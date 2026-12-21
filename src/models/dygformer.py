import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.base import BaseModel
from src.utils.clearml_logger import current_run, init_run
from temporal_shared.data import Data
from temporal_shared.sampler import get_neighbor_sampler
from dygformer.model.dygformer import DyGFormer


class DyGFormerModel(BaseModel):
    def __init__(self, name="dygformer", time_feat_dim=32, channel_embedding_dim=32,
                 patch_size=1, num_layers=2, num_heads=2, dropout=0.1,
                 max_input_sequence_length=32, learning_rate=1e-4, batch_size=16,
                 num_epochs=10, device="cpu", seed=0, node_feat_dim=64,
                 edge_feat_dim=1, eval_item_batch_size=64, num_candidates=8,
                 amp=False, patience=5):
        super().__init__(name)
        self.time_feat_dim = time_feat_dim
        self.channel_embedding_dim = channel_embedding_dim
        self.patch_size = patch_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.max_input_sequence_length = max_input_sequence_length
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.seed = seed
        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.eval_item_batch_size = eval_item_batch_size
        self.num_candidates = num_candidates
        self.amp = bool(amp)
        self.patience = max(1, int(patience))
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        elif device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.amp_enabled = self.amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.rng = np.random.RandomState(self.seed)
        self._evaluation_cache = {}
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.n_users = 0
        self.n_items = 0
        self.best_epoch = self.num_epochs
        self.best_val_ndcg = -np.inf
        self.best_state_dict = None

    def _sample_negative_items(self, users, positive_item_ids, seen_items_mask, allow_repeats=False):
        shape = (len(users), self.num_candidates)
        if allow_repeats:
            sampled = self.rng.randint(0, self.n_items - 1, size=shape)
            return sampled + (sampled >= positive_item_ids[:, None])
        sampled = self.rng.randint(0, self.n_items, size=shape)
        collisions = (sampled == positive_item_ids[:, None]) | seen_items_mask[users[:, None], sampled]
        while collisions.any():
            sampled[collisions] = self.rng.randint(0, self.n_items, size=int(collisions.sum()))
            collisions = (sampled == positive_item_ids[:, None]) | seen_items_mask[users[:, None], sampled]
        seen_items_mask[users, positive_item_ids] = True
        return sampled

    def _graph(self, frame, cache_bytes=0):
        frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        data = Data(
            src_node_ids=frame.user_id.to_numpy(np.int64) + 1,
            dst_node_ids=frame.item_id.to_numpy(np.int64) + self.n_users + 1,
            node_interact_times=frame.timestamp.to_numpy(np.float64),
            edge_ids=np.arange(1, len(frame) + 1, dtype=np.int64),
            labels=np.ones(len(frame), dtype=np.float32),
        )
        sampler = get_neighbor_sampler(data, sample_neighbor_strategy="recent", seed=self.seed,
                                       preserve_timestamp_precision=True,
                                       max_node_id=self.n_users + self.n_items,
                                       cache_max_bytes=cache_bytes)
        edges = np.zeros((len(frame) + 1, self.edge_feat_dim), dtype=np.float32)
        edges[1:, 0] = 1
        return data, sampler, edges

    def _scores(self, users, items, times):
        src, dst = self.model.compute_src_dst_node_temporal_embeddings(users, items, times)
        return (src * dst).sum(dim=-1)

    def fit(self, train_dataset, val_dataset=None, metrics=None, max_top_n=20,
            checkpoint_path=None, resume_epoch=0, init_checkpoint_path=None):
        self.dataset_name = train_dataset.name
        self.n_users, self.n_items = train_dataset.n_users, train_dataset.n_items
        self._evaluation_cache.clear()
        self.rng = np.random.RandomState(self.seed)
        torch.manual_seed(self.seed)
        frame = train_dataset._df
        self.train_data, self.train_neighbor_sampler, edges = self._graph(frame)
        nodes = self.rng.normal(size=(self.n_users + self.n_items + 1, self.node_feat_dim)).astype(np.float32)
        nodes[0] = 0
        self.model = DyGFormer(nodes, edges, self.train_neighbor_sampler,
                               time_feat_dim=self.time_feat_dim,
                               channel_embedding_dim=self.channel_embedding_dim,
                               patch_size=self.patch_size, num_layers=self.num_layers,
                               num_heads=self.num_heads, dropout=self.dropout,
                               max_input_sequence_length=self.max_input_sequence_length,
                               device=str(self.device)).to(self.device)
        if init_checkpoint_path is not None:
            initial = torch.load(init_checkpoint_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(initial.get("best_state_dict") or initial.get("model", initial))
        self.train_edge_raw_features = self.model.edge_raw_features
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-2)
        steps_per_epoch = (self.train_data.num_interactions + self.batch_size - 1) // self.batch_size
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=self.learning_rate,
            total_steps=max(1, self.num_epochs * steps_per_epoch))
        self.best_epoch, self.best_val_ndcg = 0, -np.inf
        self.best_state_dict = None
        patience_counter = 0
        start_epoch = 0
        if resume_epoch:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if "model" in state:
                weights = state["model"]
                if resume_epoch >= self.num_epochs:
                    weights = state.get("best_state_dict") or weights
                self.model.load_state_dict(weights)
                if resume_epoch < self.num_epochs:
                    self.optimizer.load_state_dict(state["optimizer"])
                    if "total_steps" in state["scheduler"]:
                        self.scheduler.load_state_dict(state["scheduler"])
                    else:
                        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                            self.optimizer, max_lr=self.learning_rate,
                            total_steps=max(1, (self.num_epochs - state["epoch"]) * steps_per_epoch))
                    self.rng.set_state(state["rng"])
                    if "torch_rng" in state:
                        torch.set_rng_state(state["torch_rng"])
                    if self.device.type == "cuda" and "cuda_rng" in state:
                        torch.cuda.set_rng_state(state["cuda_rng"], self.device)
                    if self.device.type == "mps" and "mps_rng" in state:
                        torch.mps.set_rng_state(state["mps_rng"])
                    if "scaler" in state:
                        self.scaler.load_state_dict(state["scaler"])
                    self.best_epoch = state.get("best_epoch", 0)
                    self.best_val_ndcg = state.get("best_val_ndcg", -np.inf)
                    self.best_state_dict = state.get("best_state_dict")
                    patience_counter = state.get("patience_counter", 0)
                    start_epoch = state["epoch"]
                else:
                    start_epoch = self.num_epochs
            else:
                self.model.load_state_dict(state)
                start_epoch = resume_epoch
                self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    self.optimizer, max_lr=self.learning_rate,
                    total_steps=max(1, (self.num_epochs - resume_epoch) * steps_per_epoch))
        run = current_run()
        own_run = run is None
        if own_run and start_epoch < self.num_epochs:
            run = init_run(project=os.getenv("CLEARML_PROJECT", "recsys-btl"),
                           name=os.getenv("CLEARML_TASK_NAME", f"dygformer-{train_dataset.name}"),
                           config={"model": self.name, "dataset": train_dataset.name,
                                   "batch_size": self.batch_size, "num_candidates": self.num_candidates,
                                   "num_epochs": self.num_epochs, "learning_rate": self.learning_rate,
                                   "max_input_sequence_length": self.max_input_sequence_length,
                                   "patch_size": self.patch_size, "num_heads": self.num_heads,
                                   "channel_embedding_dim": self.channel_embedding_dim,
                                   "time_feat_dim": self.time_feat_dim, "node_feat_dim": self.node_feat_dim,
                                   "num_layers": self.num_layers, "dropout": self.dropout,
                                   "patience": self.patience,
                                   "device": str(self.device), "seed": self.seed})
        indices = np.arange(self.train_data.num_interactions)
        if resume_epoch and "model" in state:
            indices = state.get("indices", indices)
        self._train_indices = indices
        allow_repeats = self.dataset_name == "LastFM"
        for epoch in range(start_epoch, self.num_epochs):
            self.model.train()
            self.model.set_neighbor_sampler(self.train_neighbor_sampler)
            self.model.edge_raw_features = self.train_edge_raw_features
            self.rng.shuffle(indices)
            losses = []
            seen = None if allow_repeats else np.zeros((self.n_users + 1, self.n_items), dtype=bool)
            for start in tqdm(range(0, len(indices), self.batch_size), desc=f"Epoch {epoch + 1}/{self.num_epochs}"):
                ix = indices[start:start + self.batch_size]
                users = self.train_data.src_node_ids[ix]
                positive = self.train_data.dst_node_ids[ix]
                times = self.train_data.node_interact_times[ix]
                negatives = self._sample_negative_items(users, positive - self.n_users - 1,
                                                        seen, allow_repeats) + self.n_users + 1
                width = negatives.shape[1]
                with torch.autocast("cuda", enabled=self.amp_enabled):
                    pos_scores = self._scores(users, positive, times)
                    neg_scores = self._scores(np.repeat(users, width), negatives.ravel(),
                                              np.repeat(times, width)).reshape(len(ix), width)
                    loss = F.softplus(neg_scores - pos_scores[:, None]).mean()
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scaler.get_scale() >= scale:
                    self.scheduler.step()
                losses.append(float(loss.detach()))
            mean_loss = float(np.mean(losses))
            report = {"epoch": epoch + 1, "loss": mean_loss}
            if val_dataset is not None and metrics is not None:
                predictions = self.predict(val_dataset, max_top_n)
                users = val_dataset.get_holdout_users()
                values = metrics(predictions[users], val_dataset.get_holdout_array()[users])
                report.update({f"val/{key}": float(value) for key, value in values.items()})
                ndcg = float(values["ndcg@20"])
                if ndcg > self.best_val_ndcg:
                    self.best_val_ndcg, self.best_epoch = ndcg, epoch + 1
                    self.best_state_dict = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                report["val/patience"] = patience_counter
            else:
                self.best_epoch = epoch + 1
            report["lr"] = self.optimizer.param_groups[0]["lr"]
            if run is not None:
                run.log(report)
            if checkpoint_path is not None:
                self.save_checkpoint(checkpoint_path, epoch + 1, patience_counter)
            if val_dataset is not None and patience_counter >= self.patience:
                break
        if self.best_state_dict is not None and val_dataset is not None:
            self.model.load_state_dict(self.best_state_dict)
        if own_run and run is not None:
            run.finish()
        return self

    def save_checkpoint(self, path, epoch=None, patience_counter=0):
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scheduler": self.scheduler.state_dict(), "rng": self.rng.get_state(),
                 "torch_rng": torch.get_rng_state(), "scaler": self.scaler.state_dict(),
                 "indices": self._train_indices,
                 "epoch": epoch if epoch is not None else self.best_epoch,
                 "best_epoch": self.best_epoch, "best_val_ndcg": self.best_val_ndcg,
                 "best_state_dict": self.best_state_dict,
                 "patience_counter": patience_counter}
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        if self.device.type == "mps":
            state["mps_rng"] = torch.mps.get_rng_state()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    @torch.no_grad()
    def predict(self, dataset, top_n, split=None, prediction_cache=None):
        self.model.eval()
        predictions = np.zeros((dataset.n_users, top_n), dtype=np.int64)
        key = ("test", dataset.name) if dataset._split == "test" else (id(dataset), dataset._split)
        cached = self._evaluation_cache.get(key)
        if cached is None:
            parts = [dataset._df_train, dataset._df_val]
            if dataset._split == "test":
                parts.append(dataset._df_test)
            history = pd.concat(parts, ignore_index=True).sort_values("timestamp", kind="mergesort")
            _, sampler, edges = self._graph(history, cache_bytes=64 * 1024 * 1024 if dataset._split == "val" else 0)
            by_user = {int(uid): (group.timestamp.to_numpy(np.float64), group.item_id.to_numpy(np.int64))
                       for uid, group in history.groupby("user_id", sort=False)}
            cached = (sampler, torch.from_numpy(edges).to(self.device), by_user)
            self._evaluation_cache[key] = cached
        sampler, edges, by_user = cached
        self.model.set_neighbor_sampler(sampler)
        self.model.edge_raw_features = edges
        item_nodes = np.arange(self.n_items, dtype=np.int64) + self.n_users + 1
        for row in tqdm(dataset._holdout_df[["user_id", "timestamp"]].itertuples(index=False),
                        total=len(dataset._holdout_df), desc=f"Predict {dataset._split}"):
            user, timestamp = int(row.user_id), float(row.timestamp)
            prediction_key = (user, timestamp)
            if prediction_cache is not None and prediction_key in prediction_cache:
                predictions[user] = prediction_cache[prediction_key]
                continue
            scores = torch.empty(self.n_items, dtype=torch.float32, device=self.device)
            for start in range(0, self.n_items, self.eval_item_batch_size):
                end = min(start + self.eval_item_batch_size, self.n_items)
                size = end - start
                scores[start:end] = self._scores(np.full(size, user + 1, dtype=np.int64),
                                                 item_nodes[start:end],
                                                 np.full(size, timestamp, dtype=np.float64)).float()
            if dataset.name != "LastFM":
                times, items = by_user[user]
                seen = items[:np.searchsorted(times, timestamp, side="left")].copy()
                scores[torch.as_tensor(seen, dtype=torch.long, device=self.device)] = -torch.inf
            top = torch.topk(scores, k=top_n).indices.cpu().numpy()
            predictions[user] = top
            if prediction_cache is not None:
                prediction_cache[prediction_key] = top
        return predictions

    def load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state.get("model", state))
        return self

    def predict_many_test_holdouts(self, datasets, top_n):
        prediction_cache = {}
        return [self.predict(dataset, top_n, prediction_cache=prediction_cache) for dataset in datasets]

    def suggest_additional_params(self):
        return {"num_epochs": int(self.best_epoch)}
