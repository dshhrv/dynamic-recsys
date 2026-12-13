from src.base import BaseModel
from src.utils.clearml_logger import current_run, init_run
import torch
import torch.nn.functional as F
import random
import numpy as np
import pandas as pd
import os
from pathlib import Path

from graphmixer.utils.DataLoader import Data
from graphmixer.utils.utils import get_neighbor_sampler
from graphmixer.models.graphmixer import GraphMixer
from graphmixer.utils.utils import NeighborSampler
from tqdm import tqdm

class GraphMixerModel(BaseModel):
    def __init__(self,
                name="graphmixer",
                time_feat_dim=100,
                num_tokens=20,
                num_layers=2,
                token_dim_expansion_factor=0.5,
                channel_dim_expansion_factor=4.0,
                dropout=0.1,
                learning_rate=1e-4,
                batch_size=200,
                num_epochs=50,
                num_neighbors=10,
                time_gap=2000,
                device="cuda",
                seed=0,
                node_feat_dim=64,
                edge_feat_dim=1,
                num_channels=64,
                eval_item_batch_size=1024,
                num_candidates=128,
                amp=False,
                patience=5,
                ):
        super().__init__(name)
        self.time_feat_dim = time_feat_dim
        self.num_tokens = num_neighbors
        self.num_layers = num_layers
        self.token_dim_expansion_factor = token_dim_expansion_factor
        self.channel_dim_expansion_factor = channel_dim_expansion_factor
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.num_neighbors = num_neighbors
        self.time_gap = time_gap
        self.seed = seed
        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.num_channels = num_channels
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
        self._evaluation_cache = {}
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self._completed_epochs = 0
        self._patience_counter = 0
        self._train_indices = None
        self.n_users = 0
        self.n_items = 0
        self.eval_item_batch_size = eval_item_batch_size
        self.best_epoch = self.num_epochs
        self.best_val_ndcg = -np.inf
        self.best_state_dict = None

    def _sample_negative_items(self, users, positive_item_ids, seen_items_mask, allow_repeats=False):
        shape = (len(users), self.num_candidates)
        if allow_repeats:
            if self.n_items < 2:
                raise ValueError("Negative sampling requires at least two items")
            sampled = self.rng.randint(0, self.n_items - 1, size=shape)
            return sampled + (sampled >= positive_item_ids[:, None])

        sampled = self.rng.randint(0, self.n_items, size=shape)
        collisions = (sampled == positive_item_ids[:, None]) | seen_items_mask[users[:, None], sampled]
        while collisions.any():
            sampled[collisions] = self.rng.randint(0, self.n_items, size=int(collisions.sum()))
            collisions = (sampled == positive_item_ids[:, None]) | seen_items_mask[users[:, None], sampled]
        seen_items_mask[users, positive_item_ids] = True
        return sampled

    def fit(
        self,
        train_dataset,
        val_dataset=None,
        metrics=None,
        max_top_n=20,
        checkpoint_path=None,
        resume_epoch=0,
    ):
        self._evaluation_cache.clear()
        self.best_epoch = self.num_epochs
        self.best_val_ndcg = -np.inf
        self.best_state_dict = None
        run = current_run()
        created_run = run is None

        if created_run:
            run = init_run(
                project=os.getenv("CLEARML_PROJECT", "recsys-btl"),
                name=os.getenv("CLEARML_TASK_NAME", f"graphmixer-{train_dataset.name}"),
                config={
                    "model": self.name,
                    "dataset": train_dataset.name,
                    "time_feat_dim": self.time_feat_dim,
                    "num_tokens": self.num_tokens,
                    "num_layers": self.num_layers,
                    "token_dim_expansion_factor": self.token_dim_expansion_factor,
                    "channel_dim_expansion_factor": self.channel_dim_expansion_factor,
                    "dropout": self.dropout,
                    "learning_rate": self.learning_rate,
                    "batch_size": self.batch_size,
                    "num_epochs": self.num_epochs,
                    "num_neighbors": self.num_neighbors,
                    "time_gap": self.time_gap,
                    "num_channels": self.num_channels,
                    "num_candidates": self.num_candidates,
                    "device": str(self.device),
                    "seed": self.seed,
                    "amp": self.amp_enabled,
                    "patience": self.patience,
                },
            )
        torch.manual_seed(self.seed)
        self.rng = np.random.RandomState(self.seed)

        self.n_users = train_dataset.n_users
        self.n_items = train_dataset.n_items
        allow_repeats = train_dataset.name == "LastFM"

        train_df = (train_dataset._df.sort_values("timestamp", kind="mergesort").reset_index(drop=True))
        self.train_df = train_df.copy()

        if val_dataset is not None:
            self.val_df = val_dataset._df.copy()

        source_nodes = train_df["user_id"].to_numpy(np.int64) + 1
        destination_nodes = (train_df["item_id"].to_numpy(np.int64) + self.n_users + 1)
        timestamps = train_df["timestamp"].to_numpy(np.float64)
        edge_ids = np.arange(1, len(train_df) + 1, dtype=np.int64)

        num_nodes = self.n_users + self.n_items + 1

        node_features = self.rng.normal(size=(num_nodes, self.node_feat_dim)).astype(np.float32)
        edge_features = np.zeros(
            (len(train_df) + 1, self.edge_feat_dim), dtype=np.float32
        )
        edge_features[1:, 0] = 1.0

            
        node_features[0] = 0
        edge_features[0] = 0
        self.train_data = Data(
            src_node_ids=source_nodes,
            dst_node_ids=destination_nodes,
            node_interact_times=timestamps,
            edge_ids=edge_ids,
            labels=np.ones(len(train_df), dtype=np.float32),
        )
        self.train_neighbor_sampler = get_neighbor_sampler(
            data=self.train_data,
            sample_neighbor_strategy="recent",
            seed=self.seed,
            preserve_timestamp_precision=train_dataset.name == "LastFM",
            max_node_id=self.n_users + self.n_items,
        )
        self.model = GraphMixer(
            node_raw_features=node_features,
            edge_raw_features=edge_features,
            neighbor_sampler=self.train_neighbor_sampler,
            time_feat_dim=self.time_feat_dim,
            num_tokens=self.num_tokens,
            num_layers=self.num_layers,
            token_dim_expansion_factor=self.token_dim_expansion_factor,
            channel_dim_expansion_factor=self.channel_dim_expansion_factor,
            dropout=self.dropout,
            num_channels=self.num_channels,
            device=str(self.device),
        ).to(self.device)
        self.train_edge_raw_features = self.model.edge_raw_features.clone()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=1e-2,
            fused=self.device.type == "cuda",
        )
        num_interactions = self.train_data.num_interactions
        indices = np.arange(num_interactions)
        steps_per_epoch = (num_interactions + self.batch_size - 1) // self.batch_size
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.learning_rate,
            total_steps=max(1, self.num_epochs * steps_per_epoch),
        )
        patience_counter = 0
        start_epoch = resume_epoch
        if resume_epoch and checkpoint_path is not None:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self._restore_checkpoint(state)
            if "model" in state:
                indices = self._train_indices
                patience_counter = self._patience_counter
                start_epoch = self._completed_epochs
            else:
                self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    self.optimizer,
                    max_lr=self.learning_rate,
                    total_steps=max(1, (self.num_epochs - resume_epoch) * steps_per_epoch),
                )
        self._completed_epochs = start_epoch
        self._patience_counter = patience_counter
        self._train_indices = indices

        for epoch in range(start_epoch, self.num_epochs):
            seen_items_mask = None if allow_repeats else np.zeros((self.n_users + 1, self.n_items), dtype=bool)
            self.model.train()
            self.rng.shuffle(indices)
            epoch_loss_sum = torch.zeros((), device=self.device)
            epoch_batches = 0
            for start in tqdm(range(0, num_interactions, self.batch_size), desc=f"Epoch {epoch + 1}/{self.num_epochs}"):
                batch_indices = indices[start:start + self.batch_size]
                users = self.train_data.src_node_ids[batch_indices]
                positive_items = self.train_data.dst_node_ids[batch_indices]
                times = self.train_data.node_interact_times[batch_indices]
                batch_size = len(batch_indices)
                positive_item_ids = positive_items - self.n_users - 1
                negative_item_ids = self._sample_negative_items(
                    users, positive_item_ids, seen_items_mask, allow_repeats=allow_repeats,
                )
                negative_items = (negative_item_ids + self.n_users + 1)
                with torch.autocast("cuda", enabled=self.amp_enabled):
                    all_embeddings = self.model.compute_node_temporal_embeddings(
                        node_ids=np.concatenate([users, positive_items, negative_items.reshape(-1)]),
                        node_interact_times=np.concatenate([
                            times,
                            times,
                            np.repeat(times, self.num_candidates),
                        ]),
                        num_neighbors=self.num_neighbors,
                        time_gap=self.time_gap,
                    )
                    user_embeddings = all_embeddings[:batch_size]
                    positive_embeddings = all_embeddings[batch_size:2 * batch_size]
                    negative_embeddings = all_embeddings[2 * batch_size:]
                    positive_scores = torch.sum(user_embeddings * positive_embeddings, dim=1)
                    negative_embeddings = negative_embeddings.view(batch_size, self.num_candidates, -1)
                    negative_scores = torch.einsum("bd,bkd->bk", user_embeddings, negative_embeddings)
                    loss = F.softplus(negative_scores - positive_scores.unsqueeze(1)).mean()
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scaler.get_scale() >= scale:
                    self.scheduler.step()
                with torch.no_grad():
                    self.model.node_raw_features[0].zero_()
                epoch_loss_sum += loss.detach().float()
                epoch_batches += 1
            mean_train_loss = (epoch_loss_sum / epoch_batches).item()
            log_dict = {"epoch": epoch + 1, "loss": mean_train_loss, "lr": self.optimizer.param_groups[0]["lr"]}

            if val_dataset is not None and metrics is not None:
                val_predictions = self.predict(val_dataset, top_n=max_top_n, split="validation")
                holdout_users = val_dataset.get_holdout_users()
                val_metrics = metrics(val_predictions[holdout_users, :], val_dataset.get_holdout_array()[holdout_users])
                log_dict.update({f"val/{k}": float(v) for k, v in val_metrics.items()})

                val_ndcg = float(val_metrics["ndcg@20"])
                if val_ndcg > self.best_val_ndcg:
                    self.best_val_ndcg = val_ndcg
                    self.best_epoch = epoch + 1
                    self.best_state_dict = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                log_dict["val/patience"] = patience_counter

                self.model.set_neighbor_sampler(self.train_neighbor_sampler)
                self.model.edge_raw_features = self.train_edge_raw_features
                self.model.train()

            run.log(log_dict)
            self._completed_epochs = epoch + 1
            self._patience_counter = patience_counter
            if checkpoint_path is not None:
                self.save_checkpoint(checkpoint_path)
            print(f"Epoch {epoch + 1}/{self.num_epochs}, loss={mean_train_loss:.4f}")
            if val_dataset is not None and metrics is not None and patience_counter >= self.patience:
                break
        if val_dataset is not None and self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        if created_run:
            run.finish()
        return self



    @torch.no_grad()
    def predict(self, dataset, top_n, split=None, prediction_cache=None):
        self.model.eval()
        if split is None:
            split = "validation" if dataset._split == "val" else dataset._split
        predictions = np.zeros((dataset.n_users, top_n), dtype=np.int64)
        targets = dataset._holdout_df[["user_id", "timestamp"]]
        cache_key = ("test", dataset.name) if dataset._split == "test" else (id(dataset), dataset._split)
        cached = self._evaluation_cache.get(cache_key)
        if cached is None:
            if dataset._split == "val":
                history_graph = pd.concat(
                    [dataset._df_train, dataset._df_val],
                    ignore_index=True,
                )
            else:
                history_graph = pd.concat(
                    [dataset._df_train, dataset._df_val, dataset._df_test],
                    ignore_index=True,
                )
            history_graph = history_graph.sort_values(
                "timestamp", kind="mergesort"
            ).reset_index(drop=True)
            source_nodes = history_graph["user_id"].to_numpy(np.int64) + 1
            destination_nodes = history_graph["item_id"].to_numpy(np.int64) + self.n_users + 1
            timestamps = history_graph["timestamp"].to_numpy(np.float64)
            edge_ids = np.arange(1, len(history_graph) + 1, dtype=np.int64)
            history_data = Data(src_node_ids=source_nodes, dst_node_ids=destination_nodes, node_interact_times=timestamps, edge_ids=edge_ids, labels=np.ones(len(history_graph), dtype=np.float32))
            eval_neighbor_sampler = get_neighbor_sampler(data=history_data,
                                                        sample_neighbor_strategy="recent",
                                                        seed=self.seed,
                                                        preserve_timestamp_precision=dataset.name == "LastFM",
                                                        max_node_id=self.n_users + self.n_items,
                                                        cache_max_bytes=64 * 1024 * 1024 if dataset._split == "val" else 0)
            self.model.set_neighbor_sampler(eval_neighbor_sampler)
            history_edge_features = np.zeros((len(history_graph) + 1, self.edge_feat_dim), dtype=np.float32)
            history_edge_features[1:, 0] = 1.0
            self.model.edge_raw_features = torch.from_numpy(history_edge_features).float().to(self.device)
            history_by_user = {}
            for user_id, group in history_graph.groupby("user_id", sort=False):
                history_by_user[int(user_id)] = (
                    group["timestamp"].to_numpy(np.float64),
                    group["item_id"].to_numpy(np.int64),
                )
            cached = (
                history_graph, eval_neighbor_sampler, self.model.edge_raw_features,
                history_by_user,
            )
            self._evaluation_cache[cache_key] = cached
        history_graph, eval_neighbor_sampler, edge_features, history_by_user = cached
        self.model.set_neighbor_sampler(eval_neighbor_sampler)
        self.model.edge_raw_features = edge_features
        all_item_ids = np.arange(self.n_items, dtype=np.int64)
        all_item_nodes = all_item_ids + self.n_users + 1

        for row in tqdm(targets.itertuples(index=False), total=len(targets), desc=f"Predict {split}"):
            user_id = int(row.user_id)
            target_time = float(row.timestamp)
            prediction_key = (user_id, target_time)
            if prediction_cache is not None and prediction_key in prediction_cache:
                predictions[user_id] = prediction_cache[prediction_key]
                continue
            user_node = np.array([user_id + 1], dtype=np.int64)
            user_time = np.array([target_time], dtype=np.float64)

            user_embedding = self.model.compute_node_temporal_embeddings(node_ids=user_node, node_interact_times=user_time, num_neighbors=self.num_neighbors, time_gap=self.time_gap)

            scores = torch.empty(self.n_items, dtype=torch.float32, device=self.device)
            for start in range(0, self.n_items, self.eval_item_batch_size):
                end = min(start + self.eval_item_batch_size, self.n_items)
                item_nodes = all_item_nodes[start:end]
                item_times = np.full(len(item_nodes), target_time, dtype=np.float64)
                item_embeddings = self.model.compute_node_temporal_embeddings(node_ids=item_nodes, node_interact_times=item_times, num_neighbors=self.num_neighbors, time_gap=self.time_gap)
                scores[start:end] = torch.matmul(item_embeddings, user_embedding.squeeze(0)).float()

            if dataset.name != "LastFM":
                user_times, user_items = history_by_user[user_id]
                seen_items = user_items[:np.searchsorted(user_times, target_time, side="left")]
                scores[torch.as_tensor(seen_items, dtype=torch.long, device=self.device)] = -torch.inf
            top_items = torch.topk(scores, k=top_n).indices.cpu().numpy()
            predictions[user_id] = top_items
            if prediction_cache is not None:
                prediction_cache[prediction_key] = top_items
        return predictions

    def predict_many_test_holdouts(self, datasets, top_n):
        prediction_cache = {}
        return [
            self.predict(dataset, top_n, prediction_cache=prediction_cache)
            for dataset in datasets
        ]

    def load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self._restore_checkpoint(state)
        return self

    def _restore_checkpoint(self, state):
        weights = state.get("model", state)
        weights.setdefault("node_raw_features", self.model.node_raw_features.detach().cpu())
        self.model.load_state_dict(weights)
        if "model" in state and self.optimizer is not None:
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            self.scaler.load_state_dict(state["scaler"])
            self.rng.set_state(state["rng"])
            self._train_indices = state["indices"]
            torch.set_rng_state(state["torch_rng"])
            if self.device.type == "cuda" and "cuda_rng" in state:
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)
            if self.device.type == "mps" and "mps_rng" in state:
                torch.mps.set_rng_state(state["mps_rng"])
            self.best_epoch = state["best_epoch"]
            self.best_val_ndcg = state["best_val_ndcg"]
            self.best_state_dict = state["best_state_dict"]
            self._patience_counter = state["patience_counter"]
            self._completed_epochs = state["epoch"]

    def save_checkpoint(self, path):
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": self.rng.get_state(),
            "indices": self._train_indices,
            "torch_rng": torch.get_rng_state(),
            "epoch": self._completed_epochs,
            "best_epoch": self.best_epoch,
            "best_val_ndcg": self.best_val_ndcg,
            "best_state_dict": self.best_state_dict,
            "patience_counter": self._patience_counter,
        }
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        if self.device.type == "mps":
            state["mps_rng"] = torch.mps.get_rng_state()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f".{path.name}.tmp")
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)

    
    def suggest_additional_params(self):
        return {"num_epochs": int(self.best_epoch)}
    
