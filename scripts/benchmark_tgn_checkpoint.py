import argparse
from pathlib import Path
import resource
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from src.models.tgn import TGNModel
from tgn.model.tgn import TGN
from tgn.utils.data import Data
from tgn.utils.utils import get_neighbor_finder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("checkpoint", "bptt"), required=True)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=1025)
    parser.add_argument("--dim", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(37)
    checkpoint(lambda x: x.sin(), torch.ones(1, requires_grad=True), use_reentrant=False).sum().backward()
    n_users, n_items = 32, args.nodes - 33
    count = 256 * args.blocks
    sources = np.arange(count) % n_users + 1
    destinations = (np.arange(count) // n_users) % 16 + n_users + 1
    times = np.arange(1, count + 1, dtype=np.float64)
    edges = np.zeros(count, dtype=np.int64)
    data = Data(sources, destinations, times, edges, np.ones(count))
    trainer = TGNModel(device="cpu", memory_dim=args.dim, n_degree=4,
                       num_candidates=8, dropout=0., use_window=True, aggregator="mean")
    trainer.n_users, trainer.n_items, trainer.train_data = n_users, n_items, data
    trainer.seen_items_mask = np.zeros((n_users, n_items), dtype=bool)
    trainer.model = TGN(
        get_neighbor_finder(data, uniform=False, max_node_idx=args.nodes - 1),
        np.zeros((args.nodes, args.dim), np.float32), np.zeros((1, args.dim), np.float32),
        "cpu", n_layers=1, n_heads=2, dropout=0., use_memory=True,
        memory_dimension=args.dim, message_function="identity", aggregator_type="mean",
        use_edge_features=False, use_window=True,
    )
    prepared = [trainer._prepare_batch(start, start + 256) for start in range(0, count, 256)]
    state = trainer.model.initialize_memory()
    loss = torch.zeros(())
    for batch in prepared:
        if args.mode == "checkpoint":
            state, batch_loss = checkpoint(trainer._forward_block, state, batch, use_reentrant=False)
        else:
            state, batch_loss = trainer._forward_block(state, batch)
        loss = loss + batch_loss
    loss = loss / count
    loss.backward()
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    print(f"{args.mode}: loss={loss.item():.6f}, peak_rss={peak_mib:.1f} MiB")


if __name__ == "__main__":
    main()
