"""Train a network by self-play with the hex-selfplay engine.

    python -m hexgnn.selfplay --model rescnn --size 9 \\
        --engine ../hex-selfplay/target/release/hex-selfplay --out runs/selfplay-rescnn

Each generation exports the current network as TorchScript, runs the engine
to play games with it, and then trains on the most recent positions. The
engine is https://github.com/charliejhart/hex-selfplay.

The output directory holds gen-NNNN.pt (the network that played generation
NNNN), games/gen-NNNN/ (that generation's samples), checkpoint.pt (the latest
weights and optimiser state, used to resume) and generations.jsonl (one line
of training metrics per generation).
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from . import board as hb
from . import models as hm
from .data import GraphCollate, GridCollate
from .train import run_epoch


class _GridExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)


class _GraphExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, batch, counts):
        return self.model(x, edge_index, batch, counts.shape[0])


def example_inputs(model, size, batch=3):
    """Inputs in the engine's format for a batch of near-empty boards."""
    boards = torch.zeros(batch, size * size, dtype=torch.long)
    for i in range(batch):
        boards[i, i] = hb.TO_PLAY
        boards[i, -1 - i] = hb.OPPONENT
    if not model.graph_input:
        return (hb.grid_features(boards),)
    xs, edges, owner, counts, offset = [], [], [], [], 0
    for g, b in enumerate(boards):
        cells, edge_index = hb.shannon_graph(b.numpy())
        n = len(cells) + 2
        x = torch.zeros(n, 2)
        x[:-2, 0] = 1
        x[-2:, 1] = 1
        xs.append(x)
        edges.append(edge_index + offset)
        owner.append(torch.full((n,), g, dtype=torch.long))
        counts.append(n)
        offset += n
    return torch.cat(xs), torch.cat(edges, dim=1), torch.cat(owner), torch.tensor(counts)


def export(model, size, path):
    """Save the model as TorchScript in the engine's input format (see the
    engine's src/net.rs) for a size x size board."""
    if getattr(model, "random_dims", 0):
        raise ValueError("models with random node features cannot be exported for self-play")
    model.eval()
    wrapper = _GraphExport(model) if model.graph_input else _GridExport(model)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example_inputs(model, size), check_trace=False)
    traced.save(str(path))
    return traced


class SelfPlayPositions:
    """Samples from the engine, in the form GridCollate and GraphCollate read."""

    def __init__(self, boards, policies, values):
        self.boards, self.policies, self.values = boards, policies, values

    def __len__(self):
        return len(self.values)

    def policy(self, i):
        return self.policies[i]


def load_recent(games_dir, max_positions):
    """The newest chunks under games_dir, up to max_positions positions.
    A chunk counts once its values file exists: the engine writes it last."""
    chunks = sorted(Path(games_dir).glob("gen-*/*.values.npy"), key=lambda p: (p.parent.name, p.name), reverse=True)
    boards, policies, values, total = [], [], [], 0
    for values_path in chunks:
        stem = str(values_path)[: -len(".values.npy")]
        v = np.load(values_path)
        boards.append(np.load(stem + ".boards.npy"))
        policies.append(np.load(stem + ".policies.npy"))
        values.append(v)
        total += len(v)
        if total >= max_positions:
            break
    if not values:
        raise FileNotFoundError(f"no samples under {games_dir}")
    return SelfPlayPositions(np.concatenate(boards), np.concatenate(policies), np.concatenate(values))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[m for m in hm.MODEL_NAMES if m != "shannon-rni"], required=True)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--engine", required=True, help="path to the hex-selfplay binary")
    parser.add_argument("--out", required=True)
    parser.add_argument("--init", help="start from these weights, such as a best.pt trained on MoHex games")
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--games", type=int, default=1000, help="games per generation")
    parser.add_argument("--simulations", type=int, default=200)
    parser.add_argument("--parallel", type=int, default=256, help="games the engine plays at once")
    parser.add_argument("--window", type=int, default=500_000, help="train on this many of the newest positions")
    parser.add_argument("--steps", type=int, default=1000, help="training batches per generation")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = hm.build(args.model, size=args.size).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start = 0
    checkpoint = out / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        start = state["generation"] + 1
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))

    for gen in range(start, args.generations):
        name = f"gen-{gen:04d}"
        network = out / f"{name}.pt"
        export(model, args.size, network)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        began = time.time()
        subprocess.run([
            args.engine, "--model", str(network), "--input", "graph" if model.graph_input else "grid",
            "--device", device.type, "--size", str(args.size), "--games", str(args.games),
            "--simulations", str(args.simulations), "--parallel", str(args.parallel),
            "--seed", str(gen), "--out", str(out / "games" / name),
        ], check=True)
        played = time.time() - began

        positions = load_recent(out / "games", args.window)
        collate = GraphCollate(positions) if model.graph_input else GridCollate(positions, rotate=True)
        sampler = RandomSampler(range(len(positions)), replacement=True, num_samples=args.steps * args.batch_size)
        loader = DataLoader(range(len(positions)), batch_size=args.batch_size, sampler=sampler,
                            collate_fn=collate, num_workers=args.workers)
        began = time.time()
        metrics = run_epoch(model, loader, device, optimiser)
        metrics.update(generation=gen, window=len(positions), selfplay_seconds=round(played, 1),
                       train_seconds=round(time.time() - began, 1))
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "generation": gen}, checkpoint)
        with open(out / "generations.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")
        print(f"generation {gen}: policy loss {metrics['policy_loss']:.3f}, value mse {metrics['value_mse']:.3f}, "
              f"{metrics['window']} positions", flush=True)


if __name__ == "__main__":
    main()
