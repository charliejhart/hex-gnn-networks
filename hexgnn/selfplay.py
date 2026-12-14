"""Train a network by self-play with the hex-selfplay engine.

    python -m hexgnn.selfplay --model rescnn --size 9 \\
        --engine ../hex-selfplay/target/release/hex-selfplay --out runs/selfplay-rescnn

Each generation exports the current network as TorchScript, runs the engine
to play games with it, and then trains on the most recent positions. The
engine is https://github.com/charliejhart/hex-selfplay.

By default the engine fills in dead and captured cells and searches only
undominated moves. Each sample holds the filled-in board the network saw and
the moves the search considered; training masks the policy to those moves.
For the dual model the engine also writes each sample's graph, so training
builds no graphs in Python.

The output directory holds gen-NNNN.pt (the network that played generation
NNNN), games/gen-NNNN/ (that generation's samples), checkpoint.pt (the latest
weights and optimiser state, used to resume) and generations.jsonl (one line
of training metrics per generation).
"""

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from . import board as hb
from . import models as hm
from .data import GraphBatch, GridBatch
from .train import run_epoch


def input_kind(model):
    if getattr(model, "dual", False):
        return "dual"
    return "graph" if model.graph_input else "grid"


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


class _DualExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, edge_type, batch, counts):
        return self.model(x, (edge_index, edge_type), batch, counts.shape[0])


def example_inputs(model, size, batch=3):
    """Inputs in the engine's format, for tracing and tests."""
    boards = torch.zeros(batch, size * size, dtype=torch.long)
    for i in range(batch):
        boards[i, i] = hb.TO_PLAY
        boards[i, -1 - i] = hb.OPPONENT
    kind = input_kind(model)
    if kind == "grid":
        return (hb.grid_features(boards),)
    if kind == "dual":
        # Small synthetic graphs of different sizes with both edge types.
        xs, edges, types, owner, counts, offset = [], [], [], [], [], 0
        for g in range(batch):
            n = 6 + g
            kinds = torch.tensor([0] * (n - 4) + [3, 3, 4, 4])
            x = torch.nn.functional.one_hot(kinds, 5).float()
            xs.append(torch.cat([x, torch.full((n, 1), 0.1 * g)], dim=1))
            src = torch.arange(n)
            dst = (src + 1) % n
            edges.append(torch.stack([torch.cat([src, dst]), torch.cat([dst, src])]) + offset)
            types.append(torch.arange(2 * n) % 2)
            owner.append(torch.full((n,), g, dtype=torch.long))
            counts.append(n)
            offset += n
        return torch.cat(xs), torch.cat(edges, dim=1), torch.cat(types), torch.cat(owner), torch.tensor(counts)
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
    wrapper = {"grid": _GridExport, "graph": _GraphExport, "dual": _DualExport}[input_kind(model)](model)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example_inputs(model, size), check_trace=False)
    traced.save(str(path))
    return traced


@dataclass
class SelfPlayPositions:
    boards: np.ndarray      # [S, cells] uint8, filled-in canonical boards
    policies: np.ndarray    # [S, cells] float32
    moves: np.ndarray       # [S, cells] uint8, 1 where the search looked
    values: np.ndarray      # [S] float32
    graphs: tuple = None    # dual graphs: nodes [N, 2], edges [E, 3], node and edge starts [S + 1]

    def __len__(self):
        return len(self.values)


def load_recent(games_dir, max_positions):
    """The newest chunks under games_dir, up to max_positions positions.
    A chunk counts once its values file exists: the engine writes it last."""
    chunks = sorted(Path(games_dir).glob("gen-*/*.values.npy"), key=lambda p: (p.parent.name, p.name), reverse=True)
    parts, total = [], 0
    for values_path in chunks:
        stem = str(values_path)[: -len(".values.npy")]
        part = {name: np.load(f"{stem}.{name}.npy") for name in ("boards", "policies", "moves", "values")}
        if Path(f"{stem}.graph_counts.npy").exists():
            for name in ("graph_nodes", "graph_edges", "graph_counts"):
                part[name] = np.load(f"{stem}.{name}.npy")
        parts.append(part)
        total += len(part["values"])
        if total >= max_positions:
            break
    if not parts:
        raise FileNotFoundError(f"no samples under {games_dir}")

    def cat(name):
        return np.concatenate([p[name] for p in parts])

    graphs = None
    if all("graph_counts" in p for p in parts):
        counts = cat("graph_counts").astype(np.int64)
        starts = [np.concatenate([[0], np.cumsum(counts[:, k])]) for k in (0, 1)]
        graphs = (cat("graph_nodes"), cat("graph_edges").astype(np.int64), starts[0], starts[1])
    return SelfPlayPositions(cat("boards"), cat("policies"), cat("moves"), cat("values"), graphs)


class GridCollate:
    """Grid batches, with each position rotated by 180 degrees at random."""

    def __init__(self, positions, rotate=True):
        self.p, self.rotate = positions, rotate

    def __call__(self, indices):
        boards = torch.as_tensor(self.p.boards[indices], dtype=torch.long)
        target = torch.as_tensor(self.p.policies[indices])
        legal = torch.as_tensor(self.p.moves[indices]).bool()
        if self.rotate:
            flip = torch.rand(len(indices)) < 0.5
            boards[flip], target[flip], legal[flip] = boards[flip].flip(-1), target[flip].flip(-1), legal[flip].flip(-1)
        return GridBatch(x=hb.grid_features(boards), target=target, legal=legal,
                         value=torch.as_tensor(self.p.values[indices]))


class GraphCollate:
    """Shannon graph batches, built in Python from the boards."""

    def __init__(self, positions):
        self.p = positions

    def __call__(self, indices):
        xs, edges, owner, targets, legal, offset = [], [], [], [], [], 0
        for g, i in enumerate(indices):
            cells, edge_index = hb.shannon_graph(self.p.boards[i])
            n = len(cells) + 2
            x = torch.zeros(n, 2)
            x[:-2, 0] = 1
            x[-2:, 1] = 1
            xs.append(x)
            edges.append(edge_index + offset)
            owner.append(torch.full((n,), g, dtype=torch.long))
            targets.append(torch.cat([torch.as_tensor(self.p.policies[i][cells]), torch.zeros(2)]))
            legal.append(torch.cat([torch.as_tensor(self.p.moves[i][cells]).bool(), torch.zeros(2, dtype=torch.bool)]))
            offset += n
        return GraphBatch(x=torch.cat(xs), edge_index=torch.cat(edges, dim=1), batch=torch.cat(owner),
                          target=torch.cat(targets), legal=torch.cat(legal),
                          value=torch.as_tensor(self.p.values[indices]))


@dataclass
class DualBatch:
    x: torch.Tensor           # [nodes, DUAL_FEATURES]
    edge_index: tuple         # (edge_index [2, E], edge_type [E])
    batch: torch.Tensor       # [nodes]
    target: torch.Tensor      # [nodes]
    legal: torch.Tensor       # [nodes] bool
    value: torch.Tensor       # [B]

    def to(self, device):
        return DualBatch(self.x.to(device), tuple(t.to(device) for t in self.edge_index), self.batch.to(device),
                         self.target.to(device), self.legal.to(device), self.value.to(device))


class DualCollate:
    """Dual graph batches, sliced from the graphs the engine wrote."""

    def __init__(self, positions):
        self.p = positions

    def __call__(self, indices):
        nodes, edges, node_start, edge_start = self.p.graphs
        cells = self.p.boards.shape[1]
        xs, edge_parts, owner, targets, legal, offset = [], [], [], [], [], 0
        for g, i in enumerate(indices):
            nd = torch.as_tensor(nodes[node_start[i]:node_start[i + 1]].astype(np.int64))
            ed = torch.as_tensor(edges[edge_start[i]:edge_start[i + 1]])
            n = len(nd)
            x = torch.nn.functional.one_hot(nd[:, 0], 5).float()
            xs.append(torch.cat([x, nd[:, 1:2].float() / cells], dim=1))
            edge_parts.append(ed + torch.tensor([offset, offset, 0]))
            owner.append(torch.full((n,), g, dtype=torch.long))
            empty = np.flatnonzero(self.p.boards[i] == hb.EMPTY)
            pad = n - len(empty)
            targets.append(torch.cat([torch.as_tensor(self.p.policies[i][empty]), torch.zeros(pad)]))
            legal.append(torch.cat([torch.as_tensor(self.p.moves[i][empty]).bool(), torch.zeros(pad, dtype=torch.bool)]))
            offset += n
        e = torch.cat(edge_parts)
        return DualBatch(x=torch.cat(xs), edge_index=(e[:, :2].t().contiguous(), e[:, 2].contiguous()),
                         batch=torch.cat(owner), target=torch.cat(targets), legal=torch.cat(legal),
                         value=torch.as_tensor(self.p.values[indices]))


def collate_for(model, positions):
    kind = input_kind(model)
    if kind == "dual":
        if positions.graphs is None:
            raise ValueError("these samples have no graphs: run the engine with --input dual")
        return DualCollate(positions)
    return GraphCollate(positions) if kind == "graph" else GridCollate(positions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=hm.SELFPLAY_MODELS, required=True)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--engine", required=True, help="path to the hex-selfplay binary")
    parser.add_argument("--out", required=True)
    parser.add_argument("--init", help="start from these weights, such as a best.pt trained on MoHex games")
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--games", type=int, default=1000, help="games per generation")
    parser.add_argument("--simulations", type=int, default=200)
    parser.add_argument("--parallel", type=int, default=256, help="games the engine plays at once")
    parser.add_argument("--no-analysis", action="store_true",
                        help="turn off the engine's dead cell, captured cell and dominated move analysis")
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
            args.engine, "--model", str(network), "--input", input_kind(model),
            "--device", device.type, "--size", str(args.size), "--games", str(args.games),
            "--simulations", str(args.simulations), "--parallel", str(args.parallel),
            "--analysis", "off" if args.no_analysis else "on",
            "--seed", str(gen), "--out", str(out / "games" / name),
        ], check=True)
        played = time.time() - began

        positions = load_recent(out / "games", args.window)
        sampler = RandomSampler(range(len(positions)), replacement=True, num_samples=args.steps * args.batch_size)
        loader = DataLoader(range(len(positions)), batch_size=args.batch_size, sampler=sampler,
                            collate_fn=collate_for(model, positions), num_workers=args.workers)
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
