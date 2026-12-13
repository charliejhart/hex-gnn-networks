"""Read MoHex self-play games and turn them into training positions.

Game file format (one game per line after a header line):

    W[i7] B[k6][h4:0.43;g5:0.19;...] W[f6][f6:0.88;...] ... -1.000000

Each move after the first carries MoHex's search distribution over moves for
the position before the move. The last number is the result for the player
who made the last move (1 = won, -1 = lost). The first move of each game is
random, so it gives no training position.
"""

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import board as hb

_MOVE = re.compile(r"([WB])\[([a-k]\d+)\](?:\[([^\]]*)\])?")


@dataclass
class Positions:
    boards: np.ndarray        # [P, NUM_CELLS] uint8, canonical
    values: np.ndarray        # [P] float32, result for the player to move
    games: np.ndarray         # [P] int32, game number
    policy_start: np.ndarray  # [P + 1] int64, offsets into policy_cells
    policy_cells: np.ndarray  # [K] int16, canonical cell index
    policy_probs: np.ndarray  # [K] float32

    def __len__(self):
        return len(self.values)

    @property
    def num_games(self):
        return int(self.games.max()) + 1 if len(self.games) else 0

    def policy(self, i):
        """Dense [NUM_CELLS] target distribution for position i."""
        target = np.zeros(hb.NUM_CELLS, dtype=np.float32)
        a, b = self.policy_start[i], self.policy_start[i + 1]
        target[self.policy_cells[a:b]] = self.policy_probs[a:b]
        return target / target.sum()


def _open(path):
    path = Path(path)
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def parse_games(path, max_games=None):
    boards, values, games = [], [], []
    starts, cells, probs = [0], [], []

    with _open(path) as f:
        f.readline()  # header
        for game, line in enumerate(f):
            if max_games is not None and game >= max_games:
                break
            tokens = line.split()
            result_for_last = float(tokens[-1])
            moves = [_MOVE.fullmatch(t).groups() for t in tokens[:-1]]
            last_colour = moves[-1][0]

            # board_from[c] is the position seen by colour c, in c's frame.
            board_from = {"W": np.zeros(hb.NUM_CELLS, np.uint8),
                          "B": np.zeros(hb.NUM_CELLS, np.uint8)}
            for i, (colour, cell, dist) in enumerate(moves):
                if i > 0:
                    boards.append(board_from[colour].copy())
                    values.append(result_for_last if colour == last_colour else -result_for_last)
                    games.append(game)
                    for pair in dist.rstrip(";").split(";"):
                        name, p = pair.split(":")
                        cells.append(hb.canonical_index(hb.cell_index(*hb.parse_cell(name)), colour))
                        probs.append(float(p))
                    starts.append(len(cells))

                index = hb.cell_index(*hb.parse_cell(cell))
                for viewer in ("W", "B"):
                    k = hb.canonical_index(index, viewer)
                    board_from[viewer][k] = hb.TO_PLAY if viewer == colour else hb.OPPONENT

    return Positions(
        boards=np.stack(boards),
        values=np.asarray(values, np.float32),
        games=np.asarray(games, np.int32),
        policy_start=np.asarray(starts, np.int64),
        policy_cells=np.asarray(cells, np.int16),
        policy_probs=np.asarray(probs, np.float32),
    )


def load_positions(path, max_games=None):
    """Parse the game file, caching the result beside it as .npz."""
    path = Path(path)
    suffix = f".{max_games}" if max_games else ""
    cache = path.with_name(path.name + suffix + ".npz")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        with np.load(cache) as z:
            return Positions(**{k: z[k] for k in z.files})
    positions = parse_games(path, max_games)
    np.savez(cache, **positions.__dict__)
    return positions


def split_by_game(positions, fractions=(0.8, 0.1, 0.1), seed=0):
    """Split position indices into train, validation and test sets.

    All positions from one game go to the same set, so the test set holds
    only games the model never saw in training.
    """
    order = np.random.default_rng(seed).permutation(positions.num_games)
    n_train = int(fractions[0] * len(order))
    n_val = int(fractions[1] * len(order))
    set_of_game = np.empty(len(order), np.int8)
    set_of_game[order[:n_train]] = 0
    set_of_game[order[n_train:n_train + n_val]] = 1
    set_of_game[order[n_train + n_val:]] = 2
    which = set_of_game[positions.games]
    return [np.flatnonzero(which == s) for s in range(3)]


@dataclass
class GridBatch:
    x: torch.Tensor        # [B, NUM_CELLS, GRID_FEATURES]
    target: torch.Tensor   # [B, NUM_CELLS]
    legal: torch.Tensor    # [B, NUM_CELLS] bool
    value: torch.Tensor    # [B]

    def to(self, device):
        return GridBatch(*(t.to(device) for t in self.__dict__.values()))


@dataclass
class GraphBatch:
    x: torch.Tensor           # [nodes, 2]
    edge_index: torch.Tensor  # [2, E]
    batch: torch.Tensor       # [nodes], graph of each node
    target: torch.Tensor      # [nodes]
    legal: torch.Tensor       # [nodes] bool, False for the edge nodes
    value: torch.Tensor       # [B]

    def to(self, device):
        return GraphBatch(*(t.to(device) for t in self.__dict__.values()))


class GridCollate:
    """Batches positions for the grid models.

    rotate=True rotates each position by 180 degrees with probability 1/2.
    The rotation is a symmetry of Hex that keeps each player's edges, so it
    doubles the training data for the CNNs. The grid GNN gives the same
    output either way, because the rotation maps the grid graph onto itself.
    """

    def __init__(self, positions, rotate=False):
        self.positions = positions
        self.rotate = rotate

    def __call__(self, indices):
        p = self.positions
        boards = torch.as_tensor(p.boards[indices], dtype=torch.long)
        target = torch.as_tensor(np.stack([p.policy(i) for i in indices]))
        if self.rotate:
            flip = torch.rand(len(indices)) < 0.5
            boards[flip] = boards[flip].flip(-1)
            target[flip] = target[flip].flip(-1)
        return GridBatch(
            x=hb.grid_features(boards),
            target=target,
            legal=boards == hb.EMPTY,
            value=torch.as_tensor(p.values[indices]),
        )


SHANNON_CELL = torch.tensor([1.0, 0.0])
SHANNON_EDGE = torch.tensor([0.0, 1.0])


class GraphCollate:
    def __init__(self, positions):
        self.positions = positions

    def __call__(self, indices):
        p = self.positions
        xs, edges, batch, targets, legal = [], [], [], [], []
        offset = 0
        for g, i in enumerate(indices):
            cells, edge_index = hb.shannon_graph(p.boards[i])
            n = len(cells) + 2
            xs.append(torch.cat([SHANNON_CELL.repeat(len(cells), 1), SHANNON_EDGE.repeat(2, 1)]))
            edges.append(edge_index + offset)
            batch.append(torch.full((n,), g, dtype=torch.long))
            policy = p.policy(i)
            targets.append(torch.cat([torch.as_tensor(policy[cells]), torch.zeros(2)]))
            legal.append(torch.cat([torch.ones(len(cells), dtype=torch.bool), torch.zeros(2, dtype=torch.bool)]))
            offset += n
        return GraphBatch(
            x=torch.cat(xs),
            edge_index=torch.cat(edges, dim=1),
            batch=torch.cat(batch),
            target=torch.cat(targets),
            legal=torch.cat(legal),
            value=torch.as_tensor(p.values[indices]),
        )
