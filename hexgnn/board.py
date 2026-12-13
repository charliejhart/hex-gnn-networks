"""Hex board encoding shared by the data pipeline, the models and the export.

Cells are indexed row * SIZE + col. Row 0 is row "1" and col 0 is column "a".
White connects column a to column k. Black connects row 1 to row 11.

Positions are stored in a canonical form, from the view of the player to move:
the player to move always connects column a to column k. When Black is to move,
the board is transposed (row and column swapped), which maps Black's edges onto
White's. Cell values are EMPTY, TO_PLAY and OPPONENT.

The MoHex data is 11x11. The functions that take a board work out its size
from its length, so self-play on smaller boards uses the same code.
"""

import math
from functools import lru_cache

import numpy as np
import torch

SIZE = 11
NUM_CELLS = SIZE * SIZE

EMPTY, TO_PLAY, OPPONENT = 0, 1, 2

# Index of the two edge nodes in a Shannon graph, relative to its cell nodes.
LEFT_EDGE, RIGHT_EDGE = 0, 1

_NEIGHBOUR_OFFSETS = ((0, 1), (1, 0), (-1, 0), (0, -1), (-1, 1), (1, -1))


def cell_index(row, col):
    return row * SIZE + col


def parse_cell(name):
    """'c5' -> (row 4, col 2)."""
    return int(name[1:]) - 1, ord(name[0]) - ord("a")


def neighbours(index, size=SIZE):
    row, col = divmod(index, size)
    for dr, dc in _NEIGHBOUR_OFFSETS:
        r, c = row + dr, col + dc
        if 0 <= r < size and 0 <= c < size:
            yield r * size + c


@lru_cache(maxsize=None)
def neighbour_table(size=SIZE):
    return tuple(tuple(neighbours(i, size)) for i in range(size * size))


NEIGHBOURS = neighbour_table(SIZE)


def board_size(cells):
    """Board size from a number of cells."""
    size = math.isqrt(cells)
    if size * size != cells:
        raise ValueError(f"{cells} cells is not a square board")
    return size

# Cell index after transposing the board.
TRANSPOSE = np.array([cell_index(c, r) for r in range(SIZE) for c in range(SIZE)])


def grid_adjacency(size=SIZE):
    """Dense [cells, cells] adjacency matrix of the hex grid."""
    adj = torch.zeros(size * size, size * size)
    for i, ns in enumerate(neighbour_table(size)):
        adj[i, list(ns)] = 1.0
    return adj


def canonical_index(index, to_play):
    """Map a real cell index to the canonical frame of the player to move."""
    return int(TRANSPOSE[index]) if to_play == "B" else index


@lru_cache(maxsize=None)
def edge_features(size=SIZE):
    """[cells, 2]: on the edges of the player to move (first and last column),
    and on the opponent's edges (first and last row)."""
    f = torch.zeros(size * size, 2)
    for i in range(size * size):
        row, col = divmod(i, size)
        f[i, 0] = float(col in (0, size - 1))
        f[i, 1] = float(row in (0, size - 1))
    return f


EDGE_FEATURES = edge_features(SIZE)

# Features per cell for the grid models: empty, player to move, opponent,
# on the mover's edge, on the opponent's edge. Transposing the board maps the
# hex grid graph onto itself, so without the edge features a GNN on the grid
# cannot tell which pair of edges the player to move must connect.
GRID_FEATURES = 5


def one_hot(board):
    """[..., NUM_CELLS] int board -> [..., NUM_CELLS, 3] float features."""
    return torch.nn.functional.one_hot(torch.as_tensor(board, dtype=torch.long), 3).float()


def grid_features(board):
    """[..., cells] int board -> [..., cells, GRID_FEATURES]."""
    stones = one_hot(board)
    edges = edge_features(board_size(stones.shape[-2])).expand(*stones.shape[:-1], 2)
    return torch.cat([stones, edges], dim=-1)


def shannon_graph(board):
    """Build the Shannon graph of a canonical position.

    The player to move is the connecting player. Their stones are contracted:
    the empty cells around one of their groups become pairwise adjacent.
    Opponent stones are deleted. Two extra nodes stand for the player's edges
    (column a and column k).

    Returns (cells, edge_index): cells is the list of empty cell indices in
    node order, followed by the two edge nodes; edge_index is a [2, E] long
    tensor with both directions of each edge.
    """
    board = np.asarray(board)
    size = board_size(len(board))
    table = neighbour_table(size)
    cells = [i for i in range(len(board)) if board[i] == EMPTY]
    node_of = {cell: n for n, cell in enumerate(cells)}
    left = len(cells) + LEFT_EDGE
    right = len(cells) + RIGHT_EDGE

    edges = set()

    def connect(nodes):
        nodes = sorted(nodes)
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                edges.add((nodes[a], nodes[b]))

    # Empty cells next to each other, and empty cells on the player's edges.
    for cell in cells:
        for n in table[cell]:
            if board[n] == EMPTY and n > cell:
                edges.add((node_of[cell], node_of[n]))
        col = cell % size
        if col == 0:
            edges.add(tuple(sorted((node_of[cell], left))))
        if col == size - 1:
            edges.add(tuple(sorted((node_of[cell], right))))

    # Each group of the player's stones joins everything around it.
    seen = set()
    for start in range(len(board)):
        if board[start] != TO_PLAY or start in seen:
            continue
        group, stack = {start}, [start]
        seen.add(start)
        while stack:
            for n in table[stack.pop()]:
                if board[n] == TO_PLAY and n not in seen:
                    seen.add(n)
                    group.add(n)
                    stack.append(n)
        around = set()
        for stone in group:
            for n in table[stone]:
                if board[n] == EMPTY:
                    around.add(node_of[n])
            col = stone % size
            if col == 0:
                around.add(left)
            if col == size - 1:
                around.add(right)
        connect(around)

    if edges:
        pairs = torch.tensor(sorted(edges), dtype=torch.long).t()
        edge_index = torch.cat([pairs, pairs.flip(0)], dim=1)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
    return cells, edge_index
