"""Hex board encoding shared by the data pipeline, the models and the export.

Cells are indexed row * SIZE + col. Row 0 is row "1" and col 0 is column "a".
White connects column a to column k. Black connects row 1 to row 11.

Positions are stored in a canonical form, from the view of the player to move:
the player to move always connects column a to column k. When Black is to move,
the board is transposed (row and column swapped), which maps Black's edges onto
White's. Cell values are EMPTY, TO_PLAY and OPPONENT.
"""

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


def neighbours(index):
    row, col = divmod(index, SIZE)
    for dr, dc in _NEIGHBOUR_OFFSETS:
        r, c = row + dr, col + dc
        if 0 <= r < SIZE and 0 <= c < SIZE:
            yield cell_index(r, c)


NEIGHBOURS = [tuple(neighbours(i)) for i in range(NUM_CELLS)]

# Cell index after transposing the board.
TRANSPOSE = np.array([cell_index(c, r) for r in range(SIZE) for c in range(SIZE)])


def grid_adjacency():
    """Dense [NUM_CELLS, NUM_CELLS] adjacency matrix of the hex grid."""
    adj = torch.zeros(NUM_CELLS, NUM_CELLS)
    for i, ns in enumerate(NEIGHBOURS):
        adj[i, list(ns)] = 1.0
    return adj


def canonical_index(index, to_play):
    """Map a real cell index to the canonical frame of the player to move."""
    return int(TRANSPOSE[index]) if to_play == "B" else index


def _edge_features():
    """[NUM_CELLS, 2]: on the edges of the player to move (columns a and k),
    and on the opponent's edges (rows 1 and 11)."""
    f = torch.zeros(NUM_CELLS, 2)
    for i in range(NUM_CELLS):
        row, col = divmod(i, SIZE)
        f[i, 0] = float(col in (0, SIZE - 1))
        f[i, 1] = float(row in (0, SIZE - 1))
    return f


EDGE_FEATURES = _edge_features()

# Features per cell for the grid models: empty, player to move, opponent,
# on the mover's edge, on the opponent's edge. Transposing the board maps the
# hex grid graph onto itself, so without the edge features a GNN on the grid
# cannot tell which pair of edges the player to move must connect.
GRID_FEATURES = 5


def one_hot(board):
    """[..., NUM_CELLS] int board -> [..., NUM_CELLS, 3] float features."""
    return torch.nn.functional.one_hot(torch.as_tensor(board, dtype=torch.long), 3).float()


def grid_features(board):
    """[..., NUM_CELLS] int board -> [..., NUM_CELLS, GRID_FEATURES]."""
    stones = one_hot(board)
    edges = EDGE_FEATURES.expand(*stones.shape[:-1], 2)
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
    cells = [i for i in range(NUM_CELLS) if board[i] == EMPTY]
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
        for n in NEIGHBOURS[cell]:
            if board[n] == EMPTY and n > cell:
                edges.add((node_of[cell], node_of[n]))
        col = cell % SIZE
        if col == 0:
            edges.add(tuple(sorted((node_of[cell], left))))
        if col == SIZE - 1:
            edges.add(tuple(sorted((node_of[cell], right))))

    # Each group of the player's stones joins everything around it.
    seen = set()
    for start in range(NUM_CELLS):
        if board[start] != TO_PLAY or start in seen:
            continue
        group, stack = {start}, [start]
        seen.add(start)
        while stack:
            for n in NEIGHBOURS[stack.pop()]:
                if board[n] == TO_PLAY and n not in seen:
                    seen.add(n)
                    group.add(n)
                    stack.append(n)
        around = set()
        for stone in group:
            for n in NEIGHBOURS[stone]:
                if board[n] == EMPTY:
                    around.add(node_of[n])
            col = stone % SIZE
            if col == 0:
                around.add(left)
            if col == SIZE - 1:
                around.add(right)
        connect(around)

    if edges:
        pairs = torch.tensor(sorted(edges), dtype=torch.long).t()
        edge_index = torch.cat([pairs, pairs.flip(0)], dim=1)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
    return cells, edge_index
