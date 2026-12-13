import random

import numpy as np

from hexgnn import board as hb


def test_grid_adjacency_degrees():
    adj = hb.grid_adjacency()
    assert (adj == adj.T).all()
    degree = adj.sum(1)
    assert degree[hb.cell_index(0, 0)] == 2
    assert degree[hb.cell_index(0, hb.SIZE - 1)] == 3
    assert degree[hb.cell_index(5, 5)] == 6


def test_transpose_maps_black_edges_to_white_edges():
    # Black connects row 1 to row 11; in Black's frame these become columns a and k.
    top = [hb.cell_index(0, c) for c in range(hb.SIZE)]
    assert {hb.canonical_index(i, "B") % hb.SIZE for i in top} == {0}
    assert all(hb.canonical_index(i, "W") == i for i in top)
    assert (hb.TRANSPOSE[hb.TRANSPOSE] == np.arange(hb.NUM_CELLS)).all()


def _reference_shannon(moves, to_play):
    """The incremental construction from the dissertation notebook.

    It works in real coordinates and does not transpose: the player to move
    contracts their stones, and the edge nodes sit on that player's edges.
    """
    left, right = "L", "R"
    adj = {i: set(hb.NEIGHBOURS[i]) for i in range(hb.NUM_CELLS)}
    adj[left], adj[right] = set(), set()
    for i in range(hb.SIZE):
        a, b = (hb.cell_index(i, 0), hb.cell_index(i, hb.SIZE - 1)) if to_play == "W" else \
               (hb.cell_index(0, i), hb.cell_index(hb.SIZE - 1, i))
        adj[a].add(left); adj[left].add(a)
        adj[b].add(right); adj[right].add(b)
    for colour, cell in moves:
        around = adj.pop(cell)
        for n in around:
            adj[n].discard(cell)
            if colour == to_play:
                adj[n] |= around - {n}
    return {frozenset((a, b)) for a, ns in adj.items() for b in ns}


def _random_game(rng, length):
    cells = rng.sample(range(hb.NUM_CELLS), length)
    return [("W" if i % 2 == 0 else "B", c) for i, c in enumerate(cells)]


def test_shannon_graph_matches_notebook_construction():
    rng = random.Random(0)
    for _ in range(200):
        moves = _random_game(rng, rng.randrange(0, 40))
        to_play = "W" if len(moves) % 2 == 0 else "B"
        board = np.zeros(hb.NUM_CELLS, np.uint8)
        for colour, cell in moves:
            board[hb.canonical_index(cell, to_play)] = hb.TO_PLAY if colour == to_play else hb.OPPONENT
        cells, edge_index = hb.shannon_graph(board)

        def label(node):
            if node >= len(cells):
                return "L" if node - len(cells) == hb.LEFT_EDGE else "R"
            return hb.canonical_index(cells[node], to_play)  # the transpose is its own inverse

        ours = {frozenset((label(a), label(b))) for a, b in edge_index.t().tolist()}
        expected = _reference_shannon(moves, to_play)
        if any(len(e) == 1 for e in expected):  # the player has already connected L to R
            continue
        assert ours == expected


def test_edge_features_break_the_transpose_symmetry():
    import torch
    from hexgnn import models as hm
    torch.manual_seed(0)
    model = hm.HexGridGNN(hidden_dim=16, num_layers=2).eval()
    empty = hb.grid_features(torch.zeros(1, hb.NUM_CELLS, dtype=torch.long))
    with torch.no_grad():
        policy, _ = model(empty)
    t = torch.as_tensor(hb.TRANSPOSE)
    assert torch.equal(hb.grid_adjacency()[t][:, t], hb.grid_adjacency())
    assert not torch.allclose(policy[0], policy[0][t], atol=1e-5)
