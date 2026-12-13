import numpy as np
import torch

from hexgnn import board as hb
from hexgnn import data as hd


def test_parse_first_game(game_file):
    p = hd.parse_games(game_file, max_games=1)
    # W[i7] is random and gives no position; B[k6] is the first.
    first = p.boards[0]
    assert (first == hb.EMPTY).sum() == hb.NUM_CELLS - 1
    i7 = hb.cell_index(*hb.parse_cell("i7"))
    assert first[hb.canonical_index(i7, "B")] == hb.OPPONENT
    # Black's search put 0.43 on h4; it is stored in Black's (transposed) frame.
    target = p.policy(0)
    h4 = hb.canonical_index(hb.cell_index(*hb.parse_cell("h4")), "B")
    assert target.argmax() == h4
    assert np.isclose(target.sum(), 1.0)
    # The second position is White to move, with one stone each.
    second = p.boards[1]
    assert second[i7] == hb.TO_PLAY
    assert (second == hb.OPPONENT).sum() == 1


def test_values_alternate_within_a_game(game_file):
    p = hd.parse_games(game_file, max_games=1)
    assert set(np.unique(p.values)) <= {-1.0, 1.0}
    assert (p.values[1:] == -p.values[:-1]).all()


def test_policy_targets_are_on_empty_cells(game_file):
    p = hd.parse_games(game_file)
    for i in range(0, len(p), 7):
        assert (p.boards[i][p.policy(i) > 0] == hb.EMPTY).all()


def test_split_keeps_games_whole(game_file):
    p = hd.parse_games(game_file)
    sets = hd.split_by_game(p)
    games = [set(p.games[s]) for s in sets]
    assert not games[0] & games[1] and not games[0] & games[2] and not games[1] & games[2]
    assert sum(len(s) for s in sets) == len(p)


def test_collate_shapes(game_file):
    p = hd.parse_games(game_file, max_games=2)
    grid = hd.GridCollate(p)([0, 1, 2])
    assert grid.x.shape == (3, hb.NUM_CELLS, hb.GRID_FEATURES) and grid.legal.shape == (3, hb.NUM_CELLS)
    graph = hd.GraphCollate(p)([0, 1, 2])
    assert graph.batch.max() == 2
    assert torch.allclose(torch.zeros(3).index_add_(0, graph.batch, graph.target), torch.ones(3))
    assert not graph.legal[graph.x[:, 1] == 1].any()
