import json
import os

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from hexgnn import board as hb
from hexgnn import models as hm
from hexgnn import selfplay
from hexgnn.train import run_epoch

SIZE = 5
EXPORTABLE = list(hm.SELFPLAY_MODELS)


def test_small_board_helpers():
    board = np.zeros(SIZE * SIZE, np.uint8)
    cells, edge_index = hb.shannon_graph(board)
    assert len(cells) == SIZE * SIZE
    grid_edges = int(hb.grid_adjacency(SIZE).sum().item()) // 2
    assert edge_index.shape[1] == 2 * (grid_edges + 2 * SIZE)
    x = hb.grid_features(torch.zeros(2, SIZE * SIZE, dtype=torch.long))
    assert x.shape == (2, SIZE * SIZE, hb.GRID_FEATURES)
    assert x[0, :, 3].sum() == 2 * SIZE  # first and last column


@pytest.mark.parametrize("name", EXPORTABLE)
def test_export_matches_the_model_at_another_batch_size(name, tmp_path):
    torch.manual_seed(0)
    model = hm.build(name, size=SIZE).eval()
    path = tmp_path / "net.pt"
    selfplay.export(model, SIZE, path)
    loaded = torch.jit.load(str(path))
    inputs = selfplay.example_inputs(model, SIZE, batch=7)  # traced with 3
    with torch.no_grad():
        policy, value = loaded(*inputs)
        kind = selfplay.input_kind(model)
        if kind == "dual":
            want_policy, want_value = model(inputs[0], (inputs[1], inputs[2]), inputs[3], 7)
        elif kind == "graph":
            want_policy, want_value = model(*inputs[:3], 7)
        else:
            want_policy, want_value = model(*inputs)
    assert value.shape == (7,)
    torch.testing.assert_close(policy, want_policy)
    torch.testing.assert_close(value, want_value)


@pytest.mark.parametrize("name", EXPORTABLE)
def test_half_export_is_close_to_the_model(name, tmp_path):
    torch.manual_seed(0)
    model = hm.build(name, size=SIZE).eval()
    path = tmp_path / "net.pt"
    selfplay.export(model, SIZE, path, half=True)
    assert next(model.parameters()).dtype == torch.float32  # the model is not changed
    loaded = torch.jit.load(str(path))
    inputs = selfplay.example_inputs(model, SIZE, batch=4)
    want = selfplay.export(model, SIZE, tmp_path / "float.pt")(*inputs)
    got = loaded(*inputs)
    for g, w in zip(got, want):
        assert g.dtype == torch.float32
        torch.testing.assert_close(g, w, atol=0.05, rtol=0.05)


@pytest.mark.parametrize("name", ["rescnn", "hexgrid", "shannon", "dual"])
def test_training_under_autocast(name, tmp_path):
    rng = np.random.default_rng(1)
    write_chunk(tmp_path / "gen-0000", "seed0-chunk00000", 24, rng)
    positions = selfplay.load_recent(tmp_path, 1000)
    model = hm.build(name, size=SIZE)
    loader = DataLoader(range(len(positions)), batch_size=8, collate_fn=selfplay.collate_for(model, positions))
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = run_epoch(model, loader, torch.device("cpu"), optimiser, amp=True)
    assert np.isfinite(metrics["loss"])
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_held_out_games_are_whole_games():
    lengths = [3, 5, 4] * 20  # 60 games
    boards = []
    for n in lengths:
        for k in range(n):
            b = np.zeros(SIZE * SIZE, np.uint8)
            b[:k] = hb.TO_PLAY
            boards.append(b)
    test = selfplay.held_out(np.array(boards))
    starts = np.cumsum([0] + lengths[:-1])
    held = [bool(test[s]) for s in starts]
    assert sum(held) == 60 // selfplay.TEST_EVERY
    for s, n, h in zip(starts, lengths, held):
        assert (test[s:s + n] == h).all()


def write_chunk(directory, stem, n, rng):
    """A chunk in the engine's format, with simple stand-in graphs."""
    directory.mkdir(parents=True, exist_ok=True)
    boards = rng.integers(0, 3, size=(n, SIZE * SIZE)).astype(np.uint8)
    boards[:, 0] = hb.EMPTY
    moves = (boards == hb.EMPTY) & (rng.random(boards.shape) < 0.7)
    moves[:, 0] = True
    policies = moves.astype(np.float32)
    policies /= policies.sum(1, keepdims=True)
    values = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    nodes, edges, counts = [], [], []
    for b in boards:
        k = int((b == hb.EMPTY).sum())
        kinds = [0] * k + [3, 3, 4, 4, 1]
        nodes += [[kind, 2 if kind == 1 else 0] for kind in kinds]
        m = len(kinds)
        ring = [(j, (j + 1) % m, j % 2) for j in range(m)]
        edges += [e for a, c, t in ring for e in ((a, c, t), (c, a, t))]
        counts.append([m, 2 * m])
    np.save(directory / f"{stem}.boards.npy", boards)
    np.save(directory / f"{stem}.policies.npy", policies)
    np.save(directory / f"{stem}.moves.npy", moves.astype(np.uint8))
    np.save(directory / f"{stem}.graph_nodes.npy", np.array(nodes, np.uint8))
    np.save(directory / f"{stem}.graph_edges.npy", np.array(edges, np.int16))
    np.save(directory / f"{stem}.graph_counts.npy", np.array(counts, np.int32))
    np.save(directory / f"{stem}.values.npy", values)


def test_load_recent_takes_the_newest_chunks_and_trains(tmp_path):
    rng = np.random.default_rng(0)
    write_chunk(tmp_path / "gen-0000", "seed0-chunk00000", 50, rng)
    write_chunk(tmp_path / "gen-0001", "seed1-chunk00000", 30, rng)
    write_chunk(tmp_path / "gen-0001", "seed1-chunk00001", 20, rng)
    positions = selfplay.load_recent(tmp_path, 40)
    assert len(positions) == 50  # both chunks of gen-0001, which pass 40
    positions = selfplay.load_recent(tmp_path, 1000)
    assert len(positions) == 100

    assert positions.graphs is not None and positions.graphs[2][-1] == len(positions.graphs[0])

    for name in ("rescnn", "shannon", "dual"):
        model = hm.build(name, size=SIZE)
        collate = selfplay.collate_for(model, positions)
        batch = collate(list(range(5)))
        assert batch.legal.sum() == positions.moves[:5].sum()  # only searched moves are legal
        loader = DataLoader(range(len(positions)), batch_size=16, collate_fn=collate)
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        metrics = run_epoch(model, loader, torch.device("cpu"), optimiser)
        assert metrics["positions"] == 100 and np.isfinite(metrics["loss"])


@pytest.mark.skipif("HEX_SELFPLAY" not in os.environ, reason="set HEX_SELFPLAY to the hex-selfplay binary")
@pytest.mark.parametrize("name", ["rescnn", "shannon", "dual"])
def test_two_generations_with_the_engine(name, tmp_path):
    args = ["--model", name, "--size", str(SIZE), "--engine", os.environ["HEX_SELFPLAY"], "--out", str(tmp_path),
            "--match-games", "4", "--generations", "2", "--games", "8", "--simulations", "8", "--parallel", "4",
            "--steps", "2", "--batch-size", "16", "--workers", "0", "--device", "cpu"]
    selfplay.main(args)
    lines = [json.loads(line) for line in (tmp_path / "generations.jsonl").read_text().splitlines()]
    assert [m["generation"] for m in lines] == [0, 1]
    assert "match_previous" not in lines[0]
    assert 0 <= lines[1]["match_previous"] <= 1 and lines[1]["match_first"] == lines[1]["match_previous"]
    assert all(np.isfinite(m["test_value_mse"]) and m["test_positions"] < m["positions"] for m in lines)
    assert (tmp_path / "gen-0001.pt").exists()
    # Resuming continues from the checkpoint.
    selfplay.main(args[:-12] + ["--generations", "3"] + args[-10:])
    lines = [json.loads(line) for line in (tmp_path / "generations.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and 0 <= lines[2]["match_first"] <= 1


@pytest.mark.skipif("HEX_SELFPLAY" not in os.environ, reason="set HEX_SELFPLAY to the hex-selfplay binary")
def test_match_between_equal_networks_is_even(tmp_path):
    model = hm.build("rescnn", size=SIZE)
    path = tmp_path / "net.pt"
    selfplay.export(model, SIZE, path)
    r = selfplay.play_match(os.environ["HEX_SELFPLAY"], path, path, "grid", SIZE, 10, 8, "cpu", True)
    assert r == {"games": 10, "wins": 5, "games_as_white": 5, "wins_as_white": r["wins_as_white"]}
