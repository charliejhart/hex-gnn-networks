import json
import os

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from hexgnn import board as hb
from hexgnn import models as hm
from hexgnn import selfplay
from hexgnn.data import GraphCollate, GridCollate
from hexgnn.train import run_epoch

SIZE = 5
EXPORTABLE = ["cnn", "rescnn", "hexgrid", "shannon", "sage"]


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
    model = hm.build(name, size=SIZE)
    path = tmp_path / "net.pt"
    selfplay.export(model, SIZE, path)
    loaded = torch.jit.load(str(path))
    inputs = selfplay.example_inputs(model, SIZE, batch=7)  # traced with 3
    with torch.no_grad():
        policy, value = loaded(*inputs)
        if model.graph_input:
            want_policy, want_value = model(*inputs[:3], 7)
        else:
            want_policy, want_value = model(*inputs)
    assert value.shape == (7,)
    torch.testing.assert_close(policy, want_policy)
    torch.testing.assert_close(value, want_value)


def write_chunk(directory, stem, n, rng):
    directory.mkdir(parents=True, exist_ok=True)
    boards = rng.integers(0, 3, size=(n, SIZE * SIZE)).astype(np.uint8)
    boards[:, 0] = hb.EMPTY
    policies = (boards == hb.EMPTY).astype(np.float32)
    policies /= policies.sum(1, keepdims=True)
    values = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    np.save(directory / f"{stem}.boards.npy", boards)
    np.save(directory / f"{stem}.policies.npy", policies)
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

    for name in ("rescnn", "shannon"):
        model = hm.build(name, size=SIZE)
        collate = GraphCollate(positions) if model.graph_input else GridCollate(positions, rotate=True)
        loader = DataLoader(range(len(positions)), batch_size=16, collate_fn=collate)
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        metrics = run_epoch(model, loader, torch.device("cpu"), optimiser)
        assert metrics["positions"] == 100 and np.isfinite(metrics["loss"])


@pytest.mark.skipif("HEX_SELFPLAY" not in os.environ, reason="set HEX_SELFPLAY to the hex-selfplay binary")
@pytest.mark.parametrize("name", ["rescnn", "shannon"])
def test_two_generations_with_the_engine(name, tmp_path):
    args = ["--model", name, "--size", str(SIZE), "--engine", os.environ["HEX_SELFPLAY"], "--out", str(tmp_path),
            "--generations", "2", "--games", "8", "--simulations", "8", "--parallel", "4",
            "--steps", "2", "--batch-size", "16", "--workers", "0", "--device", "cpu"]
    selfplay.main(args)
    lines = (tmp_path / "generations.jsonl").read_text().splitlines()
    assert [json.loads(line)["generation"] for line in lines] == [0, 1]
    assert (tmp_path / "gen-0001.pt").exists()
    # Resuming continues from the checkpoint.
    selfplay.main(args[:-12] + ["--generations", "3"] + args[-10:])
    assert len((tmp_path / "generations.jsonl").read_text().splitlines()) == 3
