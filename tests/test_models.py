import pytest
import torch
from torch.utils.data import DataLoader

from hexgnn import data as hd
from hexgnn import models as hm
from hexgnn import train as ht
from hexgnn.export import export


@pytest.mark.parametrize("name", hm.MODEL_NAMES)
def test_training_step_lowers_loss(name, game_file):
    torch.manual_seed(0)
    p = hd.parse_games(game_file, max_games=3)
    model = hm.build(name)
    collate = (hd.GraphCollate if model.graph_input else hd.GridCollate)(p)
    loader = DataLoader(list(range(64)), batch_size=64, collate_fn=collate)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)
    history = [ht.run_epoch(model, loader, "cpu", optimiser) for _ in range(30)]
    losses = [h["loss"] for h in history]
    assert sum(losses[-5:]) / 5 < losses[0]
    assert 0 <= history[-1]["policy_acc"] <= 1 and 0 <= history[-1]["value_acc"] <= 1


def test_export_matches_model(game_file, tmp_path):
    torch.manual_seed(0)
    p = hd.parse_games(game_file, max_games=1)
    model = hm.HexGridGNN(hidden_dim=16, num_layers=2).eval()
    export(model, tmp_path / "model.pt")
    loaded = torch.jit.load(str(tmp_path / "model.pt"))
    batch = hd.GridCollate(p)([5])
    policy, value = model(batch.x)
    out = loaded(batch.x, model.adjacency)
    assert out.shape == (1, 122)
    assert torch.allclose(out[0, :121], policy[0], atol=1e-5)
    assert torch.allclose(out[0, 121], value[0], atol=1e-5)
