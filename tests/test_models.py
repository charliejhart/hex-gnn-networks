import pytest
import torch
from torch.utils.data import DataLoader

from hexgnn import board as hb
from hexgnn import data as hd
from hexgnn import models as hm
from hexgnn import train as ht
from hexgnn.export import export


@pytest.mark.parametrize("dissertation", [False, True])
@pytest.mark.parametrize("name", hm.MODEL_NAMES)
def test_training_lowers_loss(name, dissertation, game_file):
    torch.manual_seed(0)
    p = hd.parse_games(game_file, max_games=3)
    model = hm.build(name, dissertation=dissertation)
    collate = (hd.GraphCollate if model.graph_input else hd.GridCollate)(p)
    loader = DataLoader(list(range(64)), batch_size=64, collate_fn=collate)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)
    losses = [ht.run_epoch(model, loader, "cpu", optimiser)["loss"] for _ in range(30)]
    assert sum(losses[-5:]) / 5 < losses[0]


def test_evaluation_reports_stages(game_file):
    p = hd.parse_games(game_file, max_games=5)
    model = hm.build("hexgrid")
    loader = DataLoader(list(range(len(p))), batch_size=32, collate_fn=hd.GridCollate(p))
    result = ht.run_epoch(model, loader, "cpu", by_stage=True)
    assert sum(s["positions"] for s in result["by_stage"].values()) == result["positions"] == len(p)
    assert 0 <= result["policy_top1"] <= result["policy_top3"] <= 1


def test_graph_top_k_matches_brute_force(game_file):
    torch.manual_seed(0)
    p = hd.parse_games(game_file, max_games=2)
    batch = hd.GraphCollate(p)(list(range(20)))
    logits = torch.randn(len(batch.x))

    class Fixed(torch.nn.Module):
        graph_input = True

        def forward(self, x, edge_index, b, n):
            return logits, torch.zeros(n)

    _, _, top1, top3, stones = ht.graph_outputs(Fixed(), batch)
    for g in range(20):
        nodes = (batch.batch == g).nonzero().squeeze(1)
        legal = nodes[batch.legal[nodes]]
        ranked = legal[logits[legal].argsort(descending=True)]
        best = batch.target[legal].max()
        assert top1[g] == (batch.target[ranked[0]] == best)
        assert top3[g] == (batch.target[ranked[:3]] == best).any()
        assert stones[g] == hb.NUM_CELLS - len(legal)


def test_hex_conv_ignores_masked_corners():
    torch.manual_seed(0)
    conv = hm.HexConv(1, 1)
    x = torch.randn(1, 1, hb.SIZE, hb.SIZE)
    before = conv(x)
    with torch.no_grad():
        conv.weight[0, 0, 0, 0] += 5
        conv.weight[0, 0, 2, 2] += 5
    assert torch.allclose(conv(x), before)


def test_rotation_is_a_symmetry_of_the_inputs():
    rotate = torch.arange(hb.NUM_CELLS).flip(0)
    adj = hb.grid_adjacency()
    assert torch.equal(adj[rotate][:, rotate], adj)
    assert torch.equal(hb.EDGE_FEATURES[rotate], hb.EDGE_FEATURES)


def test_grid_gnn_is_equivariant_to_rotation(game_file):
    torch.manual_seed(0)
    p = hd.parse_games(game_file, max_games=1)
    batch = hd.GridCollate(p)([4])
    model = hm.HexGridGNN(hidden_dim=16, num_layers=3).eval()
    with torch.no_grad():
        policy, value = model(batch.x)
        policy_r, value_r = model(batch.x.flip(1))
    assert torch.allclose(policy_r[0], policy[0].flip(0), atol=1e-5)
    assert torch.allclose(value_r, value, atol=1e-5)


def test_rni_is_deterministic_in_evaluation(game_file):
    p = hd.parse_games(game_file, max_games=1)
    batch = hd.GraphCollate(p)([0, 1])
    model = hm.build("shannon-rni").eval()
    with torch.no_grad():
        a = model(batch.x, batch.edge_index, batch.batch, 2)
        b = model(batch.x, batch.edge_index, batch.batch, 2)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.parametrize("residual", [True, False])
def test_export_matches_model(residual, game_file, tmp_path):
    torch.manual_seed(0)
    p = hd.parse_games(game_file, max_games=1)
    model = hm.HexGridGNN(hidden_dim=16, num_layers=2, residual=residual).eval()
    export(model, tmp_path / "model.pt")
    loaded = torch.jit.load(str(tmp_path / "model.pt"))
    batch = hd.GridCollate(p)([5])
    policy, value = model(batch.x)
    out = loaded(batch.x, model.adjacency)
    assert out.shape == (1, 122)
    assert torch.allclose(out[0, :121], policy[0], atol=1e-5)
    assert torch.allclose(out[0, 121], value[0], atol=1e-5)


@pytest.mark.parametrize("name", [m for m in hm.MODEL_NAMES])
def test_value_head_starts_unsaturated_on_11x11(name, game_file):
    # Sum pooling over 121 cells used to give tanh inputs in the tens at
    # initialisation, where the value head barely learns.
    torch.manual_seed(0)
    p = hd.parse_games(game_file, max_games=5)
    model = hm.build(name).train()
    inputs = {}
    model.value.net[-1].register_forward_hook(lambda mod, args, out: inputs.setdefault("pre", out))
    indices = list(range(min(32, len(p.values))))
    if model.graph_input:
        batch = hd.GraphCollate(p)(indices)
        model(batch.x, batch.edge_index, batch.batch, len(indices))
    else:
        model(hd.GridCollate(p)(indices).x)
    assert inputs["pre"].abs().mean() < 3


def test_build_takes_a_width():
    assert hm.build("dual", hidden_dim=64).first.out_features == 64
    assert hm.build("rescnn", hidden_dim=32).policy.first.in_features == 32
    assert len(hm.build("dual", depth=5).layers) == 5
    assert len(hm.build("rescnn", depth=4).blocks) == 4
