"""The five models compared in the project.

Every model returns (policy_logits, value). For grid models policy_logits is
[B, NUM_CELLS]; for graph models it is [nodes], one logit per node. value is
[B] in [-1, 1], for the player to move.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import board as hb


class NodeMLP(nn.Module):
    """Linear -> BatchNorm -> ReLU -> Linear, applied to the last dimension."""

    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.first = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.BatchNorm1d(hidden_dim)
        self.last = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        h = self.first(x)
        shape = h.shape
        h = self.norm(h.reshape(-1, shape[-1])).reshape(shape)
        return self.last(F.relu(h))


def sum_neighbours(h, edge_index):
    """Sum of h over each node's neighbours. h: [nodes, H]."""
    src, dst = edge_index
    return torch.zeros_like(h).index_add_(0, dst, h[src])


def mean_neighbours(h, edge_index):
    src, dst = edge_index
    total = sum_neighbours(h, edge_index)
    degree = torch.zeros(h.shape[0], device=h.device).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
    return total / degree.clamp(min=1).unsqueeze(-1)


class MPNNLayer(nn.Module):
    """h_i' = MLP_self(h_i) + MLP_msg(sum of h_j over neighbours j)."""

    def __init__(self, dim):
        super().__init__()
        self.self_mlp = NodeMLP(dim, dim, dim)
        self.msg_mlp = NodeMLP(dim, dim, dim)

    def forward(self, h, graph):
        # graph is a dense adjacency matrix for the grid, or an edge index.
        if graph.dtype == torch.long:
            aggregated = sum_neighbours(h, graph)
        else:
            aggregated = graph @ h
        return self.self_mlp(h) + self.msg_mlp(aggregated)


class SAGELayer(nn.Module):
    """GraphSAGE with mean aggregation: W_1 h_i + W_2 mean(h_j)."""

    def __init__(self, dim):
        super().__init__()
        self.root = nn.Linear(dim, dim, bias=False)
        self.neighbour = nn.Linear(dim, dim)

    def forward(self, h, edge_index):
        return self.root(h) + self.neighbour(mean_neighbours(h, edge_index))


def _norm_last(norm, h):
    shape = h.shape
    return norm(h.reshape(-1, shape[-1])).reshape(shape)


class _ValueHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, pooled):
        return torch.tanh(self.net(pooled)).squeeze(-1)


class HexGridGNN(nn.Module):
    """Message passing on the fixed hex grid. Input [B, NUM_CELLS, GRID_FEATURES]."""

    graph_input = False

    def __init__(self, hidden_dim=128, num_layers=10):
        super().__init__()
        self.first = nn.Linear(hb.GRID_FEATURES, hidden_dim)
        self.layers = nn.ModuleList(MPNNLayer(hidden_dim) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers))
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim)
        self.register_buffer("adjacency", hb.grid_adjacency(), persistent=False)

    def forward(self, x, adjacency=None):
        adjacency = self.adjacency if adjacency is None else adjacency
        h = self.first(x)
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            h = _norm_last(norm, layer(h, adjacency))
            if i < len(self.layers) - 1:
                h = F.relu(h)
        pooled = torch.cat([h.sum(1), h.max(1).values, h.mean(1)], dim=-1)
        return self.policy(h).squeeze(-1), self.value(pooled)


class CNN(nn.Module):
    """Convolutions over the 11x11 board. Input [B, NUM_CELLS, GRID_FEATURES]."""

    graph_input = False

    def __init__(self, hidden_dim=128, num_layers=9):
        super().__init__()
        convs = [nn.Conv2d(hb.GRID_FEATURES, hidden_dim, kernel_size=5, padding=2)]
        convs += [nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1) for _ in range(num_layers - 1)]
        self.convs = nn.ModuleList(convs)
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim)

    def forward(self, x):
        b = x.shape[0]
        # [B, cells, features] -> [B, features, rows, cols]
        h = x.transpose(1, 2).reshape(b, x.shape[-1], hb.SIZE, hb.SIZE)
        for conv in self.convs:
            h = F.relu(conv(h))
        # [B, H, rows, cols] -> [B, cells, H]
        h = h.flatten(2).transpose(1, 2)
        pooled = torch.cat([h.sum(1), h.max(1).values, h.mean(1)], dim=-1)
        return self.policy(h).squeeze(-1), self.value(pooled)


def _pool_graphs(h, batch, num_graphs):
    dim = h.shape[-1]
    index = batch.unsqueeze(-1).expand(-1, dim)
    total = torch.zeros(num_graphs, dim, device=h.device).index_add_(0, batch, h)
    count = torch.zeros(num_graphs, device=h.device).index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
    maximum = torch.full((num_graphs, dim), float("-inf"), device=h.device).scatter_reduce(
        0, index, h, reduce="amax", include_self=True)
    return torch.cat([total, maximum, total / count.unsqueeze(-1)], dim=-1)


class ShannonGNN(nn.Module):
    """Message passing on the Shannon graph of the position.

    layer is "mpnn" or "sage". random_dims > 0 adds that many random features
    to each node (random node initialisation, RNI).
    """

    graph_input = True

    def __init__(self, hidden_dim=128, num_layers=10, layer="mpnn", random_dims=0, batch_norm=True):
        super().__init__()
        self.random_dims = random_dims
        self.first = nn.Linear(2 + random_dims, hidden_dim)
        make = MPNNLayer if layer == "mpnn" else SAGELayer
        self.layers = nn.ModuleList(make(hidden_dim) for _ in range(num_layers))
        self.norms = nn.ModuleList(
            nn.BatchNorm1d(hidden_dim) if batch_norm else nn.Identity() for _ in range(num_layers))
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim)

    def forward(self, x, edge_index, batch, num_graphs):
        if self.random_dims:
            x = torch.cat([x, torch.randn(x.shape[0], self.random_dims, device=x.device)], dim=-1)
        h = self.first(x)
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            h = norm(layer(h, edge_index))
            if i < len(self.layers) - 1:
                h = F.relu(h)
        return self.policy(h).squeeze(-1), self.value(_pool_graphs(h, batch, num_graphs))


def build(name):
    """The five configurations from the dissertation."""
    if name == "cnn":
        return CNN()
    if name == "hexgrid":
        return HexGridGNN()
    if name == "shannon":
        return ShannonGNN()
    if name == "shannon-rni":
        return ShannonGNN(random_dims=6)
    if name == "sage":
        return ShannonGNN(layer="sage", batch_norm=False)
    raise ValueError(f"unknown model {name!r}")


MODEL_NAMES = ("cnn", "hexgrid", "shannon", "shannon-rni", "sage")
