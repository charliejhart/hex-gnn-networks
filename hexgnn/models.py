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
    degree = h.new_zeros(h.shape[0]).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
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
    """MLP on the pooled sum, maximum and mean of the node features.

    The sum grows with the board, so on 11x11 the unnormalised head starts
    with inputs to tanh in the tens and learns very slowly. norm=True puts
    batch norm on the pooled features first. The dissertation used norm=False.
    """

    def __init__(self, dim, norm=True):
        super().__init__()
        layers = [nn.BatchNorm1d(3 * dim)] if norm else []
        self.net = nn.Sequential(*layers, nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, pooled):
        return torch.tanh(self.net(pooled)).squeeze(-1)


def _message_passing(h, layers, norms, graph, residual):
    for i, (layer, norm) in enumerate(zip(layers, norms)):
        out = norm(layer(h, graph))
        if i < len(layers) - 1:
            out = F.relu(out)
        h = h + out if residual else out
    return h


class _LastDimNorm(nn.Module):
    """BatchNorm1d over the last dimension of a tensor of any rank."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.BatchNorm1d(dim)

    def forward(self, h):
        return _norm_last(self.norm, h)


class HexGridGNN(nn.Module):
    """Message passing on the fixed hex grid. Input [B, cells, GRID_FEATURES].
    The weights do not depend on the board size; size sets the default grid.

    residual=True adds each layer's output to its input. The dissertation
    used residual=False.
    """

    graph_input = False

    def __init__(self, hidden_dim=128, num_layers=10, residual=True, size=hb.SIZE, value_norm=True):
        super().__init__()
        self.residual = residual
        self.first = nn.Linear(hb.GRID_FEATURES, hidden_dim)
        self.layers = nn.ModuleList(MPNNLayer(hidden_dim) for _ in range(num_layers))
        self.norms = nn.ModuleList(_LastDimNorm(hidden_dim) for _ in range(num_layers))
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim, norm=value_norm)
        self.register_buffer("adjacency", hb.grid_adjacency(size), persistent=False)

    def forward(self, x, adjacency=None):
        adjacency = self.adjacency if adjacency is None else adjacency
        h = _message_passing(self.first(x), self.layers, self.norms, adjacency, self.residual)
        pooled = torch.cat([h.sum(1), h.max(1).values, h.mean(1)], dim=-1)
        return self.policy(h).squeeze(-1), self.value(pooled)


class CNN(nn.Module):
    """The dissertation's CNN: plain convolutions over the 11x11 board.
    Input [B, NUM_CELLS, GRID_FEATURES]."""

    graph_input = False

    def __init__(self, hidden_dim=128, num_layers=9, value_norm=True):
        super().__init__()
        convs = [nn.Conv2d(hb.GRID_FEATURES, hidden_dim, kernel_size=5, padding=2)]
        convs += [nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1) for _ in range(num_layers - 1)]
        self.convs = nn.ModuleList(convs)
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim, norm=value_norm)

    def forward(self, x):
        h = _to_image(x)
        for conv in self.convs:
            h = F.relu(conv(h))
        return _image_heads(self, h)


def _to_image(x):
    """[B, cells, features] -> [B, features, rows, cols]."""
    size = hb.board_size(x.shape[1])
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], size, size)


def _image_heads(model, h):
    h = h.flatten(2).transpose(1, 2)  # [B, H, rows, cols] -> [B, cells, H]
    pooled = torch.cat([h.sum(1), h.max(1).values, h.mean(1)], dim=-1)
    return model.policy(h).squeeze(-1), model.value(pooled)


class HexConv(nn.Conv2d):
    """3x3 convolution restricted to a cell and its six hex neighbours.

    In row/column coordinates the neighbours of (r, c) are (r, c +- 1),
    (r +- 1, c), (r - 1, c + 1) and (r + 1, c - 1), so the kernel's
    (-1, -1) and (+1, +1) corners are always zero.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        mask = torch.ones(3, 3)
        mask[0, 0] = mask[2, 2] = 0
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, None, padding=1)


class _ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1, self.norm1 = HexConv(dim, dim), nn.BatchNorm2d(dim)
        self.conv2, self.norm2 = HexConv(dim, dim), nn.BatchNorm2d(dim)

    def forward(self, x):
        h = F.relu(self.norm1(self.conv1(x)))
        return F.relu(x + self.norm2(self.conv2(h)))


class ResCNN(nn.Module):
    """A residual CNN with batch norm and hex-shaped kernels, the usual design
    for Hex networks. Input [B, NUM_CELLS, GRID_FEATURES]."""

    graph_input = False

    def __init__(self, hidden_dim=64, num_blocks=8, value_norm=True):
        super().__init__()
        self.stem = nn.Sequential(HexConv(hb.GRID_FEATURES, hidden_dim), nn.BatchNorm2d(hidden_dim), nn.ReLU())
        self.blocks = nn.Sequential(*(_ResBlock(hidden_dim) for _ in range(num_blocks)))
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim, norm=value_norm)

    def forward(self, x):
        return _image_heads(self, self.blocks(self.stem(_to_image(x))))


def _pool_graphs(h, batch, num_graphs):
    dim = h.shape[-1]
    index = batch.unsqueeze(-1).expand(-1, dim)
    total = h.new_zeros(num_graphs, dim).index_add_(0, batch, h)
    count = h.new_zeros(num_graphs).index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
    maximum = h.new_full((num_graphs, dim), float("-inf")).scatter_reduce(
        0, index, h, reduce="amax", include_self=True)
    return torch.cat([total, maximum, total / count.unsqueeze(-1)], dim=-1)


class ShannonGNN(nn.Module):
    """Message passing on the Shannon graph of the position.

    layer is "mpnn" or "sage". random_dims > 0 adds that many random features
    to each node (random node initialisation, RNI). In training the features
    are drawn afresh each time. In evaluation they come from a fixed seed, so
    the same position always gets the same output.
    """

    graph_input = True

    def __init__(self, hidden_dim=128, num_layers=10, layer="mpnn", random_dims=0,
                 batch_norm=True, residual=True, value_norm=True):
        super().__init__()
        self.random_dims = random_dims
        self.residual = residual
        self.first = nn.Linear(2 + random_dims, hidden_dim)
        make = MPNNLayer if layer == "mpnn" else SAGELayer
        self.layers = nn.ModuleList(make(hidden_dim) for _ in range(num_layers))
        self.norms = nn.ModuleList(
            nn.BatchNorm1d(hidden_dim) if batch_norm else nn.Identity() for _ in range(num_layers))
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim, norm=value_norm)

    def forward(self, x, edge_index, batch, num_graphs):
        if self.random_dims:
            if self.training:
                noise = torch.randn(x.shape[0], self.random_dims, device=x.device)
            else:
                generator = torch.Generator().manual_seed(0)
                noise = torch.randn(x.shape[0], self.random_dims, generator=generator).to(x.device)
            x = torch.cat([x, noise], dim=-1)
        h = _message_passing(self.first(x), self.layers, self.norms, edge_index, self.residual)
        return self.policy(h).squeeze(-1), self.value(_pool_graphs(h, batch, num_graphs))


# Node features of a dual graph: a one-hot kind (empty cell, my group, their
# group, my edge, their edge) and the group's stones divided by the cells.
DUAL_FEATURES = 6


class RelationalLayer(nn.Module):
    """h_i' = MLP_self(h_i) + sum over edge types t of MLP_t(sum of h_j over
    type-t neighbours j). graph is (edge_index, edge_type)."""

    def __init__(self, dim, edge_types=2):
        super().__init__()
        self.self_mlp = NodeMLP(dim, dim, dim)
        self.msg_mlps = nn.ModuleList(NodeMLP(dim, dim, dim) for _ in range(edge_types))

    def forward(self, h, graph):
        edge_index, edge_type = graph
        out = self.self_mlp(h)
        for t, mlp in enumerate(self.msg_mlps):
            out = out + mlp(sum_neighbours(h, edge_index[:, edge_type == t]))
        return out


class DualGNN(nn.Module):
    """Message passing on both players' Shannon graphs at once, with each
    group of stones kept as one node (the engine's DualGraph). Edges of type
    0 form the graph of the player to move, type 1 the opponent's.

    Self-play only: its inputs come from the hex-selfplay engine. forward
    takes x [nodes, DUAL_FEATURES], graph = (edge_index [2, E], edge_type
    [E]), batch [nodes] and the number of graphs. The policy is read for the
    empty-cell nodes, which come first in each graph.
    """

    graph_input = True
    dual = True

    def __init__(self, hidden_dim=128, num_layers=10, residual=True, value_norm=True):
        super().__init__()
        self.residual = residual
        self.first = nn.Linear(DUAL_FEATURES, hidden_dim)
        self.layers = nn.ModuleList(RelationalLayer(hidden_dim) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers))
        self.policy = NodeMLP(hidden_dim, hidden_dim, 1)
        self.value = _ValueHead(hidden_dim, norm=value_norm)

    def forward(self, x, graph, batch, num_graphs):
        h = _message_passing(self.first(x), self.layers, self.norms, graph, self.residual)
        return self.policy(h).squeeze(-1), self.value(_pool_graphs(h, batch, num_graphs))


def build(name, dissertation=False, size=hb.SIZE, hidden_dim=None, depth=None):
    """Build a model by name.

    dissertation=True gives the configurations from the dissertation: no
    residual connections, no batch norm in GraphSAGE, and no batch norm in
    the value head. size is the board size; only HexGridGNN needs it, for its
    grid. hidden_dim and depth, if given, replace the model's default width
    and number of layers (residual blocks for ResCNN).
    """
    new = not dissertation
    width = {} if hidden_dim is None else {"hidden_dim": hidden_dim}
    if depth is not None:
        width["num_blocks" if name == "rescnn" else "num_layers"] = depth
    if name == "cnn":
        return CNN(value_norm=new, **width)
    if name == "rescnn":
        return ResCNN(value_norm=new, **width)
    if name == "hexgrid":
        return HexGridGNN(residual=new, size=size, value_norm=new, **width)
    if name == "shannon":
        return ShannonGNN(residual=new, value_norm=new, **width)
    if name == "shannon-rni":
        return ShannonGNN(random_dims=6, residual=new, value_norm=new, **width)
    if name == "sage":
        return ShannonGNN(layer="sage", batch_norm=new, residual=new, value_norm=new, **width)
    if name == "dual":
        return DualGNN(residual=new, value_norm=new, **width)
    raise ValueError(f"unknown model {name!r}")


MODEL_NAMES = ("cnn", "rescnn", "hexgrid", "shannon", "shannon-rni", "sage")

# Models that self-play can train. DualGNN needs the engine's graphs, so it
# cannot train on the MoHex games; RNI cannot be exported.
SELFPLAY_MODELS = ("cnn", "rescnn", "hexgrid", "shannon", "sage", "dual")
