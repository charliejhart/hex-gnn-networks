"""TorchScript fixtures for tests/torch.rs. Usage: make_models.py OUTDIR"""

import sys

import torch


class Grid(torch.nn.Module):
    # Policy: the cell index. Value: the share of empty cells.
    def forward(self, x):
        b, cells, _ = x.shape
        policy = torch.arange(cells, dtype=torch.float32).expand(b, cells) + 0 * x[..., 0]
        value = x[..., 0].mean(1)
        return policy, value


class Graph(torch.nn.Module):
    # Policy: the node's index in the joined batch. Value: edges per graph.
    def forward(self, x, edge_index, batch, counts):
        policy = torch.cumsum(torch.ones_like(x[:, 0]), 0) - 1
        edges = torch.zeros(counts.shape[0]).index_add_(0, batch[edge_index[0]], torch.ones(edge_index.shape[1]))
        # Edge nodes are flagged [0, 1]: count them too, as a check on x.
        edge_nodes = torch.zeros(counts.shape[0]).index_add_(0, batch, x[:, 1])
        return policy, edges * 10 + edge_nodes


class Dual(torch.nn.Module):
    # Policy: the node's index in the joined batch. Value: edges of type 1
    # per graph, plus total stones / cells / 100 from the last feature.
    def forward(self, x, edge_index, edge_type, batch, counts):
        policy = torch.cumsum(torch.ones_like(x[:, 0]), 0) - 1
        b = counts.shape[0]
        theirs = torch.zeros(b).index_add_(0, batch[edge_index[0]], (edge_type == 1).float())
        stones = torch.zeros(b).index_add_(0, batch, x[:, 5])
        return policy, theirs + stones / 100


out = sys.argv[1]
torch.jit.script(Grid()).save(f"{out}/grid.pt")
torch.jit.script(Graph()).save(f"{out}/graph.pt")
torch.jit.script(Dual()).save(f"{out}/dual.pt")
