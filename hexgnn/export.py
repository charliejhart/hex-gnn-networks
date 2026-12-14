"""Export a trained HexGridGNN as TorchScript for gnn-neurobenzene.

    python -m hexgnn.export runs/hexgrid/best.pt model.pt

The exported module takes the inputs that gnn-neurobenzene's NNEvaluator
builds, in the canonical frame of the player to move (see hexgnn.board):

    x:          float [1, NUM_CELLS, 5]  (empty, player to move, opponent,
                                          mover's edge, opponent's edge)
    adjacency:  float [NUM_CELLS, NUM_CELLS]

and returns float [1, NUM_CELLS + 1]: the policy logits, then the value.
"""

import argparse

import torch

from . import board as hb
from .models import HexGridGNN


class _Exported(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, adjacency):
        policy, value = self.model(x, adjacency)
        return torch.cat([policy, value.reshape(-1, 1)], dim=-1)


def export(model, path):
    model.eval()
    example = (hb.grid_features(torch.zeros(1, hb.NUM_CELLS, dtype=torch.long)), hb.grid_adjacency())
    traced = torch.jit.trace(_Exported(model), example)
    traced.save(str(path))
    return traced


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--dissertation", action="store_true", help="the checkpoint was trained with --dissertation")
    args = parser.parse_args(argv)
    model = HexGridGNN(residual=not args.dissertation, value_norm=not args.dissertation)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    export(model, args.output)


if __name__ == "__main__":
    main()
