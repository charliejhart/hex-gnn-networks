# hex-gnn-networks

This repository is part of my Oxford master's project (2024). It trains neural
networks on 11x11 Hex positions. Each model predicts the move MoHex would play
(policy) and the winner of the game (value). The project compares five models:

| Model | Graph | Parameters |
|---|---|---|
| CNN | none: convolutions over the board, as a baseline | 1,263,106 |
| HexGridGNN | the hexagonal grid | 735,234 |
| ShannonGNN | the Shannon graph of the position | 734,850 |
| ShannonGNN-RNI | the Shannon graph, with 6 random features per node | 735,618 |
| GraphSAGE | the Shannon graph, with GraphSAGE layers | 395,650 |

The Shannon graph contracts the stones of the player to move and deletes the
opponent's stones. Two extra nodes stand for the edges that the player to move
must connect.

[gnn-neurobenzene](https://github.com/charliejhart/gnn-neurobenzene) runs a
trained HexGridGNN inside MoHex's search.

## Data

`data/games.txt.gz` holds 33,605 games of MoHex 2.0 self-play on an 11x11
board. Each move after the first carries MoHex's search distribution over
moves. The first move of each game is random, so it gives no training
position. The games give 1,222,919 positions.

Each position is stored from the view of the player to move. The player to
move always connects column a to column k. White does this already. For Black,
the board is transposed. The grid models also get two features per cell: on
the edges of the player to move, and on the opponent's edges. Transposing the
board maps the hex grid graph onto itself, so without these features
HexGridGNN could not tell the two pairs of edges apart. `hexgnn/board.py`
defines this encoding, and gnn-neurobenzene uses the same one.

## Use

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu  # or a CUDA build
pip install -e ".[test]"
pytest

python -m hexgnn.train --model hexgrid --out runs/hexgrid
python -m hexgnn.report runs/*
python -m hexgnn.export runs/hexgrid/best.pt model.pt  # for gnn-neurobenzene
```

`--model` takes `cnn`, `hexgrid`, `shannon`, `shannon-rni` or `sage`.

Training splits the games 80/10/10 into training, validation and test sets.
All positions from one game go to the same set, and every model uses the same
split. Training stops after 10 epochs without a lower validation loss. The
epoch with the lowest validation loss is then evaluated once on the test set.

Policy accuracy is how often the model's top move is MoHex's most likely move.
Value accuracy is how often the sign of the predicted value matches the result.

## Changes from the dissertation code

The dissertation used a Colab notebook, which is in the git history (commit
614ce31). Rewriting it as this package fixed these problems:

- The notebook split positions, not games, into training and test sets, so
  positions from one game were in both sets.
- The grid models and the Shannon models used different random splits.
- The notebook chose each model's best epoch by its test accuracy.
- The CNN used `reshape` where it needed a transpose, on both its input and
  its output, so it saw a scrambled board.
- Policy accuracy for the CNN and HexGridGNN took the softmax over the batch
  instead of over the board.
- The CNN and HexGridGNN inputs did not say which pair of edges the player to
  move connects. The Shannon graph carries this through its edge nodes. The
  grid models now get the transposed board and the two edge features.
- The Shannon models' pooling took the sum three times, instead of the sum,
  maximum and mean.

The dissertation's results came from the notebook, so they are not repeated
here.

## Results

The models have not yet been retrained with this code. Training needs a GPU:
one epoch of HexGridGNN on the full data takes over an hour on a 12-core CPU.
