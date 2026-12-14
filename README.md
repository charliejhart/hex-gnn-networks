# hex-gnn-networks

This repository started as my Oxford master's project (2024). It trains neural
networks on 11x11 Hex positions. Each model predicts the move MoHex would play
(policy) and the winner of the game (value). The project compares these models:

| Model | Graph | Parameters |
|---|---|---|
| CNN | none: the dissertation's plain CNN | 1,263,106 |
| ResCNN | none: a residual CNN with batch norm and hex-shaped kernels | 611,650 |
| HexGridGNN | the hexagonal grid | 735,234 |
| ShannonGNN | the Shannon graph of the position | 734,850 |
| ShannonGNN-RNI | the Shannon graph, with 6 random features per node | 735,618 |
| GraphSAGE | the Shannon graph, with GraphSAGE layers | 398,210 |

The Shannon graph contracts the stones of the player to move and deletes the
opponent's stones. Two extra nodes stand for the edges that the player to move
must connect.

ResCNN is not from the dissertation. It follows the usual design for Hex
networks, so that the GNNs are compared with a strong CNN. Its 3x3 kernels
cover only a cell and its six neighbours.

The GNNs have residual connections: each layer adds its output to its input.
The dissertation's GNNs had none, and its GraphSAGE had no batch norm.
Every model's value head now puts batch norm on the pooled features. Without
it, the pooled sum grows with the board: on 11x11 the inputs to tanh start in
the tens, and the value head learns very slowly. `--dissertation` trains the
versions without these changes.

[gnn-neurobenzene](https://github.com/charliejhart/gnn-neurobenzene) runs a
trained HexGridGNN inside MoHex's search. `hexgnn.selfplay` trains the same
models by self-play on boards up to 11x11 (see Self-play below).

The repository has two parts:

- `hexgnn/` is the Python package that builds, trains and tests the models.
  It rewrites the dissertation's code (see Changes from the dissertation
  code). ResCNN, DualGNN and self-play training were added in 2026.
- [`engine/`](engine/) is hex-selfplay, a self-play engine in Rust, written in
  2026. It is not part of the dissertation. It was a separate repository until
  December 2026, and its git history is kept here.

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

`--model` takes `cnn`, `rescnn`, `hexgrid`, `shannon`, `shannon-rni` or
`sage`. To train every model, with and without the dissertation's settings:

```sh
for m in cnn rescnn hexgrid shannon shannon-rni sage; do
  python -m hexgnn.train --model $m --out runs/$m
done
for m in hexgrid shannon shannon-rni sage; do
  python -m hexgnn.train --model $m --dissertation --out runs/$m-dissertation
done
python -m hexgnn.report runs/*
```

Training splits the games 80/10/10 into training, validation and test sets.
All positions from one game go to the same set, and every model uses the same
split. Training stops after 10 epochs without a lower validation loss. The
epoch with the lowest validation loss is then evaluated once on the test set.

With the default batch of 1,024 positions, training needs about 7 GB of GPU
memory for HexGridGNN and about 9 GB for the Shannon models. On a GPU with
8 GB or less, pass `--batch-size 512` to every run, so that all models are
trained the same way.

The grid models' training positions are rotated by 180 degrees at random.
This rotation is a symmetry of Hex that keeps each player's edges. It adds
data for the CNNs. The GNNs already give the same answer for both
orientations.

The report gives, for the test set:

- top-1 and top-3 accuracy: how often MoHex's most likely move is the model's
  first choice, or among its first three
- policy loss: cross-entropy against MoHex's move distribution
- value accuracy (the sign of the predicted value matches the result) and
  value mean squared error
- top-1 accuracy by stage of the game: 1-14, 15-29 and 30 or more stones
- the time for one forward pass on one position, which limits how fast MoHex
  can search

In evaluation, ShannonGNN-RNI draws its random features from a fixed seed, so
a position always gets the same output.

## Self-play

`hexgnn.selfplay` trains a model by self-play instead of on MoHex's games. The
games are played by hex-selfplay, in [`engine/`](engine/),
a Rust engine that runs the search and calls the network through libtorch.
Each generation does four things:

1. It exports the current network as TorchScript.
2. From generation 1 on, it plays the new network against the previous
   generation's and against generation 0's, `--match-games` games each. The
   shares of games won are saved as `match_previous` and `match_first`. This
   is the only measure of playing strength, since the training losses only
   show how well the network predicts its own search.
3. It runs the engine, which plays `--games` games with that network.
4. It trains for `--steps` batches on the newest `--window` positions. One
   game in 20 is held out, and the loss on the held-out games in the window is
   saved as `test_policy_loss` and `test_value_mse`. A gap between these and
   the training losses shows overfitting.

```sh
python -m hexgnn.selfplay --model rescnn --size 9 \
    --engine engine/target/release/hex-selfplay --out runs/selfplay-rescnn
```

By default the engine fills in dead and captured cells and searches only
undominated moves (`--no-analysis` turns this off). Each sample holds the
filled-in board the network saw and the moves the search considered.
Training masks the policy to those moves.

Games use the swap rule (`--no-swap` turns it off). Without it, the first
player wins with perfect play, so once the network learns this most value
targets say only that White wins. With it, White learns to open with moves
that are close to even.

On a GPU, the exported network runs in float16 and training uses bfloat16
autocast. On cards with tensor cores, such as an RTX 3070, both should be
about twice as fast as float32, but this has not been measured yet.
`--no-half` and `--no-amp` turn them off. The losses are always
computed in float32.

Each generation writes one line of metrics to `generations.jsonl`.

`--model dual` trains DualGNN, which exists only for self-play. Its input
holds both players' Shannon graphs on one set of nodes, with each group of
stones kept as one node instead of a clique. Each layer passes messages
separately along the two graphs. The engine writes each sample's graph, so
training builds no graphs in Python. The engine's README describes the graph
and the analysis.

The board size can be anything from 1 to 11. The models' weights do not depend
on the board size. So a network trained on MoHex's 11x11 games can start
self-play on 9x9 with `--init runs/rescnn/best.pt`, and a network trained on
9x9 can be tested on 11x11. ShannonGNN-RNI is not supported, because its random
features cannot be exported.

The engine and PyTorch must use the same libtorch version. The engine's README
([`engine/README.md`](engine/README.md)) explains how to build it against the
PyTorch install.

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
- The value heads took the pooled sum without normalising it. On 11x11 the
  untrained models gave inputs to tanh between 11 and 74, so tanh was
  saturated from the start.

The dissertation's results came from the notebook, so they are not repeated
here.

## Results

The models have not yet been retrained with this code. Training needs a GPU:
one epoch of HexGridGNN on the full data takes over an hour on a 12-core CPU.
