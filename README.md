# hex-selfplay

A self-play engine for the board game Hex, written in Rust. It plays many games at once with Monte Carlo tree search (MCTS). It sends the positions to a neural network in batches through libtorch, and writes the results as training samples.

Training happens in PyTorch, in [hex-gnn-networks](https://github.com/charliejhart/hex-gnn-networks). Its `hexgnn.selfplay` module runs the loop: export the network, run this engine, train on the new games, repeat.

## What it does

**Rules.** The board is a `u128` bitboard, so boards up to 11x11 (121 cells) fit in one integer. Six shifts and masks give the neighbours of every cell in a set at once. After each move the engine floods outwards from the new stone to see whether it joins the player's two edges. It only floods when the player's stones touch both edges.

**Canonical frame.** The network always sees the board from the view of the player to move, who connects the first and last columns. When Black is to move, the board is transposed. hex-gnn-networks uses the same encoding.

**Shannon graph.** Graph networks take the Shannon graph of the position:
- The nodes are the empty cells and two nodes for the edges the player to move must connect.
- Two nodes are joined when they are neighbours, or when both touch the same group of that player's stones.
- The opponent's stones are deleted.

Adjacency is one 128-bit set per node, so building a graph is a few hundred bit operations.

**Search.** PUCT search, as in AlphaZero:
- Each game has its own tree in a flat array.
- A game descends its tree until it reaches a position the network has not seen.
- The engine collects one such position from every game and evaluates them in one batch, so the batch size is the number of games in parallel.
- The root gets Dirichlet noise.
- The first moves of each game are chosen in proportion to visit counts, and later moves take the most visited child.
- Rayon spreads the games across CPU threads.

**Samples.** Each move gives one sample:
- the canonical board
- the share of root visits for each cell
- +1 if the player to move went on to win, otherwise -1

Samples are written in chunks of `.npy` files that `numpy.load` reads.

## Speed

From `cargo run --release --example bench` on an Intel Core i5-14400F (12 threads), with no network:

| | |
|---|---|
| Move with win check, 11x11 random games | 27 ns |
| Shannon graph, 11x11 board one third full | 2.2 µs (one thread) |
| Search steps per second, 256 games of 11x11, uniform network | 3.1 million |

The Python Shannon graph builder in hex-gnn-networks takes about 270 µs, so this one is about 120 times faster. At 3 million search steps a second, the network sets the speed of self-play.

## Network interface

The engine loads a TorchScript file. `hexgnn.selfplay.export` writes one from any hex-gnn-networks model except the RNI variant. Both input kinds return a tuple `(policy, value)`, with the value for the player to move.

- **Grid** (ResCNN, HexGridGNN, CNN). `forward(x)`, where `x` is float `[B, cells, 5]`. The 5 features are empty, mine, theirs, on my edge, on their edge. Returns policy `[B, cells]` and value `[B]`.
- **Graph** (ShannonGNN, GraphSAGE). `forward(x, edge_index, batch, counts)` over the batch's graphs joined into one:
  - `x` is float `[nodes, 2]`: `[1, 0]` for a cell and `[0, 1]` for an edge node
  - `edge_index` is long `[2, E]`
  - `batch` is long `[nodes]` and gives the graph of each node
  - `counts` is long `[B]` and gives the nodes in each graph

  Returns policy `[nodes]` and value `[B]`.

## Build

The engine's rules, graph and search have no dependencies beyond `rand` and `rayon`:

```
cargo test --release
cargo run --release --example bench
```

The self-play binary needs libtorch. The simplest way is to use the libtorch inside a PyTorch 2.11 install, which training needs anyway:

```
pip install "torch==2.11.*"          # a CUDA build for a GPU
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=$(python -c 'import torch, os; print(os.path.dirname(torch.__file__))')/lib
cargo build --release --features torch
cargo test --release --features torch   # runs Python to make test networks
```

The tch crate is pinned to the version for PyTorch 2.11. A different PyTorch version needs the matching tch version.

## Use

To train by self-play, run the loop from hex-gnn-networks:

```
python -m hexgnn.selfplay --model rescnn --size 9 \
    --engine target/release/hex-selfplay --out runs/selfplay-rescnn
```

To run the engine on its own:

```
target/release/hex-selfplay --model gen-0000.pt --input grid --size 9 \
    --games 1000 --parallel 256 --simulations 200 --out games/
```

Without `--model`, the engine uses a uniform network: equal priors and a value of 0. `--help` lists every option.

## A first check

A short run on a 5x5 board shows the loop learning. It used ResCNN on the CPU, 8 generations of 400 games, and 64 simulations per move:

| | Generation 0 | Generation 7 |
|---|---|---|
| First player's wins | 58% | 99% |
| Moves per game | 16.8 | 13.2 |
| Opening policy on the centre cell | 6% | 92% |

The centre is a winning first move on 5x5. Without the swap rule, the first player should win every game once both sides play well.

## Not done yet

- The search takes one position per game per batch. It has no virtual loss, so the batch can't be larger than the number of games.
- The tree is discarded after each move rather than kept for the next search.
- The CPU and GPU take turns. Splitting the games into two halves would let one half search while the network evaluates the other.
- There is no swap rule. Without it the first player can always win with perfect play.
- There is no match play between networks and no GTP interface yet.
- PyTorch 2.11 marks TorchScript as deprecated in favour of `torch.export`. libtorch still loads TorchScript files.
