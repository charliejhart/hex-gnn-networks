# hex-selfplay

A self-play engine for the board game Hex, written in Rust. It plays many games at once with Monte Carlo tree search (MCTS). It sends the positions to a neural network in batches through libtorch, and writes the results as training samples.

Training happens in PyTorch, in [hex-gnn-networks](https://github.com/charliejhart/hex-gnn-networks). Its `hexgnn.selfplay` module runs the loop: export the network, run this engine, train on the new games, repeat.

## What it does

**Rules.** The board is a `u128` bitboard, so boards up to 11x11 (121 cells) fit in one integer. Six shifts and masks give the neighbours of every cell in a set at once. After each move the engine floods outwards from the new stone to see whether it joins the player's two edges. It only floods when the player's stones touch both edges.

**Canonical frame.** The network always sees the board from the view of the player to move, who connects the first and last columns. When Black is to move, the board is transposed. hex-gnn-networks uses the same encoding.

**Shannon graph.** Graph networks can take the Shannon graph of the position:
- The nodes are the empty cells and two nodes for the edges the player to move must connect.
- Two nodes are joined when they are neighbours, or when both touch the same group of that player's stones.
- The opponent's stones are deleted.

Adjacency is one 128-bit set per node, so building a graph is a few hundred bit operations.

**Dual graph.** The second graph input holds both players' Shannon graphs on one set of nodes:
- The nodes are the empty cells, four edge nodes (two per player), and one node per group of stones.
- A group is one node joined to each empty cell next to it, rather than a clique over those cells. A group with k empty neighbours costs k edges instead of about k²/2.
- A group that touches one of its owner's edges is merged into that edge node.
- Edges of type 0 form the Shannon graph of the player to move. Edges of type 1 form the opponent's. So the network sees the opponent's connections directly, not only as gaps in its own graph.

**Inferior cell analysis.** Before the network sees a position, the engine works out which cells and moves cannot matter. Every rule is exact: it never changes the result under perfect play.
- **Dead cells.** A cell is dead if its neighbours in either player's Shannon graph are all joined to each other. It makes no difference who takes it.
- **Captured cells.** Two cells are captured by a player if each is dead once the player takes the other. If the opponent takes one, the player takes the other, so the player can treat both as theirs.
- **Filling in.** Dead and captured cells are filled in with stones, and the checks repeat until nothing changes. The filled-in position has the same value as the original.
- **Dominated moves.** Move x dominates move y if every neighbour of y, other than x, is a neighbour of x. This test is applied in both players' graphs. The search drops a move only if another move dominates it. Of two moves that dominate each other, it keeps the lower cell. So a winning move is always kept.
- **Decided positions.** If the filled-in position connects a player's edges, or the player to move can connect them in one move, the result is known. The search scores it without the network, and a game ends as soon as its current position is decided.

Dead and captured cells stay so whatever is played elsewhere. So inside the search tree, each position starts from its parent's filled-in position and only rechecks the cells near the new stone.

The rules are checked against an exact solver on 30,321 positions from boards up to 5x5 (`tests/analysis.rs`):
- The filled-in position always has the same value.
- Every decided result is right.
- A winning move is always kept.

The analysis finds fewer captured cells than MoHex. MoHex uses a large set of hand-made patterns, while this uses only the two graph rules.

**Search.** PUCT search, as in AlphaZero:
- Each game has its own tree in a flat array.
- Only the moves the analysis keeps become children.
- A game descends its tree until it reaches a position the network has not seen.
- The engine collects one such position from every game and evaluates them in one batch, so the batch size is the number of games in parallel.
- The root gets Dirichlet noise.
- The first moves of each game are chosen in proportion to visit counts, and later moves take the most visited child.
- After a move, the subtree of the move played is kept. The next search runs until its root has the set number of visits, counting the kept ones. At least a quarter of them are new, so the root noise still has an effect. `--reuse off` discards the tree instead.
- Rayon spreads the games across CPU threads. In each step, one parallel pass hands each game its network output and runs its search to the next position.

**Swap rule.** Games use the swap rule unless `--swap off` is given. After White's first stone, Black may swap instead of playing a move: the stone becomes Black's, reflected in the long diagonal, and White moves next. Without the swap rule the first player wins with perfect play.
- The player to move sees the same canonical position after a swap as before it. So the network needs no extra output.
- In the search, the swap is one more child of Black's first turn. It gets the same prior as the network's favourite move.
- If the analysis decides the position at that turn, Black wins: Black can choose whichever side wins it.
- A test checks against an exact solver that Black swaps exactly the winning first moves on 3x3.

**Samples.** Each move gives one sample, except a swap. A swap leaves the canonical position unchanged, and White's next turn gives the sample for it:
- the canonical board the network saw, filled in
- the share of root visits for each cell
- the moves the search considered, which training uses to mask the policy
- +1 if the player to move went on to win, otherwise -1
- for a dual-graph network, the dual graph, so training builds no graphs in Python

Samples are written in chunks of `.npy` files that `numpy.load` reads. `src/records.rs` lists the files.

## Speed

From `cargo run --release --example bench` on an Intel Core i5-14400F (12 threads), with no network:

| | |
|---|---|
| Move with win check, 11x11 random games | 26 ns |
| Shannon graph, 11x11 board one third full | 1.7 µs (one thread) |
| Dual graph, same positions | 2.4 µs (one thread) |
| Inferior cell analysis from scratch, same positions | 12.3 µs (one thread) |
| Inferior cell analysis after one move, as in the search tree | 4.1 µs (one thread) |
| Search steps per second, 256 games of 11x11, uniform network, no analysis | 3.9 million |
| The same, with the analysis | 0.96 million |
| Games per second, 11x11, 200 simulations, uniform network, with the analysis | 116 |

On those 11x11 positions (81 empty cells), the analysis fills in 7.4 dead and 7.4 captured cells on average. It also drops 14.6 dominated moves. That leaves about 52 moves to search instead of 81.

The Python Shannon graph builder in hex-gnn-networks takes about 270 µs, so the Rust one is about 120 times faster.

With the trained 5x5 DualGNN from the check below, on the CPU (128 games at once, 64 simulations), self-play runs at 11.5 games per second. Before the changes of 14 December 2026 it ran at 2.9 to 4.3. Three changes made the difference:
- Keeping the subtree of the move played cut the network evaluations per game from 409 to 231.
- libtorch's OpenMP threads spin for a while after each network call, which slowed the search threads. The engine now sets `OMP_WAIT_POLICY=PASSIVE` unless it is already set. On its own this raised evaluations per second by about 60%.
- A neighbour table, a direct domination test and one parallel pass per step made the search about 40% faster.

Splitting the games in two, so that the CPU searches one half while the network evaluates the other, was tried and removed. With a simulated GPU it was slower, because each batch was half as big.

The table's figures have no network. A ResCNN costs roughly 0.14 GFLOP per 11x11 position, so a 3070 should take tens of microseconds per position. That is an estimate, not a measurement. Even with the analysis, the search then takes a small share of the time.

## Network interface

The engine loads a TorchScript file. `hexgnn.selfplay.export` writes one from any hex-gnn-networks model except the RNI variant. Every input kind returns a tuple `(policy, value)`, with the value for the player to move.

- **Grid** (ResCNN, HexGridGNN, CNN). `forward(x)`, where `x` is float `[B, cells, 5]`. The 5 features are empty, mine, theirs, on my edge, on their edge. Returns policy `[B, cells]` and value `[B]`.
- **Graph** (ShannonGNN, GraphSAGE). `forward(x, edge_index, batch, counts)` over the batch's graphs joined into one:
  - `x` is float `[nodes, 2]`: `[1, 0]` for a cell and `[0, 1]` for an edge node
  - `edge_index` is long `[2, E]`
  - `batch` is long `[nodes]` and gives the graph of each node
  - `counts` is long `[B]` and gives the nodes in each graph

  Returns policy `[nodes]` and value `[B]`.
- **Dual** (DualGNN). `forward(x, edge_index, edge_type, batch, counts)`, as for Graph, over the batch's dual graphs:
  - `x` is float `[nodes, 6]`: a one-hot node kind (empty cell, my group, their group, my edge, their edge), then the node's stones divided by the number of cells
  - `edge_type` is long `[E]`: 0 for my graph, 1 for the opponent's

  Returns policy `[nodes]` and value `[B]`. The policy is read for the empty-cell nodes, which come first in each graph.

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

To play one network against another:

```
target/release/hex-selfplay --model gen-0010.pt --opponent gen-0000.pt --input grid --size 9 \
    --games 100 --simulations 200
```

It prints one line of JSON from `--model`'s side, for example `{"games": 100, "wins": 71, "games_as_white": 50, "wins_as_white": 38}`. The games come in pairs that start from the same first move for White, with the colours swapped. The first moves are the cells in a random order. After that both sides play their most visited move, without noise. `--opponent uniform` plays against the search with uniform priors.

To play another Hex program, such as MoHex, run the engine over GTP:

```
target/release/hex-selfplay gtp --model gen-0010.pt --input dual --simulations 800
```

It reads GTP commands on standard input and answers on standard output. It supports `boardsize`, `clear_board`, `play`, `genmove`, `undo`, `showboard` and the standard commands such as `name` and `list_commands`. Cells are named as in MoHex: a letter for the column and a number for the row. White connects the left and right edges, and Black the top and bottom. Either colour may move first. Each `genmove` runs one search of `--simulations` without noise and plays the most visited move.

The swap move is `swap-pieces`, as in MoHex: the stones stay where they are, the players exchange colours, and the same colour moves next. The engine plays it only as the second move of a game, and only with `--swap on`. MoHex allows it only after `param_game allow_swap 1`.

As a check, the 5x5 DualGNN network from the third run below played 10 games against MoHex with the swap rule, at 400 simulations a move against 1 second a move. A driver script chose the first move. Each first move was used twice, with the colours swapped. Every game finished with legal moves on both sides, and the swap was played in both directions. Both programs play 5x5 close to perfectly, so the second player won every pair, and the score was 5–5.

Without `--model`, the engine uses a uniform network: equal priors and a value of 0. `--analysis off` turns off the inferior cell analysis, to measure what it adds. `--reuse off` discards the tree after each move. `--help` lists every option.

## A first check

A short run on a 5x5 board shows the loop learning. It used ResCNN on the CPU, 8 generations of 400 games, and 64 simulations per move, before the analysis was added:

| | Generation 0 | Generation 7 |
|---|---|---|
| First player's wins | 58% | 99% |
| Moves per game | 16.8 | 13.2 |
| Opening policy on the centre cell | 6% | 92% |

The centre is a winning first move on 5x5. Without the swap rule, the first player should win every game once both sides play well.

A second run used the dual graph network (DualGNN) with the analysis on, and the same settings. Its value loss (mean squared error against the game result) fell from 0.55 in generation 0 to 0.22 in generation 7. Predicting 0 for every position would give 1.0. An earlier version of the network had no normalisation in its value head and stayed at about 2.0.

A third run repeated the second with the swap rule, and played each new network against the previous one and generation 0, 50 games each, after every generation. Each new network beat the previous one: by 100% after generation 1, falling to 50–54% by generations 6 and 7. Every network from generation 1 on won at least 94% against generation 0. The value loss on held-out games fell from 0.58 to 0.26, against 0.22 on the training games.

## Not done yet

- The search takes one position per game per batch. It has no virtual loss, so the batch can't be larger than the number of games.
- The analysis has no virtual-connection search (H-search). MoHex's version of it takes milliseconds per position, which would slow self-play too much.
- The CPU and GPU take turns. By the estimate above, this should cost only a few per cent on a GPU.
- PyTorch 2.11 marks TorchScript as deprecated in favour of `torch.export`. libtorch still loads TorchScript files.
