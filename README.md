# hex-gnn-networks

This repository is part of my Oxford master's project (2024). Its notebook
(`applying_gnns_to_hex.ipynb`, written for Google Colab) trains neural networks for the
game of Hex on 11x11 games played by the MoHex engine. Each model predicts the next move
(policy) and the game's outcome (value) from a board position. The notebook compares
five models:

- a CNN on the board grid, as a baseline
- a message-passing GNN on the hexagonal grid graph
- a message-passing GNN on a "Shannon" graph of the position, which adds the two board
  edges as extra nodes
- the same Shannon-graph GNN with random node features added
- a GraphSAGE model on the Shannon graph

[gnn-neurobenzene](https://github.com/charliejhart/gnn-neurobenzene) loads a trained
model as TorchScript through LibTorch. MoHex's search uses that model to evaluate
positions.

The notebook uses PyTorch and PyTorch Geometric.

## Results

Each model was trained for 100 epochs on about 20,000 MoHex-2.0 self-play games
(90% train, 10% test) on one A100.

| Model | Policy accuracy | Value accuracy |
|---|---|---|
| CNN | 0.28 | 0.84 |
| HexGridGNN | 0.38 | 0.81 |
| ShannonGNN | 0.42 | 0.78 |
| ShannonGNN-RNI | 0.42 | 0.75 |
| GraphSAGE | 0.33 | 0.61 |

Best test accuracy within 100 epochs. Policy accuracy is how often the top predicted move
matches MoHex's move. Value accuracy is how often the predicted winner is right.

![Test accuracy per epoch, policy (left) and value (right)](test-accuracies.png)

The GNNs beat the CNN on policy with 59% of its parameters. The CNN was best on value.
Adding random node features (RNI) made almost no difference.
