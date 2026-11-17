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
