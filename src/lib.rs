//! A Hex self-play engine.
//!
//! - [`board`]: the rules on a `u128` bitboard, for boards up to 11x11.
//! - [`graph`]: graph inputs for networks: the Shannon graph, and both
//!   players' graphs with groups kept as nodes.
//! - [`analysis`]: dead cells, captured cells and dominated moves.
//! - [`mcts`]: PUCT search, run over many games at once so that network
//!   evaluations go in batches.
//! - [`records`]: training samples, written as NumPy `.npy` files.
//! - [`gtp`]: a GTP interface, to play other programs such as MoHex.
//! - `net` (feature `torch`): runs a TorchScript network through libtorch.

pub mod analysis;
pub mod board;
pub mod graph;
pub mod gtp;
pub mod mcts;
pub mod records;

#[cfg(feature = "torch")]
pub mod net;
