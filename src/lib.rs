//! A Hex self-play engine.
//!
//! - [`board`]: the rules on a `u128` bitboard, for boards up to 11x11.
//! - [`graph`]: the Shannon graph of a position, the input of a graph network.
//! - [`mcts`]: PUCT search, run over many games at once so that network
//!   evaluations go in batches.
//! - [`records`]: training samples, written as NumPy `.npy` files.
//! - `net` (feature `torch`): runs a TorchScript network through libtorch.

pub mod board;
pub mod graph;
pub mod mcts;
pub mod records;

#[cfg(feature = "torch")]
pub mod net;
