//! Runs a TorchScript network through libtorch.
//!
//! Two input kinds are supported, matching hex-gnn-networks' models. Both
//! return a tuple `(policy, value)`, with values for the player to move.
//!
//! - Grid (ResCNN, HexGridGNN): `forward(x)` with `x` float `[B, cells, 5]`
//!   from [`Position::write_grid_features`]. Returns policy `[B, cells]` and
//!   value `[B]`.
//! - Graph (ShannonGNN): `forward(x, edge_index, batch, counts)` over the
//!   batch's Shannon graphs joined into one: `x` float `[nodes, 2]` (`[1, 0]`
//!   for a cell, `[0, 1]` for an edge node), `edge_index` long `[2, E]`,
//!   `batch` long `[nodes]` (the graph of each node) and `counts` long `[B]`
//!   (nodes per graph). Returns policy `[nodes]` and value `[B]`.

use rayon::prelude::*;
use tch::{CModule, Device, IValue, Kind, Tensor};

use crate::board::{BitIter, Position, GRID_FEATURES};
use crate::graph::append_shannon_graph;
use crate::mcts::{Error, Evaluator};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    Grid,
    Graph,
}

pub struct TorchNet {
    module: CModule,
    device: Device,
    input: Input,
}

impl TorchNet {
    pub fn load(path: &std::path::Path, input: Input, device: Device) -> Result<TorchNet, Error> {
        let mut module = CModule::load_on_device(path, device)?;
        module.set_eval();
        Ok(TorchNet { module, device, input })
    }

    pub fn from_module(mut module: CModule, input: Input, device: Device) -> TorchNet {
        module.set_eval();
        TorchNet { module, device, input }
    }

    fn run(&self, inputs: Vec<Tensor>) -> Result<(Tensor, Tensor), Error> {
        let inputs: Vec<IValue> = inputs.into_iter().map(|t| IValue::Tensor(t.to_device(self.device))).collect();
        match self.module.forward_is(&inputs)? {
            IValue::Tuple(mut out) if out.len() == 2 => {
                let value = out.pop().unwrap();
                let policy = out.pop().unwrap();
                match (policy, value) {
                    (IValue::Tensor(p), IValue::Tensor(v)) => Ok((to_cpu(p), to_cpu(v))),
                    _ => Err("the network must return two tensors".into()),
                }
            }
            _ => Err("the network must return a tuple (policy, value)".into()),
        }
    }
}

fn to_cpu(t: Tensor) -> Tensor {
    t.to_device(Device::Cpu).to_kind(Kind::Float).contiguous().view(-1)
}

fn copy_out(t: &Tensor, out: &mut Vec<f32>, expected: usize) -> Result<(), Error> {
    let n = t.numel();
    if n != expected {
        return Err(format!("the network returned {n} values where {expected} were expected").into());
    }
    out.resize(n, 0.0);
    t.copy_data(out, n);
    Ok(())
}

impl Evaluator for TorchNet {
    fn evaluate(&mut self, positions: &[Position], logits: &mut Vec<f32>, values: &mut Vec<f32>) -> Result<(), Error> {
        let _guard = tch::no_grad_guard();
        let b = positions.len();
        let cells = positions[0].geometry().cells;
        match self.input {
            Input::Grid => {
                let mut x = vec![0.0f32; b * cells * GRID_FEATURES];
                x.par_chunks_mut(cells * GRID_FEATURES).zip(positions).for_each(|(out, p)| p.write_grid_features(out));
                let x = Tensor::from_slice(&x).view([b as i64, cells as i64, GRID_FEATURES as i64]);
                let (policy, value) = self.run(vec![x])?;
                copy_out(&policy, logits, b * cells)?;
                copy_out(&value, values, b)?;
            }
            Input::Graph => {
                let graphs: Vec<(Vec<i64>, Vec<i64>, usize)> = positions
                    .par_iter()
                    .map(|p| {
                        let (mut src, mut dst) = (Vec::new(), Vec::new());
                        let n = append_shannon_graph(p, 0, &mut src, &mut dst);
                        (src, dst, n)
                    })
                    .collect();
                let nodes: usize = graphs.iter().map(|g| g.2).sum();
                let edges: usize = graphs.iter().map(|g| g.0.len()).sum();
                let mut x = Vec::with_capacity(nodes * 2);
                let mut edge_index = Vec::with_capacity(edges * 2);
                let mut batch = Vec::with_capacity(nodes);
                let mut counts = Vec::with_capacity(b);
                let mut offset = 0i64;
                for (k, (src, _, n)) in graphs.iter().enumerate() {
                    for j in 0..*n {
                        x.extend_from_slice(if j + 2 < *n { &[1.0f32, 0.0] } else { &[0.0, 1.0] });
                    }
                    batch.extend(std::iter::repeat_n(k as i64, *n));
                    counts.push(*n as i64);
                    edge_index.extend(src.iter().map(|s| s + offset));
                    offset += *n as i64;
                }
                offset = 0;
                for (_, dst, n) in &graphs {
                    edge_index.extend(dst.iter().map(|d| d + offset));
                    offset += *n as i64;
                }
                let (policy, value) = self.run(vec![
                    Tensor::from_slice(&x).view([nodes as i64, 2]),
                    Tensor::from_slice(&edge_index).view([2, edges as i64]),
                    Tensor::from_slice(&batch),
                    Tensor::from_slice(&counts),
                ])?;
                let mut node_logits = Vec::new();
                copy_out(&policy, &mut node_logits, nodes)?;
                copy_out(&value, values, b)?;

                // Node j of a graph is its j-th empty cell.
                logits.clear();
                logits.resize(b * cells, 0.0);
                let mut offset = 0;
                for (k, (p, (_, _, n))) in positions.iter().zip(&graphs).enumerate() {
                    for (j, cell) in BitIter(p.empty()).enumerate() {
                        logits[k * cells + cell] = node_logits[offset + j];
                    }
                    offset += n;
                }
            }
        }
        Ok(())
    }
}
