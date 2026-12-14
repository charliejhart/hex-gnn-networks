//! Training samples, written as NumPy `.npy` files.
//!
//! A chunk is a set of files that `numpy.load` reads directly. Every chunk has:
//!
//! - `<stem>.boards.npy`: uint8 `[S, cells]`, the canonical board the network
//!   saw (0 empty, 1 player to move, 2 opponent), filled in if the analysis
//!   was on
//! - `<stem>.policies.npy`: float32 `[S, cells]`, root visit shares over
//!   canonical cells
//! - `<stem>.moves.npy`: uint8 `[S, cells]`, 1 for each cell the search
//!   considered
//! - `<stem>.values.npy`: float32 `[S]`, +1 if the player to move won
//!
//! Chunks made for a dual-graph network also hold each sample's
//! [`DualGraph`], with node numbers counted from 0 within each sample:
//!
//! - `<stem>.graph_nodes.npy`: uint8 `[nodes, 2]`, kind and stone count
//! - `<stem>.graph_edges.npy`: int16 `[edges, 3]`, source, target and type
//! - `<stem>.graph_counts.npy`: int32 `[S, 2]`, nodes and edges per sample
//!
//! Each file is written under a temporary name and then renamed. The values
//! file is renamed last, so a reader can treat it as the sign that the chunk
//! is complete.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

use crate::board::{bit, Bits, Position};
use crate::graph::DualGraph;

#[derive(Default)]
pub struct GraphRecords {
    pub nodes: Vec<u8>,
    pub edges: Vec<i16>,
    pub counts: Vec<i32>,
    scratch: DualGraph,
}

pub struct Records {
    pub size: usize,
    pub boards: Vec<u8>,
    pub policies: Vec<f32>,
    pub moves: Vec<u8>,
    pub values: Vec<f32>,
    pub graphs: Option<GraphRecords>,
}

impl Records {
    pub fn new(size: usize, graphs: bool) -> Records {
        Records {
            size,
            boards: Vec::new(),
            policies: Vec::new(),
            moves: Vec::new(),
            values: Vec::new(),
            graphs: graphs.then(GraphRecords::default),
        }
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn push(&mut self, position: &Position, policy: &[f32], moves: Bits, value: f32) {
        let cells = self.size * self.size;
        let start = self.boards.len();
        self.boards.resize(start + cells, 0);
        position.write_cells(&mut self.boards[start..]);
        self.policies.extend_from_slice(policy);
        self.moves.extend((0..cells).map(|c| (moves & bit(c) != 0) as u8));
        self.values.push(value);
        if let Some(g) = &mut self.graphs {
            g.scratch.clear();
            let nodes = g.scratch.append(position, 0);
            for (&k, &s) in g.scratch.kinds.iter().zip(&g.scratch.stones) {
                g.nodes.extend([k, s]);
            }
            for ((&a, &b), &t) in g.scratch.src.iter().zip(&g.scratch.dst).zip(&g.scratch.types) {
                g.edges.extend([a as i16, b as i16, t as i16]);
            }
            g.counts.extend([nodes as i32, g.scratch.src.len() as i32]);
        }
    }

    pub fn write(&self, dir: &Path, stem: &str) -> io::Result<()> {
        let cells = self.size * self.size;
        let n = self.len();
        let le = |v: Vec<[u8; 4]>| v.concat();
        let path = |name: &str| dir.join(format!("{stem}.{name}.npy"));
        write_npy(&path("boards"), "|u1", &[n, cells], &self.boards)?;
        write_npy(&path("policies"), "<f4", &[n, cells], &le(self.policies.iter().map(|x| x.to_le_bytes()).collect()))?;
        write_npy(&path("moves"), "|u1", &[n, cells], &self.moves)?;
        if let Some(g) = &self.graphs {
            write_npy(&path("graph_nodes"), "|u1", &[g.nodes.len() / 2, 2], &g.nodes)?;
            let edges: Vec<u8> = g.edges.iter().flat_map(|x| x.to_le_bytes()).collect();
            write_npy(&path("graph_edges"), "<i2", &[g.edges.len() / 3, 3], &edges)?;
            write_npy(&path("graph_counts"), "<i4", &[n, 2], &le(g.counts.iter().map(|x| x.to_le_bytes()).collect()))?;
        }
        write_npy(&path("values"), "<f4", &[n], &le(self.values.iter().map(|x| x.to_le_bytes()).collect()))
    }
}

/// Writes an array in NumPy's `.npy` format, version 1.0.
pub fn write_npy(path: &Path, descr: &str, shape: &[usize], data: &[u8]) -> io::Result<()> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shape = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // Magic (6) + version (2) + length (2) + header + newline, padded to 64 bytes.
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');

    let tmp = path.with_extension("npy.tmp");
    let mut f = io::BufWriter::new(fs::File::create(&tmp)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(data)?;
    f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    fs::rename(tmp, path)
}
