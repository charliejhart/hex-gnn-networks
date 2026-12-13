//! Training samples, written as NumPy `.npy` files.
//!
//! A chunk is three files that `numpy.load` reads directly:
//!
//! - `<stem>.boards.npy`: uint8 `[S, cells]`, the canonical board (0 empty,
//!   1 player to move, 2 opponent)
//! - `<stem>.policies.npy`: float32 `[S, cells]`, root visit shares over
//!   canonical cells
//! - `<stem>.values.npy`: float32 `[S]`, +1 if the player to move won
//!
//! Each file is written under a temporary name and then renamed. The values
//! file is renamed last, so a reader can treat it as the sign that the chunk
//! is complete.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

pub struct Records {
    pub size: usize,
    pub boards: Vec<u8>,
    pub policies: Vec<f32>,
    pub values: Vec<f32>,
}

impl Records {
    pub fn new(size: usize) -> Records {
        Records { size, boards: Vec::new(), policies: Vec::new(), values: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn push(&mut self, cells: &[u8], policy: &[f32], value: f32) {
        self.boards.extend_from_slice(cells);
        self.policies.extend_from_slice(policy);
        self.values.push(value);
    }

    pub fn write(&self, dir: &Path, stem: &str) -> io::Result<()> {
        let cells = self.size * self.size;
        let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        write_npy(&dir.join(format!("{stem}.boards.npy")), "|u1", &[self.len(), cells], &self.boards)?;
        write_npy(&dir.join(format!("{stem}.policies.npy")), "<f4", &[self.len(), cells], &floats(&self.policies))?;
        write_npy(&dir.join(format!("{stem}.values.npy")), "<f4", &[self.len()], &floats(&self.values))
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
