//! Runs the libtorch evaluator on TorchScript fixtures made by make_models.py.
#![cfg(feature = "torch")]

mod common;

use std::path::PathBuf;
use std::process::Command;

use common::random_boards;
use hex_selfplay::board::Position;
use hex_selfplay::graph::{append_shannon_graph, DualGraph};
use hex_selfplay::mcts::{Config, Evaluator, SelfPlay};
use hex_selfplay::net::{Input, TorchNet};

fn fixtures() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hex-selfplay-models-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let python = std::env::var("PYTHON").unwrap_or_else(|_| "python3".into());
    let status = Command::new(python)
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/make_models.py"))
        .arg(&dir)
        .status()
        .expect("running python");
    assert!(status.success());
    dir
}

fn positions() -> Vec<Position> {
    random_boards(7, 6, 4).iter().step_by(5).map(|b| b.position()).collect()
}

#[test]
fn grid_and_graph_networks() {
    let dir = fixtures();
    let positions = positions();
    let cells = 49;
    let (mut logits, mut values) = (Vec::new(), Vec::new());

    let mut grid = TorchNet::load(&dir.join("grid.pt"), Input::Grid, tch::Device::Cpu).unwrap();
    grid.evaluate(&positions, &mut logits, &mut values).unwrap();
    for (k, p) in positions.iter().enumerate() {
        assert_eq!(logits[k * cells + 30], 30.0);
        let empty = p.empty().count_ones() as f32 / cells as f32;
        assert!((values[k] - empty).abs() < 1e-6);
    }

    let mut graph = TorchNet::load(&dir.join("graph.pt"), Input::Graph, tch::Device::Cpu).unwrap();
    graph.evaluate(&positions, &mut logits, &mut values).unwrap();
    let mut offset = 0;
    for (k, p) in positions.iter().enumerate() {
        let (mut src, mut dst) = (Vec::new(), Vec::new());
        let nodes = append_shannon_graph(p, 0, &mut src, &mut dst);
        assert_eq!(values[k], (src.len() * 10 + 2) as f32);
        // The j-th empty cell is node offset + j.
        for (j, cell) in hex_selfplay::board::BitIter(p.empty()).enumerate() {
            assert_eq!(logits[k * cells + cell], (offset + j) as f32);
        }
        offset += nodes;
    }

    let mut dual = TorchNet::load(&dir.join("dual.pt"), Input::Dual, tch::Device::Cpu).unwrap();
    dual.evaluate(&positions, &mut logits, &mut values).unwrap();
    let mut offset = 0;
    for (k, p) in positions.iter().enumerate() {
        let mut g = DualGraph::default();
        let nodes = g.append(p, 0);
        let theirs = g.types.iter().filter(|&&t| t == 1).count() as f32;
        let stones: u32 = g.stones.iter().map(|&s| s as u32).sum();
        let want = theirs + stones as f32 / cells as f32 / 100.0;
        assert!((values[k] - want).abs() < 1e-3, "{} vs {want}", values[k]);
        for (j, cell) in hex_selfplay::board::BitIter(p.empty()).enumerate() {
            assert_eq!(logits[k * cells + cell], (offset + j) as f32);
        }
        offset += nodes;
    }

    // A short self-play run through each network.
    for (name, input) in [("grid.pt", Input::Grid), ("graph.pt", Input::Graph), ("dual.pt", Input::Dual)] {
        let mut net = TorchNet::load(&dir.join(name), input, tch::Device::Cpu).unwrap();
        let mut sp = SelfPlay::new(5, Config { simulations: 8, ..Config::for_size(5) }, 4, 6, 1, input == Input::Dual);
        while sp.step(&mut net).unwrap() {}
        assert_eq!(sp.games_finished, 6);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
