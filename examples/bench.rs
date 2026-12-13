//! Speed of the engine's parts on one machine, without a network.
//!
//!     cargo run --release --example bench

use std::time::Instant;

use hex_selfplay::board::{Board, Position};
use hex_selfplay::graph::append_shannon_graph;
use hex_selfplay::mcts::{Config, SelfPlay, Uniform};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

fn random_games(size: usize, games: usize) {
    let mut rng = SmallRng::seed_from_u64(0);
    let mut order: Vec<usize> = (0..size * size).collect();
    let mut moves = 0u64;
    let start = Instant::now();
    for _ in 0..games {
        order.shuffle(&mut rng);
        let mut board = Board::new(size);
        for &cell in &order {
            board.play(cell);
            moves += 1;
            if board.winner().is_some() {
                break;
            }
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{size}x{size} random games: {:.0} games/s, {:.1} ns per move with win check",
        games as f64 / secs,
        secs * 1e9 / moves as f64
    );
}

fn shannon_graphs(size: usize) {
    let mut rng = SmallRng::seed_from_u64(1);
    let mut positions: Vec<Position> = Vec::new();
    while positions.len() < 10_000 {
        let mut order: Vec<usize> = (0..size * size).collect();
        order.shuffle(&mut rng);
        let mut board = Board::new(size);
        for &cell in order.iter().take(size * size / 3) {
            board.play(cell);
            if board.winner().is_some() {
                break;
            }
        }
        if board.winner().is_none() {
            positions.push(board.position());
        }
    }
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    let start = Instant::now();
    let rounds = 20;
    for _ in 0..rounds {
        for p in &positions {
            src.clear();
            dst.clear();
            append_shannon_graph(p, 0, &mut src, &mut dst);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{size}x{size} Shannon graphs, one third full: {:.2} us each (one thread)",
        secs * 1e6 / (rounds * positions.len()) as f64
    );
}

fn search(size: usize) {
    let config = Config { simulations: 200, ..Config::for_size(size) };
    let mut sp = SelfPlay::new(size, config, 256, 256, 0);
    let start = Instant::now();
    while sp.step(&mut Uniform).unwrap() {}
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{size}x{size} self-play, 256 games, 200 simulations, uniform network: {:.0} evaluations/s ({} threads)",
        sp.evaluations as f64 / secs,
        rayon::current_num_threads()
    );
}

fn main() {
    random_games(11, 200_000);
    random_games(9, 200_000);
    shannon_graphs(11);
    shannon_graphs(9);
    search(9);
    search(11);
}
