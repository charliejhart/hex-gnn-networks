//! Speed of the engine's parts on one machine, without a network.
//!
//!     cargo run --release --example bench

use std::time::Instant;

use hex_selfplay::analysis::{analyse, analyse_after};
use hex_selfplay::board::{Board, Position};
use hex_selfplay::graph::{append_shannon_graph, DualGraph};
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

/// Positions from random games, one third full, with no winner.
fn positions(size: usize, count: usize) -> Vec<Position> {
    let mut rng = SmallRng::seed_from_u64(1);
    let mut out = Vec::new();
    while out.len() < count {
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
            out.push(board.position());
        }
    }
    out
}

fn time_each(label: &str, positions: &[Position], mut f: impl FnMut(&Position)) {
    let rounds = 20;
    let start = Instant::now();
    for _ in 0..rounds {
        for p in positions {
            f(p);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!("{label}: {:.2} us each (one thread)", secs * 1e6 / (rounds * positions.len()) as f64);
}

fn per_position(size: usize) {
    let ps = positions(size, 10_000);
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    time_each(&format!("{size}x{size} Shannon graph, one third full"), &ps, |p| {
        src.clear();
        dst.clear();
        append_shannon_graph(p, 0, &mut src, &mut dst);
    });
    let mut dual = DualGraph::default();
    time_each(&format!("{size}x{size} dual graph, one third full"), &ps, |p| {
        dual.clear();
        dual.append(p, 0);
    });
    time_each(&format!("{size}x{size} inferior cell analysis, one third full"), &ps, |p| {
        std::hint::black_box(analyse(p));
    });
    let after: Vec<(Position, usize)> = ps
        .iter()
        .map(analyse)
        .filter(|a| a.decided.is_none())
        .map(|a| (a.filled, a.moves.trailing_zeros() as usize))
        .collect();
    let rounds = 20;
    let start = Instant::now();
    for _ in 0..rounds {
        for (p, m) in &after {
            std::hint::black_box(analyse_after(p, *m));
        }
    }
    println!(
        "{size}x{size} analysis after one move, as in the search tree: {:.2} us each (one thread)",
        start.elapsed().as_secs_f64() * 1e6 / (rounds * after.len()) as f64
    );
    let (mut dead, mut captured, mut pruned, mut decided) = (0u64, 0u64, 0u64, 0usize);
    for p in &ps {
        let a = analyse(p);
        dead += a.dead.count_ones() as u64;
        captured += a.captured.count_ones() as u64;
        decided += a.decided.is_some() as usize;
        if a.decided.is_none() {
            pruned += (a.filled.empty() & !a.moves).count_ones() as u64;
        }
    }
    let n = ps.len() as f64;
    println!(
        "  per position: {:.2} dead, {:.2} captured, {:.2} pruned moves of {:.1} empty; {:.1}% decided",
        dead as f64 / n,
        captured as f64 / n,
        pruned as f64 / n,
        ps.iter().map(|p| p.empty().count_ones() as f64).sum::<f64>() / n,
        100.0 * decided as f64 / n
    );
}

fn search(size: usize, analysis: bool, reuse: bool) {
    let config = Config { simulations: 200, analysis, reuse, ..Config::for_size(size) };
    let mut sp = SelfPlay::new(size, config, 256, 256, 0, false);
    let start = Instant::now();
    while sp.step(&mut Uniform).unwrap() {}
    let secs = start.elapsed().as_secs_f64();
    let on = |b: bool| if b { "on " } else { "off" };
    println!(
        "  analysis {}, reuse {}: {:6.1} games/s, {:7.0} evaluations/s, {:5.1} evaluations per move",
        on(analysis),
        on(reuse),
        sp.games_finished as f64 / secs,
        sp.evaluations as f64 / secs,
        sp.evaluations as f64 / sp.records().len() as f64,
    );
}

fn main() {
    random_games(11, 200_000);
    random_games(9, 200_000);
    per_position(11);
    per_position(9);
    for size in [9, 11] {
        println!(
            "{size}x{size} self-play, 256 games, 200 simulations, uniform network, {} threads:",
            rayon::current_num_threads()
        );
        for (analysis, reuse) in [(false, false), (true, false), (true, true)] {
            search(size, analysis, reuse);
        }
    }
}
