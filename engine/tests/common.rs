//! Plain reference implementations to check the bitboard code against.
#![allow(dead_code)]

use hex_selfplay::board::{BitIter, Bits, Board, Colour, Position};
use hex_selfplay::mcts::{Error, Evaluator, Uniform};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

pub fn naive_neighbours(size: usize, cell: usize) -> Vec<usize> {
    let (r, c) = ((cell / size) as i64, (cell % size) as i64);
    let n = size as i64;
    let mut out: Vec<usize> = [(0, 1), (1, 0), (-1, 0), (0, -1), (-1, 1), (1, -1)]
        .iter()
        .map(|(dr, dc)| (r + dr, c + dc))
        .filter(|&(r, c)| r >= 0 && r < n && c >= 0 && c < n)
        .map(|(r, c)| (r * n + c) as usize)
        .collect();
    out.sort();
    out
}

/// 0 empty, 1 mine, 2 theirs.
pub fn cells_of(pos: &Position) -> Vec<u8> {
    let mut v = vec![0; pos.geometry().cells];
    pos.write_cells(&mut v);
    v
}

/// Does the player with stones `value` connect the first and last columns
/// (`by_columns`) or rows? Breadth-first search over a cell array.
pub fn naive_connected(size: usize, cells: &[u8], value: u8, by_columns: bool) -> bool {
    let on_start = |i: usize| if by_columns { i.is_multiple_of(size) } else { i / size == 0 };
    let on_end = |i: usize| if by_columns { i % size == size - 1 } else { i / size == size - 1 };
    let mut seen = vec![false; cells.len()];
    let mut stack: Vec<usize> = (0..cells.len()).filter(|&i| cells[i] == value && on_start(i)).collect();
    for &i in &stack {
        seen[i] = true;
    }
    while let Some(i) = stack.pop() {
        if on_end(i) {
            return true;
        }
        for n in naive_neighbours(size, i) {
            if cells[n] == value && !seen[n] {
                seen[n] = true;
                stack.push(n);
            }
        }
    }
    false
}

/// Random positions from random games, `per_game` sampled stone counts each.
pub fn random_boards(size: usize, games: usize, seed: u64) -> Vec<Board> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = Vec::new();
    for _ in 0..games {
        let mut order: Vec<usize> = (0..size * size).collect();
        order.shuffle(&mut rng);
        let mut board = Board::new(size);
        for &cell in &order {
            if board.winner().is_some() {
                break;
            }
            out.push(board.clone());
            board.play(cell);
        }
    }
    out
}

/// Whether the player to move wins with perfect play, without the swap rule.
pub fn wins(board: &Board, memo: &mut std::collections::HashMap<(Bits, Bits, bool), bool>) -> bool {
    let key = (board.stones(Colour::White), board.stones(Colour::Black), board.to_play() == Colour::White);
    if let Some(&w) = memo.get(&key) {
        return w;
    }
    let w = BitIter(board.empty()).any(|c| {
        let mut b = board.clone();
        b.play(c);
        b.winner().is_some() || !wins(&b, memo)
    });
    memo.insert(key, w);
    w
}

/// Equal logits and the exact value of each position.
pub struct Exact(pub std::collections::HashMap<(Bits, Bits, bool), bool>);

impl Evaluator for Exact {
    fn evaluate(&mut self, positions: &[Position], logits: &mut Vec<f32>, values: &mut Vec<f32>) -> Result<(), Error> {
        Uniform.evaluate(positions, logits, values)?;
        for (v, p) in values.iter_mut().zip(positions) {
            // The player to move connects the columns, as White does.
            let board = Board::from_stones(p.size as usize, p.mine, p.theirs, Colour::White);
            *v = if wins(&board, &mut self.0) { 1.0 } else { -1.0 };
        }
        Ok(())
    }
}
