//! Checks the inferior cell analysis against an exact solver on small boards.

mod common;

use std::collections::HashMap;

use common::random_boards;
use hex_selfplay::analysis::{analyse, analyse_after, Analysis};
use hex_selfplay::board::{BitIter, Board, Colour, Position};

/// Exact solver: does the player to move win?
#[derive(Default)]
struct Solver {
    memo: HashMap<(u128, u128, bool), bool>,
}

impl Solver {
    fn wins(&mut self, b: &Board) -> bool {
        if let Some(w) = b.winner() {
            return w == b.to_play();
        }
        let key = (b.stones(Colour::White), b.stones(Colour::Black), b.to_play() == Colour::White);
        if let Some(&v) = self.memo.get(&key) {
            return v;
        }
        let mut result = false;
        for c in BitIter(b.empty()) {
            let mut next = b.clone();
            next.play(c);
            if next.winner().is_some() || !self.wins(&next) {
                result = true;
                break;
            }
        }
        self.memo.insert(key, result);
        result
    }

    /// Does the player to move win after playing the real cell `c`?
    fn move_wins(&mut self, b: &Board, c: usize) -> bool {
        let mut next = b.clone();
        next.play(c);
        next.winner().is_some() || !self.wins(&next)
    }
}

/// The real board for a canonical position, with the same player to move.
fn real_board(b: &Board, p: &Position) -> Board {
    let g = b.geometry();
    let me = b.to_play();
    let (mine, theirs) = match me {
        Colour::White => (p.mine, p.theirs),
        Colour::Black => (g.transpose_bits(p.mine), g.transpose_bits(p.theirs)),
    };
    let (white, black) = if me == Colour::White { (mine, theirs) } else { (theirs, mine) };
    Board::from_stones(b.size(), white, black, me)
}

#[derive(Default, Debug)]
struct Fired {
    positions: usize,
    dead: usize,
    captured: usize,
    pruned: usize,
    decided: usize,
}

fn check(size: usize, games: usize, min_stones: usize, seed: u64, solver: &mut Solver, fired: &mut Fired) {
    for b in random_boards(size, games, seed) {
        let stones = (b.stones(Colour::White) | b.stones(Colour::Black)).count_ones() as usize;
        if stones < min_stones {
            continue;
        }
        let a = analyse(&b.position());
        check_one(&b, &a, solver, fired);
        // Each kept move, analysed from the filled-in position.
        if a.decided.is_none() {
            for m in BitIter(a.moves) {
                let mut next = b.clone();
                next.play(b.canonical_cell(m));
                if next.winner().is_none() {
                    check_one(&next, &analyse_after(&a.filled, m), solver, fired);
                }
            }
        }
    }
}

fn check_one(b: &Board, a: &Analysis, solver: &mut Solver, fired: &mut Fired) {
    let value = solver.wins(b);
    fired.positions += 1;
    fired.dead += (a.dead != 0) as usize;
    fired.captured += (a.captured != 0) as usize;

    // Filling in keeps the value of the position.
    let filled = real_board(b, &a.filled);
    let filled_value = match filled.winner() {
        Some(w) => w == b.to_play(),
        None => solver.wins(&filled),
    };
    assert_eq!(filled_value, value, "fill-in changed the value: {b:?} -> {:?}", a.filled);

    if let Some(d) = a.decided {
        fired.decided += 1;
        assert_eq!(d, value, "wrong decision for {b:?}");
        return;
    }
    let empty = a.filled.empty();
    assert!(a.moves != 0 && a.moves & !empty == 0);
    fired.pruned += (a.moves != empty) as usize;
    // Pruning keeps a winning move whenever there is one.
    if value {
        let kept_wins = BitIter(a.moves).any(|c| solver.move_wins(b, b.canonical_cell(c)));
        assert!(kept_wins, "no winning move kept: {b:?}, moves {:x}", a.moves);
    }
}

#[test]
fn analysis_agrees_with_the_solver() {
    let mut fired = Fired::default();
    for size in 1..=3 {
        check(size, 300, 0, size as u64, &mut Solver::default(), &mut fired);
    }
    let mut solver = Solver::default();
    check(4, 400, 2, 4, &mut solver, &mut fired);
    let mut solver = Solver::default();
    check(5, 150, 12, 5, &mut solver, &mut fired);
    println!("{fired:?}");
    // Every rule took part.
    assert!(fired.dead > 0 && fired.captured > 0 && fired.pruned > 0 && fired.decided > 0, "{fired:?}");
}
