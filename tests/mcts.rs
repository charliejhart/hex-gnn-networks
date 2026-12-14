mod common;

use hex_selfplay::board::*;
use hex_selfplay::mcts::*;

fn quiet(simulations: u32) -> Config {
    Config {
        simulations,
        c_puct: 1.5,
        dirichlet_alpha: 0.3,
        dirichlet_fraction: 0.0,
        temperature_moves: 0,
        analysis: false,
        reuse: false,
        swap: false,
    }
}

fn best(visits: &[(usize, u32)]) -> usize {
    visits.iter().max_by_key(|v| v.1).unwrap().0
}

#[test]
fn search_finds_a_winning_move_with_a_uniform_network() {
    // White holds row 2 except one cell; any other move loses the race.
    let size = 5;
    let mut board = Board::new(size);
    let white = [10, 11, 12, 14];
    let black = [0, 1, 3, 20];
    for (w, b) in white.iter().zip(black) {
        board.play(*w);
        board.play(b);
    }
    let visits = search(&board, &quiet(400), &mut Uniform).unwrap();
    assert_eq!(best(&visits), 13);
}

#[test]
fn search_blocks_the_opponents_winning_move() {
    // White holds row 2 except cell 13, which is White's only winning move.
    // Black (to move) must block it.
    let size = 5;
    let mut board = Board::new(size);
    for (w, b) in [10, 11, 12].iter().zip([0, 4, 24]) {
        board.play(*w);
        board.play(b);
    }
    board.play(14);
    assert_eq!(board.to_play(), Colour::Black);
    let visits = search(&board, &quiet(800), &mut Uniform).unwrap();
    assert_eq!(best(&visits), 13);
}

/// Puts all its prior on one canonical cell, if empty.
struct Prefers(usize);

impl Evaluator for Prefers {
    fn evaluate(&mut self, positions: &[Position], logits: &mut Vec<f32>, values: &mut Vec<f32>) -> Result<(), Error> {
        let cells = positions[0].geometry().cells;
        logits.clear();
        logits.resize(positions.len() * cells, 0.0);
        for k in 0..positions.len() {
            logits[k * cells + self.0] = 50.0;
        }
        values.clear();
        values.resize(positions.len(), 0.0);
        Ok(())
    }
}

#[test]
fn network_policy_is_read_in_the_canonical_frame() {
    let size = 5;
    let canonical = 7; // row 1, col 2
    let mut board = Board::new(size);
    assert_eq!(best(&search(&board, &quiet(2), &mut Prefers(canonical)).unwrap()), 7);
    board.play(0);
    // Black to move: canonical cell 7 is real cell 11 (row 2, col 1).
    assert_eq!(best(&search(&board, &quiet(2), &mut Prefers(canonical)).unwrap()), 11);
}

/// Whether the player to move wins with perfect play, without the swap rule.
fn wins(board: &Board, memo: &mut std::collections::HashMap<(Bits, Bits, bool), bool>) -> bool {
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
struct Exact(std::collections::HashMap<(Bits, Bits, bool), bool>);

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

#[test]
fn black_swaps_exactly_the_winning_openings() {
    let size = 3;
    let mut memo = std::collections::HashMap::new();
    let mut exact = Exact(std::collections::HashMap::new());
    let config = Config { swap: true, ..quiet(200) };
    let (mut swapped, mut kept) = (0, 0);
    for cell in 0..size * size {
        let mut board = Board::new(size);
        board.play(cell);
        let opening_wins = !wins(&board, &mut memo);
        let visits = search(&board, &config, &mut exact).unwrap();
        let swaps = best(&visits) == SWAP;
        assert_eq!(swaps, opening_wins, "opening {cell}");
        if swaps {
            swapped += 1;
        } else {
            kept += 1;
        }
    }
    // Both kinds of opening occur on 3x3.
    assert!(swapped > 0 && kept > 0);
}

#[test]
fn self_play_with_the_swap_rule() {
    let size = 4;
    let cells = size * size;
    let config = Config { swap: true, temperature_moves: 4, dirichlet_fraction: 0.25, ..quiet(32) };
    let mut sp = SelfPlay::new(size, config, 8, 40, 11, false);
    while sp.step(&mut Uniform).unwrap() {}
    let r = sp.take_records();
    let mut swaps = 0;
    for i in 0..r.len() {
        let board = &r.boards[i * cells..(i + 1) * cells];
        let policy = &r.policies[i * cells..(i + 1) * cells];
        assert!((policy.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let stones = board.iter().filter(|&&v| v != EMPTY).count();
        if stones == 0 {
            continue;
        }
        let previous = r.boards[(i - 1) * cells..i * cells].iter().filter(|&&v| v != EMPTY).count();
        if stones == 1 && previous == 0 && r.values[i] == r.values[i - 1] {
            // After White's first stone the same player gave both samples, so
            // Black swapped and White is to move. The board looks the same as
            // for Black's own turn, with one opposing stone.
            swaps += 1;
            assert_eq!(board.iter().filter(|&&v| v == THEIRS).count(), 1);
        } else {
            assert_eq!(r.values[i], -r.values[i - 1]);
        }
    }
    assert!(swaps > 0, "no game used the swap");
}

#[test]
fn self_play_samples_are_consistent() {
    for reuse in [false, true] {
        samples_are_consistent(reuse);
    }
}

fn samples_are_consistent(reuse: bool) {
    let size = 5;
    let config = Config { temperature_moves: 4, dirichlet_fraction: 0.25, reuse, ..quiet(16) };
    let mut sp = SelfPlay::new(size, config, 8, 20, 3, false);
    while sp.step(&mut Uniform).unwrap() {}
    assert_eq!(sp.games_finished, 20);
    let r = sp.take_records();
    let cells = size * size;
    assert_eq!(r.boards.len(), r.len() * cells);
    assert_eq!(r.policies.len(), r.len() * cells);

    let mut games = 0;
    for i in 0..r.len() {
        let board = &r.boards[i * cells..(i + 1) * cells];
        let policy = &r.policies[i * cells..(i + 1) * cells];
        assert!((policy.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        for c in 0..cells {
            if board[c] != EMPTY {
                assert_eq!(policy[c], 0.0, "policy on an occupied cell");
            }
        }
        // Stone counts restart at 0 with each game. Consecutive samples in a
        // game alternate players, so their values alternate too.
        let stones = board.iter().filter(|&&v| v != EMPTY).count();
        if stones == 0 {
            games += 1;
        } else {
            assert_eq!(r.values[i], -r.values[i - 1]);
        }
        assert!(r.values[i] == 1.0 || r.values[i] == -1.0);
    }
    assert_eq!(games, 20);
}

#[test]
fn last_mover_wins_each_game() {
    // In each game's last sample the player to move makes the winning move.
    let size = 4;
    let mut sp = SelfPlay::new(size, quiet(8), 4, 10, 9, false);
    while sp.step(&mut Uniform).unwrap() {}
    let r = sp.take_records();
    let cells = size * size;
    for i in 0..r.len() {
        let next_is_new_game = i + 1 == r.len() || r.boards[(i + 1) * cells..(i + 2) * cells].iter().all(|&v| v == 0);
        if next_is_new_game {
            assert_eq!(r.values[i], 1.0);
        }
    }
}

#[test]
fn self_play_with_analysis_searches_only_the_kept_moves() {
    let size = 6;
    let config = Config { simulations: 24, ..Config::for_size(size) };
    let mut sp = SelfPlay::new(size, config, 8, 16, 5, true);
    while sp.step(&mut Uniform).unwrap() {}
    assert_eq!(sp.games_finished, 16);
    let r = sp.take_records();
    let cells = size * size;
    let g = r.graphs.as_ref().unwrap();
    assert_eq!(g.counts.len(), 2 * r.len());
    for i in 0..r.len() {
        let board = &r.boards[i * cells..(i + 1) * cells];
        let policy = &r.policies[i * cells..(i + 1) * cells];
        let moves = &r.moves[i * cells..(i + 1) * cells];
        assert!(moves.contains(&1));
        for c in 0..cells {
            if moves[c] == 1 {
                assert_eq!(board[c], EMPTY, "a move on a filled cell");
            } else {
                assert_eq!(policy[c], 0.0, "policy outside the searched moves");
            }
        }
        assert!((policy.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}

#[test]
fn search_with_analysis_takes_an_undecided_position() {
    let board = Board::new(5);
    let config = Config { simulations: 50, dirichlet_fraction: 0.0, ..Config::for_size(5) };
    let visits = search(&board, &config, &mut Uniform).unwrap();
    assert_eq!(visits.iter().map(|v| v.1).sum::<u32>(), 49);
}

#[test]
fn reuse_saves_evaluations() {
    let size = 6;
    let run = |reuse: bool| {
        let config = Config { simulations: 32, reuse, ..Config::for_size(size) };
        let mut sp = SelfPlay::new(size, config, 8, 8, 2, false);
        while sp.step(&mut Uniform).unwrap() {}
        let moves = sp.records().len() as f64;
        sp.evaluations as f64 / moves
    };
    let (without, with) = (run(false), run(true));
    assert!(with < 0.9 * without, "evaluations per move: {with} with reuse, {without} without");
}

#[test]
fn equal_networks_split_each_pair_of_match_games() {
    // Both sides search the same way, so the two games of a pair are the same
    // game with the colours swapped, and each side wins one.
    let config = Config { simulations: 24, ..Config::for_size(5) };
    let mut m = Match::new(5, config, 7, 30, 1);
    while m.step(&mut Uniform, &mut Uniform).unwrap() {}
    let r = m.result;
    assert_eq!((r.games, r.wins, r.games_as_white), (30, 15, 15));
}

#[test]
fn a_perfect_black_wins_every_game_with_the_swap_rule() {
    // With the swap rule the second player wins 3x3 with perfect play: Black
    // swaps a winning first move and answers a losing one.
    let config = Config { simulations: 200, swap: true, ..quiet(200) };
    let mut m = Match::new(3, config, 8, 18, 2);
    let mut exact = Exact(std::collections::HashMap::new());
    while m.step(&mut exact, &mut Uniform).unwrap() {}
    let r = m.result;
    assert_eq!(r.games, 18);
    assert_eq!(r.games_as_white, 9);
    assert_eq!(r.wins - r.wins_as_white, 9, "{r:?}");
}
