mod common;

use common::{wins, Exact};
use hex_selfplay::board::*;
use hex_selfplay::gtp::*;
use hex_selfplay::mcts::{Config, Uniform};

fn config(swap: bool) -> Config {
    Config { simulations: 200, swap, ..Config::for_size(3) }
}

fn session(gtp: &mut Gtp<impl hex_selfplay::mcts::Evaluator>, input: &str) -> String {
    let mut out = Vec::new();
    gtp.run(input.as_bytes(), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn responses_carry_the_command_id() {
    let mut gtp = Gtp::new(5, config(true), Uniform);
    let out = session(&mut gtp, "1 name\nprotocol_version\n# comment\n\n7 frobnicate\nquit\nname\n");
    assert_eq!(out, "=1 hex-selfplay\n\n= 2\n\n?7 unknown command\n\n=\n\n");
}

#[test]
fn moves_use_letters_for_columns_and_numbers_for_rows() {
    for size in 1..=MAX_SIZE {
        for cell in 0..size * size {
            let name = format_move(Move::Cell(cell), size);
            assert_eq!(parse_move(&name, size), Ok(Move::Cell(cell)));
        }
    }
    assert_eq!(parse_move("c2", 5), Ok(Move::Cell(5 + 2)));
    assert_eq!(parse_move("K11", 11), Ok(Move::Cell(120)));
    assert_eq!(parse_move("swap-pieces", 5), Ok(Move::Swap));
    for bad in ["f1", "a6", "a0", "", "1a", "aa"] {
        assert!(parse_move(bad, 5).is_err(), "{bad}");
    }
}

#[test]
fn white_connects_the_columns_and_black_the_rows() {
    let mut gtp = Gtp::new(3, config(false), Uniform);
    for (c, m) in [("w", "a2"), ("b", "a1"), ("w", "b2"), ("b", "c1"), ("w", "c2")] {
        assert_eq!(gtp.command(&format!("play {c} {m}")), Ok(String::new()));
    }
    assert_eq!(gtp.board().winner(), Some(Colour::White));
    assert!(gtp.command("play b a3").is_err(), "the game is over");

    gtp.command("clear_board").unwrap();
    for (c, m) in [("b", "b1"), ("w", "a1"), ("b", "b2"), ("w", "c1"), ("b", "b3")] {
        gtp.command(&format!("play {c} {m}")).unwrap();
    }
    assert_eq!(gtp.board().winner(), Some(Colour::Black));
}

#[test]
fn play_checks_its_moves_and_undo_restores_the_board() {
    let mut gtp = Gtp::new(5, config(true), Uniform);
    gtp.command("play b c3").unwrap();
    assert!(gtp.command("play w c3").is_err(), "occupied");
    assert!(gtp.command("play w z9").is_err());
    gtp.command("play w b2").unwrap();
    assert!(gtp.command("play b swap-pieces").is_err(), "too late to swap");
    gtp.command("undo").unwrap();
    assert_eq!(gtp.board().stones(Colour::White), 0);
    assert_eq!(gtp.board().to_play(), Colour::White);
    gtp.command("undo").unwrap();
    assert!(gtp.command("undo").is_err());
    gtp.command("boardsize 7 7").unwrap();
    assert_eq!(gtp.board().size(), 7);
    assert!(gtp.command("boardsize 7 9").is_err());
}

#[test]
fn swap_pieces_keeps_the_board_and_the_same_colour_moves_next() {
    // As in MoHex: the players exchange colours instead of the stone.
    for (first, second) in [("b", "w"), ("w", "b")] {
        let mut gtp = Gtp::new(5, config(true), Uniform);
        gtp.command(&format!("play {first} b1")).unwrap();
        let before = gtp.board().clone();
        gtp.command(&format!("play {second} swap-pieces")).unwrap();
        assert_eq!(gtp.board().stones(Colour::White), before.stones(Colour::White));
        assert_eq!(gtp.board().stones(Colour::Black), before.stones(Colour::Black));
        assert_eq!(gtp.board().to_play(), parse_colour(second).unwrap());
        assert!(gtp.command(&format!("play {first} swap-pieces")).is_err());
        assert!(gtp.command(&format!("play {second} swap-pieces")).is_err());
        gtp.command(&format!("play {second} c3")).unwrap();
    }
}

#[test]
fn genmove_plays_a_winning_move_whenever_there_is_one() {
    // Every 3x3 position from random games, with either colour to move.
    let size = 3;
    let mut memo = std::collections::HashMap::new();
    let mut checked = 0;
    for board in common::random_boards(size, 200, 1) {
        for colour in [Colour::White, Colour::Black] {
            let (white, black) = (board.stones(Colour::White), board.stones(Colour::Black));
            let start = Board::from_stones(size, white, black, colour);
            if start.winner().is_some() || !wins(&start, &mut memo) {
                continue;
            }
            for analysis in [false, true] {
                let mut gtp = Gtp::new(size, Config { analysis, ..config(false) }, Exact(Default::default()));
                for cell in BitIter(white) {
                    gtp.play(Colour::White, Move::Cell(cell)).unwrap();
                }
                for cell in BitIter(black) {
                    gtp.play(Colour::Black, Move::Cell(cell)).unwrap();
                }
                let Some(Move::Cell(cell)) = gtp.genmove(colour).unwrap() else { panic!("no move") };
                let mut after = start.clone();
                after.play(cell);
                assert!(after.winner() == Some(colour) || !wins(&after, &mut memo), "{start:?}: {cell}");
                checked += 1;
            }
        }
    }
    assert!(checked > 100, "{checked}");
}

#[test]
fn genmove_swaps_exactly_the_winning_openings_for_either_first_player() {
    let size = 3;
    let mut memo = std::collections::HashMap::new();
    for cell in 0..size * size {
        let mut board = Board::new(size);
        board.play(cell);
        let opening_wins = !wins(&board, &mut memo);
        for (first, second) in [(Colour::White, Colour::Black), (Colour::Black, Colour::White)] {
            let mut gtp = Gtp::new(size, config(true), Exact(Default::default()));
            // The same opening for Black stands reflected in the long diagonal.
            let opening = if first == Colour::White { cell } else { board.geometry().transpose[cell] as usize };
            gtp.play(first, Move::Cell(opening)).unwrap();
            let mv = gtp.genmove(second).unwrap().unwrap();
            assert_eq!(mv == Move::Swap, opening_wins, "{first:?} opens at {opening}");
            gtp.play(second, mv).unwrap();
            // After a swap the same colour moves again, and may not swap back.
            if mv == Move::Swap {
                assert!(matches!(gtp.genmove(second).unwrap(), Some(Move::Cell(_))));
            }
        }
    }
}

#[test]
fn genmove_resigns_a_finished_game() {
    let mut gtp = Gtp::new(1, config(true), Uniform);
    gtp.command("play b a1").unwrap();
    assert_eq!(gtp.command("genmove w"), Ok("resign".into()));
    // genmove plays its move.
    gtp.command("clear_board").unwrap();
    assert_eq!(gtp.command("genmove w"), Ok("a1".into()));
    assert_eq!(gtp.board().winner(), Some(Colour::White));
}
