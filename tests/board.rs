mod common;

use common::*;
use hex_selfplay::board::*;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

#[test]
fn neighbours_match_the_hex_grid() {
    for size in 1..=MAX_SIZE {
        let g = Geometry::get(size);
        for cell in 0..g.cells {
            let got: Vec<usize> = BitIter(g.neighbours(bit(cell))).collect();
            assert_eq!(got, naive_neighbours(size, cell), "size {size} cell {cell}");
            assert_eq!(g.adjacent[cell], g.neighbours(bit(cell)), "size {size} cell {cell}");
        }
    }
}

#[test]
fn transpose_is_an_involution_that_swaps_rows_and_columns() {
    for size in 1..=MAX_SIZE {
        let g = Geometry::get(size);
        for cell in 0..g.cells {
            let t = g.transpose[cell] as usize;
            assert_eq!(g.transpose[t] as usize, cell);
            assert_eq!((t / size, t % size), (cell % size, cell / size));
        }
        assert_eq!(g.transpose_bits(g.row_first), g.col_first);
        assert_eq!(g.transpose_bits(g.row_last), g.col_last);
    }
}

#[test]
fn win_detection_matches_a_breadth_first_search() {
    let mut rng = SmallRng::seed_from_u64(1);
    for size in 1..=MAX_SIZE {
        for _ in 0..300 {
            let mut order: Vec<usize> = (0..size * size).collect();
            order.shuffle(&mut rng);
            let mut board = Board::new(size);
            let mut cells = vec![0u8; size * size]; // 1 White, 2 Black
            for &cell in &order {
                let mover = board.to_play();
                board.play(cell);
                cells[cell] = if mover == Colour::White { 1 } else { 2 };
                let white = naive_connected(size, &cells, 1, true);
                let black = naive_connected(size, &cells, 2, false);
                let expected = if white {
                    Some(Colour::White)
                } else if black {
                    Some(Colour::Black)
                } else {
                    None
                };
                assert_eq!(board.winner(), expected, "size {size}");
                if expected.is_some() {
                    break;
                }
            }
            // Hex has no draws: a full board always has a winner.
            assert!(board.winner().is_some());
        }
    }
}

#[test]
fn position_is_from_the_view_of_the_player_to_move() {
    let mut board = Board::new(5);
    board.play(7); // White at row 1, col 2
    let pos = board.position(); // Black to move: transposed
    assert_eq!(board.to_play(), Colour::Black);
    assert_eq!(pos.mine, 0);
    assert_eq!(pos.theirs, bit(11)); // row 2, col 1
    assert_eq!(board.canonical_cell(7), 11);
    board.play(3);
    let pos = board.position(); // White to move: not transposed
    assert_eq!(pos.mine, bit(7));
    assert_eq!(pos.theirs, bit(3));
}

#[test]
fn black_winning_chain_becomes_a_column_chain_in_canonical_form() {
    // Black fills column 0 (rows 0..n-1) but has not moved last; check the
    // canonical frame puts Black's stones on row 0 when Black is to move.
    let size = 4;
    let mut board = Board::new(size);
    for row in 0..size - 1 {
        board.play(row * size + 3); // White, column 3
        board.play(row * size); // Black, column 0
    }
    assert_eq!(board.to_play(), Colour::White);
    board.play(15); // White, row 3 col 3: White's stones touch both columns? No: only column 3.
    assert!(board.winner().is_none());
    let pos = board.position();
    let g = Geometry::get(size);
    // Black's three stones in column 0 map onto row 0.
    assert_eq!(pos.mine, g.transpose_bits(board.stones(Colour::Black)));
    assert_eq!(pos.mine & g.row_first, pos.mine);
    board.play(12); // Black completes column 0, joining rows 0 and 3.
    assert_eq!(board.winner(), Some(Colour::Black));
}

#[test]
fn grid_features_match_cells_and_edges() {
    for board in random_boards(7, 20, 2) {
        let pos = board.position();
        let cells = cells_of(&pos);
        let mut f = vec![0.0; 49 * GRID_FEATURES];
        pos.write_grid_features(&mut f);
        for i in 0..49 {
            let (r, c) = (i / 7, i % 7);
            let want = [
                (cells[i] == EMPTY) as u8 as f32,
                (cells[i] == MINE) as u8 as f32,
                (cells[i] == THEIRS) as u8 as f32,
                (c == 0 || c == 6) as u8 as f32,
                (r == 0 || r == 6) as u8 as f32,
            ];
            assert_eq!(&f[i * 5..i * 5 + 5], &want);
        }
    }
}

#[test]
fn swap_keeps_the_canonical_position() {
    for size in 1..=MAX_SIZE {
        let g = Geometry::get(size);
        for cell in 0..g.cells {
            let mut board = Board::new(size);
            assert!(!board.can_swap());
            board.play(cell);
            if board.winner().is_some() {
                continue;
            }
            assert!(board.can_swap());
            let before = board.position();
            board.swap();
            assert_eq!(board.to_play(), Colour::White);
            assert_eq!(board.stones(Colour::White), 0);
            assert_eq!(board.stones(Colour::Black), bit(g.transpose[cell] as usize));
            assert_eq!(board.position(), before);
            assert!(!board.can_swap());
        }
    }
}
