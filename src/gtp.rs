//! A GTP (Go Text Protocol) interface, so that the engine can play other Hex
//! programs such as MoHex.
//!
//! Cells are named as in MoHex: a letter for the column and a
//! number for the row, with `a1` in a corner. White connects columns `a` and
//! the last column, Black rows `1` and the last row. Either colour may move
//! first.
//!
//! The swap move is `swap-pieces`, as in MoHex: the board stays as it is and
//! the players exchange colours, so the same colour moves again next. For
//! example, after `play b c3` and `play w swap-pieces`, the player who opened
//! now plays White and moves next. The engine's own swap (see [`Board::swap`])
//! reflects the stone and changes its colour instead. The two give the same
//! game with the colours exchanged, so the network sees the same position.
//!
//! `genmove` runs one search without noise and plays the most visited move.

use std::io::{BufRead, Write};

use crate::board::{bit, Bits, Board, Colour, MAX_SIZE};
use crate::mcts::{search, Config, Error, Evaluator, SWAP};

const COMMANDS: &[&str] = &[
    "boardsize",
    "clear_board",
    "genmove",
    "known_command",
    "list_commands",
    "name",
    "play",
    "protocol_version",
    "quit",
    "showboard",
    "undo",
    "version",
];

/// A move in GTP terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Cell(usize),
    Swap,
}

pub struct Gtp<E: Evaluator> {
    evaluator: E,
    config: Config,
    board: Board,
    history: Vec<Board>,
}

impl<E: Evaluator> Gtp<E> {
    /// `config` sets the simulations, analysis and swap rule. Noise,
    /// temperature and tree reuse are turned off.
    pub fn new(size: usize, config: Config, evaluator: E) -> Gtp<E> {
        let config = Config { dirichlet_fraction: 0.0, temperature_moves: 0, reuse: false, ..config };
        Gtp { evaluator, config, board: Board::new(size), history: Vec::new() }
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Reads commands until `quit` or the end of the input, and writes a
    /// response to each.
    pub fn run(&mut self, input: impl BufRead, mut output: impl Write) -> Result<(), Error> {
        for line in input.lines() {
            let line = line?;
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (id, command) = match line.split_once(char::is_whitespace) {
                Some((first, rest)) if first.parse::<u32>().is_ok() => (first, rest.trim()),
                _ if line.parse::<u32>().is_ok() => (line, ""),
                _ => ("", line),
            };
            let (mark, text) = match self.command(command) {
                Ok(text) => ('=', text),
                Err(text) => ('?', text),
            };
            let space = if text.is_empty() { "" } else { " " };
            write!(output, "{mark}{id}{space}{text}\n\n")?;
            output.flush()?;
            if command.split_whitespace().next() == Some("quit") {
                break;
            }
        }
        Ok(())
    }

    /// Runs one command and returns the response text, or an error message.
    pub fn command(&mut self, line: &str) -> Result<String, String> {
        let mut words = line.split_whitespace();
        let name = words.next().unwrap_or("");
        let args: Vec<&str> = words.collect();
        match name {
            "protocol_version" => Ok("2".into()),
            "name" => Ok("hex-selfplay".into()),
            "version" => Ok(env!("CARGO_PKG_VERSION").into()),
            "known_command" => Ok(COMMANDS.contains(&args.first().copied().unwrap_or("")).to_string()),
            "list_commands" => Ok(COMMANDS.join("\n")),
            "quit" => Ok(String::new()),
            "boardsize" => {
                // MoHex sends the width and height.
                let size: usize = args.first().and_then(|s| s.parse().ok()).ok_or("boardsize needs a size")?;
                if args.get(1).is_some_and(|h| h.parse() != Ok(size)) {
                    return Err("only square boards are supported".into());
                }
                if !(1..=MAX_SIZE).contains(&size) {
                    return Err(format!("board size must be 1 to {MAX_SIZE}"));
                }
                self.board = Board::new(size);
                self.history.clear();
                Ok(String::new())
            }
            "clear_board" => {
                self.board = Board::new(self.board.size());
                self.history.clear();
                Ok(String::new())
            }
            "play" => {
                let [colour, mv] = args[..] else { return Err("play needs a colour and a move".into()) };
                let colour = parse_colour(colour)?;
                let mv = parse_move(mv, self.board.size())?;
                self.play(colour, mv).map(|()| String::new())
            }
            "genmove" => {
                let [colour] = args[..] else { return Err("genmove needs a colour".into()) };
                let colour = parse_colour(colour)?;
                match self.genmove(colour).map_err(|e| e.to_string())? {
                    None => Ok("resign".into()),
                    Some(mv) => {
                        self.play(colour, mv)?;
                        Ok(format_move(mv, self.board.size()))
                    }
                }
            }
            "undo" => {
                self.board = self.history.pop().ok_or("nothing to undo")?;
                Ok(String::new())
            }
            "showboard" => Ok(format!("\n{}", show(&self.board))),
            _ => Err("unknown command".into()),
        }
    }

    /// Plays a move for `colour`, who need not be the player the board
    /// expects.
    pub fn play(&mut self, colour: Colour, mv: Move) -> Result<(), String> {
        if self.board.winner().is_some() {
            return Err("the game is over".into());
        }
        let size = self.board.size();
        let (mut white, mut black) = (self.board.stones(Colour::White), self.board.stones(Colour::Black));
        match mv {
            Move::Cell(cell) => {
                if (white | black) & bit(cell) != 0 {
                    return Err("cell is occupied".into());
                }
                *stones_of(&mut white, &mut black, colour) |= bit(cell);
            }
            Move::Swap => {
                let (mine, theirs) = (self.board.stones(colour), self.board.stones(colour.other()));
                if self.history.len() != 1 || mine != 0 || theirs.count_ones() != 1 {
                    return Err("swap-pieces is only the second move, after the other colour's first stone".into());
                }
                // The board stays as it is and the same colour moves again.
                self.history.push(self.board.clone());
                self.board = Board::from_stones(size, white, black, colour);
                return Ok(());
            }
        }
        self.history.push(self.board.clone());
        self.board = Board::from_stones(size, white, black, colour.other());
        Ok(())
    }

    /// Searches the position with `colour` to move and returns the most
    /// visited move, or `None` if the game is already over.
    pub fn genmove(&mut self, colour: Colour) -> Result<Option<Move>, Error> {
        let (white, black) = (self.board.stones(Colour::White), self.board.stones(Colour::Black));
        let size = self.board.size();
        let g = self.board.geometry();
        // Swapping is only allowed as the second move of the game. A position
        // after a swap looks like one after a first move, so count the moves.
        let second_move = self.config.swap && self.history.len() == 1;
        let config = Config { swap: second_move, ..self.config.clone() };
        // The engine's swap rule is for Black after White's first stone. When
        // Black moved first, search the mirror image: colours swapped and the
        // board reflected in the long diagonal.
        let mirror = second_move && colour == Colour::White && white == 0 && black.count_ones() == 1;
        let board = if mirror {
            Board::from_stones(size, g.transpose_bits(black), 0, Colour::Black)
        } else {
            Board::from_stones(size, white, black, colour)
        };
        if board.winner().is_some() {
            return Ok(None);
        }
        let mut visits = search(&board, &config, &mut self.evaluator)?;
        if visits.is_empty() {
            // The analysis has decided the game, so the search plays nothing.
            // Search without the analysis to choose a move all the same.
            visits = search(&board, &Config { analysis: false, ..config }, &mut self.evaluator)?;
        }
        // max_by_key keeps the last maximum; reverse so ties go to the first.
        let Some(&(cell, _)) = visits.iter().rev().max_by_key(|(_, v)| *v) else { return Ok(None) };
        Ok(Some(match cell {
            SWAP => Move::Swap,
            cell if mirror => Move::Cell(g.transpose[cell] as usize),
            cell => Move::Cell(cell),
        }))
    }
}

fn stones_of<'a>(white: &'a mut Bits, black: &'a mut Bits, colour: Colour) -> &'a mut Bits {
    match colour {
        Colour::White => white,
        Colour::Black => black,
    }
}

pub fn parse_colour(s: &str) -> Result<Colour, String> {
    match s.to_ascii_lowercase().as_str() {
        "w" | "white" => Ok(Colour::White),
        "b" | "black" => Ok(Colour::Black),
        _ => Err(format!("unknown colour {s:?}")),
    }
}

pub fn parse_move(s: &str, size: usize) -> Result<Move, String> {
    let s = s.to_ascii_lowercase();
    if s == "swap-pieces" {
        return Ok(Move::Swap);
    }
    let bad = || format!("unknown move {s:?}");
    let mut chars = s.chars();
    let col = chars.next().filter(char::is_ascii_lowercase).ok_or_else(bad)? as usize - 'a' as usize;
    let row = chars.as_str().parse::<usize>().ok().filter(|&r| r >= 1).ok_or_else(bad)? - 1;
    if col >= size || row >= size {
        return Err(format!("{s} is off the board"));
    }
    Ok(Move::Cell(row * size + col))
}

pub fn format_move(mv: Move, size: usize) -> String {
    match mv {
        Move::Swap => "swap-pieces".into(),
        Move::Cell(cell) => format!("{}{}", (b'a' + (cell % size) as u8) as char, cell / size + 1),
    }
}

/// The board as text, each row one place further right than the last. `W`
/// connects the left and right edges, `B` the top and bottom.
pub fn show(board: &Board) -> String {
    let size = board.size();
    let letters: Vec<String> = (0..size).map(|c| ((b'a' + c as u8) as char).to_string()).collect();
    let mut out = format!("    {}\n", letters.join(" "));
    for row in 0..size {
        let cells: Vec<&str> = (0..size)
            .map(|col| {
                let b = bit(row * size + col);
                if board.stones(Colour::White) & b != 0 {
                    "W"
                } else if board.stones(Colour::Black) & b != 0 {
                    "B"
                } else {
                    "."
                }
            })
            .collect();
        out += &format!("{}{:>2}  {}\n", " ".repeat(row), row + 1, cells.join(" "));
    }
    out
}
