//! Hex rules on a `u128` bitboard.
//!
//! Cells are indexed `row * size + col`, so an 11x11 board uses bits 0 to 120.
//! White moves first and connects the first and last columns. Black connects
//! the first and last rows. These are the conventions of hex-gnn-networks.
//!
//! A [`Position`] is the board seen by the player to move, who always connects
//! the columns. When Black is to move the board is transposed (row and column
//! swapped), which maps Black's edges onto the columns.

pub type Bits = u128;

pub const MAX_SIZE: usize = 11;

/// Iterates over the indices of the set bits, lowest first.
#[derive(Clone, Copy)]
pub struct BitIter(pub Bits);

impl Iterator for BitIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let i = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(i)
    }
}

#[inline]
pub const fn bit(cell: usize) -> Bits {
    1 << cell
}

/// Masks and tables for one board size.
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub size: usize,
    pub cells: usize,
    pub all: Bits,
    pub col_first: Bits,
    pub col_last: Bits,
    pub row_first: Bits,
    pub row_last: Bits,
    /// Cell index after swapping row and column.
    pub transpose: [u8; 128],
    /// The neighbours of each cell.
    pub adjacent: [Bits; 128],
}

impl Geometry {
    const fn new(size: usize) -> Geometry {
        let cells = size * size;
        let mut g = Geometry {
            size,
            cells,
            all: 0,
            col_first: 0,
            col_last: 0,
            row_first: 0,
            row_last: 0,
            transpose: [0; 128],
            adjacent: [0; 128],
        };
        let mut row = 0;
        while row < size {
            let mut col = 0;
            while col < size {
                let i = row * size + col;
                g.all |= bit(i);
                if col == 0 {
                    g.col_first |= bit(i);
                }
                if col == size - 1 {
                    g.col_last |= bit(i);
                }
                if row == 0 {
                    g.row_first |= bit(i);
                }
                if row == size - 1 {
                    g.row_last |= bit(i);
                }
                g.transpose[i] = (col * size + row) as u8;
                if col + 1 < size {
                    g.adjacent[i] |= bit(i + 1);
                }
                if col > 0 {
                    g.adjacent[i] |= bit(i - 1);
                }
                if row + 1 < size {
                    g.adjacent[i] |= bit(i + size);
                }
                if row > 0 {
                    g.adjacent[i] |= bit(i - size);
                }
                if row > 0 && col + 1 < size {
                    g.adjacent[i] |= bit(i - size + 1);
                }
                if row + 1 < size && col > 0 {
                    g.adjacent[i] |= bit(i + size - 1);
                }
                col += 1;
            }
            row += 1;
        }
        g
    }

    /// The geometry of a `size` x `size` board, for sizes 1 to 11.
    pub fn get(size: usize) -> &'static Geometry {
        assert!((1..=MAX_SIZE).contains(&size), "board size must be 1 to {MAX_SIZE}, not {size}");
        &GEOMETRIES[size]
    }

    /// Every cell next to a cell in `m`. The neighbours of (r, c) are
    /// (r, c +- 1), (r +- 1, c), (r - 1, c + 1) and (r + 1, c - 1).
    #[inline]
    pub fn neighbours(&self, m: Bits) -> Bits {
        let n = self.size;
        let right = (m << 1) & !self.col_first;
        let left = (m >> 1) & !self.col_last;
        let down = m << n;
        let up = m >> n;
        let up_right = (m >> (n - 1)) & !self.col_first;
        let down_left = (m << (n - 1)) & !self.col_last;
        (right | left | down | up | up_right | down_left) & self.all
    }

    /// The cells of `stones` connected to `seed` through `stones`.
    #[inline]
    pub fn flood(&self, stones: Bits, seed: Bits) -> Bits {
        let mut group = seed & stones;
        loop {
            let next = (group | self.neighbours(group)) & stones;
            if next == group {
                return group;
            }
            group = next;
        }
    }

    pub fn transpose_bits(&self, m: Bits) -> Bits {
        BitIter(m).fold(0, |t, i| t | bit(self.transpose[i] as usize))
    }
}

static GEOMETRIES: [Geometry; MAX_SIZE + 1] = {
    let mut g = [Geometry::new(1); MAX_SIZE + 1];
    let mut size = 1;
    while size <= MAX_SIZE {
        g[size] = Geometry::new(size);
        size += 1;
    }
    g
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colour {
    White,
    Black,
}

impl Colour {
    pub fn other(self) -> Colour {
        match self {
            Colour::White => Colour::Black,
            Colour::Black => Colour::White,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Board {
    geometry: &'static Geometry,
    stones: [Bits; 2],
    to_play: Colour,
    winner: Option<Colour>,
}

impl Board {
    /// An empty board with White to move.
    pub fn new(size: usize) -> Board {
        Board { geometry: Geometry::get(size), stones: [0, 0], to_play: Colour::White, winner: None }
    }

    /// A board with the given stones and player to move. The stones must not
    /// overlap.
    pub fn from_stones(size: usize, white: Bits, black: Bits, to_play: Colour) -> Board {
        let g = Geometry::get(size);
        assert!(white & black == 0 && (white | black) & !g.all == 0, "stones overlap or lie off the board");
        let joins = |stones: Bits, a: Bits, b: Bits| g.flood(stones, stones & a) & b != 0;
        let winner = if joins(white, g.col_first, g.col_last) {
            Some(Colour::White)
        } else if joins(black, g.row_first, g.row_last) {
            Some(Colour::Black)
        } else {
            None
        };
        Board { geometry: g, stones: [white, black], to_play, winner }
    }

    pub fn geometry(&self) -> &'static Geometry {
        self.geometry
    }

    pub fn size(&self) -> usize {
        self.geometry.size
    }

    pub fn to_play(&self) -> Colour {
        self.to_play
    }

    pub fn winner(&self) -> Option<Colour> {
        self.winner
    }

    pub fn stones(&self, colour: Colour) -> Bits {
        self.stones[colour as usize]
    }

    pub fn empty(&self) -> Bits {
        self.geometry.all & !(self.stones[0] | self.stones[1])
    }

    /// Plays a stone for the player to move. The cell must be empty and the
    /// game not over.
    pub fn play(&mut self, cell: usize) {
        debug_assert!(self.winner.is_none(), "game is over");
        debug_assert!(self.empty() & bit(cell) != 0, "cell {cell} is not empty");
        let g = self.geometry;
        let me = self.to_play as usize;
        self.stones[me] |= bit(cell);
        let stones = self.stones[me];
        let (a, b) = match self.to_play {
            Colour::White => (g.col_first, g.col_last),
            Colour::Black => (g.row_first, g.row_last),
        };
        // Only a stone set that touches both edges can connect them.
        if stones & a != 0 && stones & b != 0 {
            let group = g.flood(stones, bit(cell));
            if group & a != 0 && group & b != 0 {
                self.winner = Some(self.to_play);
            }
        }
        self.to_play = self.to_play.other();
    }

    /// Whether the swap rule applies: Black to move after White's first stone.
    pub fn can_swap(&self) -> bool {
        self.to_play == Colour::Black && self.stones[1] == 0 && self.stones[0].count_ones() == 1
    }

    /// Black takes White's first stone instead of playing a move. The stone
    /// becomes Black's, reflected in the long diagonal so that it stands the
    /// same way to Black's edges, and White is to move. The player to move
    /// then sees the same canonical position as before the swap.
    pub fn swap(&mut self) {
        assert!(self.can_swap(), "the swap rule does not apply");
        let cell = self.stones[0].trailing_zeros() as usize;
        *self = Board::from_stones(self.size(), 0, bit(self.geometry.transpose[cell] as usize), Colour::White);
    }

    /// Maps a cell between the real board and the canonical frame of the
    /// player to move. The map is its own inverse.
    #[inline]
    pub fn canonical_cell(&self, cell: usize) -> usize {
        match self.to_play {
            Colour::White => cell,
            Colour::Black => self.geometry.transpose[cell] as usize,
        }
    }

    /// The board seen by the player to move.
    pub fn position(&self) -> Position {
        let mine = self.stones(self.to_play);
        let theirs = self.stones(self.to_play.other());
        let (mine, theirs) = match self.to_play {
            Colour::White => (mine, theirs),
            Colour::Black => (self.geometry.transpose_bits(mine), self.geometry.transpose_bits(theirs)),
        };
        Position { size: self.geometry.size as u8, mine, theirs }
    }
}

/// A board from the view of the player to move, who connects the first and
/// last columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub size: u8,
    pub mine: Bits,
    pub theirs: Bits,
}

/// Cell values in [`Position::write_cells`], as in hex-gnn-networks.
pub const EMPTY: u8 = 0;
pub const MINE: u8 = 1;
pub const THEIRS: u8 = 2;

/// Features per cell in [`Position::write_grid_features`].
pub const GRID_FEATURES: usize = 5;

impl Position {
    pub fn geometry(&self) -> &'static Geometry {
        Geometry::get(self.size as usize)
    }

    pub fn empty(&self) -> Bits {
        self.geometry().all & !(self.mine | self.theirs)
    }

    /// Writes one byte per cell: [`EMPTY`], [`MINE`] or [`THEIRS`].
    pub fn write_cells(&self, out: &mut [u8]) {
        for (i, v) in out[..self.geometry().cells].iter_mut().enumerate() {
            *v = if self.mine & bit(i) != 0 {
                MINE
            } else if self.theirs & bit(i) != 0 {
                THEIRS
            } else {
                EMPTY
            };
        }
    }

    /// Writes `[cells, 5]` features, the input of hex-gnn-networks' grid
    /// models: empty, mine, theirs, on my edges (first and last column), on
    /// their edges (first and last row).
    pub fn write_grid_features(&self, out: &mut [f32]) {
        let g = self.geometry();
        for (i, f) in out[..g.cells * GRID_FEATURES].chunks_exact_mut(GRID_FEATURES).enumerate() {
            let b = bit(i);
            let mine = self.mine & b != 0;
            let theirs = self.theirs & b != 0;
            f[0] = (!mine && !theirs) as u8 as f32;
            f[1] = mine as u8 as f32;
            f[2] = theirs as u8 as f32;
            f[3] = ((g.col_first | g.col_last) & b != 0) as u8 as f32;
            f[4] = ((g.row_first | g.row_last) & b != 0) as u8 as f32;
        }
    }
}
