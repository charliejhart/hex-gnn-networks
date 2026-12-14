//! Inferior cell analysis: dead cells, captured cells and dominated moves.
//!
//! The analysis works on the two Shannon graphs of a position, one per player,
//! in clique form (see [`shannon_adjacency`]). In a player's graph, that
//! player's move contracts a cell (its neighbours become joined to each other)
//! and the opponent's move deletes it. The graph holds everything that decides
//! the game, so two positions with the same graph have the same value. Every
//! rule below is exact: it never changes the result of the game under perfect
//! play. Write N(v) for the neighbours of v in one graph.
//!
//! - **Dead cell.** If N(v) is a clique, contracting v adds no edge and
//!   deleting v cuts no path, so it makes no difference who takes v. This
//!   stays true whatever is played elsewhere. Dead cells are filled in.
//! - **Captured pair.** Take cells x and y with x dead once y is contracted,
//!   and y dead once x is contracted. If the opponent takes one, the player
//!   takes the other, and the result is the same as owning both. So the pair
//!   is filled in with the player's stones.
//! - **Domination in my graph.** If N(y) \ {x} is inside N(x), then contracting
//!   x leaves y dead, and the result equals contracting y and then x. Playing x
//!   is therefore at least as good as playing y.
//! - **Domination in the opponent's graph.** If N(y) \ {x} is inside N(x)
//!   there, any connection the opponent could make through y after I delete x,
//!   they could make through x after I delete y. Deleting x is at least as
//!   good.
//!
//! Filling in repeats until nothing changes. A filled-in position has the same
//! value as the original, and so does each move played into it, so the moves
//! of the filled-in position are enough. Of those, a move is dropped only if
//! another move dominates it, and of two moves that dominate each other the
//! lower cell is kept. This keeps a winning move whenever one exists. The
//! analysis also reports a result when the filled-in position
//! connects one player's edges, or when the player to move can connect them
//! in one move.

use crate::board::{bit, BitIter, Bits, Geometry, Position};
use crate::graph::{shannon_adjacency, FIRST, LAST};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Analysis {
    /// The position with dead and captured cells filled in.
    pub filled: Position,
    /// The moves worth searching, as canonical cells: the empty cells of
    /// `filled` that no kept move dominates.
    pub moves: Bits,
    /// `Some(true)` if the player to move wins with perfect play,
    /// `Some(false)` if they lose, `None` if the analysis cannot tell.
    pub decided: Option<bool>,
    /// Cells filled in as dead.
    pub dead: Bits,
    /// Cells filled in as captured, by either player.
    pub captured: Bits,
}

impl Analysis {
    /// No analysis: every empty cell is a move.
    pub fn none(pos: &Position) -> Analysis {
        Analysis { filled: *pos, moves: pos.empty(), decided: None, dead: 0, captured: 0 }
    }
}

type Adjacency = [Bits; 128];

/// The player to move's graph is index 0, the opponent's is index 1.
struct State {
    size: u8,
    empty: Bits,
    stones: [Bits; 2],
    adj: [Adjacency; 2],
}

fn contract(adj: &mut Adjacency, v: usize) {
    let n = adj[v];
    for u in BitIter(n) {
        adj[u] = (adj[u] | n) & !bit(u) & !bit(v);
    }
    adj[v] = 0;
}

fn delete(adj: &mut Adjacency, v: usize) {
    for u in BitIter(adj[v]) {
        adj[u] &= !bit(v);
    }
    adj[v] = 0;
}

#[inline]
fn is_clique(adj: &Adjacency, n: Bits) -> bool {
    BitIter(n).all(|u| n & !bit(u) & !adj[u] == 0)
}

/// Row of `a` in the graph after contracting `y`.
#[inline]
fn row_after(adj: &Adjacency, y: usize, a: usize) -> Bits {
    let mut row = adj[a];
    if adj[y] & bit(a) != 0 {
        row |= adj[y];
    }
    row & !bit(a) & !bit(y)
}

/// Is `x` dead once `y` is contracted?
fn dead_after(adj: &Adjacency, y: usize, x: usize) -> bool {
    let n = row_after(adj, y, x);
    BitIter(n).all(|a| n & !bit(a) & !row_after(adj, y, a) == 0)
}

/// Bits above `a`.
#[inline]
fn above(a: usize) -> Bits {
    if a >= 127 {
        0
    } else {
        !((bit(a) << 1) - 1)
    }
}

/// A cell y such that {x, y} is captured in this graph, if there is one.
fn capture_partner(adj: &Adjacency, empty: Bits, x: usize) -> Option<usize> {
    let n = adj[x];
    // Contracting y must join every unjoined pair a, b of neighbours of x, so
    // y is a or b, or a neighbour of both. Intersect those sets.
    let mut candidates = empty & !bit(x);
    let mut unjoined = false;
    'pairs: for a in BitIter(n) {
        for b in BitIter(n & !adj[a] & above(a)) {
            unjoined = true;
            candidates &= bit(a) | bit(b) | (adj[a] & adj[b]);
            if candidates == 0 {
                break 'pairs;
            }
        }
    }
    // With no unjoined pair, x is dead and the dead-cell pass fills it.
    if !unjoined {
        return None;
    }
    BitIter(candidates).find(|&y| dead_after(adj, y, x) && dead_after(adj, x, y))
}

impl State {
    fn new(pos: &Position) -> State {
        let g: &Geometry = pos.geometry();
        let empty = pos.empty();
        State {
            size: pos.size,
            empty,
            stones: [pos.mine, pos.theirs],
            adj: [
                shannon_adjacency(g, pos.mine, empty, g.col_first, g.col_last),
                shannon_adjacency(g, pos.theirs, empty, g.row_first, g.row_last),
            ],
        }
    }

    /// Gives cell `v` to player `side`.
    fn fill(&mut self, side: usize, v: usize) {
        contract(&mut self.adj[side], v);
        delete(&mut self.adj[1 - side], v);
        self.empty &= !bit(v);
        self.stones[side] |= bit(v);
    }

    /// Empty cells whose rows change when `v` is filled.
    fn touched(&self, v: usize) -> Bits {
        (self.adj[0][v] | self.adj[1][v]) & self.empty & !bit(v)
    }

    /// Empty cells within two steps of `v` in either graph.
    fn near(&self, v: usize) -> Bits {
        let n = self.adj[0][v] | self.adj[1][v];
        let mut r = n;
        for u in BitIter(n & !(bit(FIRST) | bit(LAST))) {
            r |= self.adj[0][u] | self.adj[1][u];
        }
        r & self.empty & !bit(v)
    }

    fn connected(&self, side: usize) -> bool {
        self.adj[side][FIRST] & bit(LAST) != 0
    }
}

/// Moves of `moves` that no other move of `moves` dominates in `adj`, where
/// a tie between two moves that dominate each other goes to the lower cell.
///
/// If x dominates y then y has no more neighbours than x, and the same number
/// only when y also dominates x. So a dropped move is dominated by a move with
/// more neighbours, or with as many and a lower cell. Following those
/// dominators from a dropped move must end at a kept move, which is at least
/// as good as every move on the way.
fn undominated(adj: &Adjacency, moves: Bits) -> Bits {
    let mut kept = moves;
    for y in BitIter(moves) {
        // x dominates y exactly when every neighbour a of y other than x is
        // a neighbour of x, that is, when x is a or a neighbour of a. A move
        // with no neighbours does nothing, so every other move dominates it.
        let ny = adj[y];
        let mut dominators = moves & !bit(y);
        for a in BitIter(ny) {
            dominators &= adj[a] | bit(a);
            if dominators == 0 {
                break;
            }
        }
        let degree = ny.count_ones();
        if BitIter(dominators).any(|x| {
            let d = adj[x].count_ones();
            d > degree || (d == degree && x < y)
        }) {
            kept &= !bit(y);
        }
    }
    kept
}

/// Analyses a position whose game is not over.
pub fn analyse(pos: &Position) -> Analysis {
    let s = State::new(pos);
    let all = s.empty;
    run(s, all, all)
}

/// Analyses the position after the player to move in `pos` plays the
/// canonical cell `cell`, seen from the new player to move. `pos` should be
/// the `filled` position of an earlier analysis and `cell` one of its moves.
///
/// Dead and captured cells stay so whatever is played outside them, so the
/// filled-in cells carry over. Only cells near the new stone can change, so
/// only they are checked, which makes this much faster than [`analyse`].
pub fn analyse_after(pos: &Position, cell: usize) -> Analysis {
    let g = pos.geometry();
    let t = g.transpose[cell] as usize;
    let child =
        Position { size: pos.size, mine: g.transpose_bits(pos.theirs), theirs: g.transpose_bits(pos.mine) | bit(t) };
    let s = State::new(&child);
    // The new stone joins a group of the opponent's. Rows change for the
    // cells around that group, so check them and their neighbours.
    let group = g.flood(child.theirs, bit(t));
    let around = g.neighbours(group) & s.empty;
    let mut near = around;
    for c in BitIter(around) {
        near |= s.adj[0][c] | s.adj[1][c];
    }
    near &= s.empty;
    run(s, near, near)
}

fn run(mut s: State, mut check_dead: Bits, mut check_captured: Bits) -> Analysis {
    let size = s.size;
    let (mut dead, mut captured) = (0, 0);
    // Cells to check for being dead, and for being in a captured pair. A
    // cell is checked again only when a fill near it changes its graphs.
    'fill: loop {
        while check_dead != 0 {
            let v = check_dead.trailing_zeros() as usize;
            check_dead &= check_dead - 1;
            for side in 0..2 {
                if is_clique(&s.adj[side], s.adj[side][v]) {
                    // Contracting v in this graph adds nothing, so v simply
                    // disappears from both graphs.
                    check_dead |= s.touched(v);
                    check_captured |= s.touched(v);
                    s.fill(side, v);
                    dead |= bit(v);
                    break;
                }
            }
        }
        if s.connected(0) || s.connected(1) {
            break;
        }
        check_captured &= s.empty;
        while check_captured != 0 {
            let x = check_captured.trailing_zeros() as usize;
            check_captured &= check_captured - 1;
            for side in 0..2 {
                if let Some(y) = capture_partner(&s.adj[side], s.empty, x) {
                    check_dead |= s.touched(x) | s.touched(y);
                    check_captured |= s.near(x) | s.near(y);
                    s.fill(side, x);
                    s.fill(side, y);
                    captured |= bit(x) | bit(y);
                    check_dead &= s.empty;
                    continue 'fill;
                }
            }
        }
        break;
    }

    let filled = Position { size, mine: s.stones[0], theirs: s.stones[1] };
    let decided = if s.connected(0) || s.adj[0][FIRST] & s.adj[0][LAST] & s.empty != 0 {
        Some(true)
    } else if s.connected(1) {
        Some(false)
    } else {
        None
    };
    let moves = match decided {
        Some(_) => s.empty,
        None => undominated(&s.adj[1], undominated(&s.adj[0], s.empty)),
    };
    Analysis { filled, moves, decided, dead, captured }
}
