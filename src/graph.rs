//! The Shannon graph of a position.
//!
//! The nodes are the empty cells, in increasing cell order, then two nodes for
//! the first and last columns: the edges the player to move must connect. Two
//! nodes are joined when the cells are neighbours, or when both touch the same
//! group of the mover's stones. The opponent's stones are deleted. This is the
//! graph `hexgnn.board.shannon_graph` builds.
//!
//! Adjacency is kept as one bitset per node. Cells use their own bit, and the
//! two edge nodes use bits 126 and 127, which no cell of an 11x11 board uses.

use crate::board::{bit, BitIter, Bits, Position};

const LEFT: usize = 126;
const RIGHT: usize = 127;

/// Appends the graph's edges to `src` and `dst`, both directions of each, with
/// node numbers starting at `offset`. Returns the number of nodes.
pub fn append_shannon_graph(pos: &Position, offset: i64, src: &mut Vec<i64>, dst: &mut Vec<i64>) -> usize {
    let g = pos.geometry();
    let empty = pos.empty();
    let mut adj = [0 as Bits; 128];

    for c in BitIter(empty) {
        let mut row = g.neighbours(bit(c)) & empty;
        if g.col_first & bit(c) != 0 {
            row |= bit(LEFT);
            adj[LEFT] |= bit(c);
        }
        if g.col_last & bit(c) != 0 {
            row |= bit(RIGHT);
            adj[RIGHT] |= bit(c);
        }
        adj[c] |= row;
    }

    // Each group of the mover's stones joins everything around it.
    let mut rest = pos.mine;
    while rest != 0 {
        let group = g.flood(pos.mine, rest & rest.wrapping_neg());
        rest &= !group;
        let mut around = g.neighbours(group) & empty;
        if group & g.col_first != 0 {
            around |= bit(LEFT);
        }
        if group & g.col_last != 0 {
            around |= bit(RIGHT);
        }
        for v in BitIter(around) {
            adj[v] |= around & !bit(v);
        }
    }

    let mut node = [0i64; 128];
    let mut n = 0;
    for c in BitIter(empty) {
        node[c] = n;
        n += 1;
    }
    node[LEFT] = n;
    node[RIGHT] = n + 1;

    for u in BitIter(empty | bit(LEFT) | bit(RIGHT)) {
        for v in BitIter(adj[u]) {
            src.push(offset + node[u]);
            dst.push(offset + node[v]);
        }
    }
    n as usize + 2
}
