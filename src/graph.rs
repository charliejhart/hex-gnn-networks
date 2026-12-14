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
//!
//! [`DualGraph`] is a second input format: both players' graphs on one set of
//! nodes, with groups kept as nodes.

use crate::board::{bit, BitIter, Bits, Geometry, Position};

/// Bits used for a Shannon graph's two edge nodes. No cell of an 11x11 board
/// uses them.
pub const FIRST: usize = 126;
pub const LAST: usize = 127;

/// The Shannon graph for the player who owns `short` and connects the cells
/// in `first` to those in `last`, as one adjacency bitset per node. Rows are
/// indexed by cell, with the edge nodes at [`FIRST`] and [`LAST`]. The player's
/// groups are contracted (a group joins all the nodes around it) and every
/// other stone is deleted.
pub fn shannon_adjacency(g: &Geometry, short: Bits, empty: Bits, first: Bits, last: Bits) -> [Bits; 128] {
    let mut adj = [0 as Bits; 128];
    for c in BitIter(empty) {
        let mut row = g.neighbours(bit(c)) & empty;
        if first & bit(c) != 0 {
            row |= bit(FIRST);
            adj[FIRST] |= bit(c);
        }
        if last & bit(c) != 0 {
            row |= bit(LAST);
            adj[LAST] |= bit(c);
        }
        adj[c] |= row;
    }
    let mut rest = short;
    while rest != 0 {
        let group = g.flood(short, rest & rest.wrapping_neg());
        rest &= !group;
        let mut around = g.neighbours(group) & empty;
        if group & first != 0 {
            around |= bit(FIRST);
        }
        if group & last != 0 {
            around |= bit(LAST);
        }
        for v in BitIter(around) {
            adj[v] |= around & !bit(v);
        }
    }
    adj
}

/// Appends the graph's edges to `src` and `dst`, both directions of each, with
/// node numbers starting at `offset`. Returns the number of nodes.
pub fn append_shannon_graph(pos: &Position, offset: i64, src: &mut Vec<i64>, dst: &mut Vec<i64>) -> usize {
    let g = pos.geometry();
    let empty = pos.empty();
    let adj = shannon_adjacency(g, pos.mine, empty, g.col_first, g.col_last);

    let mut node = [0i64; 128];
    let mut n = 0;
    for c in BitIter(empty) {
        node[c] = n;
        n += 1;
    }
    node[FIRST] = n;
    node[LAST] = n + 1;

    for u in BitIter(empty | bit(FIRST) | bit(LAST)) {
        for v in BitIter(adj[u]) {
            src.push(offset + node[u]);
            dst.push(offset + node[v]);
        }
    }
    n as usize + 2
}

/// Node kinds in a [`DualGraph`].
pub const EMPTY_CELL: u8 = 0;
pub const MY_GROUP: u8 = 1;
pub const THEIR_GROUP: u8 = 2;
pub const MY_EDGE: u8 = 3;
pub const THEIR_EDGE: u8 = 4;

/// Edge types in a [`DualGraph`].
pub const MY_EDGES: u8 = 0;
pub const THEIR_EDGES: u8 = 1;

/// Both players' Shannon graphs on one set of nodes, with each group of stones
/// kept as a single node rather than replaced by a clique.
///
/// Nodes, in order:
/// - the empty cells, in increasing cell order
/// - four edge nodes: my first and last column, their first and last row
/// - one node per group of my stones, then one per group of theirs
///
/// A group that touches one of its owner's edges is merged into that edge
/// node. Compared with the clique form, this drops edges between two cells
/// next to the same edge, which never shorten a path between the edges. A
/// group with no empty cell next to it is left out.
///
/// Edges of type [`MY_EDGES`] form my Shannon graph: neighbouring empty cells,
/// and each empty cell to my groups and edges next to it. Edges of type
/// [`THEIR_EDGES`] form the opponent's graph in the same way. Every edge is
/// stored in both directions.
#[derive(Default)]
pub struct DualGraph {
    /// Node kind, one of the constants above.
    pub kinds: Vec<u8>,
    /// Stones in a group or merged into an edge node, up to 255; 0 for a cell.
    pub stones: Vec<u8>,
    pub src: Vec<i64>,
    pub dst: Vec<i64>,
    pub types: Vec<u8>,
}

impl DualGraph {
    pub fn clear(&mut self) {
        self.kinds.clear();
        self.stones.clear();
        self.src.clear();
        self.dst.clear();
        self.types.clear();
    }

    fn edge(&mut self, a: i64, b: i64, t: u8) {
        self.src.extend([a, b]);
        self.dst.extend([b, a]);
        self.types.extend([t, t]);
    }

    /// Appends the graph of `pos`, numbering its nodes from `offset`. Returns
    /// the number of nodes.
    pub fn append(&mut self, pos: &Position, offset: i64) -> usize {
        let g = pos.geometry();
        let empty = pos.empty();
        let base = self.kinds.len();
        let mut node = [0i64; 128];
        for (n, c) in BitIter(empty).enumerate() {
            node[c] = offset + n as i64;
            self.kinds.push(EMPTY_CELL);
            self.stones.push(0);
        }
        let cells = self.kinds.len() - base;
        let edges_at = offset + cells as i64;
        self.kinds.extend([MY_EDGE, MY_EDGE, THEIR_EDGE, THEIR_EDGE]);
        self.stones.extend([0; 4]);

        let sides = [
            (pos.mine, g.col_first, g.col_last, MY_GROUP, MY_EDGES, 0usize),
            (pos.theirs, g.row_first, g.row_last, THEIR_GROUP, THEIR_EDGES, 2usize),
        ];
        for (stones, first, last, kind, etype, edge_slot) in sides {
            let mut at_edge = [first & empty, last & empty];
            let mut rest = stones;
            while rest != 0 {
                let group = g.flood(stones, rest & rest.wrapping_neg());
                rest &= !group;
                let libs = g.neighbours(group) & empty;
                let size = group.count_ones().min(255) as u8;
                let touches = [group & first != 0, group & last != 0];
                if let Some(e) = (0..2).find(|&e| touches[e]) {
                    at_edge[e] |= libs;
                    let s = &mut self.stones[base + cells + edge_slot + e];
                    *s = s.saturating_add(size);
                } else if libs != 0 {
                    let id = offset + (self.kinds.len() - base) as i64;
                    self.kinds.push(kind);
                    self.stones.push(size);
                    for c in BitIter(libs) {
                        self.edge(node[c], id, etype);
                    }
                }
            }
            for (e, cells_at) in at_edge.iter().enumerate() {
                for c in BitIter(*cells_at) {
                    self.edge(node[c], edges_at + (edge_slot + e) as i64, etype);
                }
            }
            for c in BitIter(empty) {
                for d in BitIter(g.neighbours(bit(c)) & empty & !(bit(c) - 1)) {
                    self.edge(node[c], node[d], etype);
                }
            }
        }
        self.kinds.len() - base
    }
}
