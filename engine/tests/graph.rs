mod common;

use std::collections::BTreeSet;

use common::*;
use hex_selfplay::board::{bit, BitIter};
use hex_selfplay::graph::{append_shannon_graph, shannon_adjacency, DualGraph, FIRST, LAST, MY_EDGE, THEIR_EDGE};

/// A direct port of hexgnn.board.shannon_graph: edges as (low, high) node pairs.
fn reference(size: usize, cells: &[u8]) -> (usize, BTreeSet<(i64, i64)>) {
    let empty: Vec<usize> = (0..cells.len()).filter(|&i| cells[i] == 0).collect();
    let node_of = |c: usize| empty.iter().position(|&e| e == c).unwrap() as i64;
    let (left, right) = (empty.len() as i64, empty.len() as i64 + 1);
    let mut edges = BTreeSet::new();
    let mut add = |a: i64, b: i64| {
        edges.insert((a.min(b), a.max(b)));
    };
    for &c in &empty {
        for n in naive_neighbours(size, c) {
            if cells[n] == 0 && n > c {
                add(node_of(c), node_of(n));
            }
        }
        if c % size == 0 {
            add(node_of(c), left);
        }
        if c % size == size - 1 {
            add(node_of(c), right);
        }
    }
    let mut seen = vec![false; cells.len()];
    for start in 0..cells.len() {
        if cells[start] != 1 || seen[start] {
            continue;
        }
        let mut group = vec![start];
        seen[start] = true;
        let mut i = 0;
        while i < group.len() {
            for n in naive_neighbours(size, group[i]) {
                if cells[n] == 1 && !seen[n] {
                    seen[n] = true;
                    group.push(n);
                }
            }
            i += 1;
        }
        let mut around = BTreeSet::new();
        for &s in &group {
            for n in naive_neighbours(size, s) {
                if cells[n] == 0 {
                    around.insert(node_of(n));
                }
            }
            if s % size == 0 {
                around.insert(left);
            }
            if s % size == size - 1 {
                around.insert(right);
            }
        }
        let around: Vec<i64> = around.into_iter().collect();
        for a in 0..around.len() {
            for b in a + 1..around.len() {
                add(around[a], around[b]);
            }
        }
    }
    (empty.len() + 2, edges)
}

#[test]
fn shannon_graph_matches_the_reference() {
    for size in [1, 2, 3, 5, 7, 9, 11] {
        for board in random_boards(size, 30, size as u64) {
            let pos = board.position();
            let (want_nodes, want_edges) = reference(size, &cells_of(&pos));
            let (mut src, mut dst) = (Vec::new(), Vec::new());
            let offset = 5;
            let nodes = append_shannon_graph(&pos, offset, &mut src, &mut dst);
            assert_eq!(nodes, want_nodes);
            let directed: BTreeSet<(i64, i64)> =
                src.iter().zip(&dst).map(|(&s, &d)| (s - offset, d - offset)).collect();
            assert_eq!(directed.len(), src.len(), "no duplicate edges");
            let both: BTreeSet<(i64, i64)> = want_edges.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect();
            assert_eq!(directed, both, "size {size}");
        }
    }
}

/// Each half of the dual graph, with its group nodes contracted, is that
/// player's Shannon graph, apart from edges between two cells next to the
/// same edge node.
#[test]
fn dual_graph_halves_are_the_two_shannon_graphs() {
    for size in [1, 2, 4, 7, 11] {
        for board in random_boards(size, 20, 40 + size as u64) {
            let pos = board.position();
            let g = pos.geometry();
            let empty = pos.empty();
            let k = empty.count_ones() as usize;
            let mut dual = DualGraph::default();
            let offset = 3;
            let nodes = dual.append(&pos, offset);
            assert_eq!(nodes, dual.kinds.len());
            assert_eq!(&dual.kinds[k..k + 4], &[MY_EDGE, MY_EDGE, THEIR_EDGE, THEIR_EDGE]);
            assert!(dual.kinds[..k].iter().all(|&kind| kind == 0));

            let mut cell_of = vec![usize::MAX; nodes];
            for (j, c) in BitIter(empty).enumerate() {
                cell_of[j] = c;
            }
            let halves = [
                (0u8, shannon_adjacency(g, pos.mine, empty, g.col_first, g.col_last), k),
                (1u8, shannon_adjacency(g, pos.theirs, empty, g.row_first, g.row_last), k + 2),
            ];
            for (t, adj, first_edge) in halves {
                // Neighbours of each node in this half, as node sets.
                let mut nbrs = vec![BTreeSet::new(); nodes];
                for i in 0..dual.src.len() {
                    if dual.types[i] == t {
                        let (a, b) = ((dual.src[i] - offset) as usize, (dual.dst[i] - offset) as usize);
                        assert!(nbrs[a].insert(b), "duplicate edge");
                    }
                }
                for (a, set) in nbrs.iter().enumerate() {
                    assert!(set.iter().all(|&b| nbrs[b].contains(&a)), "edge stored in one direction only");
                }
                let bit_of = |n: usize| {
                    if n < k {
                        Some(cell_of[n])
                    } else if n == first_edge {
                        Some(FIRST)
                    } else if n == first_edge + 1 {
                        Some(LAST)
                    } else {
                        None
                    }
                };
                for (n, set) in nbrs.iter().enumerate().take(k) {
                    let c = cell_of[n];
                    // Neighbours directly, or through a group node.
                    let mut want = 0u128;
                    for &m in set {
                        match bit_of(m) {
                            Some(b) => want |= bit(b),
                            None => {
                                for &o in &nbrs[m] {
                                    if o != n {
                                        want |= bit(bit_of(o).expect("groups join only cells"));
                                    }
                                }
                            }
                        }
                    }
                    // Merging an edge-touching group into the edge node drops
                    // edges between two neighbours of that edge. Such edges
                    // never shorten a path between the edges, so ignore them.
                    let normal = |row: u128| {
                        let mut r = row;
                        for e in [FIRST, LAST] {
                            if row & bit(e) != 0 {
                                r &= !adj[e] | bit(FIRST) | bit(LAST);
                            }
                        }
                        r
                    };
                    assert_eq!(normal(want), normal(adj[c]), "size {size}, type {t}, cell {c}");
                }
            }
        }
    }
}
