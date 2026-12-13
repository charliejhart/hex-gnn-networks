mod common;

use std::collections::BTreeSet;

use common::*;
use hex_selfplay::graph::append_shannon_graph;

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
