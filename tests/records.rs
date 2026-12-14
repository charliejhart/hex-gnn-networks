use hex_selfplay::board::{bit, Position};
use hex_selfplay::records::Records;

#[test]
fn npy_header_is_valid() {
    let dir = std::env::temp_dir().join(format!("hex-selfplay-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut r = Records::new(2, true);
    let p = Position { size: 2, mine: bit(1), theirs: bit(2) };
    r.push(&p, &[0.5, 0.0, 0.0, 0.5], bit(0) | bit(3), 1.0);
    let p = Position { size: 2, mine: bit(0) | bit(1), theirs: bit(2) };
    r.push(&p, &[0.0, 0.0, 0.0, 1.0], bit(3), -1.0);
    assert_eq!(r.boards, [0, 1, 2, 0, 1, 1, 2, 0]);
    assert_eq!(r.moves, [1, 0, 0, 1, 0, 0, 0, 1]);
    r.write(&dir, "t").unwrap();
    let g = r.graphs.as_ref().unwrap();
    let (nodes, edges) = (g.nodes.len() / 2, g.edges.len() / 3);
    let files = [
        ("boards", "(2, 4)".to_string(), 8),
        ("policies", "(2, 4)".to_string(), 32),
        ("moves", "(2, 4)".to_string(), 8),
        ("values", "(2,)".to_string(), 8),
        ("graph_nodes", format!("({nodes}, 2)"), nodes * 2),
        ("graph_edges", format!("({edges}, 3)"), edges * 6),
        ("graph_counts", "(2, 2)".to_string(), 16),
    ];
    for (name, shape, data_len) in files {
        let bytes = std::fs::read(dir.join(format!("t.{name}.npy"))).unwrap();
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + len) % 64, 0);
        let header = std::str::from_utf8(&bytes[10..10 + len]).unwrap();
        assert!(header.contains(&format!("'shape': {shape}")), "{header}");
        assert!(header.ends_with('\n'));
        assert_eq!(bytes.len() - 10 - len, data_len);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
