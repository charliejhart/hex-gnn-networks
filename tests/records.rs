use hex_selfplay::records::Records;

#[test]
fn npy_header_is_valid() {
    let dir = std::env::temp_dir().join(format!("hex-selfplay-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut r = Records::new(2);
    r.push(&[0, 1, 2, 0], &[0.5, 0.0, 0.0, 0.5], 1.0);
    r.push(&[1, 1, 2, 0], &[0.0, 0.0, 0.0, 1.0], -1.0);
    r.write(&dir, "t").unwrap();
    for (name, shape, data_len) in [("boards", "(2, 4)", 8), ("policies", "(2, 4)", 32), ("values", "(2,)", 8)] {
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
