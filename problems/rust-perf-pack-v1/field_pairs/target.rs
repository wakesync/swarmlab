// Emit sum then difference (left minus right) modulo 2147483647 for each adjacent disjoint pair. Use all input bits. Ignore odd tail.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let p = 2147483647u64;
    let mut out = vec![0; a.len() / 2 * 2];
    for (c, o) in a.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
        let x = c[0] as u64;
        let y = c[1] as u64;
        o[0] = ((x + y) % p) as u32;
        o[1] = ((x + 3 * p - y) % p) as u32;
    }
    out
}
