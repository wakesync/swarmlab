// Emit sum then difference (left minus right) modulo 2147483647 for each adjacent disjoint pair. Use all input bits. Ignore odd tail.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let p = 2147483647;
    let mut out = vec![0; a.len() / 2 * 2];
    for (c, o) in a.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
        let x = c[0] % p;
        let y = c[1] % p;
        let s = x + y;
        let d = x + p - y;
        o[0] = s.min(s.wrapping_sub(p));
        o[1] = d.min(d.wrapping_sub(p));
    }
    out
}
