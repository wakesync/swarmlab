// Emit sum then difference (left minus right) modulo 2147483647 for each adjacent disjoint pair. Use all input bits. Ignore odd tail.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let p = 2147483647u32;
    let mut out = vec![0; a.len() / 2 * 2];
    for (c, o) in a.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
        // 2^31 is 1 modulo p: add the top bit to the rest, then map p and p + 1 to 0 and 1.
        let x = (c[0] & p) + (c[0] >> 31);
        let x = (x + ((x + 1) >> 31)) & p;
        let y = (c[1] & p) + (c[1] >> 31);
        let y = (y + ((y + 1) >> 31)) & p;
        let s = x + y;
        let d = x.wrapping_sub(y);
        o[0] = (s + ((s + 1) >> 31)) & p;
        o[1] = d.wrapping_sub(d >> 31) & p;
    }
    out
}
