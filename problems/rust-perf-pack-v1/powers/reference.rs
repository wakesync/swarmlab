// Evaluate 13x^7 + 3x^6 + 11x^5 + 5x^4 + 23x^3 + 7x^2 + 17x + 1 mod 2^32 for every word.
pub fn solve(a: &[u32]) -> Vec<u32> {
    a.iter()
        .map(|&x| {
            let y = x.wrapping_mul(x);
            let z = y.wrapping_mul(y);
            let p = |a: u32, b: u32| x.wrapping_mul(a).wrapping_add(b);
            let lo = p(17, 1).wrapping_add(y.wrapping_mul(p(23, 7)));
            let hi = p(11, 5).wrapping_add(y.wrapping_mul(p(13, 3)));
            lo.wrapping_add(z.wrapping_mul(hi))
        })
        .collect()
}
