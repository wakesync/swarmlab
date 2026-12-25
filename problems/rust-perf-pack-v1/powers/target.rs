// Evaluate 13x^7 + 3x^6 + 11x^5 + 5x^4 + 23x^3 + 7x^2 + 17x + 1 mod 2^32 for every word.
pub fn solve(a: &[u32]) -> Vec<u32> {
    a.iter()
        .map(|&x| {
            [13u32, 3, 11, 5, 23, 7, 17, 1]
                .into_iter()
                .fold(0u32, |s, c| s.wrapping_mul(x).wrapping_add(c))
        })
        .collect()
}
