// Return one word: dot product modulo 2013265921 of two equal halves, discarding an odd final word.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let n = a.len() / 2;
    let s = a[..n]
        .iter()
        .zip(&a[n..])
        .fold(0u128, |s, (&x, &y)| s + x as u128 * y as u128);
    vec![(s % 2013265921) as u32]
}
