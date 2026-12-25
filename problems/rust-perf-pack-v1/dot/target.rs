// Return one word: dot product modulo 2013265921 of two equal halves, discarding an odd final word.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let n = a.len() / 2;
    let mut s = 0;
    for (&x, &y) in a[..n].iter().zip(&a[n..]) {
        s = (s + x as u64 * y as u64) % 2013265921;
    }
    vec![s as u32]
}
