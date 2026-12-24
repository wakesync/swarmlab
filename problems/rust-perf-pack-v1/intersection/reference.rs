// Two equal bit vectors (ignore odd last word). Emit the sizes of their intersection, left only, right only and neither, in bits.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let n = a.len() / 2;
    let mut both = 0;
    let mut left = 0;
    let mut right = 0;
    for (&x, &y) in a[..n].iter().zip(&a[n..]) {
        both += (x & y).count_ones();
        left += x.count_ones();
        right += y.count_ones();
    }
    vec![
        both,
        left - both,
        right - both,
        n as u32 * 32 + both - left - right,
    ]
}
