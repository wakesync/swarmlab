// Two equal bit vectors (ignore odd last word). Emit the sizes of their intersection, left only, right only and neither, in bits.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let n = a.len() / 2;
    let mut counts = [0; 4];
    for (&x, &y) in a[..n].iter().zip(&a[n..]) {
        counts[0] += (x & y).count_ones();
        counts[1] += (x & !y).count_ones();
        counts[2] += (!x & y).count_ones();
        counts[3] += (!(x | y)).count_ones();
    }
    counts.to_vec()
}
