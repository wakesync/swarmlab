// For each consecutive block of 12 words including any short tail, emit its total unsigned LEB128 byte length. Zero occupies one byte.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let c = a.chunks_exact(12);
    let r = c.remainder();
    let size = |b: &[u32]| -> u32 {
        b.iter()
            .map(|&x| (32 - (x | 1).leading_zeros()).div_ceil(7))
            .sum()
    };
    let mut out = Vec::with_capacity(a.len().div_ceil(12));
    out.extend(c.map(size));
    if !r.is_empty() {
        out.push(size(r));
    }
    out
}
