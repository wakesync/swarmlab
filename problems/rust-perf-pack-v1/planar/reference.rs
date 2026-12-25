// Deinterleave four channels: concatenate words at indices congruent to 0,1,2,3 modulo four, preserving channel order.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    for i in 0..4 {
        out.extend(a.iter().skip(i).step_by(4).copied());
    }
    out
}
