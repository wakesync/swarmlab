// Return all unsigned 32-bit keys in ascending order, retaining duplicates.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut keys = a.to_vec();
    keys.sort_unstable();
    keys
}
