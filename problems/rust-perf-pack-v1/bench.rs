// Trusted Witness driver. Candidate is a separate no_std library, not a module.
use std::hint::black_box;
use std::time::Instant;

type Kernel = fn(&[u32]) -> Vec<u32>;

fn words(mut seed: u32, n: usize) -> Vec<u32> {
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        })
        .collect()
}

fn check(a: &[u32]) -> bool {
    candidate::solve(a) == baseline::solve(a)
}

// Explicit SipHash-2-4 for reproducible, domain-separated streams without Cargo.
// The replay seed is only 32 bits; derivation does not add entropy.
#[allow(deprecated)]
fn stream(seed: u32, domain: &str, rep: usize, half: usize, item: usize, retry: u32) -> u32 {
    use std::hash::{Hash, Hasher, SipHasher};
    let mut h = SipHasher::new_with_keys(seed.into(), 0x727573745f763100);
    (domain, rep, half, item, retry).hash(&mut h);
    h.finish() as u32
}

fn measure(kernel: Kernel, inputs: &[Vec<u32>], expected: &[Vec<u32>]) -> Option<u128> {
    let mut elapsed = 0;
    for (a, answer) in inputs.iter().zip(expected) {
        let start = Instant::now();
        let output = black_box(black_box(kernel)(black_box(a)));
        elapsed += start.elapsed().as_nanos();
        if output.as_slice() != answer.as_slice() {
            return None;
        }
    }
    Some(elapsed)
}

fn main() {
    let reps: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let seed: u32 = std::env::args().nth(2).unwrap().parse().unwrap();
    if !check(&[]) || !check(&[1, 7, 0, 9, 1]) {
        println!("public");
        return;
    }
    for n in [
        1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 95, 96, 97, 127, 128, 129, 255, 256,
        257, 1024,
    ] {
        for a in [
            vec![0; n],
            vec![u32::MAX; n],
            words(0xa347124b, n),
            (0..n as u32).collect(),
            (0..n as u32).rev().collect(),
            (0..n)
                .map(|i| [0, 1, 1, u32::MAX, 1 << 31, 0xffff0000, 16][i % 7])
                .collect(),
        ] {
            if !check(&a) {
                println!("hidden");
                return;
            }
        }
    }
    // Straddle chunk, field, bit width, framing, sort and index boundaries.
    let edges = [
        0,
        1,
        2,
        3,
        4,
        7,
        8,
        15,
        16,
        17,
        30,
        31,
        32,
        33,
        63,
        64,
        95,
        96,
        97,
        127,
        128,
        129,
        254,
        255,
        256,
        257,
        2046,
        2047,
        2048,
        4095,
        4096,
        4097,
        16383,
        16384,
        16385,
        65534,
        65535,
        65536,
        (1 << 21) - 1,
        1 << 21,
        (1 << 28) - 1,
        1 << 28,
        2013265920,
        2013265921,
        2013265922,
        2147483646,
        2147483647,
        2147483648,
        2147483649,
        4026531842,
        u32::MAX - 1,
        u32::MAX,
    ];
    for i in 0..edges.len() {
        let mut v = edges;
        v.rotate_left(i);
        if !check(&v) {
            println!("hidden");
            return;
        }
    }
    // Test both sides of the history cutoff with the same low half but
    // different high halves. Also exercise full and truncated records.
    for gap in [15, 16, 95, 96, 97, 127, 128, 129] {
        let mut marker: Vec<u32> = (0..=gap).collect();
        marker[0] = 65551;
        if gap > 15 {
            marker[15] = 999;
        }
        marker[gap as usize] = 15;
        if !check(&marker) {
            println!("hidden");
            return;
        }
    }
    let field = [
        0,
        1,
        2013265920,
        2013265921,
        2013265922,
        2147483646,
        2147483647,
        2147483648,
        u32::MAX,
    ];
    let pairs: Vec<_> = field
        .iter()
        .flat_map(|&x| field.iter().flat_map(move |&y| [x, y]))
        .collect();
    if !check(&pairs) {
        println!("hidden");
        return;
    }
    let mut used = std::collections::BTreeSet::from([0, 0xa347124b]);
    for n in [4095, 4096, 4097, 65535] {
        let state = stream(seed, "check", 0, 0, n, 0).max(1);
        used.insert(state);
        let mut repeated: Vec<_> = edges.iter().copied().cycle().take(n).collect();
        repeated[n - 1] = u32::MAX;
        if !check(&words(state, n)) || !check(&repeated) || !check(&vec![u32::MAX; n]) {
            println!("hidden");
            return;
        }
    }
    // Exact multiples (including a rounded-down reciprocal), long interior
    // runs, a terminated frame, full-width counters and occupied zero XORs.
    let mut long = vec![1; 65535];
    long[0] = 0;
    long[65534] = 0;
    for a in [
        vec![49, 49, 98],
        vec![49, 3288334287],
        vec![u32::MAX - 1, u32::MAX - 1],
        vec![1, 1, 2013265920, 1],
        long,
        vec![2013265920, 1, 2013265921, 4026531842],
        vec![2147483646, 1, 2147483647, 0],
        vec![
            15,
            u32::MAX,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            0,
            2,
            1,
        ],
        (0..65535).rev().collect(),
        (0..16384).flat_map(|x| [x, x]).collect(),
        (0..65535).map(|i| (i % 2) << 31 | (i % 4)).collect(),
    ] {
        if !check(&a) {
            println!("hidden");
            return;
        }
    }
    for d in [
        3u32,
        7,
        49,
        127,
        65537,
        2013265921,
        2147483647,
        4000000001,
        // For these large odd divisors, d-1 exposes a 63-bit reciprocal
        // rounded up far enough to yield 1 instead of 0.
        3200000005,
        3500000003,
        3750000005,
        4000000005,
        4175761505,
        4250000015,
        u32::MAX,
    ] {
        let multiple = u32::MAX / d * d;
        if !check(&[
            d,
            d - 1,
            d,
            multiple - 1,
            multiple,
            multiple.saturating_add(1),
        ]) {
            println!("hidden");
            return;
        }
    }
    // Floating-point reciprocal multiplication can round an exact quotient
    // down just before a power of two. Exercise neighbors on both sides of
    // each representable multiple, not only the largest multiple per divisor.
    for d in [
        3u32, 7, 49, 103, 107, 161, 187, 197, 237, 239, 249, 253, 65537,
    ] {
        let mut cases = vec![d];
        for k in 1..32 {
            let power = 1u32 << k;
            for q in [power - 1, power] {
                if let Some(m) = d.checked_mul(q) {
                    cases.extend([m - 1, m, m.saturating_add(1)]);
                }
            }
        }
        if !check(&cases) {
            println!("hidden");
            return;
        }
    }
    let a: Kernel = baseline::solve;
    let b: Kernel = candidate::solve;
    let mut times = Vec::with_capacity(4 * reps);
    for rep in 0..reps {
        for (half, (first, second)) in [(a, b), (b, a)].into_iter().enumerate() {
            // Reject truncated hash collisions: distinct xorshift states give
            // distinct first words. Only the two arms of this pair share data.
            let inputs: Vec<_> = (0..28)
                .map(|i| {
                    let state = (0..=u32::MAX)
                        .map(|retry| stream(seed, "timed", rep, half, i, retry))
                        .find(|&s| used.insert(s))
                        .unwrap();
                    words(state, 3072 + i)
                })
                .collect();
            let expected: Vec<Vec<u32>> = inputs.iter().map(|a| baseline::solve(a)).collect();
            let Some(t1) = measure(first, &inputs, &expected) else {
                println!("workload");
                return;
            };
            let Some(t2) = measure(second, &inputs, &expected) else {
                println!("workload");
                return;
            };
            times.extend([t1, t2]);
        }
    }
    for t in times {
        println!("{t}");
    }
}
