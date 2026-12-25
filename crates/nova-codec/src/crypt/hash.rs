//! RFC 1321 §3 and FIPS 180-4 §§4–6. Constants derived from the
//! absolute sines of 1..=64 and fractional square/cube roots of primes.
const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];
const SHA_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];
const SHA_IV: [u64; 16] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
    0xcbbb9d5dc1059ed8,
    0x629a292a367cd507,
    0x9159015a3070dd17,
    0x152fecd8f70e5939,
    0x67332667ffc00b31,
    0x8eb44a8768581511,
    0xdb0c2e0d64f98fa7,
    0x47b5481dbefa4fa4,
];

// Feed discontiguous fields without copying a potentially large document ID.
fn padded<const N: usize>(parts: &[&[u8]], trailer: &[u8], mut compress: impl FnMut(&[u8; N])) {
    let mut buffer = [0; N];
    let mut used = 0;
    for &mut_part in parts {
        let mut part = mut_part;
        while !part.is_empty() {
            let n = (N - used).min(part.len());
            buffer[used..used + n].copy_from_slice(&part[..n]);
            used += n;
            part = &part[n..];
            if used == N {
                compress(&buffer);
                used = 0;
            }
        }
    }
    buffer[used] = 128;
    buffer[used + 1..].fill(0);
    if used >= N - trailer.len() {
        compress(&buffer);
        buffer.fill(0);
    }
    buffer[N - trailer.len()..].copy_from_slice(trailer);
    compress(&buffer);
}

pub(super) fn md5(parts: &[&[u8]]) -> [u8; 16] {
    const ROT: [[u32; 4]; 4] = [
        [7, 12, 17, 22],
        [5, 9, 14, 20],
        [4, 11, 16, 23],
        [6, 10, 15, 21],
    ];
    let mut state = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
    let len = parts
        .iter()
        .fold(0u64, |sum, p| sum.wrapping_add(p.len() as u64));
    padded::<64>(parts, &len.wrapping_mul(8).to_le_bytes(), |bytes| {
        let words: [u32; 16] =
            std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|j| bytes[i * 4 + j])));
        let [mut a, mut b, mut c, mut d] = state;
        for (i, k) in MD5_K.into_iter().enumerate() {
            let (f, index) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let sum = a.wrapping_add(f).wrapping_add(k).wrapping_add(words[index]);
            let next = b.wrapping_add(sum.rotate_left(ROT[i / 16][i % 4]));
            [a, b, c, d] = [d, next, b, c];
        }
        for (x, w) in state.iter_mut().zip([a, b, c, d]) {
            *x = x.wrapping_add(w);
        }
    });
    std::array::from_fn(|i| state[i / 4].to_le_bytes()[i % 4])
}

// FIPS 180-4 §§6.2 and 6.4 share the compression recurrence. Only the
// word size, schedule length, constants and rotation distances differ.
macro_rules! compress_sha {
    ($word:ty,$rounds:expr,$state:ident,$bytes:ident,
     [$s0a:expr,$s0b:expr,$s0c:expr],[$s1a:expr,$s1b:expr,$s1c:expr],
     [$a0:expr,$a1:expr,$a2:expr],[$e0:expr,$e1:expr,$e2:expr]) => {{
        let mut w = [0 as $word; $rounds];
        for (i, t) in w[..16].iter_mut().enumerate() {
            *t =
                <$word>::from_be_bytes(std::array::from_fn(|j| $bytes[i * size_of::<$word>() + j]));
        }
        for i in 16..$rounds {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right($s0a) ^ x.rotate_right($s0b) ^ (x >> $s0c);
            let s1 = y.rotate_right($s1a) ^ y.rotate_right($s1b) ^ (y >> $s1c);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = $state;
        for (word, constant) in w.into_iter().zip(SHA_K) {
            let k = (constant >> (64 - <$word>::BITS)) as $word;
            let sum_e = e.rotate_right($e0) ^ e.rotate_right($e1) ^ e.rotate_right($e2);
            let sum_a = a.rotate_right($a0) ^ a.rotate_right($a1) ^ a.rotate_right($a2);
            let choose = (e & f) ^ (!e & g);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t = h
                .wrapping_add(sum_e)
                .wrapping_add(choose)
                .wrapping_add(k)
                .wrapping_add(word);
            let u = sum_a.wrapping_add(majority);
            [a, b, c, d, e, f, g, h] = [t.wrapping_add(u), a, b, c, d.wrapping_add(t), e, f, g];
        }
        for (x, v) in $state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *x = x.wrapping_add(v);
        }
    }};
}

pub(super) fn sha256(input: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = std::array::from_fn(|i| (SHA_IV[i] >> 32) as u32);
    padded::<64>(
        &[input],
        &(input.len() as u64).wrapping_mul(8).to_be_bytes(),
        |bytes| {
            compress_sha!(
                u32,
                64,
                state,
                bytes,
                [7, 18, 3],
                [17, 19, 10],
                [2, 13, 22],
                [6, 11, 25]
            );
        },
    );
    std::array::from_fn(|i| state[i / 4].to_be_bytes()[i % 4])
}

fn wide<const N: usize>(input: &[u8], offset: usize) -> [u8; N] {
    let mut state: [u64; 8] = std::array::from_fn(|i| SHA_IV[i + offset]);
    padded::<128>(
        &[input],
        &((input.len() as u128) * 8).to_be_bytes(),
        |bytes| {
            compress_sha!(
                u64,
                80,
                state,
                bytes,
                [1, 8, 7],
                [19, 61, 6],
                [28, 34, 39],
                [14, 18, 41]
            );
        },
    );
    std::array::from_fn(|i| state[i / 8].to_be_bytes()[i % 8])
}

pub(super) fn sha384(input: &[u8]) -> [u8; 48] {
    wide(input, 8)
}
pub(super) fn sha512(input: &[u8]) -> [u8; 64] {
    wide(input, 0)
}
