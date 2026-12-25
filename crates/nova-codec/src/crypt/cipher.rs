//! RC4 and AES (FIPS 197 §5). Only the PDF security handler uses these
//! primitives. CBC for the password algorithms operates without padding.
use crate::{NovaResult, invalid};

pub(super) fn rc4(key: &[u8], data: &mut [u8]) {
    let mut s: [u8; 256] = std::array::from_fn(|i| i as u8);
    let mut j = 0u8;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, j as usize);
    }
    j = 0;
    let mut i = 0u8;
    for byte in data {
        i = i.wrapping_add(1);
        j = j.wrapping_add(s[i as usize]);
        s.swap(i as usize, j as usize);
        *byte ^= s[s[i as usize].wrapping_add(s[j as usize]) as usize];
    }
}

const fn xtime(x: u8) -> u8 {
    (x << 1) ^ (0x1b & 0u8.wrapping_sub(x >> 7))
}
const fn product(mut x: u8, mut y: u8) -> u8 {
    let mut z = 0;
    while y != 0 {
        if y & 1 != 0 {
            z ^= x;
        }
        x = xtime(x);
        y >>= 1;
    }
    z
}

// Derive the AES substitution and inverse from the field inverse x^254
// and the affine transformation of FIPS 197 §5.1.1 at compile time.
const fn substitutions() -> ([u8; 256], [u8; 256]) {
    let mut forward = [0; 256];
    let mut inverse = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut x = i as u8;
        let mut inv = 1;
        let mut bit = 0;
        while bit < 7 {
            x = product(x, x);
            inv = product(inv, x);
            bit += 1;
        }
        let s = inv
            ^ inv.rotate_left(1)
            ^ inv.rotate_left(2)
            ^ inv.rotate_left(3)
            ^ inv.rotate_left(4)
            ^ 0x63;
        forward[i] = s;
        inverse[s as usize] = i as u8;
        i += 1;
    }
    (forward, inverse)
}
const BOXES: ([u8; 256], [u8; 256]) = substitutions();

type Block = [u8; 16];

fn xor(block: &mut Block, key: &Block) {
    for (x, k) in block.iter_mut().zip(key) {
        *x ^= *k;
    }
}

fn substitute_shift(block: &mut Block, inverse: bool) {
    let table = if inverse { &BOXES.1 } else { &BOXES.0 };
    let old = *block;
    for (i, x) in block.iter_mut().enumerate() {
        let offset = if inverse {
            16 - 4 * (i % 4)
        } else {
            4 * (i % 4)
        };
        *x = table[old[(i + offset) % 16] as usize];
    }
}

fn mix(block: &mut Block, inverse: bool) {
    for column in block.chunks_exact_mut(4) {
        if inverse {
            // M^-1 = M * M². M² mixes opposite row pairs only.
            let a = xtime(xtime(column[0] ^ column[2]));
            let b = xtime(xtime(column[1] ^ column[3]));
            column[0] ^= a;
            column[2] ^= a;
            column[1] ^= b;
            column[3] ^= b;
        }
        let sum = column[0] ^ column[1] ^ column[2] ^ column[3];
        let first = column[0];
        for i in 0..3 {
            column[i] ^= sum ^ xtime(column[i] ^ column[i + 1]);
        }
        column[3] ^= sum ^ xtime(column[3] ^ first);
    }
}

pub(super) struct Aes {
    keys: [Block; 15],
    rounds: usize,
}

impl Aes {
    pub(super) fn new(key: &[u8]) -> NovaResult<Self> {
        let rounds = match key.len() {
            16 => 10,
            32 => 14,
            _ => return Err(invalid("invalid PDF AES key size")),
        };
        let mut keys = [[0; 16]; 15];
        let schedule = keys.as_flattened_mut();
        schedule[..key.len()].copy_from_slice(key);
        let mut rc = 1;
        for i in (key.len()..16 * (rounds + 1)).step_by(4) {
            let mut word: [u8; 4] = std::array::from_fn(|j| schedule[i - 4 + j]);
            if i % key.len() == 0 {
                word.rotate_left(1);
                word = word.map(|x| BOXES.0[x as usize]);
                word[0] ^= rc;
                rc = xtime(rc);
            } else if key.len() == 32 && i % 32 == 16 {
                word = word.map(|x| BOXES.0[x as usize]);
            }
            for j in 0..4 {
                schedule[i + j] = schedule[i - key.len() + j] ^ word[j];
            }
        }
        Ok(Self { keys, rounds })
    }

    pub(super) fn encrypt(&self, block: &mut Block) {
        xor(block, &self.keys[0]);
        for round in 1..=self.rounds {
            substitute_shift(block, false);
            if round != self.rounds {
                mix(block, false);
            }
            xor(block, &self.keys[round]);
        }
    }

    pub(super) fn decrypt(&self, block: &mut Block) {
        xor(block, &self.keys[self.rounds]);
        for round in (0..self.rounds).rev() {
            substitute_shift(block, true);
            xor(block, &self.keys[round]);
            if round != 0 {
                mix(block, true);
            }
        }
    }

    pub(super) fn cbc(&self, data: &mut [u8], mut iv: Block, encrypt: bool) -> NovaResult<()> {
        let (blocks, tail) = data.as_chunks_mut::<16>();
        if !tail.is_empty() {
            return Err(invalid("misaligned PDF AES ciphertext"));
        }
        for block in blocks {
            if encrypt {
                xor(block, &iv);
                self.encrypt(block);
                iv = *block;
            } else {
                let previous = *block;
                self.decrypt(block);
                xor(block, &iv);
                iv = previous;
            }
        }
        Ok(())
    }
}

pub(super) fn decrypt_padded(key: &[u8], data: &[u8]) -> NovaResult<Vec<u8>> {
    let (iv, ciphertext) = data
        .split_first_chunk::<16>()
        .ok_or_else(|| invalid("missing PDF AES IV"))?;
    if ciphertext.is_empty() || ciphertext.len() % 16 != 0 {
        return Err(invalid("invalid PDF AES length"));
    }
    let mut out = super::copy_bytes(ciphertext)?;
    Aes::new(key)?.cbc(&mut out, *iv, false)?;
    let pad = out[out.len() - 1];
    let mut bad = !(1..=16).contains(&pad);
    for (i, &byte) in out.iter().rev().take(16).enumerate() {
        bad |= (i < pad as usize) & (byte != pad);
    }
    if bad {
        return Err(invalid("invalid PDF AES padding"));
    }
    out.truncate(out.len() - pad as usize);
    Ok(out)
}
