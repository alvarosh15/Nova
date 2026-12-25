//! Standard PDF security handler, ISO 32000-1 §7.6 and ISO 32000-2 §7.6.4.
//! This is a document reader API. The caller selects the crypt filters and
//! excludes encryption dictionaries, unencrypted metadata and cross references.
mod cipher;
mod hash;
use crate::{NovaResult, invalid, limit};
use cipher::{Aes, decrypt_padded, rc4};
use hash::{md5, sha256, sha384, sha512};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CryptMethod {
    None,
    V2Rc4,
    AesV2,
    AesV3,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncryptParams {
    pub v: i32,
    pub r: i32,
    pub length_bits: u32,
    pub p: i32,
    pub o: Vec<u8>,
    pub u: Vec<u8>,
    pub oe: Option<Vec<u8>>,
    pub ue: Option<Vec<u8>>,
    pub perms: Option<Vec<u8>>,
    pub id0: Vec<u8>,
    pub encrypt_metadata: bool,
    pub stream_method: CryptMethod,
    pub string_method: CryptMethod,
}

pub struct SecurityHandler {
    key: Vec<u8>,
    stream: CryptMethod,
    string: CryptMethod,
}

impl std::fmt::Debug for SecurityHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecurityHandler")
            .field("stream", &self.stream)
            .field("string", &self.string)
            .finish_non_exhaustive()
    }
}

fn copy_bytes(bytes: &[u8]) -> NovaResult<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len()).map_err(|_| limit())?;
    out.extend_from_slice(bytes);
    Ok(out)
}

fn equal(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |diff, (x, y)| diff | (x ^ y)) == 0
}

impl SecurityHandler {
    /// Supply the password as PDF password bytes (legacy encoding for R2–4,
    /// prepared UTF-8 for R5–6). Truncation is applied after encoding.
    pub fn authenticate(p: &EncryptParams, password: &[u8]) -> NovaResult<Self> {
        let valid_length = match (p.v, p.r) {
            (1, 2) => p.length_bits == 40,
            (2, 3) | (4, 4) => {
                (40..=128).contains(&p.length_bits) && p.length_bits.is_multiple_of(8)
            }
            (5, 5 | 6) => p.length_bits == 256,
            _ => false,
        };
        if !valid_length {
            return Err(invalid("unsupported PDF encryption revision or key length"));
        }
        for method in [p.stream_method, p.string_method] {
            let valid = match method {
                CryptMethod::None => true,
                CryptMethod::V2Rc4 => p.v <= 4,
                CryptMethod::AesV2 => p.v == 4 && p.length_bits == 128,
                CryptMethod::AesV3 => p.v == 5,
            };
            if !valid {
                return Err(invalid("inconsistent PDF crypt filter"));
            }
        }
        let key = if p.r <= 4 {
            legacy_key(p, password)?
        } else {
            modern_key(p, password)?
        };
        Ok(Self {
            key,
            stream: p.stream_method,
            string: p.string_method,
        })
    }

    pub fn decrypt_string(&self, obj_num: u32, gen_num: u16, data: &[u8]) -> NovaResult<Vec<u8>> {
        self.decrypt(self.string, obj_num, gen_num, data)
    }
    pub fn decrypt_stream(&self, obj_num: u32, gen_num: u16, data: &[u8]) -> NovaResult<Vec<u8>> {
        // Some producers serialize an empty AES stream as the IV alone,
        // omitting the padding block. This exception is stream-only. Any
        // ciphertext must still pass the full length and padding checks.
        if matches!(self.stream, CryptMethod::AesV2 | CryptMethod::AesV3) && data.len() == 16 {
            return Ok(Vec::new());
        }
        self.decrypt(self.stream, obj_num, gen_num, data)
    }
    fn decrypt(
        &self,
        method: CryptMethod,
        obj: u32,
        generation: u16,
        data: &[u8],
    ) -> NovaResult<Vec<u8>> {
        match method {
            CryptMethod::None => copy_bytes(data),
            CryptMethod::AesV3 => decrypt_padded(&self.key, data),
            CryptMethod::AesV2 | CryptMethod::V2Rc4 => {
                let aes = method == CryptMethod::AesV2;
                let digest = object_key(&self.key, obj, generation, aes);
                let key = &digest[..(self.key.len() + 5).min(16)];
                if aes {
                    decrypt_padded(key, data)
                } else {
                    let mut out = copy_bytes(data)?;
                    rc4(key, &mut out);
                    Ok(out)
                }
            }
        }
    }
}

// ISO 32000-1 Algorithm 1. Only the low three object-number bytes enter MD5.
fn object_key(key: &[u8], obj: u32, generation: u16, aes: bool) -> [u8; 16] {
    md5(&[
        key,
        &obj.to_le_bytes()[..3],
        &generation.to_le_bytes(),
        if aes { b"sAlT" } else { b"" },
    ])
}

const PAD: [u8; 32] = [
    0x28, 0xbf, 0x4e, 0x5e, 0x4e, 0x75, 0x8a, 0x41, 0x64, 0x00, 0x4e, 0x56, 0xff, 0xfa, 0x01, 0x08,
    0x2e, 0x2e, 0x00, 0xb6, 0xd0, 0x68, 0x3e, 0x80, 0x2f, 0x0c, 0xa9, 0xfe, 0x64, 0x53, 0x69, 0x7a,
];

fn pad(password: &[u8]) -> [u8; 32] {
    let n = password.len().min(32);
    let mut bytes = [0; 32];
    bytes[..n].copy_from_slice(&password[..n]);
    bytes[n..].copy_from_slice(&PAD[..32 - n]);
    bytes
}

// Algorithms 3–7. RC4 is XOR with the generated stream, so the same
// 20 keys undo the owner entry and generate the user check string.
fn legacy_rc4(key: &[u8], r: i32, data: &mut [u8]) {
    if r == 2 {
        rc4(key, data);
        return;
    }
    let mut round = [0; 16];
    for i in 0..20 {
        for (v, k) in round.iter_mut().zip(key) {
            *v = k ^ i;
        }
        rc4(&round[..key.len()], data);
    }
}

fn owner_key(password: &[u8], r: i32) -> [u8; 16] {
    let mut key = md5(&[&pad(password)]);
    if r >= 3 {
        for _ in 0..50 {
            key = md5(&[&key]);
        }
    }
    key
}

fn legacy_file_key(p: &EncryptParams, padded: &[u8], n: usize) -> [u8; 16] {
    let metadata: &[u8] = if p.r >= 4 && !p.encrypt_metadata {
        &[255; 4]
    } else {
        &[]
    };
    let mut digest = md5(&[padded, &p.o, &p.p.to_le_bytes(), &p.id0, metadata]);
    if p.r >= 3 {
        for _ in 0..50 {
            digest = md5(&[&digest[..n]]);
        }
    }
    digest
}

fn user_check(p: &EncryptParams, key: &[u8]) -> [u8; 32] {
    let mut check = PAD;
    if p.r >= 3 {
        check[..16].copy_from_slice(&md5(&[&PAD, &p.id0]));
    }
    legacy_rc4(key, p.r, &mut check);
    check
}

fn legacy_key(p: &EncryptParams, password: &[u8]) -> NovaResult<Vec<u8>> {
    if p.o.len() != 32 || p.u.len() != 32 {
        return Err(invalid("bad standard PDF password entries"));
    }
    let n = (p.length_bits / 8) as usize;
    let check_len = if p.r == 2 { 32 } else { 16 };
    let mut candidate = pad(password);
    for owner in [false, true] {
        if owner {
            candidate.copy_from_slice(&p.o);
            legacy_rc4(&owner_key(password, p.r)[..n], p.r, &mut candidate);
        }
        let digest = legacy_file_key(p, &candidate, n);
        let key = &digest[..n];
        if equal(&user_check(p, key)[..check_len], &p.u[..check_len]) {
            return Ok(key.to_vec());
        }
    }
    Err(invalid("invalid PDF password"))
}

// ISO 32000-2 Algorithms 2.A and 2.B. The caller has already checked
// the record sizes. Every round has <= 64 * (127 + 64 + 48) bytes.
fn salted_hash(r: i32, password: &[u8], salt: &[u8], user: &[u8]) -> NovaResult<[u8; 32]> {
    let password = &password[..password.len().min(127)];
    let mut buffer = Vec::with_capacity(64 * (password.len() + 64 + user.len()));
    buffer.extend_from_slice(password);
    buffer.extend_from_slice(salt);
    buffer.extend_from_slice(user);
    let initial = sha256(&buffer);
    if r == 5 {
        return Ok(initial);
    }
    let mut key = Vec::with_capacity(64);
    key.extend(initial);
    // The last ciphertext byte is <=255, hence at most 287 rounds.
    for round in 1..=287 {
        buffer.clear();
        for _ in 0..64 {
            buffer.extend_from_slice(password);
            buffer.extend_from_slice(&key);
            buffer.extend_from_slice(user);
        }
        let iv = std::array::from_fn(|i| key[i + 16]);
        Aes::new(&key[..16])?.cbc(&mut buffer, iv, true)?;
        // 256 ≡ 1 (mod 3), so summing the first 16 bytes suffices.
        let selector = buffer[..16].iter().map(|&b| usize::from(b)).sum::<usize>() % 3;
        key.clear();
        match selector {
            0 => key.extend(sha256(&buffer)),
            1 => key.extend(sha384(&buffer)),
            _ => key.extend(sha512(&buffer)),
        }
        if round >= 64 && usize::from(buffer[buffer.len() - 1]) + 32 <= round {
            return Ok(std::array::from_fn(|i| key[i]));
        }
    }
    Err(invalid("invalid PDF password hash round count"))
}

fn modern_key(p: &EncryptParams, password: &[u8]) -> NovaResult<Vec<u8>> {
    if p.o.len() < 48
        || p.u.len() < 48
        || p.oe.as_ref().map(Vec::len) != Some(32)
        || p.ue.as_ref().map(Vec::len) != Some(32)
    {
        return Err(invalid("bad AES-256 PDF password entries"));
    }
    let u48 = &p.u[..48];
    let o48 = &p.o[..48];
    let perms: Option<[u8; 16]> = match p.perms.as_deref() {
        Some(b) if b.len() >= 16 => Some(b[..16].try_into().unwrap()),
        Some(_) => return Err(invalid("bad PDF Perms length")),
        None if p.r == 5 => None,
        None => return Err(invalid("bad PDF Perms length")),
    };
    for (record, encrypted, user) in [(o48, &p.oe, u48), (u48, &p.ue, &[][..])] {
        let hash = salted_hash(p.r, password, &record[32..40], user)?;
        if !equal(&hash, &record[..32]) {
            continue;
        }
        let kek = salted_hash(p.r, password, &record[40..48], user)?;
        let mut key = encrypted
            .clone()
            .ok_or_else(|| invalid("missing encrypted PDF key"))?;
        Aes::new(&kek)?.cbc(&mut key, [0; 16], false)?;
        if let Some(mut plain) = perms {
            Aes::new(&key)?.decrypt(&mut plain);
            let metadata = if p.encrypt_metadata { b'T' } else { b'F' };
            if plain[..4] != p.p.to_le_bytes()
                || plain[4..8] != [255; 4]
                || plain[8] != metadata
                || &plain[9..12] != b"adb"
            {
                return Err(invalid("inconsistent PDF permissions"));
            }
        }
        return Ok(key);
    }
    Err(invalid("invalid PDF password"))
}

#[cfg(test)]
mod tests;
