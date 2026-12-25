use super::*;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn rfc1321_md5_and_nist_sha2() {
    assert_eq!(
        md5(&[b""]).to_vec(),
        hex("d41d8cd98f00b204e9800998ecf8427e")
    );
    assert_eq!(
        md5(&[b"a", b"bc"]).to_vec(),
        hex("900150983cd24fb0d6963f7d28e17f72")
    );
    let s = b"1234567890".repeat(8);
    assert_eq!(
        md5(&[&s[..63], &s[63..]]).to_vec(),
        hex("57edf4a22be3c955ac49da2e2107b67a")
    );
    assert_eq!(
        sha256(b"abc").to_vec(),
        hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    );
    assert_eq!(
        sha384(b"abc").to_vec(),
        hex(concat!(
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded163",
            "1a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        ))
    );
    assert_eq!(
        sha512(b"abc").to_vec(),
        hex(concat!(
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a",
            "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        ))
    );
    let multi = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    assert_eq!(
        sha256(multi).to_vec(),
        hex("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
    );
}

#[test]
fn rfc6229_rc4() {
    let mut stream = [0u8; 32];
    rc4(&[1, 2, 3, 4, 5], &mut stream);
    assert_eq!(
        stream.to_vec(),
        hex("b2396305f03dc027ccc3524a0a1118a86982944f18fc82d589c403a47a0d0919")
    );
}

#[test]
fn fips197_aes_and_nist_cbc() {
    let original: [u8; 16] = std::array::from_fn(|i| i as u8 * 17);
    for (n, result) in [
        (16, "69c4e0d86a7b0430d8cdb78070b4c55a"),
        (32, "8ea2b7ca516745bfeafc49904b496089"),
    ] {
        let aes = Aes::new(&(0..n).collect::<Vec<u8>>()).unwrap();
        let mut block = original;
        aes.encrypt(&mut block);
        assert_eq!(block.to_vec(), hex(result));
        aes.decrypt(&mut block);
        assert_eq!(block, original);
    }
    let aes = Aes::new(&hex("2b7e151628aed2a6abf7158809cf4f3c")).unwrap();
    let mut data = hex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51");
    let plain = data.clone();
    let iv = std::array::from_fn(|i| i as u8);
    aes.cbc(&mut data, iv, true).unwrap();
    assert_eq!(
        data,
        hex("7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b2")
    );
    aes.cbc(&mut data, iv, false).unwrap();
    assert_eq!(data, plain);
}

fn encrypt_aes(key: &[u8], plain: &[u8]) -> Vec<u8> {
    let iv = [0xa7; 16];
    let mut out = iv.to_vec();
    out.extend(plain);
    let n = 16 - plain.len() % 16;
    out.resize(out.len() + n, n as u8);
    Aes::new(key)
        .unwrap()
        .cbc(&mut out[16..], iv, true)
        .unwrap();
    out
}

fn params(v: i32, r: i32, method: CryptMethod) -> EncryptParams {
    EncryptParams {
        v,
        r,
        length_bits: match v {
            1 => 40,
            5 => 256,
            _ => 128,
        },
        p: -44,
        o: vec![],
        u: vec![],
        oe: None,
        ue: None,
        perms: None,
        id0: b"0123456789abcdef".to_vec(),
        encrypt_metadata: false,
        stream_method: method,
        string_method: method,
    }
}

fn legacy_fixture(mut p: EncryptParams, password: &[u8]) -> (EncryptParams, Vec<u8>) {
    let n = (p.length_bits / 8) as usize;
    let user = pad(password);
    p.o = user.to_vec();
    legacy_rc4(&owner_key(b"owner", p.r)[..n], p.r, &mut p.o);
    let key = legacy_file_key(&p, &user, n)[..n].to_vec();
    p.u = user_check(&p, &key).to_vec();
    if p.r != 2 {
        p.u[16..].fill(42);
    }
    (p, key)
}

#[test]
fn legacy_rc4_user_owner_and_generation() {
    for (v, r) in [(1, 2), (2, 3), (4, 4)] {
        let (p, key) = legacy_fixture(params(v, r, CryptMethod::V2Rc4), b"reader");
        let digest = md5(&[&key, &[0x56, 0x34, 0x12, 0x78, 0x9a]]);
        let mut bytes = b"round trip".to_vec();
        rc4(&digest[..(key.len() + 5).min(16)], &mut bytes);
        for password in [b"reader".as_slice(), b"owner"] {
            let handler = SecurityHandler::authenticate(&p, password).unwrap();
            assert_eq!(
                handler.decrypt_stream(0x123456, 0x9a78, &bytes).unwrap(),
                b"round trip"
            );
            assert_eq!(
                handler.decrypt_string(0x123456, 0x9a78, &bytes).unwrap(),
                b"round trip"
            );
        }
        assert!(SecurityHandler::authenticate(&p, b"wrong").is_err());
    }
}

#[test]
fn r4_aes_empty_password_and_mixed_filters() {
    let (mut p, key) = legacy_fixture(params(4, 4, CryptMethod::AesV2), b"");
    p.string_method = CryptMethod::None;
    let handler = SecurityHandler::authenticate(&p, b"").unwrap();
    let digest = md5(&[&key, b"\x02\x00\x00\x01\x00sAlT"]);
    for len in 0..=32 {
        let plain = vec![42; len];
        let bytes = encrypt_aes(&digest, &plain);
        assert_eq!(handler.decrypt_stream(2, 1, &bytes).unwrap(), plain);
        assert_eq!(handler.decrypt_string(2, 1, &bytes).unwrap(), bytes);
    }
    let mut bad = encrypt_aes(&digest, b"short");
    bad[15] ^= 1;
    assert!(handler.decrypt_stream(2, 1, &bad).is_err());
    assert_eq!(handler.decrypt_stream(2, 1, &[0; 16]).unwrap(), b"");
    for bytes in [&[][..], &[0; 15], &[0; 17], &[0; 31]] {
        assert!(handler.decrypt_stream(2, 1, bytes).is_err());
    }
    p.encrypt_metadata = true;
    assert!(SecurityHandler::authenticate(&p, b"").is_err());
}

fn record(r: i32, password: &[u8], user: &[u8], key: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    let salts = if user.is_empty() {
        b"0123456789abcdef"
    } else {
        b"fedcba9876543210"
    };
    let mut entry = salted_hash(r, password, &salts[..8], user)
        .unwrap()
        .to_vec();
    entry.extend(salts);
    let kek = salted_hash(r, password, &salts[8..], user).unwrap();
    let mut wrapped = key.to_vec();
    Aes::new(&kek)
        .unwrap()
        .cbc(&mut wrapped, [0; 16], true)
        .unwrap();
    (entry, Some(wrapped))
}

#[test]
fn aes256_passwords_permissions_and_roundtrip() {
    for (r, password) in [(5, b"reader".as_slice()), (6, b"")] {
        let mut p = params(5, r, CryptMethod::AesV3);
        let key: Vec<u8> = (1..=32).collect();
        (p.u, p.ue) = record(r, password, &[], &key);
        (p.o, p.oe) = record(r, "dueño".as_bytes(), &p.u, &key);
        let mut perms = [255; 16];
        perms[..4].copy_from_slice(&p.p.to_le_bytes());
        perms[8..].copy_from_slice(b"Fadbrand");
        Aes::new(&key).unwrap().encrypt(&mut perms);
        p.perms = Some(perms.to_vec());
        let data = encrypt_aes(&key, b"modern PDF string or stream");
        for pw in [password, "dueño".as_bytes()] {
            let h = SecurityHandler::authenticate(&p, pw).unwrap();
            let iv = &data[..16];
            assert_eq!(h.decrypt_stream(99, 0, iv).unwrap(), b"");
            assert!(h.decrypt_string(99, 0, iv).is_err());
            assert!(h.decrypt_stream(99, 0, &data[..17]).is_err());
            assert_eq!(
                h.decrypt_string(1, 2, &data).unwrap(),
                b"modern PDF string or stream"
            );
            assert_eq!(
                h.decrypt_stream(99, 0, &data).unwrap(),
                b"modern PDF string or stream"
            );
        }
        assert!(SecurityHandler::authenticate(&p, b"wrong").is_err());
        // Identity defaults for an EFOpen document apply to page data.
        // Explicit authentication must still validate the password.
        let mut defaults = p.clone();
        defaults.stream_method = CryptMethod::None;
        defaults.string_method = CryptMethod::None;
        assert!(SecurityHandler::authenticate(&defaults, b"wrong").is_err());
        let identity = SecurityHandler::authenticate(&defaults, password).unwrap();
        assert_eq!(identity.decrypt_stream(5, 0, b"BT ET").unwrap(), b"BT ET");
        assert_eq!(identity.decrypt_string(5, 0, &[7; 16]).unwrap(), [7; 16]);
        p.p ^= 4;
        assert!(SecurityHandler::authenticate(&p, password).is_err());
    }
}

#[test]
fn rejects_malformed_dictionary_fields() {
    let mut p = params(5, 6, CryptMethod::AesV3);
    assert!(SecurityHandler::authenticate(&p, b"").is_err());
    p.u = vec![0; 48];
    p.o = vec![0; 48];
    p.ue = Some(vec![0; 32]);
    p.oe = Some(vec![0; 32]);
    p.perms = Some(vec![0; 15]);
    assert!(SecurityHandler::authenticate(&p, b"").is_err());
    let mut p = params(2, 3, CryptMethod::AesV2);
    assert!(SecurityHandler::authenticate(&p, b"").is_err());
    p.length_bits = u32::MAX;
    assert!(SecurityHandler::authenticate(&p, b"").is_err());
}
