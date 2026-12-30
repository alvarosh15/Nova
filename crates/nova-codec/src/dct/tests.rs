use super::*;
use crate::{Budget, FilterSpec, NovaError, decode_filter};

struct Jpeg(Vec<u8>);
impl Jpeg {
    fn segment(&mut self, code: u8, data: &[u8]) {
        self.0.extend([255, code]);
        self.0.extend(((data.len() + 2) as u16).to_be_bytes());
        self.0.extend(data);
    }
    fn new(frame: u8, w: u16, h: u16, sampling: &[u8]) -> Self {
        let mut j = Self(vec![255, 216]);
        let mut sof = vec![8];
        sof.extend(h.to_be_bytes());
        sof.extend(w.to_be_bytes());
        sof.push(sampling.len() as u8);
        for (i, &hv) in sampling.iter().enumerate() {
            sof.extend([i as u8 + 1, hv, 0]);
        }
        j.segment(frame, &sof);
        j
    }
    fn tables(&mut self) {
        let mut q = [8; 65];
        q[0] = 0;
        self.segment(0xdb, &q);
        // DC categories 0..11 use four bits. AC symbols use three bits.
        let mut table = vec![0; 17];
        table[4] = 12;
        table.extend(0..12);
        let mut ac = [0; 17];
        ac[0] = 16;
        ac[3] = 6;
        table.extend(ac);
        table.extend([0, 1, 0x10, 0xf0, 0x11, 2]);
        self.segment(0xc4, &table);
    }
    fn scan(&mut self, ids: &[u8], band: [u8; 3], data: &str) {
        let mut header = vec![ids.len() as u8];
        for &id in ids {
            header.extend([id, 0]);
        }
        header.extend(band);
        self.segment(0xda, &header);
        self.bits(data);
    }
    fn bits(&mut self, data: &str) {
        let mut byte = 0;
        let mut n = 0;
        for bit in data
            .bytes()
            .filter(|&b| b != b' ')
            .chain(std::iter::repeat_n(b'1', 7))
        {
            byte = (byte << 1) | (bit - b'0');
            n += 1;
            if n == 8 {
                self.0.push(byte);
                if byte == 255 {
                    self.0.push(0);
                }
                n = 0;
            }
        }
    }
    fn finish(&self) -> Vec<u8> {
        let mut bytes = self.0.clone();
        bytes.extend([255, 217]);
        bytes
    }
    fn image(&self) -> DecodedJpeg {
        decode_dct_image(&self.finish(), &DctParams::default(), 1 << 20).unwrap()
    }
}

#[test]
fn gray_sequential_and_exact_storage_budget() {
    for mode in [0xc0, 0xc1] {
        let mut j = Jpeg::new(mode, 8, 8, &[0x11]);
        j.tables();
        j.scan(&[1], [0, 63, 0], "0011 001 000"); // DC -6
        let image = j.image();
        assert_eq!((image.width, image.height, image.components), (8, 8, 1));
        assert_eq!(image.data, [122; 64]);
        let p = DctParams::default();
        assert!(matches!(
            decode_dct(&j.finish(), &p, 191),
            Err(NovaError::LimitExceeded(_))
        ));
        assert_eq!(decode_dct(&j.finish(), &p, 192).unwrap(), [122; 64]);
        let b = Budget {
            max_image_pixels: 63,
            ..Default::default()
        };
        assert!(matches!(
            decode_filter(&j.finish(), &FilterSpec::Dct(p), &b),
            Err(NovaError::LimitExceeded(_))
        ));
    }
}

#[test]
fn sequential_scan_can_end_with_metadata_instead_of_eoi() {
    let p = DctParams::default();
    let mut j = Jpeg::new(0xc0, 8, 8, &[0x11]);
    j.tables();
    j.scan(&[1], [0, 63, 0], "0011 001 000");
    let expected = j.image().data;
    assert!(decode_dct(&j.0[..j.0.len() - 1], &p, 192).is_err());
    assert_eq!(decode_dct(&j.0, &p, 192).unwrap(), expected);
    j.0.extend(b"\0\0camera metadata");
    assert_eq!(decode_dct(&j.0, &p, 192).unwrap(), expected);
    assert!(matches!(
        decode_dct(&j.0, &p, 191),
        Err(NovaError::LimitExceeded(_))
    ));

    let mut partial = Jpeg::new(0xc0, 8, 8, &[0x11; 3]);
    partial.tables();
    partial.scan(&[1], [0, 63, 0], "0000 000");
    partial.0.extend(b"metadata");
    assert!(decode_dct(&partial.0, &p, 4096).is_err());
}

#[test]
fn sampled_color_with_restarts_and_raw_transform() {
    for sampling in [0x22, 0x21, 0x12, 0x11, 0x31] {
        let nx = sampling >> 4;
        let ny = sampling & 15;
        let mut j = Jpeg::new(
            0xc0,
            u16::from(nx) * 8 * 10 - 1,
            u16::from(ny) * 8 - 1,
            &[sampling, 0x11, 0x11],
        );
        j.tables();
        j.segment(0xdd, &[0, 1]);
        let mcu = format!(
            "0101 10000 000 {} 0100 0111 000 0100 1000 000",
            "0000 000 ".repeat((nx * ny - 1) as usize)
        );
        j.scan(&[1, 2, 3], [0, 63, 0], &mcu);
        for rst in 0..9 {
            j.0.extend([255, 0xd0 + rst % 8]);
            j.bits(&mcu);
        }
        let image = j.image();
        assert_eq!(
            image.data,
            [155, 141, 130].repeat((image.width * image.height) as usize)
        );
        let p = DctParams {
            color_transform: Some(0),
        };
        assert!(
            decode_dct(&j.finish(), &p, 1 << 20)
                .unwrap()
                .chunks_exact(3)
                .all(|p| p == [144, 120, 136])
        );
    }
}

#[test]
fn progressive_new_negative_ac_correction_and_trailing_eobrun() {
    let mut j = Jpeg::new(0xc2, 16, 8, &[0x11]);
    j.tables();
    j.scan(&[1], [0, 0, 1], "0001 1 0000");
    assert_eq!(j.image().data, [130; 128]);
    j.scan(&[1], [1, 5, 1], "001 1 000 001 0 000"); // +/-2
    assert_eq!(
        &j.image().data[..16],
        &[
            133, 132, 132, 131, 129, 128, 128, 127, 127, 128, 128, 129, 131, 132, 132, 133
        ]
    );
    j.scan(&[1], [0, 0, 0x10], "10");
    assert_eq!(&j.image().data[..2], &[134, 133]);
    // New -1 at index 2, correct +2 to +3, EOB for both blocks,
    // and finally correct -2 to -3 in the second block.
    j.scan(&[1], [1, 5, 0x10], "001 0 1 010 0 1");
    let image = j.image();
    assert_eq!(
        &image.data[..16],
        &[
            134, 133, 132, 130, 129, 127, 126, 125, 126, 126, 128, 129, 131, 132, 134, 134
        ]
    );
    assert_eq!(
        &image.data[112..120],
        &[137, 136, 135, 133, 132, 130, 129, 128]
    );
}

#[test]
fn progressive_restart_stuffing_and_first_eobrun() {
    let mut j = Jpeg::new(0xc2, 32, 1, &[0x11]);
    j.tables();
    j.segment(0xdd, &[0, 2]);
    for (band, bits) in [
        ([0, 0, 1], "0001 0 0000"),
        ([1, 63, 1], "010 0"),
        ([0, 0, 0x10], "11"),
        ([1, 63, 0x10], "010 0"),
    ] {
        j.scan(&[1], band, bits);
        j.0.extend([255, 208]);
        j.bits(bits);
    }
    assert!(j.0.windows(2).any(|s| s == [255, 0]));
    assert_eq!(j.image().data, [127; 32]);
}

#[test]
fn adobe_ycck_and_cmyk() {
    for adobe in [None, Some(0), Some(2)] {
        let mut j = Jpeg::new(0xc0, 1, 1, &[0x11; 4]);
        j.tables();
        if let Some(t) = adobe {
            let mut app = b"Adobe\x00\x64\x00\x00\x00\x00".to_vec();
            app.push(t);
            j.segment(0xee, &app);
        }
        j.scan(
            &[1, 2, 3, 4],
            [0, 63, 0],
            "0101 10000 000 0100 0111 000 0100 1000 000 0001 1 000",
        );
        let raw = [144, 120, 136, 129];
        let cmyk = [100, 114, 125, 129];
        assert_eq!(j.image().data, if adobe == Some(2) { cmyk } else { raw });
        for shift in 1..=3 {
            let scaled =
                decode_dct_image_scaled(&j.finish(), &DctParams::default(), 4096, shift).unwrap();
            assert_eq!(scaled, j.image());
        }
        if adobe.is_none() {
            assert_eq!(
                decode_dct(
                    &j.finish(),
                    &DctParams {
                        color_transform: Some(1)
                    },
                    4096
                )
                .unwrap(),
                cmyk
            );
        }
    }
}

#[test]
fn missing_tables_duplicate_scans_and_huge_frame() {
    let p = DctParams::default();
    for missing in [0xc4, 0xdb] {
        let mut j = Jpeg::new(0xc0, 1, 1, &[0x11]);
        j.tables();
        let k = j.0.windows(2).position(|s| s == [255, missing]).unwrap();
        j.0[k + 1] = 0xfe;
        j.scan(&[1], [0, 63, 0], "0000 000");
        assert!(matches!(
            decode_dct(&j.finish(), &p, 4096),
            Err(NovaError::Codec(_))
        ));
    }
    let huge = Jpeg::new(0xc2, 32767, 32767, &[0x11; 4]);
    assert!(matches!(
        decode_dct(&huge.0, &p, 1 << 30),
        Err(NovaError::LimitExceeded(_))
    ));
    let mut j = Jpeg::new(0xc2, 1, 1, &[0x11]);
    j.tables();
    j.scan(&[1], [0, 0, 0], "0000");
    j.scan(&[1], [0, 0, 0], "0000");
    assert!(matches!(
        decode_dct(&j.finish(), &p, 4096),
        Err(NovaError::Codec(_))
    ));
}

#[test]
fn progressive_separate_ac_grid_omits_interleaved_padding() {
    // 17×9 at 4:2:0 gives two MCUs, each containing four Y blocks.
    // The Y-only AC scan sends just the visible 3×2 block rectangle.
    let mut j = Jpeg::new(0xc2, 17, 9, &[0x22, 0x11, 0x11]);
    j.tables();
    j.scan(&[1, 2, 3], [0, 0, 0], &"0000 ".repeat(12));
    j.scan(&[1], [1, 1, 0], "001 1 001 0 001 1 001 0 001 1 001 0");
    let image = j.image();
    for (y, ys) in [(0, [129, 127, 129]), (8, [127, 129, 127])] {
        for (x, value) in [0, 8, 16].into_iter().zip(ys) {
            let at = (17 * y + x) * 3;
            assert_eq!(image.data[at..at + 3], [value; 3]);
        }
    }
    let bytes = j.finish();
    for end in 0..bytes.len() {
        assert!(decode_dct(&bytes[..end], &DctParams::default(), 4096).is_err());
    }
}

#[test]
fn rejects_broken_restart_and_excess_eobrun() {
    let mut j = Jpeg::new(0xc2, 16, 8, &[0x11]);
    j.tables();
    j.segment(0xdd, &[0, 1]);
    j.scan(&[1], [0, 0, 0], "0000");
    let rst = j.0.len() + 1;
    j.0.extend([255, 209]);
    j.bits("0000");
    assert!(matches!(
        decode_dct(&j.finish(), &DctParams::default(), 4096),
        Err(NovaError::Codec(_))
    ));
    j.0[rst] = 208;
    j.scan(&[1], [1, 63, 0], "010 0");
    j.0.extend([255, 208]);
    j.bits("000");
    assert!(matches!(
        decode_dct(&j.finish(), &DctParams::default(), 4096),
        Err(NovaError::Codec(_))
    ));
}

#[test]
fn rgb_identifiers_without_transform_keep_gray_neutral() {
    let mut j = Jpeg::new(0xc0, 1, 1, &[0x11; 3]);
    for (field, id) in j.0[12..].chunks_exact_mut(3).zip(*b"RGB") {
        field[0] = id;
    }
    j.tables();
    j.scan(b"RGB", [0, 63, 0], &"0110 100111 000 ".repeat(3));
    assert_eq!(j.image().data, [167; 3]);
    let converted = decode_dct(
        &j.finish(),
        &DctParams {
            color_transform: Some(1),
        },
        4096,
    )
    .unwrap();
    assert_ne!(converted, [167; 3]);
    j.segment(0xee, b"Adobe\0d\0\0\0\0\x01");
    assert_eq!(j.image().data, converted);
}

#[test]
fn trailing_restart_must_match_interval_and_sequence() {
    for (interval, marker, valid) in [
        (1, 0xd0, true),
        (2, 0xd0, false),
        (1, 0xd1, false),
        (0, 0xd0, false),
    ] {
        let mut j = Jpeg::new(0xc0, 8, 8, &[0x11]);
        j.tables();
        j.segment(0xdd, &[0, interval]);
        j.scan(&[1], [0, 63, 0], "0000 000");
        j.0.extend([255, marker]);
        assert_eq!(
            decode_dct(&j.finish(), &DctParams::default(), 192).is_ok(),
            valid
        );
    }
}

#[test]
fn long_huffman_codes_at_a_marker_boundary() {
    let mut j = Jpeg::new(0xc0, 8, 8, &[0x11]);
    j.tables();
    // Two 16-bit DC codes, then one 16-bit EOB. Use the second
    // DC code so the slow path must recover the correct symbol index.
    let mut h = vec![0; 17];
    h[16] = 2;
    h.extend([1, 0]);
    let mut ac = [0; 17];
    ac[0] = 16;
    ac[16] = 1;
    h.extend(ac);
    h.push(0);
    j.segment(0xc4, &h);
    j.scan(&[1], [0, 63, 0], "0000000000000001 0000000000000000");
    assert_eq!(j.image().data, [128; 64]);
    j.0.pop();
    assert!(decode_dct(&j.finish(), &DctParams::default(), 192).is_err());
}

#[test]
fn parallel_420_partial_mcu_edges() {
    let mut j = Jpeg::new(0xc0, 321, 313, &[0x22, 0x11, 0x11]);
    j.tables();
    let mcu = "0000 000 ".repeat(6);
    j.scan(&[1, 2, 3], [0, 63, 0], &mcu.repeat(21 * 20));
    assert_eq!(j.image().data, vec![128; 321 * 313 * 3]);
}

#[test]
fn scaled_low_frequencies_match_box_and_clamp() {
    for mode in [0xc0, 0xc1] {
        let mut j = Jpeg::new(mode, 8, 8, &[0x11]);
        j.tables();
        // Nonzero horizontal and vertical first harmonics.
        j.scan(&[1], [0, 63, 0], "0011 001 101 11 101 00 000");
        let p = DctParams::default();
        for shift in [0, 1, 2, 3, 4, 255] {
            let got = decode_dct_image_scaled(&j.finish(), &p, 192, shift).unwrap();
            let mut reference = j.image();
            reference.box_reduce(1 << shift.min(3));
            assert_eq!(
                (got.width, got.height, got.components),
                (reference.width, reference.height, 1)
            );
            assert_eq!(got.data.len(), reference.data.len());
            assert!(
                got.data
                    .iter()
                    .zip(reference.data)
                    .all(|(&a, b)| a.abs_diff(b) <= 1)
            );
            if shift == 0 {
                assert_eq!(got, j.image());
            }
            if shift >= 3 {
                assert_eq!(got.data, [122]);
            }
            let storage = 192 >> (2 * shift.min(3));
            assert_eq!(
                decode_dct_image_scaled(&j.finish(), &p, storage, shift).unwrap(),
                got
            );
            assert!(matches!(
                decode_dct_image_scaled(&j.finish(), &p, storage - 1, shift),
                Err(NovaError::LimitExceeded(_))
            ));
        }
    }
}

#[test]
fn scaled_partial_mcus_and_color_transforms() {
    for sampling in [0x11, 0x21, 0x12, 0x22, 0x31] {
        let mut j = Jpeg::new(0xc0, 17, 9, &[sampling, 0x11, 0x11]);
        j.tables();
        // Noninterleaved scans omit padding blocks on the right and bottom.
        j.scan(&[1], [0, 63, 0], &"0000 000 ".repeat(6));
        let n = 17usize.div_ceil(8 * usize::from(sampling >> 4))
            * 9usize.div_ceil(8 * usize::from(sampling & 15));
        for id in [2, 3] {
            j.scan(
                &[id],
                [0, 63, 0],
                &format!("0100 1000 000 {}", "0000 000 ".repeat(n - 1)),
            );
        }
        for color_transform in [Some(0), Some(1)] {
            let p = DctParams { color_transform };
            for shift in 0..=3 {
                let got = decode_dct_image_scaled(&j.finish(), &p, 4096, shift).unwrap();
                let mut reference = decode_dct_image(&j.finish(), &p, 4096).unwrap();
                reference.box_reduce(1 << shift);
                assert_eq!(got, reference);
                assert_eq!(
                    (got.width, got.height),
                    (17u32.div_ceil(1 << shift), 9u32.div_ceil(1 << shift))
                );
            }
        }
    }
}

#[test]
fn scaled_progressive_box_edges_and_invalid_ac() {
    let mut j = Jpeg::new(0xc2, 9, 3, &[0x11]);
    j.tables();
    j.scan(&[1], [0, 0, 0], "0000 0011 111");
    j.scan(&[1], [1, 1, 0], "101 11 000");
    for shift in 1..=3 {
        let got = decode_dct_image_scaled(&j.finish(), &DctParams::default(), 4096, shift).unwrap();
        let full = j.image();
        let f = 1usize << shift;
        let mut expected = vec![];
        for band in full.data.chunks(9 * f) {
            for x in (0..9).step_by(f) {
                let pixels: Vec<_> = band
                    .chunks(9)
                    .flat_map(|row| &row[x..9.min(x + f)])
                    .collect();
                let sum: usize = pixels.iter().map(|&&v| usize::from(v)).sum();
                expected.push(((sum + pixels.len() / 2) / pixels.len()) as u8);
            }
        }
        assert_eq!(got.data, expected);
    }
    let mut bad = Jpeg::new(0xc0, 8, 8, &[0x11]);
    bad.tables();
    bad.scan(&[1], [0, 63, 0], "0000 011 011 011 011");
    for shift in 0..=3 {
        assert!(decode_dct_image_scaled(&bad.finish(), &DctParams::default(), 192, shift).is_err());
    }
}

#[test]
fn progressive_882_ac_scans_cpu_bomb_and_bulk_eobrun() {
    use std::time::Instant;

    // Helper: progressive 1-component JPEG with compact 1-bit DC=0 and 1-bit EOB14 AC tables.
    let build_prog = |w: u16, h: u16, restart: Option<u16>| {
        let mut j = Jpeg::new(0xc2, w, h, &[0x11]);
        let mut q = [8u8; 65];
        q[0] = 0;
        j.segment(0xdb, &q);
        // DC table 0: 1-bit code `0` -> symbol 0 (DC diff = 0).
        let mut huff = vec![0u8; 17];
        huff[1] = 1;
        huff.push(0);
        // AC table 0 (tag 0x10): `0` -> 0xE0 (EOB14 = 16384..32767),
        // `10` -> 0xB0 (EOB11 = 2048..4095), `110` -> 0x00 (EOB0 = 1).
        let mut ac = [0u8; 17];
        ac[0] = 0x10;
        ac[1] = 1;
        ac[2] = 1;
        ac[3] = 1;
        huff.extend(ac);
        huff.extend([0xE0, 0xB0, 0x00]);
        j.segment(0xc4, &huff);
        if let Some(dri) = restart {
            j.segment(0xdd, &dri.to_be_bytes());
        }
        j
    };

    // 1. Hostile 882-AC-scan progressive JPEG on 1024x1024 (16,384 blocks x 882 AC scans).
    let mut bomb = build_prog(1024, 1024, None);
    // DC scan: 16,384 zero bits = 2,048 zero bytes.
    bomb.segment(0xda, &[1, 1, 0, 0, 0, 0]);
    bomb.0.extend(std::iter::repeat_n(0u8, 16_384 / 8));
    // 63 AC bands * 14 bit planes = 882 AC scans, each with a single EOB14 covering 16,384 blocks:
    // code `0` + 14 zero bits + pad `1` = [0x00, 0x01].
    for ss in 1..=63u8 {
        bomb.segment(0xda, &[1, 1, 0, ss, ss, 13]);
        bomb.0.extend([0x00, 0x01]);
        for al in (0..13u8).rev() {
            let approx = ((al + 1) << 4) | al;
            bomb.segment(0xda, &[1, 1, 0, ss, ss, approx]);
            bomb.0.extend([0x00, 0x01]);
        }
    }
    let bomb_bytes = bomb.finish();
    let max_mem = 1024 * 1024 + 16_384 * 128 + 4096;
    let t0 = Instant::now();
    let res = decode_dct_image(&bomb_bytes, &DctParams::default(), max_mem);
    let elapsed = t0.elapsed();
    assert!(
        matches!(res, Err(NovaError::LimitExceeded(_))),
        "expected LimitExceeded for 882-AC-scan progressive bomb, got {res:?}"
    );
    assert!(
        elapsed.as_millis() < 50,
        "progressive JPEG bomb took {elapsed:?}, expected < 50 ms"
    );

    // 2. Bulk EOBRUN skip correctness on high == 0 first AC scan (with and without restarts).
    let mut fast = build_prog(1024, 1024, None);
    fast.segment(0xda, &[1, 1, 0, 0, 0, 0]);
    fast.0.extend(std::iter::repeat_n(0u8, 16_384 / 8));
    fast.segment(0xda, &[1, 1, 0, 1, 63, 0]);
    fast.0.extend([0x00, 0x01]); // EOB14 = 16,384 blocks
    let t1 = Instant::now();
    let img = decode_dct_image(&fast.finish(), &DctParams::default(), max_mem).unwrap();
    assert!(t1.elapsed().as_millis() < 50);
    assert_eq!(img.data.len(), 1024 * 1024);
    assert!(img.data.iter().all(|&px| px == 128));

    // EOB run exceeding scan length (16,385 > 16,384) must still be rejected.
    let mut overflow = build_prog(1024, 1024, None);
    overflow.segment(0xda, &[1, 1, 0, 0, 0, 0]);
    overflow.0.extend(std::iter::repeat_n(0u8, 16_384 / 8));
    overflow.segment(0xda, &[1, 1, 0, 1, 63, 0]);
    overflow.0.extend([0x00, 0x03]); // code `0` + 14-bit `1` (16,385) + pad `1`
    assert!(decode_dct_image(&overflow.finish(), &DctParams::default(), max_mem).is_err());

    // Bulk EOBRUN with DRI restart interval (512x512 = 4096 blocks, restart = 2048).
    let mut rst_ok = build_prog(512, 512, Some(2048));
    rst_ok.segment(0xda, &[1, 1, 0, 0, 0, 0]);
    rst_ok.0.extend(std::iter::repeat_n(0u8, 2048 / 8));
    rst_ok.0.extend([0xff, 0xd0]);
    rst_ok.0.extend(std::iter::repeat_n(0u8, 2048 / 8));
    // AC scan: EOB11 = 2048 (`10` + 11 zeros + pad `111` = [0x80, 0x07]), RST0, EOB11 = 2048.
    rst_ok.segment(0xda, &[1, 1, 0, 1, 63, 0]);
    rst_ok.0.extend([0x80, 0x07, 0xff, 0xd0, 0x80, 0x07]);
    let img_rst = decode_dct_image(&rst_ok.finish(), &DctParams::default(), max_mem).unwrap();
    assert!(img_rst.data.iter().all(|&px| px == 128));

    // EOB run crossing a restart boundary (2049 > 2048) must be rejected.
    let mut rst_bad = build_prog(512, 512, Some(2048));
    rst_bad.segment(0xda, &[1, 1, 0, 0, 0, 0]);
    rst_bad.0.extend(std::iter::repeat_n(0u8, 2048 / 8));
    rst_bad.0.extend([0xff, 0xd0]);
    rst_bad.0.extend(std::iter::repeat_n(0u8, 2048 / 8));
    rst_bad.segment(0xda, &[1, 1, 0, 1, 63, 0]);
    // `10` + 11-bit `1` (2049) + pad `111` = 10_000000_00001_111 = [0x80, 0x0F]
    rst_bad.0.extend([0x80, 0x0F, 0xff, 0xd0, 0x80, 0x07]);
    assert!(decode_dct_image(&rst_bad.finish(), &DctParams::default(), max_mem).is_err());
}

#[test]
fn sequential_444_matches_general_scan_at_every_scale() {
    // A restart interval longer than the scan selects the general MCU
    // loop without adding a marker or resetting predictors.
    let encode = |restart| {
        let mut j = Jpeg::new(0xc0, 17, 9, &[0x11; 3]);
        j.tables();
        if restart {
            j.segment(0xdd, &[0, 7]);
        }
        let mcu = "0011 001 101 11 101 00 000  0111 1000000 000  0000 000 ";
        j.scan(&[3, 1, 2], [0, 63, 0], &mcu.repeat(6));
        j.finish()
    };
    for shift in 0..=3 {
        let decode =
            |input: &[u8]| decode_dct_image_scaled(input, &DctParams::default(), 4096, shift);
        let fast = encode(false);
        assert_eq!(decode(&fast).unwrap(), decode(&encode(true)).unwrap());
        assert!(decode(&fast[..fast.len() - 5]).is_err());
    }
}

#[test]
fn restart_rows_partial_edges_and_ordered_failures() {
    // 65 x 33 MCUs, with a clipped last row and column. The predictors
    // restart at each row even when a worker handles several intervals.
    for sampling in [&[0x22, 0x11, 0x11][..], &[0x11; 4]] {
        let edge = if sampling.len() == 4 { 8 } else { 16 };
        let mut j = Jpeg::new(0xc0, 65 * edge - 1, 33 * edge - 3, sampling);
        j.tables();
        j.segment(0xdd, &[0, 65]);
        let ids = (1..=sampling.len() as u8).collect::<Vec<_>>();
        let blocks = if sampling.len() == 4 { 4 } else { 6 };
        let row = format!("0001 1 000 {}", "0000 000 ".repeat(65 * blocks - 1));
        j.scan(&ids, [0, 63, 0], &row);
        let mut marker = 0;
        for i in 0..32 {
            j.0.extend([255, 255, 0xd0 + i % 8]);
            marker = j.0.len() - 1;
            j.bits(&row);
        }
        let params = DctParams {
            color_transform: Some(0),
        };
        for shift in 0..=3 {
            let image = decode_dct_image_scaled(&j.finish(), &params, 8 << 20, shift).unwrap();
            assert!(
                image
                    .data
                    .chunks_exact(sampling.len())
                    .all(|p| p[0] == 129 && p[1..].iter().all(|&x| x == 128))
            );
        }
        j.0[marker] ^= 1;
        assert!(decode_dct(&j.finish(), &params, 8 << 20).is_err());
        j.0[marker] ^= 1;
        j.0.truncate(marker + 2);
        assert!(decode_dct(&j.finish(), &params, 8 << 20).is_err());
    }
}

#[test]
fn striped_color_matches_general_scan_and_respects_late_markers() {
    // At least 2048 MCUs, odd edges, nonzero predictors, sparse AC,
    // DC-only chroma and stuffed bytes across word boundaries.
    for sampling in [0x11u8, 0x12, 0x21, 0x22] {
        let h = u16::from(sampling >> 4);
        let v = u16::from(sampling & 15);
        let mut j = Jpeg::new(0xc0, 65 * 8 * h - 1, 33 * 8 * v - 3, &[sampling, 17, 17]);
        j.tables();
        let mcu = format!(
            "0000 101 11 001 0 000 {} 0000 000 0000 000 ",
            "0000 000 ".repeat(usize::from(h * v - 1))
        );
        let row = format!(
            "0100 1000 000 {} 0100 0011 000 0100 1111 000 {}",
            "0000 000 ".repeat(usize::from(h * v - 1)),
            mcu.repeat(64)
        );
        let p = DctParams::default();
        let decode = |input: &[u8]| decode_dct_image(input, &p, 8 << 20);
        let mut slow = Jpeg(j.0.clone());
        slow.segment(0xdd, &65535u16.to_be_bytes());
        slow.scan(&[1, 2, 3], [0, 63, 0], &row.repeat(33));
        let expected = decode(&slow.finish()).unwrap();
        let mut serial = Jpeg(j.0.clone());
        serial.scan(&[1, 2, 3], [0, 63, 0], &row.repeat(33));
        assert_eq!(decode(&serial.finish()).unwrap(), expected);
        let half = |input: &[u8]| decode_dct_image_scaled(input, &p, 8 << 20, 1).unwrap();
        assert_eq!(half(&serial.finish()), half(&slow.finish()));
        assert!(decode(&serial.0[..serial.0.len() - 5]).is_err());
        let raw = decode_dct_image(
            &serial.finish(),
            &DctParams {
                color_transform: Some(0),
            },
            8 << 20,
        )
        .unwrap();
        serial.segment(0xee, b"Adobe\0\0\0\0\0\0\0");
        assert_eq!(decode(&serial.finish()).unwrap(), raw);
        j.segment(0xdd, &65u16.to_be_bytes());
        j.scan(&[1, 2, 3], [0, 63, 0], &row);
        let mut marker = 0;
        for i in 0..32 {
            j.0.extend([255, 255, 0xd0 + i % 8]);
            marker = j.0.len() - 1;
            j.bits(&row);
        }
        let mut reference = Jpeg(j.0.clone());
        reference.segment(0xfe, b"after scan");
        assert_eq!(half(&j.finish()), half(&reference.finish()));
        assert_eq!(
            decode(&j.finish()).unwrap(),
            decode(&reference.finish()).unwrap()
        );
        j.0[marker] ^= 1;
        assert!(decode(&j.finish()).is_err());
    }
}

#[test]
fn multirow_restart_pipeline_matches_plane_decode() {
    // Eight complete intervals and a short final one, including an RST
    // wrap, nonzero predictors across rows, and AC pairs in each block.
    for sampling in [&[0x22, 0x11, 0x11][..], &[0x11; 4]] {
        let edge = if sampling.len() == 4 { 8 } else { 16 };
        let blocks = if sampling.len() == 4 { 4 } else { 6 };
        let mut j = Jpeg::new(0xc0, 65 * edge - 5, 33 * edge - 3, sampling);
        j.tables();
        j.segment(0xdd, &(65u16 * 4).to_be_bytes());
        let ids = (1..=sampling.len() as u8).collect::<Vec<_>>();
        let row = format!(
            "0001 1 001 0 101 10 000 {}",
            "0000 000 ".repeat(65 * blocks - 1)
        );
        j.scan(&ids, [0, 63, 0], &row.repeat(4));
        for i in 0..8 {
            j.0.extend([255, 0xd0 + i]);
            j.bits(&row.repeat(if i == 7 { 1 } else { 4 }));
        }
        let mut reference = Jpeg(j.0.clone());
        // A trailing comment forces replay through the general path.
        reference.segment(0xfe, b"replay");
        for shift in 0..=3 {
            for color_transform in [Some(1), None] {
                let params = DctParams { color_transform };
                let decode = |s: &Jpeg| {
                    decode_dct_image_scaled(&s.finish(), &params, 8 << 20, shift).unwrap()
                };
                assert_eq!(decode(&j), decode(&reference));
            }
        }
        j.0.extend([255, 0xd0]);
        assert!(decode_dct_image(&j.finish(), &DctParams::default(), 8 << 20).is_err());
    }
}

#[test]
fn jpeg_prefix_ignores_nested_markers_and_stuffed_bytes() {
    let mut jpeg = Jpeg::new(0xc0, 8, 8, &[0x11]);
    jpeg.segment(0xe1, b"\xff\xd8 EI \xff\xd9");
    jpeg.segment(0xfe, b"\xff\xd9 EI ");
    jpeg.tables();
    jpeg.scan(&[1], [0, 63, 0], "0011 001 000");
    let mut input = jpeg.finish();
    let len = input.len();
    input.extend_from_slice(b" EI Q");
    let decoded = crate::decode_filter_prefix(
        &input,
        &FilterSpec::Dct(Default::default()),
        &Budget::default(),
    )
    .unwrap();
    assert_eq!(decoded.consumed, len);
    assert_eq!(decoded.data, [122; 64]);
    jpeg.0
        .extend_from_slice(b"\xff\0\xd9\xff\xd3 EI \xff\xff\xd0");
    jpeg.segment(0xda, b"\xff\xd9");
    jpeg.0.extend_from_slice(b"\xff\0\xd9");
    assert!(prefix_len(&jpeg.0).is_err());
    assert_eq!(prefix_len(&jpeg.finish()).unwrap(), jpeg.0.len() + 2);
}
