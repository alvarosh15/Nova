use super::*;

// Five independently coded horizontal pairs. Each has an empty LL
// packet and a signed high-pass MQ coefficient of magnitude 12.
fn alternating_tiles(reversible: u8) -> Vec<u8> {
    let mut s = size([10, 1, 0, 0, 2, 1, 0, 0], &[[7, 1, 1]]);
    let mut cod = LOSSLESS.to_vec();
    cod[5] = 1;
    cod[9] = reversible;
    let qcd: &[u8] = if reversible == 1 {
        &[0x20, 64, 64, 64, 64]
    } else {
        &[0x21, 64, 0]
    };
    headers(&mut s, &cod, qcd);
    for tile in 0..5 {
        let mut packets = vec![0];
        packets.extend(sample(4, tile % 2 == 1));
        part(&mut s, tile, 0, 1, &[], &packets);
    }
    s.extend([255, 0xd9]);
    s
}

#[test]
fn mq_cleanup_stripe_with_three_leading_zeros() {
    // At the initial run and uniform contexts, 0x03 with FF fill
    // selects a nonempty stripe, row 3 (11) and a positive sign.
    let mut packet = bits("11 00001 0 0 001");
    packet.push(3);
    let stream = complete(grid(1, 4, 1), LOSSLESS, Q8, &packet);
    assert_eq!(decode_jpx(&stream, 4).unwrap(), [128, 128, 128, 140]);
}

#[test]
fn signed_detail_across_tile_boundaries() {
    for (filter, delta) in [(1, 6), (0, 12)] {
        let expected: [u8; 10] = std::array::from_fn(|i| {
            if matches!(i % 4, 0 | 3) {
                128 - delta
            } else {
                128 + delta
            }
        });
        assert_eq!(
            decode_jpx(&alternating_tiles(filter), 10).unwrap(),
            expected
        );
    }
}

use crate::{Budget, FilterSpec, NovaError, decode_filter};

fn marker(out: &mut Vec<u8>, tag: u8, body: &[u8]) {
    out.extend([255, tag]);
    out.extend((body.len() as u16 + 2).to_be_bytes());
    out.extend(body);
}
fn size(coords: [u32; 8], components: &[[u8; 3]]) -> Vec<u8> {
    let mut body = vec![0, 0];
    for n in coords {
        body.extend(n.to_be_bytes());
    }
    body.extend((components.len() as u16).to_be_bytes());
    for c in components {
        body.extend(c);
    }
    let mut s = vec![255, 0x4f];
    marker(&mut s, 0x51, &body);
    s
}
fn grid(w: u32, h: u32, n: usize) -> Vec<u8> {
    size([w, h, 0, 0, w, h, 0, 0], &vec![[7, 1, 1]; n])
}
const LOSSLESS: &[u8] = &[0, 0, 0, 1, 0, 0, 4, 4, 0, 1];
const Q8: &[u8] = &[0x20, 0x40];
fn headers(out: &mut Vec<u8>, cod: &[u8], qcd: &[u8]) {
    marker(out, 0x52, cod);
    marker(out, 0x5c, qcd);
}
fn part(out: &mut Vec<u8>, tile: u16, index: u8, count: u8, markers: &[u8], data: &[u8]) {
    let mut sot = tile.to_be_bytes().to_vec();
    sot.extend(((14 + markers.len() + data.len()) as u32).to_be_bytes());
    sot.extend([index, count]);
    marker(out, 0x90, &sot);
    out.extend(markers);
    out.extend([255, 0x93]);
    out.extend(data);
}
fn complete(mut s: Vec<u8>, cod: &[u8], qcd: &[u8], data: &[u8]) -> Vec<u8> {
    headers(&mut s, cod, qcd);
    part(&mut s, 0, 0, 1, &[], data);
    s.extend([255, 0xd9]);
    s
}

fn bits(code: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut left = 0;
    for b in code.bytes().filter(|&b| b != b' ') {
        if left == 0 {
            left = if out.last() == Some(&255) { 7 } else { 8 };
            out.push(0u8);
        }
        left -= 1;
        *out.last_mut().unwrap() |= (b - b'0') << left;
    }
    if out.last() == Some(&255) {
        out.push(0);
    }
    out
}
// In the initial MQ interval, these single bytes select significant
// followed by a positive or negative sign. One cleanup pass is retained.
fn sample(zeros: usize, negative: bool) -> Vec<u8> {
    let mut p = bits(&format!("11 {}1 0 0 001", "0".repeat(zeros)));
    p.push(if negative { 7 } else { 0 });
    p
}

#[test]
fn raw_grayscale_both_filters_and_level_shift() {
    for reversible in [0, 1] {
        let mut cod = LOSSLESS.to_vec();
        cod[5] = 1;
        cod[9] = reversible;
        let qcd = if reversible == 1 {
            &[0x20, 64, 72, 72, 80][..]
        } else {
            &[0x21, 64, 0][..]
        };
        let mut data = sample(4, false);
        data.push(0);
        let s = complete(grid(2, 2, 1), &cod, qcd, &data);
        let image = decode_jpx_image(&s, 4).unwrap();
        assert_eq!(
            (
                image.width,
                image.height,
                image.components,
                image.bits_per_component
            ),
            (2, 2, 1, 8)
        );
        assert_eq!(image.color_space, JpxColorSpace::Gray);
        assert_eq!(image.data, [140; 4]);
        assert_eq!(
            decode_filter(&s, &FilterSpec::Jpx, &Budget::default()).unwrap(),
            image.data
        );
    }
}

#[test]
fn rct_and_ict() {
    let packets = [sample(4, false), sample(5, true), sample(3, false)].concat();
    for (transform, expected) in [(1, [160, 136, 130]), (0, [174, 125, 129])] {
        let mut cod = LOSSLESS.to_vec();
        cod[4] = 1;
        cod[9] = transform;
        let q = if transform == 1 { Q8 } else { &[0x22, 64, 0] };
        let s = complete(grid(1, 1, 3), &cod, q, &packets);
        let image = decode_jpx_image(&s, 3).unwrap();
        assert_eq!(image.color_space, JpxColorSpace::Rgb);
        assert_eq!(image.data, expected);
    }
}

#[test]
fn nonzero_high_band_and_odd_origin() {
    // Single horizontal high coefficient of +12, low is zero.
    let mut cod = LOSSLESS.to_vec();
    cod[5] = 1;
    let packet = [vec![0], sample(4, false)].concat();
    let q = &[0x20, 64, 64, 64, 64];
    let s = complete(grid(2, 1, 1), &cod, q, &packet);
    assert_eq!(decode_jpx(&s, 2).unwrap(), [122, 134]);
    let offset = size([3, 1, 1, 0, 2, 1, 1, 0], &[[7, 1, 1]]);
    assert_eq!(
        decode_jpx(&complete(offset, &cod, q, &packet), 2).unwrap(),
        [134, 122]
    );
    cod[9] = 0;
    let s = complete(grid(2, 1, 1), &cod, &[0x21, 64, 0], &packet);
    assert_eq!(decode_jpx(&s, 2).unwrap(), [116, 140]);
}

#[test]
fn component_precision_subsampling_and_shift() {
    let s = size(
        [4, 1, 0, 0, 4, 1, 0, 0],
        &[[7, 1, 1], [3, 4, 1], [0x8b, 4, 1]],
    );
    let packets = [vec![0], sample(5, false), sample(4, true)].concat();
    let image = decode_jpx(&complete(s, LOSSLESS, Q8, &packets), 12).unwrap();
    assert_eq!(image, [128, 238, 127].repeat(4));
}

#[test]
fn overrides_roi_and_expounded_quantization() {
    let mut s = grid(1, 1, 3);
    headers(&mut s, LOSSLESS, Q8);
    marker(&mut s, 0x53, &[1, 0, 0, 4, 4, 0, 0]);
    marker(&mut s, 0x5d, &[1, 0x22, 0x44, 0]); // delta = 1.5
    marker(&mut s, 0x5e, &[2, 0, 8]); // Maxshift, extend the coded precision
    let data = [sample(4, false), sample(4, false), sample(4, true)].concat();
    part(&mut s, 0, 0, 1, &[], &data);
    s.extend([255, 217]);
    assert_eq!(decode_jpx(&s, 3).unwrap(), [140, 146, 116]);
}

#[test]
fn packet_positions_and_all_progressions() {
    // Two single-sample precincts per component, two quality layers.
    for order in 0..5 {
        let cod = [1, order, 0, 2, 0, 0, 4, 4, 0, 1, 0];
        let mut packets = Vec::new();
        let data = [
            sample(4, false),
            sample(4, true),
            sample(5, false),
            sample(5, true),
        ];
        let indices = if order == 2 || order == 3 {
            [0, 2, 1, 3]
        } else {
            [0, 1, 2, 3]
        };
        for index in indices {
            packets.extend(&data[index]);
            if order >= 2 {
                packets.push(0);
            }
        }
        if order < 2 {
            packets.extend([0; 4]);
        }
        let s = complete(grid(2, 1, 2), &cod, Q8, &packets);
        assert_eq!(
            decode_jpx(&s, 4).unwrap(),
            [140, 134, 116, 122],
            "order {order}"
        );
    }
}

#[test]
fn packed_headers_sop_eph_and_progression_changes() {
    for main in [false, true] {
        let mut s = grid(1, 1, 2);
        let mut cod = LOSSLESS.to_vec();
        cod[0] = 6;
        headers(&mut s, &cod, Q8);
        marker(&mut s, 0x5f, &[0, 1, 0, 1, 1, 2, 4, 0, 0, 0, 1, 1, 2, 2]);
        marker(&mut s, 0x63, &[0; 8]);
        marker(&mut s, 0x64, &[0, 1, b'x']);
        let mut header = sample(4, false);
        header.pop();
        header.extend([255, 0x92]);
        let mut tile = Vec::new();
        if main {
            let mut chunk = vec![0];
            chunk.extend((2 * header.len() as u32).to_be_bytes());
            chunk.extend(&header);
            marker(&mut s, 0x60, &chunk);
            marker(&mut s, 0x60, &[vec![1], header].concat());
        } else {
            marker(&mut tile, 0x61, &[vec![0], header.clone(), header].concat());
        }
        part(
            &mut s,
            0,
            0,
            1,
            &tile,
            &[255, 0x91, 0, 4, 0, 0, 7, 255, 0x91, 0, 4, 0, 1, 0],
        );
        s.extend([255, 217]);
        assert_eq!(decode_jpx(&s, 2).unwrap(), [140, 116]);
    }
}

#[test]
fn interleaved_tiles_late_inclusion_and_indexes() {
    let mut s = size([2, 1, 0, 0, 1, 1, 0, 0], &[[7, 1, 1]]);
    let mut cod = LOSSLESS.to_vec();
    cod[3] = 2;
    headers(&mut s, &cod, Q8);
    marker(&mut s, 0x55, &[0, 0, 0, 15, 0, 18, 0, 17]);
    marker(&mut s, 0x57, &[0, 1, 1, 2, 3, 1, 1, 3]);
    part(&mut s, 0, 0, 2, &[], &[0x80]); // tag-tree lower bound becomes 1
    let mut tile = Vec::new();
    marker(&mut tile, 0x58, &[0, 3, 1]);
    let mut right = sample(4, true);
    right.push(0);
    part(&mut s, 1, 0, 1, &tile, &right);
    part(&mut s, 0, 1, 2, &[], &sample(4, false));
    s.extend([255, 217]);
    assert_eq!(decode_jpx(&s, 2).unwrap(), [140, 116]);
}

#[test]
fn layered_codeword_and_termination_styles() {
    // Second layer adds the propagation and refinement passes. Their
    // length contribution is zero, so these still read from one MQ segment.
    let mut cod = LOSSLESS.to_vec();
    cod[3] = 2;
    let data = [sample(4, false), bits("11 10 0 0000")].concat();
    let s = complete(grid(1, 1, 1), &cod, Q8, &data);
    assert_eq!(decode_jpx(&s, 1).unwrap(), [142]);
    cod[3] = 1;
    cod[8] = 2 | 4 | 8; // reset, terminate every pass and vertically causal
    let mut data = bits("11 00001 1100 0 001 000 001");
    // A restarted interval at state 0 assigns the upper interval to LPS.
    data.extend([0, 0xc0]);
    assert_eq!(
        decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &data), 1).unwrap(),
        [142]
    );
}

fn jpbox(name: &[u8; 4], content: &[u8]) -> Vec<u8> {
    let mut v = (8 + content.len() as u32).to_be_bytes().to_vec();
    v.extend(name);
    v.extend(content);
    v
}
fn wrap(n: u16, depth: u8, extra: &[u8], s: &[u8]) -> Vec<u8> {
    let mut header = vec![0, 0, 0, 1, 0, 0, 0, 1];
    header.extend(n.to_be_bytes());
    header.extend([depth, 7, 0, 0]);
    let mut jp2h = jpbox(b"ihdr", &header);
    jp2h.extend(extra);
    [
        jpbox(b"jP  ", b"\r\n\x87\n"),
        jpbox(b"ftyp", b"jp2 \0\0\0\0jp2 "),
        jpbox(b"jp2h", &jp2h),
        jpbox(b"jp2c", s),
    ]
    .concat()
}

#[test]
fn jp2_palette_channel_definitions_and_budget() {
    let mut extra = jpbox(b"colr", &[1, 0, 0, 0, 0, 0, 16]);
    extra.extend(jpbox(b"pclr", &[0, 2, 3, 7, 7, 7, 0, 0, 0, 12, 34, 56]));
    extra.extend(jpbox(b"cmap", &[0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 2]));
    extra.extend(jpbox(
        b"cdef",
        &[0, 3, 0, 0, 0, 0, 0, 3, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 0, 2],
    ));
    let small = size([1, 1, 0, 0, 1, 1, 0, 0], &[[0, 1, 1]]);
    let s = wrap(1, 0, &extra, &complete(small, LOSSLESS, &[32, 8], &[0]));
    let image = decode_jpx_image(&s, 3).unwrap();
    assert_eq!(
        (image.components, image.color_space),
        (3, JpxColorSpace::Srgb)
    );
    assert_eq!(image.data, [34, 56, 12]);
    assert!(matches!(
        decode_jpx(&s, 2),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn jp2_color_spaces_and_icc_fallback() {
    for (enum_cs, n, color) in [
        (12, 4, JpxColorSpace::Cmyk),
        (16, 3, JpxColorSpace::Srgb),
        (17, 1, JpxColorSpace::Gray),
        (18, 3, JpxColorSpace::Rgb),
    ] {
        let extra = jpbox(b"colr", &[1, 0, 0, 0, 0, 0, enum_cs]);
        let stream = complete(grid(1, 1, n), LOSSLESS, Q8, &vec![0; n]);
        let image = decode_jpx_image(&wrap(n as u16, 7, &extra, &stream), n).unwrap();
        assert_eq!(image.color_space, color);
        assert_eq!(image.data, vec![128; n]);
    }
    let mut profile = vec![0; 19];
    profile[0] = 2;
    profile.extend(b"RGB ");
    let extra = jpbox(b"colr", &profile);
    let s = complete(grid(1, 1, 4), LOSSLESS, Q8, &[0; 4]);
    assert_eq!(
        decode_jpx_image(&wrap(4, 7, &extra, &s), 4)
            .unwrap()
            .color_space,
        JpxColorSpace::Rgb
    );
}

#[test]
fn jpx_componente_vacio() {
    let grid = size([2, 1, 1, 0, 2, 1, 0, 0], &[[7, 2, 1]]);
    assert!(matches!(decode_jpx(&grid,100),Err(NovaError::Codec(msg)) if msg.contains("empty")));
}
#[test]
fn jpx_caja_corta() {
    for len in [0, 2, 7, 8, 11, 13, u32::MAX] {
        let mut b = jpbox(b"jP  ", b"\r\n\x87\n");
        b[..4].copy_from_slice(&len.to_be_bytes());
        assert!(matches!(decode_jpx(&b, 100), Err(NovaError::Codec(_))));
    }
    for len in [0, 15, 32, u64::MAX] {
        let mut b = vec![0, 0, 0, 1];
        b.extend(b"jP  ");
        b.extend(len.to_be_bytes());
        assert!(matches!(decode_jpx(&b, 100), Err(NovaError::Codec(_))));
    }
    let s = complete(grid(1, 1, 1), LOSSLESS, Q8, &[0]);
    for extra in [&[0, 0, 0, 7, 0, 0, 0, 0][..], &[0, 0, 0, 9, 0, 0, 0, 0]] {
        assert!(decode_jpx(&wrap(1, 7, extra, &s), 1).is_err());
    }
}
#[test]
fn jpx_componentes() {
    assert!(
        matches!(decode_jpx(&grid(1,1,64),100),Err(NovaError::Codec(msg)) if msg.contains("component count"))
    );
}
#[test]
fn jpx_tesela_vacia() {
    for coords in [
        [10, 10, 5, 0, 5, 10, 0, 0],
        [10, 10, 0, 6, 10, 5, 0, 1],
        [10, 10, 0, 0, 10, 0, 0, 0],
        [10, 10, 0, 0, 1, 1, 1, 0],
        [10, 10, 10, 0, 10, 10, 0, 0],
        [10, 10, 0, 10, 10, 10, 0, 0],
    ] {
        let s = size(coords, &[[7, 1, 1]]);
        assert!(matches!(decode_jpx(&s,100),Err(NovaError::Codec(msg)) if msg.contains("grid")));
    }
}
#[test]
fn jpx_siz_doble() {
    let mut s = grid(1, 1, 1);
    s.extend(&grid(8, 8, 1)[2..]);
    assert!(matches!(decode_jpx(&s,100),Err(NovaError::Codec(msg)) if msg.contains("duplicate")));
}
#[test]
fn jpx_bloques() {
    let mut cod = LOSSLESS.to_vec();
    cod[6] = 0;
    cod[7] = 0;
    let s = complete(grid(16384, 16384, 1), &cod, Q8, &[0]);
    assert!(s.len() < 100);
    assert!(matches!(
        decode_jpx(&s, usize::MAX),
        Err(NovaError::LimitExceeded(_))
    ));
}
#[test]
fn jpx_submuestreo() {
    let s = size([255, 255, 0, 0, 255, 255, 0, 0], &[[7, 255, 255]; 64]);
    assert!(matches!(
        decode_jpx(&s, usize::MAX),
        Err(NovaError::Codec(_))
    ));
    for sampling in [[7, 0, 1], [7, 1, 0]] {
        assert!(matches!(
            decode_jpx(&size([1, 1, 0, 0, 1, 1, 0, 0], &[sampling]), 1),
            Err(NovaError::Codec(_))
        ));
    }
    let s = size([255, 255, 0, 0, 255, 255, 0, 0], &[[7, 255, 255]; 3]);
    assert!(matches!(
        decode_jpx(&s, 3),
        Err(NovaError::LimitExceeded(_))
    ));
}
#[test]
fn jpx_lado_enorme() {
    let s = grid(32768, 32768, 8);
    assert!(s.len() < 100);
    assert!(matches!(
        decode_jpx(&s, usize::MAX),
        Err(NovaError::LimitExceeded(_))
    ));
    assert!(matches!(
        decode_jpx(&grid(u32::MAX, u32::MAX, 16), usize::MAX),
        Err(NovaError::LimitExceeded(_))
    ));
}
#[test]
fn jpx_teselas() {
    let s = size([255, 255, 0, 0, 1, 1, 0, 0], &[[7, 1, 1]; 96]);
    assert!(
        matches!(decode_jpx(&s,usize::MAX),Err(NovaError::Codec(msg)) if msg.contains("tiles"))
    );
}
#[test]
fn filter_limits_and_mutated_inputs() {
    let stream = alternating_tiles(1);
    for budget in [
        Budget {
            max_image_pixels: 8,
            ..Budget::default()
        },
        Budget {
            max_memory_bytes: 64,
            ..Budget::default()
        },
        Budget {
            max_stream_output_bytes: 8,
            ..Budget::default()
        },
    ] {
        assert!(matches!(
            decode_filter(&stream, &FilterSpec::Jpx, &budget),
            Err(NovaError::LimitExceeded(_))
        ));
    }
    for i in 0..stream.len() {
        assert!(decode_jpx(&stream[..i], 4096).is_err());
        for bit in 0..8 {
            let mut s = stream.to_vec();
            s[i] ^= 1 << bit;
            if let Ok(bytes) = decode_jpx(&s, 4096) {
                assert!(bytes.len() <= 4096);
            }
        }
    }
}

#[test]
fn lazy_and_predictable_termination() {
    let mut cod = LOSSLESS.to_vec();
    cod[8] = 1 | 16;
    // 12 passes split into 10 MQ and 2 bypass passes. The coded magnitude
    // starts with 1111, then the last raw refinement bit is one.
    let mut packet = bits("11 0001 1111 00110 0 000010 0001");
    packet.extend([0, 0x68, 0xaa]);
    let result = decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &packet), 1);
    assert_eq!(result.unwrap(), [159]);
    *packet.last_mut().unwrap() ^= 1;
    assert!(decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &packet), 1).is_err());
    // With only one magnitude plane the MQ interval for +1 begins at zero.
    cod[8] = 16;
    let mut data = sample(7, false);
    assert_eq!(
        decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &data), 1).unwrap(),
        [129]
    );
    *data.last_mut().unwrap() = 1;
    assert!(decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &data), 1).is_err());
}

#[test]
fn shared_tag_tree_and_lblock_growth() {
    // The grid spans two adjacent 4-wide blocks, each clipped to one
    // sample. Both leaves share inclusion and zero-plane ancestors.
    let mut cod = LOSSLESS.to_vec();
    cod[6] = 0;
    let s = size([5, 1, 3, 0, 2, 1, 3, 0], &[[7, 1, 1]]);
    let mut packet = bits("1 11 000011 0 10 0001  1 01 0 0 001");
    packet.extend([0, 7]);
    assert_eq!(
        decode_jpx(&complete(s, &cod, Q8, &packet), 2).unwrap(),
        [140, 122]
    );
}

#[test]
fn block_limit_spans_multiple_tiles() {
    // Each tile fits the limit independently. The whole grid exceeds it
    // by one column, and the pixel budget alone would permit the image.
    let mut cod = LOSSLESS.to_vec();
    cod[6] = 0;
    cod[7] = 0;
    let mut s = size([2052, 2048, 0, 0, 1028, 2048, 0, 0], &[[7, 1, 1]]);
    headers(&mut s, &cod, Q8);
    for id in 0..2 {
        part(&mut s, id, 0, 1, &[], &[0]);
    }
    s.extend([255, 217]);
    assert!(matches!(
        decode_jpx(&s, 2052 * 2048),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn large_absolute_origins_and_subsampled_tile_edges() {
    let max = u32::MAX;
    let mut s = size(
        [max, max, max - 3, max - 1, 1, 1, max - 3, max - 1],
        &[[7, 2, 1]],
    );
    headers(&mut s, LOSSLESS, Q8);
    part(&mut s, 0, 0, 1, &[], &sample(4, false));
    part(&mut s, 1, 0, 1, &[], &[]);
    part(&mut s, 2, 0, 1, &[], &sample(4, true));
    s.extend([255, 217]);
    assert_eq!(decode_jpx(&s, 3).unwrap(), [140, 140, 116]);
}

#[test]
fn malformed_packets_fail_cleanly() {
    let mut cod = LOSSLESS.to_vec();
    for bad in [
        bits("11 00000000"),                             // no magnitude planes
        bits("11 00000001 10"),                          // too many passes for one plane
        bits("11 1 0 11111111111111111111111111111111"), // excessive Lblock
        vec![255, 255],
        vec![0, 0], // extra packet
        vec![0xe7], // short codeword
    ] {
        assert!(decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &bad), 1).is_err());
    }
    cod[8] = 32;
    assert!(
        matches!(decode_jpx(&complete(grid(1,1,1),&cod,Q8,&sample(4,false)),1),
        Err(NovaError::Codec(msg)) if msg.contains("segmentation"))
    );
    cod[8] = 0;
    cod[0] = 4;
    assert!(decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &[0]), 1).is_err());
}

#[test]
fn sycc_conversion_and_extended_boxes() {
    let s = complete(
        grid(1, 1, 3),
        LOSSLESS,
        Q8,
        &[sample(4, false), sample(5, true), sample(3, false)].concat(),
    );
    let extra = jpbox(b"colr", &[1, 0, 0, 0, 0, 0, 18]);
    let mut file = wrap(3, 7, &extra, &s);
    let at = file.len() - s.len() - 8;
    file[at..at + 4].copy_from_slice(&0u32.to_be_bytes());
    assert_eq!(decode_jpx(&file, 3).unwrap(), [174, 125, 129]);
    file[at..at + 4].copy_from_slice(&1u32.to_be_bytes());
    file.splice(at + 8..at + 8, (s.len() as u64 + 16).to_be_bytes());
    assert_eq!(decode_jpx(&file, 3).unwrap(), [174, 125, 129]);
}

#[test]
fn segmentation_symbol_and_full_precision() {
    // The lower endpoint after +1 and four uniform decisions (1010) is
    // 0x35c0a with CT=2. D.4.2 flushes it as two bytes.
    let mut cod = LOSSLESS.to_vec();
    cod[8] = 16 | 32;
    let mut packet = bits("11 00000001 0 0 010");
    packet.extend([1, 0xae]);
    assert_eq!(
        decode_jpx(&complete(grid(1, 1, 1), &cod, Q8, &packet), 1).unwrap(),
        [129]
    );
}

#[test]
fn maxshift_background_and_out_of_range_plane() {
    let mut s = grid(1, 1, 1);
    headers(&mut s, LOSSLESS, Q8);
    marker(&mut s, 0x5e, &[0, 0, 255]);
    let mut background = s.clone();
    part(&mut background, 0, 0, 1, &[], &sample(259, false));
    background.extend([255, 217]);
    assert_eq!(decode_jpx(&background, 1).unwrap(), [140]);
    part(&mut s, 0, 0, 1, &[], &sample(16, false));
    s.extend([255, 217]);
    assert!(matches!(decode_jpx(&s, 1), Err(NovaError::Codec(_))));
}

#[test]
fn valid_psot_zero_and_tile_header_precedence() {
    let mut s = grid(1, 1, 1);
    headers(&mut s, LOSSLESS, Q8);
    marker(&mut s, 0x53, &[0, 0, 0, 4, 4, 0, 1]);
    marker(&mut s, 0x5d, &[0, 32, 64]);
    let mut tile = Vec::new();
    let mut cod = LOSSLESS.to_vec();
    cod[9] = 0;
    headers(&mut tile, &cod, &[0x21, 0x44, 0]);
    let start = s.len();
    part(&mut s, 0, 0, 0, &tile, &sample(4, false));
    s[start + 6..start + 10].fill(0);
    s.extend([255, 217]);
    assert_eq!(decode_jpx(&s, 1).unwrap(), [146]);
}

#[test]
fn pdf_indexed_retains_four_bit_indices_with_or_without_jp2_palette() {
    let mut extra = jpbox(b"colr", &[1, 0, 0, 0, 0, 0, 16]);
    let mut palette = vec![0, 16, 3, 7, 7, 7];
    palette.extend([147, 147, 148].repeat(16));
    extra.extend(jpbox(b"pclr", &palette));
    extra.extend(jpbox(b"cmap", &[0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 2]));
    let grid = size([1, 1, 0, 0, 1, 1, 0, 0], &[[3, 1, 1]]);
    let raw = complete(grid, LOSSLESS, &[32, 32], &[0]);
    let jp2 = wrap(1, 3, &extra, &raw);
    assert_eq!(decode_jpx(&jp2, 3).unwrap(), [147, 147, 148]);
    assert_eq!(decode_jpx(&raw, 1).unwrap(), [136]);
    for input in [raw, jp2] {
        let image = decode_jpx_indexed(&input, 1).unwrap();
        assert_eq!(image.components, 1);
        assert_eq!(image.data, [8]);
        assert!(decode_jpx_indexed(&input, 0).is_err());
    }
}

#[test]
fn tile_total_as_last_index_requires_contiguous_parts() {
    let mut cod = LOSSLESS.to_vec();
    cod[3] = 2;
    for (last, total, ok) in [
        (1, 1, true),
        (1, 2, true),
        (1, 0, true),
        (2, 1, false),
        (0, 1, false),
        (1, 3, false),
    ] {
        let mut s = grid(1, 1, 1);
        headers(&mut s, &cod, Q8);
        part(&mut s, 0, 0, total, &[], &[0]);
        part(&mut s, 0, last, total, &[], &[0]);
        s.extend([255, 0xd9]);
        assert_eq!(decode_jpx(&s, 1).is_ok(), ok);
    }
}

#[test]
fn tile_final_index_cannot_be_extended_by_changing_totals() {
    let mut cod = LOSSLESS.to_vec();
    cod[3] = 3;
    for total in [0, 1, 2] {
        let mut s = grid(1, 1, 1);
        headers(&mut s, &cod, Q8);
        part(&mut s, 0, 0, 1, &[], &[0]);
        part(&mut s, 0, 1, 1, &[], &[0]);
        part(&mut s, 0, 2, total, &[], &[0]);
        s.extend([255, 0xd9]);
        assert!(decode_jpx(&s, 1).is_err());
    }
}

#[test]
fn tiled_grayscale_lifting_respects_shared_memory_budget() {
    // Odd tile width, partial last column and nonzero reference origin.
    let mut stream = size([515, 258, 1, 1, 257, 257, 0, 0], &[[7, 1, 1]]);
    let mut cod = LOSSLESS.to_vec();
    cod[5] = 1;
    headers(&mut stream, &cod, &[0x20, 64, 72, 72, 80]);
    for tile in 0..6 {
        part(&mut stream, tile, 0, 1, &[], &[]);
    }
    stream.extend([255, 217]);
    let n = 514 * 257;
    let full = decode_jpx(&stream, n).unwrap();
    assert_eq!(full, vec![128; n]);
    // Enough to lift one large tile, but not both simultaneously.
    assert_eq!(decode(&stream, n, n as u64, 1_100_000).unwrap().data, full);
    assert!(matches!(
        decode(&stream, n, n as u64, 500_000),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn four_channel_tile_batches_match_serial_budget_and_reject_bad_packets() {
    let mut stream = size([512, 256, 0, 0, 256, 256, 0, 0], &[[7, 1, 1]; 4]);
    let mut cod = LOSSLESS.to_vec();
    cod[4] = 1;
    cod[5] = 2;
    headers(&mut stream, &cod, &[0x20, 64, 72, 72, 80, 72, 72, 80]);
    part(&mut stream, 0, 0, 1, &[], &[]);
    let prefix = stream.len();
    part(&mut stream, 1, 0, 1, &[], &[]);
    stream.extend([255, 217]);
    let n = 512 * 256 * 4;
    let full = decode_jpx(&stream, n).unwrap();
    assert_eq!(full, vec![128; n]);
    assert_eq!(decode(&stream, n, n as u64, 4 << 20).unwrap().data, full);
    stream.truncate(prefix);
    part(&mut stream, 1, 0, 1, &[], &[255]);
    stream.extend([255, 217]);
    assert!(decode_jpx(&stream, n).is_err());
}

#[test]
fn scaled_signed_detail_matches_box_average_and_reduced_budget() {
    for filter in [0, 1] {
        let s = alternating_tiles(filter);
        let full = decode_jpx_image(&s, 10).unwrap();
        let half = decode_jpx_image_scaled(&s, 1 << 20, 5, 1).unwrap();
        assert_eq!((half.width, half.height), (5, 1));
        for (pair, &v) in full.data.chunks_exact(2).zip(&half.data) {
            assert_eq!(u16::from(pair[0]) + u16::from(pair[1]), 2 * u16::from(v));
        }
        for (w, h) in [(0, 1), (1, 0), (6, 1), (1, 2), (usize::MAX, usize::MAX)] {
            assert_eq!(decode_jpx_image_scaled(&s, 1 << 20, w, h).unwrap(), full);
        }
        assert_eq!(
            decode_with_mapping(&s, 5, 10, 1 << 20, false, (1, 1)).unwrap(),
            half
        );
        assert!(matches!(
            decode_with_mapping(&s, 4, 10, 1 << 20, false, (1, 1)),
            Err(NovaError::LimitExceeded(_))
        ));
    }
}

#[test]
fn scaled_color_and_late_ll_packets() {
    for filter in [0, 1] {
        let mut cod = LOSSLESS.to_vec();
        cod[4] = 1;
        cod[5] = 1;
        cod[9] = filter;
        let qcd: &[u8] = if filter == 1 {
            &[32, 64, 72, 72, 80]
        } else {
            &[33, 64, 0]
        };
        let ll = [sample(4, false), sample(5, true), sample(3, false)];
        for order in 0..5 {
            cod[1] = order;
            let packets = if order >= 3 {
                ll.iter()
                    .flat_map(|p| p.iter().copied().chain([0]))
                    .collect()
            } else {
                [ll.concat(), vec![0; 3]].concat()
            };
            let s = complete(grid(2, 2, 3), &cod, qcd, &packets);
            let half = decode_jpx_image_scaled(&s, 1 << 20, 1, 1).unwrap();
            assert_eq!((half.width, half.height, half.components), (1, 1, 3));
            assert_eq!(half.data.repeat(4), decode_jpx(&s, 12).unwrap());
            assert_ne!(half.data, [128; 3]);
        }
        // LRCP, two layers. A high-band packet with a body precedes
        // the first inclusion of LL in the second layer.
        cod[1] = 0;
        cod[3] = 2;
        cod[4] = 0;
        let packets = [vec![0], sample(4, true), sample(4, false), vec![0]].concat();
        let s = complete(grid(2, 1, 1), &cod, qcd, &packets);
        assert_eq!(
            decode_jpx_image_scaled(&s, 1 << 20, 1, 1).unwrap().data,
            [140]
        );
    }
}

#[test]
fn scaled_odd_tiles_and_retained_detail() {
    let mut cod = LOSSLESS.to_vec();
    cod[5] = 2;
    let q = &[32, 64, 64, 64, 64, 64, 64, 64];
    let mut s = size([513, 257, 0, 0, 257, 255, 0, 0], &[[7, 1, 1]]);
    headers(&mut s, &cod, q);
    for tile in 0..4 {
        part(&mut s, tile, 0, 1, &[], &[]);
    }
    s.extend([255, 217]);
    for (w, h, expected) in [
        (1, 1, (129, 65)),
        (130, 1, (257, 129)),
        (1, 66, (257, 129)),
        (258, 1, (513, 257)),
    ] {
        let result = decode_jpx_image_scaled(&s, 1 << 20, w, h).unwrap();
        assert_eq!((result.width, result.height), expected);
        assert_eq!(result.data, vec![128; (expected.0 * expected.1) as usize]);
    }
    let packets = [vec![0], sample(4, false), vec![0]].concat();
    let s = complete(grid(4, 1, 1), &cod, q, &packets);
    assert_eq!(
        decode_jpx_image_scaled(&s, 1 << 20, 2, 1).unwrap().data,
        [122, 134]
    );
    assert_eq!(
        decode_jpx_image_scaled(&s, 1 << 20, 1, 1).unwrap().data,
        [128]
    );
}

#[test]
fn scaled_fallback_for_palette_subsampling_and_unequal_levels() {
    let mut cod = LOSSLESS.to_vec();
    cod[5] = 1;
    let q = &[32, 64, 72, 72, 80];
    let check = |s: &[u8]| {
        let full = decode_jpx_image(s, 64).unwrap();
        assert_eq!(full.width, 4);
        assert_eq!(decode_jpx_image_scaled(s, 1 << 20, 1, 1).unwrap(), full);
    };
    let mut extra = jpbox(b"pclr", &[0, 2, 1, 7, 10, 20]);
    extra.extend(jpbox(b"cmap", &[0, 0, 1, 0]));
    let mut jp2 = wrap(1, 7, &extra, &complete(grid(4, 1, 1), &cod, q, &[]));
    let i = jp2.windows(4).position(|s| s == b"ihdr").unwrap();
    jp2[i + 11] = 4;
    check(&jp2);
    let s = size([4, 1, 0, 0, 4, 1, 0, 0], &[[7, 1, 1], [7, 2, 1]]);
    check(&complete(s, &cod, q, &[]));
    let mut s = grid(4, 1, 2);
    headers(&mut s, &cod, q);
    marker(&mut s, 0x53, &[1, 0, 0, 4, 4, 0, 1]);
    part(&mut s, 0, 0, 1, &[], &[]);
    s.extend([255, 217]);
    check(&s);
}

#[test]
fn scaled_empty_edge_tiles_and_missing_detail_body() {
    // At half scale only even reference-grid coordinates survive. Odd
    // tiles are empty, but their packet lengths must still be consumed.
    let mut cod = LOSSLESS.to_vec();
    cod[5] = 1;
    let q = &[32, 64, 64, 64, 64];
    let stream = |truncate: bool| {
        let mut s = size([4, 1, 0, 0, 1, 1, 0, 0], &[[7, 1, 1]]);
        headers(&mut s, &cod, q);
        for tile in 0..4 {
            let mut packet = sample(4, tile >= 2);
            if truncate && tile == 3 {
                packet.pop();
            }
            part(&mut s, tile, 0, 1, &[], &packet);
        }
        s.extend([255, 217]);
        s
    };
    assert_eq!(
        decode_jpx_image_scaled(&stream(false), 1 << 20, 2, 1)
            .unwrap()
            .data,
        [140, 116]
    );
    assert!(decode_jpx_image_scaled(&stream(true), 1 << 20, 2, 1).is_err());
}

#[test]
fn scaled_workspace_counts_full_headers_and_only_retained_planes() {
    let mut cod = LOSSLESS.to_vec();
    cod[5] = 3;
    let qcd = [32, 64, 72, 72, 80, 72, 72, 80, 72, 72, 80];
    let stream = complete(grid(4096, 4096, 3), &cod, &qcd, &[]);
    // The full output alone is 48 MiB. At 1/8 the output fits in a
    // MiB but the retained planes and full block metadata do not.
    let scaled = decode_jpx_image_scaled(&stream, 16 << 20, 512, 512).unwrap();
    assert_eq!((scaled.width, scaled.height), (512, 512));
    assert!(scaled.data.iter().all(|&b| b == 128));
    for (cap, minimum) in [(1 << 20, 512), (16 << 20, 2048)] {
        assert!(matches!(
            decode_jpx_image_scaled(&stream, cap, minimum, minimum),
            Err(NovaError::LimitExceeded(_))
        ));
    }
    // A reduced grid must never excuse excessive blocks in omitted detail.
    cod[6] = 0;
    cod[7] = 0;
    let tiny_blocks = complete(grid(4096, 4096, 3), &cod, &qcd, &[]);
    assert!(matches!(
        decode_jpx_image_scaled(&tiny_blocks, usize::MAX, 1, 1),
        Err(NovaError::LimitExceeded(_))
    ));
}
