use super::{OneByte, stored};
use crate::{Budget, NovaError, PredictorParams, StreamingImageSpec, stream_flate_downsample};

fn spec(components: u8, predictor: u32) -> StreamingImageSpec {
    StreamingImageSpec {
        src_width: 17,
        src_height: 11,
        components,
        bits_per_component: 8,
        predictor: Some(PredictorParams {
            predictor,
            colors: components.into(),
            bits_per_component: 8,
            columns: 17,
        }),
        dst_width: 7,
        dst_height: 4,
    }
}

// Encode predictors from the original (unmodified) source neighbourhood.
fn encode(raw: &[u8], s: &StreamingImageSpec) -> Vec<u8> {
    let c = usize::from(s.components);
    let stride = s.src_width as usize * c;
    let predictor = s.predictor.map_or(1, |p| p.predictor);
    let mut data = Vec::new();
    for (y, row) in raw.chunks_exact(stride).enumerate() {
        let filter = match predictor {
            1 => 0,
            2 => 1,
            _ => {
                let tag = (y % 5) as u8;
                data.push(tag);
                tag
            }
        };
        for (x, &sample) in row.iter().enumerate() {
            let at = |dy, dx| {
                if y < dy || x < dx {
                    0i32
                } else {
                    i32::from(raw[(y - dy) * stride + x - dx])
                }
            };
            let (a, b, d) = (at(0, c), at(1, 0), at(1, c));
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                _ => [a, b, d]
                    .into_iter()
                    .min_by_key(|v| (a + b - d - v).abs())
                    .unwrap(),
            };
            data.push(sample.wrapping_sub(pred as u8));
        }
    }
    stored(&data, true)
}

// Independent reference: explicitly replicate each source pixel dw by dh
// times on an integer grid, then average the sw by sh cells in each box.
fn reference(raw: &[u8], s: &StreamingImageSpec) -> Vec<u8> {
    let [sw, sh, dw, dh] =
        [s.src_width, s.src_height, s.dst_width, s.dst_height].map(|v| v as usize);
    let c = usize::from(s.components);
    let mut out = Vec::new();
    for dy in 0..dh {
        for dx in 0..dw {
            for k in 0..c {
                let mut sum = 0;
                for y in dy * sh..(dy + 1) * sh {
                    for x in dx * sw..(dx + 1) * sw {
                        sum += usize::from(raw[((y / dh) * sw + x / dw) * c + k]);
                    }
                }
                out.push(((sum + sw * sh / 2) / (sw * sh)) as u8);
            }
        }
    }
    out
}

#[test]
fn exact_fractional_boxes_all_filters_and_components() {
    for components in [1, 3, 4] {
        let raw: Vec<u8> = (0..17 * 11 * usize::from(components))
            .map(|i| (i * 177 + i * i / 7) as u8)
            .collect();
        for predictor in [1, 2, 10, 11, 12, 13, 14, 15] {
            let mut s = spec(components, predictor);
            let wire = encode(&raw, &s);
            for (w, h) in [(7, 4), (1, 1), (17, 11), (13, 10), (17, 3)] {
                s.dst_width = w;
                s.dst_height = h;
                let output =
                    stream_flate_downsample(OneByte(&wire), &s, &Budget::default()).unwrap();
                assert_eq!(output, reference(&raw, &s));
            }
        }
    }
}

#[test]
fn exact_half_rounds_up_and_only_returned_stream_is_materialized() {
    let s = StreamingImageSpec {
        src_width: 2,
        src_height: 2,
        dst_width: 1,
        dst_height: 1,
        predictor: None,
        ..spec(1, 1)
    };
    let budget = Budget {
        max_stream_output_bytes: 1,
        ..Budget::default()
    };
    let encoded = stored(&[0, 255, 255, 0], true);
    assert_eq!(
        stream_flate_downsample(&encoded[..], &s, &budget).unwrap(),
        [128]
    );
}

#[test]
fn truncated_extra_rows_and_bad_predictor_metadata() {
    let mut s = spec(3, 15);
    let raw = vec![255; 17 * 11 * 3];
    let encoded = encode(&raw, &s);
    let decode = |bytes: &[u8], s: &StreamingImageSpec| {
        stream_flate_downsample(bytes, s, &Budget::default())
    };
    let mut broken = encoded.clone();
    broken[5] = 5;
    assert!(decode(&broken, &s).is_err());
    let payload = &encoded[5..];
    assert!(decode(&stored(&payload[..payload.len() - 1], true), &s).is_err());
    let mut extra = payload.to_vec();
    extra.push(0);
    assert!(matches!(
        decode(&stored(&extra, true), &s),
        Err(NovaError::LimitExceeded(_))
    ));
    let mut zlib = vec![0x78, 0x9c];
    zlib.extend(&encoded);
    zlib.extend([0; 3]);
    // A partial Adler trailer is harmless only with all rows present.
    assert_eq!(decode(&zlib, &s).unwrap(), decode(&encoded, &s).unwrap());
    zlib.truncate(2 + encoded.len() - 1);
    assert!(decode(&zlib, &s).is_err());
    for predictor in [0, 3, 9, 16] {
        assert!(decode(&encoded, &spec(3, predictor)).is_err());
    }
    s.predictor.as_mut().unwrap().columns -= 1;
    assert!(decode(&encoded, &s).is_err());
    for s in [
        StreamingImageSpec {
            bits_per_component: 4,
            ..spec(1, 1)
        },
        StreamingImageSpec {
            dst_width: 0,
            ..spec(1, 1)
        },
        StreamingImageSpec {
            src_height: 0,
            ..spec(1, 1)
        },
        StreamingImageSpec {
            dst_height: 12,
            ..spec(1, 1)
        },
        spec(2, 1),
    ] {
        assert!(decode(&encoded, &s).is_err());
    }
}

#[test]
fn checked_large_image_layout_and_memory_caps() {
    let mut s = StreamingImageSpec {
        src_width: 46_341,
        src_height: 46_341,
        dst_width: 9,
        dst_height: 9,
        ..spec(3, 15)
    };
    s.predictor.as_mut().unwrap().columns = s.src_width;
    let empty = stored(&[], true);
    let decode = |s: &StreamingImageSpec, b: &Budget| stream_flate_downsample(&empty[..], s, b);
    // 2,147,488,281 pixels and over 6 GiB pass the default layout check.
    // The short stream must be rejected as truncated, not as a size limit.
    assert!(matches!(
        decode(&s, &Budget::default()),
        Err(NovaError::Codec(_))
    ));
    for budget in [
        Budget {
            max_image_pixels: i32::MAX as u64,
            ..Budget::default()
        },
        Budget {
            max_memory_bytes: 200_000,
            ..Budget::default()
        },
        Budget {
            max_stream_output_bytes: 242,
            ..Budget::default()
        },
    ] {
        assert!(matches!(
            decode(&s, &budget),
            Err(NovaError::LimitExceeded(_))
        ));
    }
    s.dst_width = s.src_width;
    s.dst_height = s.src_height;
    assert!(matches!(
        decode(&s, &Budget::default()),
        Err(NovaError::LimitExceeded(_))
    ));
    let maximal = StreamingImageSpec {
        src_width: u32::MAX,
        src_height: u32::MAX,
        dst_width: u32::MAX,
        dst_height: u32::MAX,
        ..spec(4, 1)
    };
    let unlimited = Budget {
        max_image_pixels: u64::MAX,
        max_memory_bytes: usize::MAX,
        max_stream_output_bytes: usize::MAX,
        ..Budget::default()
    };
    assert!(matches!(
        decode(&maximal, &unlimited),
        Err(NovaError::LimitExceeded(_))
    ));
    let small = spec(3, 15);
    let tight = Budget {
        max_memory_bytes: 7 * 4 * 3 * 8 + 2 * 17 * 3 - 1,
        ..Budget::default()
    };
    assert!(matches!(
        decode(&small, &tight),
        Err(NovaError::LimitExceeded(_))
    ));
}

// A repeated 1 is both a PNG Sub row tag and the component difference
// that constructs an RGB ramp. Build a single zlib block without ever
// constructing the expanded raster.
fn sub_ramp(len: usize) -> Vec<u8> {
    let mut w = super::Writer::default();
    super::dynamic_header(&mut w);
    // Literal 1 = 0, EOB = 10, length 258 = 11, distance 1 = 0.
    w.huffman(0, 2);
    w.huffman(1, 2);
    for zeros in [138, 116] {
        w.huffman(3, 2);
        w.field(zeros - 11, 7);
    }
    w.huffman(2, 2);
    w.huffman(3, 2);
    w.field(28 - 11, 7);
    w.huffman(2, 2);
    w.huffman(1, 2);
    w.huffman(0, 1);
    for _ in 0..(len - 1) / 258 {
        w.field(3, 3);
    }
    for _ in 0..(len - 1) % 258 {
        w.huffman(0, 1);
    }
    w.huffman(2, 2);
    let mut encoded = vec![0x78, 0x9c];
    encoded.extend(w.bytes);
    let n = len as u128;
    let a = (1 + n) % 65521;
    let b = (n + n * (n + 1) / 2) % 65521;
    encoded.extend(((b << 16 | a) as u32).to_be_bytes());
    encoded
}

fn verify_ramp(side: u32, dst: u32) {
    let mut s = StreamingImageSpec {
        src_width: side,
        src_height: side,
        dst_width: dst,
        dst_height: dst,
        ..spec(3, 15)
    };
    s.predictor.as_mut().unwrap().columns = side;
    let bytes = (3 * side as usize + 1) * side as usize;
    let encoded = sub_ramp(bytes);
    let budget = Budget {
        max_memory_bytes: 24 << 20,
        ..Budget::default()
    };
    let start = std::time::Instant::now();
    let result = stream_flate_downsample(&encoded[..], &s, &budget).unwrap();
    eprintln!(
        "{} compressed, {bytes} inflated, {} returned in {:?}",
        encoded.len(),
        result.len(),
        start.elapsed()
    );
    let mut expected = Vec::new();
    for x in 0..dst {
        let start = u64::from(x) * u64::from(side);
        let sum: u64 = (start..start + u64::from(side))
            .map(|tick| (tick / u64::from(dst) + 1) % 256)
            .sum();
        let gray = ((sum + u64::from(side) / 2) / u64::from(side)) as u8;
        expected.extend([gray; 3]);
    }
    assert_eq!(result.len(), expected.len() * dst as usize);
    assert!(
        result
            .chunks_exact(expected.len())
            .all(|row| row == expected)
    );
}

#[test]
fn png_sub_spans_inflate_windows() {
    verify_ramp(313, 29);
}

#[test]
// A large source crosses the signed 32-bit pixel threshold while only a narrow
// window of decoded rows and the reduced output need to be resident.
#[ignore = "release large streaming image measurement"]
fn large_streaming_png_sub() {
    verify_ramp(46_341, 900);
}
