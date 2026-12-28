//! T.88 Annexes A, E and G. The software convention complements C.
use crate::mq_states::STATES;
use crate::{NovaResult, invalid};

pub(super) struct Mq<'a> {
    bytes: &'a [u8],
    interval: u32,
    code: u32,
    left: u8,
}

impl<'a> Mq<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> NovaResult<Self> {
        // The terminating marker supplies virtual fill bits. It is never consumed,
        // so byte_in always has at least two bytes of lookahead.
        if !bytes.ends_with(&[0xff, 0xac]) {
            return Err(invalid("missing JBIG2 arithmetic terminator"));
        }
        if bytes[..bytes.len() - 1]
            .windows(2)
            .any(|p| p[0] == 0xff && p[1] > 0x8f)
        {
            return Err(invalid("premature JBIG2 arithmetic marker"));
        }
        let mut mq = Self {
            bytes,
            interval: 0x8000,
            code: u32::from(!bytes[0]) << 16,
            left: 0,
        };
        mq.byte_in();
        mq.code <<= 7;
        mq.left -= 7;
        Ok(mq)
    }

    fn byte_in(&mut self) {
        let next = u32::from(self.bytes[1]);
        self.left = 8;
        if self.bytes[0] == 0xff {
            if next > 0x8f {
                return;
            }
            self.left = 7;
            self.code = self.code.wrapping_add(0xfe00).wrapping_sub(next << 9);
        } else {
            self.code = self.code.wrapping_add(0xff00 - (next << 8));
        }
        self.bytes = &self.bytes[1..];
    }

    #[inline]
    pub(super) fn bit(&mut self, context: &mut u8) -> u8 {
        let (qe, nmps, nlps) = STATES[(*context & 127) as usize];
        let mps = *context & 128;
        self.interval -= qe;
        let upper = self.code >> 16 >= self.interval;
        if !upper && self.interval >= 0x8000 {
            return mps >> 7;
        }

        // Conditional exchange assigns the smaller interval to the LPS.
        let lps = upper ^ (self.interval < qe);
        if upper {
            self.code -= self.interval << 16;
            self.interval = qe;
        }
        *context = mps ^ if lps { nlps } else { nmps };
        // Both candidate intervals are positive. At most 15 shifts.
        while self.interval < 0x8000 {
            if self.left == 0 {
                self.byte_in();
            }
            self.interval <<= 1;
            self.code <<= 1;
            self.left -= 1;
        }
        (mps >> 7) ^ u8::from(lps)
    }

    pub(super) fn integer(&mut self, states: &mut [u8; 512]) -> Option<i64> {
        let mut prev = 1;
        let mut next = || {
            let d = self.bit(&mut states[prev]) as usize;
            prev = (prev & 256) | ((prev * 2 + d) & 511);
            d as i64
        };
        let negative = next() != 0;
        let mut class = 0;
        while class < 5 && next() != 0 {
            class += 1;
        }
        let (bits, base) = [(2, 0), (4, 4), (6, 20), (8, 84), (12, 340), (32, 4436)][class];
        let value = (0..bits).fold(0i64, |v, _| (v << 1) | next()) + base;
        if negative {
            (value != 0).then_some(-value)
        } else {
            Some(value)
        }
    }

    pub(super) fn id(&mut self, tree: &mut [u8]) -> usize {
        let mut node = 1;
        while node < tree.len() {
            node = node * 2 + self.bit(&mut tree[node]) as usize;
        }
        node - tree.len()
    }
}

#[test]
fn adaptive_binary_decisions() {
    // A code point inside the final interval for these 48 decisions,
    // starting with a single fresh context and alternating short runs.
    let encoded = [
        0x4c, 0xb7, 0x23, 0x75, 0x8b, 0x54, 0x4c, 0x4e, 0x7f, 0xff, 0xac,
    ];
    let expected = [0x0f, 0x5e, 0x89, 0xd3, 0x03, 0x5b];
    let mut mq = Mq::new(&encoded).unwrap();
    let mut state = 0;
    for byte in expected {
        assert_eq!((0..8).fold(0u8, |b, _| (b << 1) | mq.bit(&mut state)), byte);
    }
}
