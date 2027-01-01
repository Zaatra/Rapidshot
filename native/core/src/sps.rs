//! Writing the colours into an H.264 stream whose encoder does not.
//!
//! A decoder that is told nothing guesses: BT.601 for small pictures, limited range. The
//! place for it is the sequence parameter set (SPS), H.264 7.3.2.1.1 and E.1.1. Only the
//! fields up to there are read; the rest is copied.

struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<bool> {
        let byte = *self.bytes.get(self.at / 8)?;
        let bit = byte >> (7 - self.at % 8) & 1 != 0;
        self.at += 1;
        Some(bit)
    }

    fn number(&mut self, bits: u32) -> Option<u32> {
        (0..bits).try_fold(0, |n, _| Some(n << 1 | self.bit()? as u32))
    }

    /// ue(v), and se(v) for whoever only skips it.
    fn exp_golomb(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while !self.bit()? {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some((1 << zeros) - 1 + self.number(zeros)?)
    }

    fn signed(&mut self) -> Option<i32> {
        let n = self.exp_golomb()? as i64;
        Some(if n % 2 == 1 { (n + 1) / 2 } else { -(n / 2) } as i32)
    }
}

#[derive(Default)]
struct Written {
    bytes: Vec<u8>,
    bits: usize,
}

impl Written {
    fn number(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().expect("just made") |=
                ((value >> i & 1) as u8) << (7 - self.bits % 8);
            self.bits += 1;
        }
    }

    fn copy(&mut self, from: &mut Bits, until: usize) -> Option<()> {
        while from.at < until {
            self.number(from.bit()? as u32, 1);
        }
        Some(())
    }
}

/// What a decoder should know. The numbers are those of H.264's tables E-3 to E-5.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Colours {
    pub full_range: bool,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}

/// The packet with these colours in each SPS in it; `None` if one cannot be read.
pub(crate) fn label(packet: &[u8], colours: Colours) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(packet.len() + 16);
    let mut copied = 0;
    let mut at = 0;
    while at + 3 < packet.len() {
        if packet[at..at + 3] != [0, 0, 1] {
            at += 1;
            continue;
        }
        let from = at + 3;
        at = from;
        if packet[from] & 0x1f != 7 {
            continue;
        }
        // Up to the zero bytes of the next start code, or the end.
        let end = (from..packet.len())
            .find(|&i| packet[i..].starts_with(&[0, 0, 0]) || packet[i..].starts_with(&[0, 0, 1]))
            .unwrap_or(packet.len());
        out.extend_from_slice(&packet[copied..from + 1]);
        out.extend(escaped(&rewritten(
            &plain(&packet[from + 1..end]),
            colours,
        )?));
        copied = end;
        at = end;
    }
    out.extend_from_slice(&packet[copied..]);
    Some(out)
}

/// Without the 3 that keeps start codes out of the data.
fn plain(bytes: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut zeros = 0;
    for &byte in bytes {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

fn escaped(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + 4);
    let mut zeros = 0;
    for &byte in bytes {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

fn rewritten(sps: &[u8], colours: Colours) -> Option<Vec<u8>> {
    // The last 1 ends the data.
    let last = sps.iter().rposition(|&b| b != 0)?;
    let end = last * 8 + 7 - sps[last].trailing_zeros() as usize;
    let mut from = Bits { bytes: sps, at: 0 };
    to_the_vui(&mut from)?;
    let mut to = Written::default();
    let mut begin = Bits { bytes: sps, at: 0 };
    to.copy(&mut begin, from.at)?;

    let there = from.bit()?;
    to.number(1, 1);
    let mut signal = Bits {
        bytes: sps,
        at: from.at,
    };
    if there {
        if signal.bit()? && signal.number(8)? == 255 {
            signal.number(32)?; // the shape of a pixel
        }
        if signal.bit()? {
            signal.bit()?; // overscan
        }
        to.copy(&mut from, signal.at)?;
        // What is there about the colours is left out.
        if from.bit()? {
            from.number(4)?;
            if from.bit()? {
                from.number(24)?;
            }
        }
    } else {
        to.number(0, 2);
    }
    to.number(1, 1);
    to.number(5, 3); // video_format: unspecified
    to.number(colours.full_range as u32, 1);
    to.number(1, 1);
    for code in [colours.primaries, colours.transfer, colours.matrix] {
        to.number(code as u32, 8);
    }
    if there {
        to.copy(&mut from, end)?;
    } else {
        // Chroma place, timing, two buffer models, picture structure, restrictions: none.
        to.number(0, 6);
    }
    to.number(1, 1);
    Some(to.bytes)
}

/// Read all that comes before `vui_parameters_present_flag`.
fn to_the_vui(sps: &mut Bits) -> Option<()> {
    let profile = sps.number(8)?;
    sps.number(16)?; // constraints and level
    sps.exp_golomb()?;
    if [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135].contains(&profile) {
        let chroma = sps.exp_golomb()?;
        if chroma == 3 {
            sps.bit()?;
        }
        sps.exp_golomb()?;
        sps.exp_golomb()?;
        sps.bit()?;
        if sps.bit()? {
            for list in 0..if chroma == 3 { 12 } else { 8 } {
                if sps.bit()? {
                    let (mut last, mut next) = (8, 8);
                    for _ in 0..if list < 6 { 16 } else { 64 } {
                        if next != 0 {
                            next = (last + sps.signed()?).rem_euclid(256);
                        }
                        last = if next == 0 { last } else { next };
                    }
                }
            }
        }
    }
    sps.exp_golomb()?;
    match sps.exp_golomb()? {
        0 => {
            sps.exp_golomb()?;
        }
        1 => {
            sps.bit()?;
            sps.exp_golomb()?;
            sps.exp_golomb()?;
            for _ in 0..sps.exp_golomb()?.min(255) {
                sps.exp_golomb()?;
            }
        }
        _ => {}
    }
    sps.exp_golomb()?; // reference frames
    sps.bit()?;
    sps.exp_golomb()?; // size
    sps.exp_golomb()?;
    if !sps.bit()? {
        sps.bit()?;
    }
    sps.bit()?;
    if sps.bit()? {
        for _ in 0..4 {
            sps.exp_golomb()?; // cropping
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLOURS: Colours = Colours {
        full_range: true,
        primaries: 1,
        transfer: 1,
        matrix: 6,
    };

    /// 640x368 less 8 rows, Main, with this after the cropping.
    fn sps(rest: &[(u32, u32)]) -> Vec<u8> {
        let mut out = Written::default();
        for (value, bits) in [
            (77, 8),
            (0, 8),
            (31, 8),
            (1, 1),       // id 0
            (1, 1),       // frame numbers of 4 bits
            (0b011, 3),   // order type 2
            (0b010, 3),   // a reference
            (0, 1),       // no gaps
            (40, 11),     // 39: 40 blocks wide
            (23, 9),      // 22: 23 high
            (0b11, 2),    // whole frames, direct
            (1, 1),       // cropped:
            (0b111, 3),   // 0, 0, 0
            (0b00101, 5), // 4
        ]
        .iter()
        .chain(rest)
        {
            out.number(*value, *bits);
        }
        out.number(1, 1);
        out.bytes
    }

    /// The colours, and all bits after them.
    fn seen(sps: &[u8]) -> (Colours, String) {
        let mut bits = Bits { bytes: sps, at: 0 };
        to_the_vui(&mut bits).unwrap();
        assert!(bits.bit().unwrap(), "it has a VUI");
        if bits.bit().unwrap() {
            assert_eq!(bits.number(8), Some(1));
        }
        assert_eq!(bits.number(1 + 1 + 3), Some(0b01101));
        let full_range = bits.bit().unwrap();
        assert!(bits.bit().unwrap());
        let mut code = || bits.number(8).unwrap() as u8;
        let colours = Colours {
            full_range,
            primaries: code(),
            transfer: code(),
            matrix: code(),
        };
        let mut rest = String::new();
        while let Some(bit) = bits.bit() {
            rest.push(if bit { '1' } else { '0' });
        }
        (colours, rest.trim_end_matches('0').to_owned())
    }

    #[test]
    fn the_colours_are_written_whatever_was_there() {
        for (rest, after) in [
            // No VUI: one with nothing else in it.
            (&[(0, 1)][..], "0000001"),
            // A VUI without colours; then no chroma place, no timing and so on.
            (&[(1, 1), (0, 3), (0b000001, 6), (0b1011, 4)], "00000110111"),
            // Square pixels, and other colours, which go.
            (
                &[
                    (1, 1),
                    (1, 1),
                    (1, 8),
                    (0, 1),
                    (1, 1),
                    (0b10101, 5),
                    (0x020202, 24),
                    (0b011, 3),
                ],
                "0111",
            ),
            // Only a range.
            (&[(1, 1), (0, 2), (1, 1), (0b10100, 5), (0, 6)], "0000001"),
        ] {
            let new = rewritten(&sps(rest), COLOURS).unwrap();
            assert_eq!(seen(&new), (COLOURS, after.to_owned()), "{rest:?}");
        }
    }

    #[test]
    fn only_the_sps_of_a_packet_changes() {
        let body = escaped(&sps(&[(0, 1)]));
        let mut packet = vec![0, 0, 0, 1, 9, 0x10, 0, 0, 0, 1, 0x67];
        packet.extend(&body);
        let tail = [0, 0, 0, 1, 0x68, 1, 2, 0, 0, 1, 0x65, 0x67, 0, 0, 3, 7];
        packet.extend(tail);
        let new = label(&packet, COLOURS).unwrap();
        assert_eq!(new[..11], packet[..11]);
        assert!(new.ends_with(&tail));
        assert_eq!(seen(&plain(&new[11..new.len() - tail.len()])).0, COLOURS);
        assert_eq!(label(&new, COLOURS).unwrap(), new, "nothing left to do");

        let without = [0, 0, 1, 0x41, 1, 2, 3];
        assert_eq!(label(&without, COLOURS).unwrap(), without);
        assert_eq!(label(&[0, 0, 1, 0x67, 77, 0, 31], COLOURS), None);
    }

    #[test]
    fn start_codes_stay_out_of_the_data() {
        for bytes in [&[0, 0, 1, 9][..], &[0, 0, 0, 0, 0, 3], &[1, 0, 0, 4]] {
            let safe = escaped(bytes);
            assert!(!safe.windows(3).any(|w| w[..2] == [0, 0] && w[2] < 3));
            assert_eq!(plain(&safe), bytes);
        }
    }

    #[test]
    fn scaling_lists_are_passed_over() {
        let mut high = Written::default();
        high.number(100, 8);
        high.number(40, 16);
        // id 0, 4:2:0, 8 and 8 bits, no bypass, lists: one of 16 with a first step only.
        for (value, bits) in [(1, 1), (0b010, 3), (0b11, 2), (0, 1), (1, 1), (1, 1)] {
            high.number(value, bits);
        }
        high.number(0b10000, 9); // +8: 16
        for _ in 0..15 {
            high.number(1, 1); // the same
        }
        high.number(0, 7);
        let rest = sps(&[(0, 1)]);
        let mut copy = Bits {
            bytes: &rest,
            at: 25,
        };
        high.copy(&mut copy, rest.len() * 8).unwrap();
        assert_eq!(seen(&rewritten(&high.bytes, COLOURS).unwrap()).0, COLOURS);
    }
}
