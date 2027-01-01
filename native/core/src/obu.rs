//! AV1 packets without the zeros that fill them up to a constant bitrate.
//!
//! Intel's encoder puts them at the end of the last tile. A tile ends in a one bit and
//! then zeros, as many as you like (AV1 specification, 8.2.4), and that tile's size is
//! what is left of its OBU. So they can go, if the size in front of the OBU is put right.

const TILE_GROUP: u8 = 4;
const FRAME: u8 = 6;

/// `None` if there is nothing to cut, or if the packet is not of the shape it knows.
pub(crate) fn without_padding(packet: &[u8]) -> Option<Vec<u8>> {
    let mut at = 0;
    loop {
        let header = *packet.get(at)?;
        let kind = header >> 3 & 15;
        if header & 2 == 0 {
            return None; // without its size
        }
        let size_at = at + 1 + (header >> 2 & 1) as usize;
        let (size, start) = read(packet, size_at)?;
        let end = start.checked_add(size)?;
        if end < packet.len() {
            at = end;
            continue;
        }
        if end > packet.len() || !matches!(kind, TILE_GROUP | FRAME) {
            return None;
        }
        let last = start + packet[start..].iter().rposition(|&b| b != 0)?;
        // One zero stays: the driver ends every packet in one.
        let keep = last + 2;
        if keep >= end {
            return None;
        }
        let mut cut = packet[..size_at].to_vec();
        write(&mut cut, keep - start);
        cut.extend_from_slice(&packet[start..keep]);
        return Some(cut);
    }
}

/// A number in LEB128, and where what follows it starts.
fn read(packet: &[u8], at: usize) -> Option<(usize, usize)> {
    let mut number = 0u64;
    for i in 0..8 {
        let byte = *packet.get(at + i)?;
        number |= ((byte & 127) as u64) << (7 * i);
        if byte & 128 == 0 {
            return Some((usize::try_from(number).ok()?, at + i + 1));
        }
    }
    None
}

fn write(to: &mut Vec<u8>, mut number: usize) {
    while number > 127 {
        to.push(number as u8 | 128);
        number >>= 7;
    }
    to.push(number as u8);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A temporal delimiter, and a frame with that content; its size in four bytes, as
    /// Intel's encoder writes it.
    fn packet(kind: u8, content: &[u8]) -> Vec<u8> {
        let size = content.len();
        let mut packet = vec![0x12, 0, kind << 3 | 2];
        packet.extend((0..3).map(|i| (size >> (7 * i)) as u8 | 128));
        packet.push((size >> 21) as u8);
        packet.extend(content);
        packet
    }

    #[test]
    fn the_zeros_go_and_the_size_is_right() {
        let content: Vec<u8> = (0..300).map(|i| (i % 7) as u8).chain([0x80]).collect();
        for zeros in [2, 3, 40_000] {
            let filled = packet(FRAME, &[&content[..], &vec![0; zeros]].concat());
            let cut = without_padding(&filled).unwrap();
            assert_eq!(cut[..3], filled[..3]);
            let (size, start) = read(&cut, 3).unwrap();
            assert_eq!(size, cut.len() - start);
            assert_eq!(cut[start..], [&content[..], &[0]].concat());
            assert_eq!(without_padding(&cut), None, "nothing is left to cut");
        }
    }

    #[test]
    fn anything_else_stays_as_it_is() {
        let filled = [1, 2, 0x80, 0, 0, 0];
        assert_eq!(without_padding(&packet(FRAME, &filled[..4])), None);
        assert_eq!(without_padding(&packet(1, &filled)), None, "not a tile");
        assert_eq!(without_padding(&packet(FRAME, &[0; 9])), None);
        assert_eq!(without_padding(&[]), None);
        let whole = packet(FRAME, &filled);
        for length in 1..whole.len() {
            assert_eq!(
                without_padding(&whole[..length]),
                None,
                "{length} bytes of it"
            );
        }
        assert_eq!(without_padding(&[0x30, 1, 0x80, 0, 0, 0]), None, "no size");
    }
}
