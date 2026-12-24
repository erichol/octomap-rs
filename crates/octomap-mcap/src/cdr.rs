//! ROS 2 CDR (XCDR1, plain) reader and writer.
//!
//! A serialized message starts with a 4-byte encapsulation header: `[0x00, 0x01, _, _]` is
//! little-endian, `[0x00, 0x00, _, _]` big-endian. Primitive alignment is relative to the byte
//! *after* that header.

use crate::error::{decode_err, Result};

/// Zero-copy CDR reader over one serialized message.
pub struct CdrReader<'a> {
    buf: &'a [u8],
    pos: usize,
    little: bool,
}

impl<'a> CdrReader<'a> {
    /// Validates the encapsulation header and positions the reader after it.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        if data.len() < 4 {
            return decode_err("CDR payload shorter than its 4-byte header");
        }
        let little = match (data[0], data[1]) {
            (0x00, 0x01) => true,
            (0x00, 0x00) => false,
            (a, b) => {
                return decode_err(format!(
                    "unsupported CDR encapsulation 0x{a:02x}{b:02x} (only plain CDR is supported)"
                ))
            }
        };
        Ok(Self {
            buf: &data[4..],
            pos: 0,
            little,
        })
    }

    pub fn is_little_endian(&self) -> bool {
        self.little
    }

    fn align(&mut self, n: usize) {
        self.pos = (self.pos + n - 1) & !(n - 1);
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos > self.buf.len() || n > self.buf.len() - self.pos {
            return decode_err(format!(
                "CDR payload truncated at byte {} (needed {n} more)",
                self.pos
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.align(N);
        Ok(self.take(N)?.try_into().unwrap())
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn bool(&mut self) -> Result<bool> {
        Ok(self.u8()? != 0)
    }

    pub fn u32(&mut self) -> Result<u32> {
        let b = self.arr::<4>()?;
        Ok(if self.little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    pub fn f64(&mut self) -> Result<f64> {
        let b = self.arr::<8>()?;
        Ok(if self.little {
            f64::from_le_bytes(b)
        } else {
            f64::from_be_bytes(b)
        })
    }

    /// A string: `uint32` length including the NUL terminator, then the bytes.
    pub fn string(&mut self) -> Result<&'a str> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        let b = b.strip_suffix(&[0]).unwrap_or(b);
        std::str::from_utf8(b).or_else(|_| decode_err("CDR string is not valid UTF-8"))
    }

    /// A `sequence<uint8>`: `uint32` length then raw bytes.
    pub fn byte_seq(&mut self) -> Result<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }

    /// A `builtin_interfaces/msg/Time` as nanoseconds (negative times clamp to 0).
    pub fn time_ns(&mut self) -> Result<u64> {
        let sec = self.i32()?;
        let nsec = self.u32()?;
        Ok((sec.max(0) as u64) * 1_000_000_000 + nsec as u64)
    }
}

/// Little-endian CDR writer (used for fixtures and synthetic recordings).
pub struct CdrWriter {
    buf: Vec<u8>,
}

impl Default for CdrWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl CdrWriter {
    pub fn new() -> Self {
        Self {
            buf: vec![0x00, 0x01, 0x00, 0x00],
        }
    }

    fn align(&mut self, n: usize) {
        while !(self.buf.len() - 4).is_multiple_of(n) {
            self.buf.push(0);
        }
    }

    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn u32(&mut self, v: u32) {
        self.align(4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn i32(&mut self, v: i32) {
        self.u32(v as u32);
    }

    pub fn f64(&mut self, v: f64) {
        self.align(8);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn string(&mut self, s: &str) {
        self.u32(s.len() as u32 + 1);
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
    }

    pub fn byte_seq(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    pub fn time_ns(&mut self, ns: u64) {
        self.i32((ns / 1_000_000_000) as i32);
        self.u32((ns % 1_000_000_000) as u32);
    }

    pub fn finish(self) -> Vec<u8> {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_with_alignment() {
        let mut w = CdrWriter::new();
        w.u8(7);
        w.f64(1.5);
        w.string("map");
        w.u8(1);
        w.u32(42);
        w.time_ns(3_000_000_007);
        let data = w.finish();
        // u8 at 0, f64 aligned to 8.
        assert_eq!(data.len() % 4, 0);
        let mut r = CdrReader::new(&data).unwrap();
        assert_eq!(r.u8().unwrap(), 7);
        assert_eq!(r.f64().unwrap(), 1.5);
        assert_eq!(r.string().unwrap(), "map");
        assert!(r.bool().unwrap());
        assert_eq!(r.u32().unwrap(), 42);
        assert_eq!(r.time_ns().unwrap(), 3_000_000_007);
        assert!(r.u32().is_err());
    }

    #[test]
    fn big_endian_and_bad_headers() {
        let data = [0x00, 0x00, 0, 0, 0, 0, 0, 5];
        let mut r = CdrReader::new(&data).unwrap();
        assert!(!r.is_little_endian());
        assert_eq!(r.u32().unwrap(), 5);
        assert!(CdrReader::new(&[0x00, 0x07, 0, 0]).is_err());
        assert!(CdrReader::new(&[0x00]).is_err());
        // String length larger than buffer.
        assert!(CdrReader::new(&[0, 1, 0, 0, 255, 255, 255, 255])
            .unwrap()
            .string()
            .is_err());
    }
}
