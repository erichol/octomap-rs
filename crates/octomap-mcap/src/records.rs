//! MCAP record layouts (spec v0, <https://mcap.dev/spec>) and a bounds-checked byte cursor.

use std::collections::BTreeMap;

use crate::error::{format_err, Result};

/// The 8-byte magic at the start and end of every MCAP file.
pub const MAGIC: &[u8; 8] = b"\x89MCAP0\r\n";

/// Record opcodes.
pub mod op {
    pub const HEADER: u8 = 0x01;
    pub const FOOTER: u8 = 0x02;
    pub const SCHEMA: u8 = 0x03;
    pub const CHANNEL: u8 = 0x04;
    pub const MESSAGE: u8 = 0x05;
    pub const CHUNK: u8 = 0x06;
    pub const MESSAGE_INDEX: u8 = 0x07;
    pub const CHUNK_INDEX: u8 = 0x08;
    pub const STATISTICS: u8 = 0x0B;
    pub const DATA_END: u8 = 0x0F;
}

/// Size of a footer record including its opcode and length prefix.
pub const FOOTER_RECORD_LEN: u64 = 1 + 8 + 20;

/// Little-endian cursor over a byte slice. Every read is bounds-checked.
pub struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return format_err(format!(
                "record truncated: need {n} bytes, {} left",
                self.remaining()
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// `uint32` length-prefixed UTF-8 string.
    pub fn string(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        match std::str::from_utf8(b) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => format_err("string is not valid UTF-8"),
        }
    }

    /// `uint32` length-prefixed byte array.
    pub fn bytes32(&mut self) -> Result<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }

    /// `uint64` length-prefixed byte array.
    pub fn bytes64(&mut self) -> Result<&'a [u8]> {
        let n = self.u64()?;
        if n > self.remaining() as u64 {
            return format_err("byte array longer than record");
        }
        self.take(n as usize)
    }

    pub fn rest(&mut self) -> &'a [u8] {
        let s = &self.buf[self.pos..];
        self.pos = self.buf.len();
        s
    }
}

/// A message schema (e.g. `sensor_msgs/msg/PointCloud2`, encoding `ros2msg`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schema {
    pub id: u16,
    pub name: String,
    pub encoding: String,
    pub data: Vec<u8>,
}

/// A channel: one topic with one schema and message encoding (e.g. `cdr`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Channel {
    pub id: u16,
    pub schema_id: u16,
    pub topic: String,
    pub message_encoding: String,
    pub metadata: BTreeMap<String, String>,
}

/// Location and time range of one chunk, from the summary section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkIndex {
    pub message_start_time: u64,
    pub message_end_time: u64,
    pub chunk_start_offset: u64,
    pub chunk_length: u64,
    /// Channel id -> file offset of that channel's message index record for this chunk.
    pub message_index_offsets: BTreeMap<u16, u64>,
    pub compression: String,
}

/// File-wide statistics, from the summary section.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Statistics {
    pub message_count: u64,
    pub message_start_time: u64,
    pub message_end_time: u64,
    pub channel_message_counts: BTreeMap<u16, u64>,
}

/// A decoded chunk header (records not yet decompressed).
pub struct ChunkHeader<'a> {
    pub message_start_time: u64,
    pub message_end_time: u64,
    pub uncompressed_size: u64,
    pub compression: String,
    pub records: &'a [u8],
}

pub fn parse_schema(c: &mut Cursor<'_>) -> Result<Schema> {
    Ok(Schema {
        id: c.u16()?,
        name: c.string()?,
        encoding: c.string()?,
        data: c.bytes32()?.to_vec(),
    })
}

pub fn parse_channel(c: &mut Cursor<'_>) -> Result<Channel> {
    let id = c.u16()?;
    let schema_id = c.u16()?;
    let topic = c.string()?;
    let message_encoding = c.string()?;
    let mut map = Cursor::new(c.bytes32()?);
    let mut metadata = BTreeMap::new();
    while map.remaining() > 0 {
        let k = map.string()?;
        let v = map.string()?;
        metadata.insert(k, v);
    }
    Ok(Channel {
        id,
        schema_id,
        topic,
        message_encoding,
        metadata,
    })
}

/// Fixed part of a message record: `(channel_id, sequence, log_time, publish_time)`.
pub fn parse_message_header(c: &mut Cursor<'_>) -> Result<(u16, u32, u64, u64)> {
    Ok((c.u16()?, c.u32()?, c.u64()?, c.u64()?))
}

pub fn parse_chunk<'a>(c: &mut Cursor<'a>) -> Result<ChunkHeader<'a>> {
    let message_start_time = c.u64()?;
    let message_end_time = c.u64()?;
    let uncompressed_size = c.u64()?;
    let _crc = c.u32()?;
    let compression = c.string()?;
    let records = c.bytes64()?;
    Ok(ChunkHeader {
        message_start_time,
        message_end_time,
        uncompressed_size,
        compression,
        records,
    })
}

pub fn parse_chunk_index(c: &mut Cursor<'_>) -> Result<ChunkIndex> {
    let message_start_time = c.u64()?;
    let message_end_time = c.u64()?;
    let chunk_start_offset = c.u64()?;
    let chunk_length = c.u64()?;
    let mut map = Cursor::new(c.bytes32()?);
    let mut message_index_offsets = BTreeMap::new();
    while map.remaining() > 0 {
        let ch = map.u16()?;
        let off = map.u64()?;
        message_index_offsets.insert(ch, off);
    }
    let _message_index_length = c.u64()?;
    let compression = c.string()?;
    let _compressed_size = c.u64()?;
    let _uncompressed_size = c.u64()?;
    Ok(ChunkIndex {
        message_start_time,
        message_end_time,
        chunk_start_offset,
        chunk_length,
        message_index_offsets,
        compression,
    })
}

pub fn parse_statistics(c: &mut Cursor<'_>) -> Result<Statistics> {
    let message_count = c.u64()?;
    let _schema_count = c.u16()?;
    let _channel_count = c.u32()?;
    let _attachment_count = c.u32()?;
    let _metadata_count = c.u32()?;
    let _chunk_count = c.u32()?;
    let message_start_time = c.u64()?;
    let message_end_time = c.u64()?;
    let mut map = Cursor::new(c.bytes32()?);
    let mut channel_message_counts = BTreeMap::new();
    while map.remaining() > 0 {
        let ch = map.u16()?;
        let n = map.u64()?;
        channel_message_counts.insert(ch, n);
    }
    Ok(Statistics {
        message_count,
        message_start_time,
        message_end_time,
        channel_message_counts,
    })
}

/// Decompresses chunk records. Supports `""` (none), `zstd` and `lz4` (frame format).
pub fn decompress(compression: &str, data: &[u8], uncompressed_size: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    // Refuse absurd sizes from corrupt headers before allocating.
    const MAX_CHUNK: u64 = 4 << 30;
    if uncompressed_size > MAX_CHUNK {
        return format_err(format!(
            "chunk claims {uncompressed_size} bytes uncompressed"
        ));
    }
    let mut out = Vec::with_capacity(uncompressed_size as usize);
    match compression {
        "" => out.extend_from_slice(data),
        "zstd" => {
            let mut dec = ruzstd::decoding::StreamingDecoder::new(data)
                .map_err(|e| crate::Error::Format(format!("zstd: {e}")))?;
            dec.read_to_end(&mut out)
                .map_err(|e| crate::Error::Format(format!("zstd: {e}")))?;
        }
        "lz4" => {
            lz4_flex::frame::FrameDecoder::new(data)
                .read_to_end(&mut out)
                .map_err(|e| crate::Error::Format(format!("lz4: {e}")))?;
        }
        other => return format_err(format!("unsupported chunk compression '{other}'")),
    }
    if out.len() as u64 != uncompressed_size {
        return format_err(format!(
            "chunk decompressed to {} bytes, header says {uncompressed_size}",
            out.len()
        ));
    }
    Ok(out)
}

/// Splits a buffer of concatenated records into `(opcode, body)` pairs.
pub fn records(buf: &[u8]) -> impl Iterator<Item = Result<(u8, &[u8])>> {
    let mut c = Cursor::new(buf);
    let mut failed = false;
    std::iter::from_fn(move || {
        if failed || c.remaining() == 0 {
            return None;
        }
        let r = (|| {
            let opcode = c.u8()?;
            let body = c.bytes64()?;
            Ok((opcode, body))
        })();
        failed = r.is_err();
        Some(r)
    })
}
