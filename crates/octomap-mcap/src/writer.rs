//! Minimal MCAP writer: uncompressed chunks, message indexes and a summary with chunk indexes
//! and statistics. It exists to generate test fixtures and synthetic recordings; files it
//! writes open in the official MCAP tools, Foxglove and Rerun.

use std::collections::BTreeMap;
use std::io::{self, Write};

use crate::records::{op, MAGIC};

#[derive(Default)]
struct Buf(Vec<u8>);

impl Buf {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.0.extend_from_slice(s.as_bytes());
    }
    fn bytes32(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b);
    }
    fn record(&mut self, opcode: u8, body: &[u8]) {
        self.u8(opcode);
        self.u64(body.len() as u64);
        self.0.extend_from_slice(body);
    }
}

struct OpenChunk {
    records: Buf,
    start: u64,
    end: u64,
    /// channel -> (log_time, offset within the uncompressed records)
    index: BTreeMap<u16, Vec<(u64, u64)>>,
}

/// Writes an MCAP file to any [`Write`] sink.
pub struct McapWriter<W: Write> {
    out: W,
    pos: u64,
    schemas: Vec<(u16, Vec<u8>)>,
    channels: Vec<(u16, Vec<u8>)>,
    chunk: Option<OpenChunk>,
    chunk_indexes: Vec<Vec<u8>>,
    channel_counts: BTreeMap<u16, u64>,
    message_count: u64,
    start: u64,
    end: u64,
    chunk_target: usize,
    next_schema: u16,
    next_channel: u16,
}

impl<W: Write> McapWriter<W> {
    /// Starts a file with profile `ros2`.
    pub fn new(out: W) -> io::Result<Self> {
        let mut w = Self {
            out,
            pos: 0,
            schemas: Vec::new(),
            channels: Vec::new(),
            chunk: None,
            chunk_indexes: Vec::new(),
            channel_counts: BTreeMap::new(),
            message_count: 0,
            start: u64::MAX,
            end: 0,
            chunk_target: 1 << 20,
            next_schema: 1,
            next_channel: 0,
        };
        w.emit_raw(MAGIC)?;
        let mut h = Buf::default();
        h.str("ros2");
        h.str("octomap-mcap");
        w.emit_record(op::HEADER, &h.0)?;
        Ok(w)
    }

    /// Target uncompressed chunk size in bytes (default 1 MiB).
    pub fn set_chunk_size(&mut self, bytes: usize) {
        self.chunk_target = bytes.max(1);
    }

    /// Registers a schema and returns its id.
    pub fn add_schema(&mut self, name: &str, encoding: &str, data: &[u8]) -> io::Result<u16> {
        let id = self.next_schema;
        self.next_schema += 1;
        let mut b = Buf::default();
        b.u16(id);
        b.str(name);
        b.str(encoding);
        b.bytes32(data);
        self.emit_record(op::SCHEMA, &b.0)?;
        self.schemas.push((id, b.0));
        Ok(id)
    }

    /// Registers a channel (topic) and returns its id.
    pub fn add_channel(&mut self, schema_id: u16, topic: &str, encoding: &str) -> io::Result<u16> {
        let id = self.next_channel;
        self.next_channel += 1;
        let mut b = Buf::default();
        b.u16(id);
        b.u16(schema_id);
        b.str(topic);
        b.str(encoding);
        b.u32(0); // empty metadata map
        self.emit_record(op::CHANNEL, &b.0)?;
        self.channels.push((id, b.0));
        Ok(id)
    }

    /// Appends a message. `log_time` and `publish_time` are in nanoseconds.
    pub fn write_message(
        &mut self,
        channel_id: u16,
        sequence: u32,
        log_time: u64,
        publish_time: u64,
        data: &[u8],
    ) -> io::Result<()> {
        let chunk = self.chunk.get_or_insert_with(|| OpenChunk {
            records: Buf::default(),
            start: u64::MAX,
            end: 0,
            index: BTreeMap::new(),
        });
        let offset = chunk.records.0.len() as u64;
        let mut b = Buf::default();
        b.u16(channel_id);
        b.u32(sequence);
        b.u64(log_time);
        b.u64(publish_time);
        b.0.extend_from_slice(data);
        chunk.records.record(op::MESSAGE, &b.0);
        chunk.start = chunk.start.min(log_time);
        chunk.end = chunk.end.max(log_time);
        chunk
            .index
            .entry(channel_id)
            .or_default()
            .push((log_time, offset));
        self.start = self.start.min(log_time);
        self.end = self.end.max(log_time);
        self.message_count += 1;
        *self.channel_counts.entry(channel_id).or_default() += 1;
        if chunk.records.0.len() >= self.chunk_target {
            self.flush_chunk()?;
        }
        Ok(())
    }

    fn flush_chunk(&mut self) -> io::Result<()> {
        let Some(chunk) = self.chunk.take() else {
            return Ok(());
        };
        let chunk_start = self.pos;
        let mut b = Buf::default();
        b.u64(chunk.start);
        b.u64(chunk.end);
        b.u64(chunk.records.0.len() as u64);
        b.u32(0); // CRC not computed
        b.str("");
        b.u64(chunk.records.0.len() as u64);
        b.0.extend_from_slice(&chunk.records.0);
        self.emit_record(op::CHUNK, &b.0)?;
        let chunk_len = self.pos - chunk_start;

        let index_start = self.pos;
        let mut offsets = Buf::default();
        for (&ch, entries) in &chunk.index {
            offsets.u16(ch);
            offsets.u64(self.pos);
            let mut m = Buf::default();
            m.u16(ch);
            m.u32((entries.len() * 16) as u32);
            for &(t, off) in entries {
                m.u64(t);
                m.u64(off);
            }
            self.emit_record(op::MESSAGE_INDEX, &m.0)?;
        }
        let index_len = self.pos - index_start;

        let mut ci = Buf::default();
        ci.u64(chunk.start);
        ci.u64(chunk.end);
        ci.u64(chunk_start);
        ci.u64(chunk_len);
        ci.bytes32(&offsets.0);
        ci.u64(index_len);
        ci.str("");
        ci.u64(chunk.records.0.len() as u64);
        ci.u64(chunk.records.0.len() as u64);
        self.chunk_indexes.push(ci.0);
        Ok(())
    }

    /// Writes the summary and footer and returns the sink.
    pub fn finish(mut self) -> io::Result<W> {
        self.flush_chunk()?;
        let mut de = Buf::default();
        de.u32(0);
        self.emit_record(op::DATA_END, &de.0)?;

        let summary_start = self.pos;
        for (_, body) in std::mem::take(&mut self.schemas) {
            self.emit_record(op::SCHEMA, &body)?;
        }
        for (_, body) in std::mem::take(&mut self.channels) {
            self.emit_record(op::CHANNEL, &body)?;
        }
        let mut st = Buf::default();
        st.u64(self.message_count);
        st.u16(self.next_schema - 1);
        st.u32(self.next_channel as u32);
        st.u32(0);
        st.u32(0);
        st.u32(self.chunk_indexes.len() as u32);
        st.u64(if self.message_count == 0 {
            0
        } else {
            self.start
        });
        st.u64(self.end);
        let mut counts = Buf::default();
        for (&ch, &n) in &self.channel_counts {
            counts.u16(ch);
            counts.u64(n);
        }
        st.bytes32(&counts.0);
        self.emit_record(op::STATISTICS, &st.0)?;
        for body in std::mem::take(&mut self.chunk_indexes) {
            self.emit_record(op::CHUNK_INDEX, &body)?;
        }

        let mut ft = Buf::default();
        ft.u64(summary_start);
        ft.u64(0); // no summary offset section
        ft.u32(0); // CRC not computed
        self.emit_record(op::FOOTER, &ft.0)?;
        self.emit_raw(MAGIC)?;
        self.out.flush()?;
        Ok(self.out)
    }

    fn emit_raw(&mut self, b: &[u8]) -> io::Result<()> {
        self.out.write_all(b)?;
        self.pos += b.len() as u64;
        Ok(())
    }

    fn emit_record(&mut self, opcode: u8, body: &[u8]) -> io::Result<()> {
        let mut hdr = [0u8; 9];
        hdr[0] = opcode;
        hdr[1..].copy_from_slice(&(body.len() as u64).to_le_bytes());
        self.emit_raw(&hdr)?;
        self.emit_raw(body)
    }
}
