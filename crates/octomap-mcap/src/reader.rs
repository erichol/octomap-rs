//! Streaming MCAP reader.
//!
//! The file is never loaded whole. With a summary section (every file written by `ros2 bag
//! record` or the official MCAP writers), only the chunks that overlap the requested time range
//! and contain a requested channel are read and decompressed. Files without a summary are
//! scanned once on open, skipping message payloads, and then read linearly.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::{format_err, Result};
use crate::records::{self, op, Channel, ChunkIndex, Cursor, Schema, Statistics, MAGIC};

/// One message, borrowed from a decompressed chunk or a read buffer.
#[derive(Clone, Copy, Debug)]
pub struct Message<'a> {
    pub channel_id: u16,
    pub sequence: u32,
    /// Time the message was recorded, in nanoseconds (usually since the Unix epoch).
    pub log_time: u64,
    pub publish_time: u64,
    pub data: &'a [u8],
}

/// Which messages [`McapReader::for_each_message`] visits.
#[derive(Clone, Debug)]
pub struct Filter {
    /// Channel ids to visit; `None` visits every channel.
    pub channels: Option<BTreeSet<u16>>,
    /// Inclusive log-time range in nanoseconds.
    pub start_ns: u64,
    pub end_ns: u64,
}

impl Filter {
    /// Every message on the given channels.
    pub fn channels(ids: impl IntoIterator<Item = u16>) -> Self {
        Self {
            channels: Some(ids.into_iter().collect()),
            start_ns: 0,
            end_ns: u64::MAX,
        }
    }

    /// Restricts the filter to the inclusive log-time range `[start_ns, end_ns]`.
    pub fn time_range(mut self, start_ns: u64, end_ns: u64) -> Self {
        self.start_ns = start_ns;
        self.end_ns = end_ns;
        self
    }

    fn wants_channel(&self, id: u16) -> bool {
        self.channels.as_ref().is_none_or(|c| c.contains(&id))
    }

    fn wants_time(&self, t: u64) -> bool {
        t >= self.start_ns && t <= self.end_ns
    }

    fn overlaps(&self, start: u64, end: u64) -> bool {
        start <= self.end_ns && end >= self.start_ns
    }
}

/// An open MCAP file.
pub struct McapReader {
    path: PathBuf,
    file: BufReader<File>,
    file_size: u64,
    schemas: BTreeMap<u16, Schema>,
    channels: BTreeMap<u16, Channel>,
    chunk_indexes: Vec<ChunkIndex>,
    stats: Statistics,
    indexed: bool,
}

impl McapReader {
    /// Opens `path`, validates the magic bytes and loads the summary (or scans the file once
    /// when it has none).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let f = File::open(&path)?;
        let file_size = f.metadata()?.len();
        let mut file = BufReader::with_capacity(1 << 16, f);

        let mut magic = [0u8; 8];
        if file_size < 8 || file.read_exact(&mut magic).is_err() || &magic != MAGIC {
            return format_err("file does not start with the MCAP magic bytes");
        }

        let mut reader = Self {
            path,
            file,
            file_size,
            schemas: BTreeMap::new(),
            channels: BTreeMap::new(),
            chunk_indexes: Vec::new(),
            stats: Statistics::default(),
            indexed: false,
        };
        let summary_loaded = reader.load_summary().unwrap_or(false);
        if !summary_loaded {
            reader.scan_linear()?;
        }
        Ok(reader)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    pub fn schemas(&self) -> &BTreeMap<u16, Schema> {
        &self.schemas
    }

    pub fn channels(&self) -> &BTreeMap<u16, Channel> {
        &self.channels
    }

    /// Message counts and time range. Exact for files with a summary or after a linear scan.
    pub fn statistics(&self) -> &Statistics {
        &self.stats
    }

    /// `true` when reads can seek straight to the relevant chunks.
    pub fn is_indexed(&self) -> bool {
        self.indexed
    }

    /// The schema name of a channel (`""` for schemaless channels).
    pub fn schema_name(&self, channel: &Channel) -> &str {
        self.schemas
            .get(&channel.schema_id)
            .map(|s| s.name.as_str())
            .unwrap_or("")
    }

    /// Ids of all channels publishing on `topic`.
    pub fn channels_for_topic(&self, topic: &str) -> Vec<u16> {
        self.channels
            .values()
            .filter(|c| c.topic == topic)
            .map(|c| c.id)
            .collect()
    }

    /// Ids of all channels whose schema is `schema_name`.
    pub fn channels_with_schema(&self, schema_name: &str) -> Vec<u16> {
        self.channels
            .values()
            .filter(|c| self.schema_name(c) == schema_name)
            .map(|c| c.id)
            .collect()
    }

    /// Calls `f` for every message that passes `filter`, in file order (which within a chunk is
    /// not guaranteed to be time order: sort if you need it).
    pub fn for_each_message<F>(&mut self, filter: &Filter, mut f: F) -> Result<()>
    where
        F: FnMut(&Channel, &Message<'_>) -> Result<()>,
    {
        if self.indexed {
            let mut chunks: Vec<ChunkIndex> = self
                .chunk_indexes
                .iter()
                .filter(|ci| filter.overlaps(ci.message_start_time, ci.message_end_time))
                .filter(|ci| {
                    ci.message_index_offsets.is_empty()
                        || ci
                            .message_index_offsets
                            .keys()
                            .any(|&id| filter.wants_channel(id))
                })
                .cloned()
                .collect();
            chunks.sort_by_key(|ci| (ci.message_start_time, ci.chunk_start_offset));
            let mut buf = Vec::new();
            for ci in &chunks {
                if ci.chunk_start_offset + ci.chunk_length > self.file_size {
                    return format_err("chunk index points past the end of the file");
                }
                self.file.seek(SeekFrom::Start(ci.chunk_start_offset))?;
                buf.resize(ci.chunk_length as usize, 0);
                self.file.read_exact(&mut buf)?;
                let mut c = Cursor::new(&buf);
                if c.u8()? != op::CHUNK {
                    return format_err("chunk index does not point at a chunk record");
                }
                let body = c.bytes64()?;
                process_chunk(body, filter, &mut self.schemas, &mut self.channels, &mut f)?;
            }
            Ok(())
        } else {
            self.linear(Some(filter), &mut f)
        }
    }

    /// Reads the summary section. Returns `Ok(false)` if the file has none or it lacks a chunk
    /// index for chunked data.
    fn load_summary(&mut self) -> Result<bool> {
        if self.file_size < 8 + 8 + records::FOOTER_RECORD_LEN {
            return Ok(false);
        }
        let footer_pos = self.file_size - 8 - records::FOOTER_RECORD_LEN;
        self.file.seek(SeekFrom::Start(footer_pos))?;
        let mut tail = [0u8; (records::FOOTER_RECORD_LEN + 8) as usize];
        self.file.read_exact(&mut tail)?;
        if &tail[tail.len() - 8..] != MAGIC || tail[0] != op::FOOTER {
            return Ok(false);
        }
        let mut c = Cursor::new(&tail[9..]);
        let summary_start = c.u64()?;
        if summary_start == 0 || summary_start >= footer_pos {
            return Ok(false);
        }
        let mut summary = vec![0u8; (footer_pos - summary_start) as usize];
        self.file.seek(SeekFrom::Start(summary_start))?;
        self.file.read_exact(&mut summary)?;

        let mut stats = None;
        for rec in records::records(&summary) {
            let (opcode, body) = rec?;
            let mut c = Cursor::new(body);
            match opcode {
                op::SCHEMA => {
                    let s = records::parse_schema(&mut c)?;
                    self.schemas.insert(s.id, s);
                }
                op::CHANNEL => {
                    let ch = records::parse_channel(&mut c)?;
                    self.channels.insert(ch.id, ch);
                }
                op::CHUNK_INDEX => self.chunk_indexes.push(records::parse_chunk_index(&mut c)?),
                op::STATISTICS => stats = Some(records::parse_statistics(&mut c)?),
                _ => {}
            }
        }

        if self.chunk_indexes.is_empty() {
            // Unchunked file (or empty): fall back to a linear scan for message access.
            self.schemas.clear();
            self.channels.clear();
            return Ok(false);
        }
        self.indexed = true;
        self.stats = match stats {
            Some(s) => s,
            None => self.stats_from_message_indexes()?,
        };
        Ok(true)
    }

    /// Message counts from per-chunk message index records (used when there is no statistics
    /// record). Each index entry is 16 bytes.
    fn stats_from_message_indexes(&mut self) -> Result<Statistics> {
        let mut s = Statistics {
            message_start_time: u64::MAX,
            ..Default::default()
        };
        let indexes = self.chunk_indexes.clone();
        for ci in &indexes {
            s.message_start_time = s.message_start_time.min(ci.message_start_time);
            s.message_end_time = s.message_end_time.max(ci.message_end_time);
            for (&ch, &off) in &ci.message_index_offsets {
                self.file.seek(SeekFrom::Start(off))?;
                let mut hdr = [0u8; 1 + 8 + 2 + 4];
                self.file.read_exact(&mut hdr)?;
                if hdr[0] != op::MESSAGE_INDEX {
                    return format_err("message index offset does not point at a message index");
                }
                let n = u32::from_le_bytes(hdr[11..15].try_into().unwrap()) as u64 / 16;
                *s.channel_message_counts.entry(ch).or_default() += n;
                s.message_count += n;
            }
        }
        if s.message_count == 0 {
            s.message_start_time = 0;
        }
        Ok(s)
    }

    /// One pass over the data section that collects schemas, channels and statistics.
    fn scan_linear(&mut self) -> Result<()> {
        let mut stats = Statistics {
            message_start_time: u64::MAX,
            ..Default::default()
        };
        self.linear(None, &mut |_, m| {
            stats.message_count += 1;
            stats.message_start_time = stats.message_start_time.min(m.log_time);
            stats.message_end_time = stats.message_end_time.max(m.log_time);
            *stats
                .channel_message_counts
                .entry(m.channel_id)
                .or_default() += 1;
            Ok(())
        })?;
        if stats.message_count == 0 {
            stats.message_start_time = 0;
        }
        self.stats = stats;
        Ok(())
    }

    /// Walks the data section record by record. With `filter == None` message payloads are
    /// skipped (only the callback's metadata is meaningful: `data` is empty).
    fn linear<F>(&mut self, filter: Option<&Filter>, f: &mut F) -> Result<()>
    where
        F: FnMut(&Channel, &Message<'_>) -> Result<()>,
    {
        let all = Filter {
            channels: None,
            start_ns: 0,
            end_ns: u64::MAX,
        };
        let want_data = filter.is_some();
        let filter = filter.unwrap_or(&all);
        self.file.seek(SeekFrom::Start(8))?;
        let mut pos = 8u64;
        let mut buf = Vec::new();
        loop {
            let mut hdr = [0u8; 9];
            if pos + 9 > self.file_size || self.file.read_exact(&mut hdr).is_err() {
                break;
            }
            let opcode = hdr[0];
            let len = u64::from_le_bytes(hdr[1..9].try_into().unwrap());
            pos += 9;
            if pos + len > self.file_size {
                return format_err(format!(
                    "record at offset {} runs past the end of the file",
                    pos - 9
                ));
            }
            match opcode {
                op::MESSAGE if len >= 22 => {
                    let mut fixed = [0u8; 22];
                    self.file.read_exact(&mut fixed)?;
                    let (channel_id, sequence, log_time, publish_time) =
                        records::parse_message_header(&mut Cursor::new(&fixed))?;
                    let rest = len - 22;
                    let wanted = filter.wants_channel(channel_id) && filter.wants_time(log_time);
                    if wanted && want_data {
                        buf.resize(rest as usize, 0);
                        self.file.read_exact(&mut buf)?;
                    } else {
                        self.file.seek_relative(rest as i64)?;
                        buf.clear();
                    }
                    if wanted {
                        if let Some(ch) = self.channels.get(&channel_id) {
                            f(
                                ch,
                                &Message {
                                    channel_id,
                                    sequence,
                                    log_time,
                                    publish_time,
                                    data: &buf,
                                },
                            )?;
                        }
                    }
                }
                op::CHUNK if len >= 16 => {
                    let mut times = [0u8; 16];
                    self.file.read_exact(&mut times)?;
                    let start = u64::from_le_bytes(times[0..8].try_into().unwrap());
                    let end = u64::from_le_bytes(times[8..16].try_into().unwrap());
                    // A full scan (no filter) must still look inside every chunk for channels.
                    if want_data && !filter.overlaps(start, end) {
                        self.file.seek_relative((len - 16) as i64)?;
                    } else {
                        buf.resize(len as usize, 0);
                        buf[..16].copy_from_slice(&times);
                        self.file.read_exact(&mut buf[16..])?;
                        process_chunk(&buf, filter, &mut self.schemas, &mut self.channels, f)?;
                    }
                }
                op::SCHEMA | op::CHANNEL => {
                    buf.resize(len as usize, 0);
                    self.file.read_exact(&mut buf)?;
                    let mut c = Cursor::new(&buf);
                    if opcode == op::SCHEMA {
                        let s = records::parse_schema(&mut c)?;
                        self.schemas.entry(s.id).or_insert(s);
                    } else {
                        let ch = records::parse_channel(&mut c)?;
                        self.channels.entry(ch.id).or_insert(ch);
                    }
                }
                op::DATA_END | op::FOOTER => break,
                _ => self.file.seek_relative(len as i64)?,
            }
            pos += len;
        }
        Ok(())
    }
}

/// Decompresses one chunk record body and visits its messages.
fn process_chunk<F>(
    body: &[u8],
    filter: &Filter,
    schemas: &mut BTreeMap<u16, Schema>,
    channels: &mut BTreeMap<u16, Channel>,
    f: &mut F,
) -> Result<()>
where
    F: FnMut(&Channel, &Message<'_>) -> Result<()>,
{
    let chunk = records::parse_chunk(&mut Cursor::new(body))?;
    let data = records::decompress(&chunk.compression, chunk.records, chunk.uncompressed_size)?;
    for rec in records::records(&data) {
        let (opcode, body) = rec?;
        let mut c = Cursor::new(body);
        match opcode {
            op::MESSAGE => {
                let (channel_id, sequence, log_time, publish_time) =
                    records::parse_message_header(&mut c)?;
                if !filter.wants_channel(channel_id) || !filter.wants_time(log_time) {
                    continue;
                }
                if let Some(ch) = channels.get(&channel_id) {
                    f(
                        ch,
                        &Message {
                            channel_id,
                            sequence,
                            log_time,
                            publish_time,
                            data: c.rest(),
                        },
                    )?;
                }
            }
            op::SCHEMA => {
                let s = records::parse_schema(&mut c)?;
                schemas.entry(s.id).or_insert(s);
            }
            op::CHANNEL => {
                let ch = records::parse_channel(&mut c)?;
                channels.entry(ch.id).or_insert(ch);
            }
            _ => {}
        }
    }
    Ok(())
}
