//! Full-probability `.ot` (OcTree) binary serialization and deserialization compatible with
//! upstream OctoMap 1.10 (`AbstractOcTree::write` / `read`, ROS 2 `octomap_full`).
//!
//! Directly reads & writes `OctetBlock`s (zero child hash lookups for leaf children!).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use byteorder::{ByteOrder, LittleEndian};
use core::fmt;

use crate::key::TREE_DEPTH;
use crate::morton::MortonKey;
use crate::octree::OcTree;
use crate::storage::{shard_id_for_key, OctetBlock, SplitList, SHARD_DEPTH};

/// Exact upstream `.ot` full-tree file header magic line.
pub const OT_FILE_HEADER: &str = "# Octomap OcTree file";

/// Errors returned during `.ot` full-tree serialization or deserialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OtError {
    InvalidHeader,
    MalformedHeader(String),
    TreeTypeMismatch {
        expected: String,
        actual: String,
    },
    InvalidResolution,
    UnexpectedEof,
    MaxDepthExceeded,
    SizeMismatch {
        expected: usize,
        actual: usize,
    },
    #[cfg(feature = "std")]
    Io(String),
}

impl fmt::Display for OtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => write!(f, "invalid .ot header magic"),
            Self::MalformedHeader(msg) => write!(f, "malformed .ot header: {msg}"),
            Self::TreeTypeMismatch { expected, actual } => {
                write!(
                    f,
                    "tree type mismatch: expected `{expected}`, got `{actual}`"
                )
            }
            Self::InvalidResolution => write!(f, "invalid resolution in .ot header"),
            Self::UnexpectedEof => write!(f, "unexpected EOF while reading .ot binary body"),
            Self::MaxDepthExceeded => write!(f, "octree depth exceeded maximum (16)"),
            Self::SizeMismatch { expected, actual } => {
                write!(
                    f,
                    "tree size mismatch: expected {expected} nodes, read {actual}"
                )
            }
            #[cfg(feature = "std")]
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for OtError {}

#[cfg(feature = "std")]
impl From<std::io::Error> for OtError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(format!("{err}"))
    }
}

/// Parsed metadata from an `.ot` ASCII header.
#[derive(Clone, Debug)]
pub struct OtHeader<'a> {
    pub id: &'a str,
    pub size: usize,
    pub resolution: f64,
    pub body: &'a [u8],
}

/// Parses an upstream `.ot` ASCII header and returns the tree `id`, `size`, `resolution`, and body slice.
pub fn parse_ot_header(data: &[u8]) -> Result<OtHeader<'_>, OtError> {
    let first_nl = data
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(OtError::InvalidHeader)?;
    let first_line = core::str::from_utf8(&data[..first_nl])
        .unwrap_or("")
        .trim_end_matches('\r');

    if !first_line.starts_with(OT_FILE_HEADER) && !first_line.starts_with("# OctoMap OcTree file") {
        return Err(OtError::InvalidHeader);
    }

    let mut pos = first_nl + 1;
    let mut id: Option<&str> = None;
    let mut size: Option<usize> = None;
    let mut res: Option<f64> = None;
    let mut saw_data = false;

    while pos < data.len() {
        let rel_nl = data[pos..].iter().position(|&b| b == b'\n');
        let line_end = match rel_nl {
            Some(rel) => pos + rel,
            None => data.len(),
        };
        let line = core::str::from_utf8(&data[pos..line_end])
            .map_err(|_| OtError::MalformedHeader(String::from("non-UTF8 header line")))?
            .trim();
        pos = if rel_nl.is_some() {
            line_end + 1
        } else {
            data.len()
        };

        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(token) = parts.next() else {
            continue;
        };

        match token {
            "data" => {
                saw_data = true;
                break;
            }
            "id" => {
                let raw_id = parts
                    .next()
                    .ok_or_else(|| OtError::MalformedHeader(String::from("missing id")))?;
                id = Some(if raw_id == "1" { "OcTree" } else { raw_id });
            }
            "size" => {
                let raw = parts
                    .next()
                    .ok_or_else(|| OtError::MalformedHeader(String::from("missing size")))?;
                size =
                    Some(raw.parse::<usize>().map_err(|_| {
                        OtError::MalformedHeader(String::from("invalid size integer"))
                    })?);
            }
            "res" => {
                let raw = parts
                    .next()
                    .ok_or_else(|| OtError::MalformedHeader(String::from("missing res")))?;
                res =
                    Some(raw.parse::<f64>().map_err(|_| {
                        OtError::MalformedHeader(String::from("invalid res float"))
                    })?);
            }
            _ => {}
        }
    }

    if !saw_data {
        return Err(OtError::MalformedHeader(String::from(
            "missing data marker",
        )));
    }
    let id = id.ok_or_else(|| OtError::MalformedHeader(String::from("missing id field")))?;
    let resolution = res.ok_or(OtError::InvalidResolution)?;
    if resolution <= 0.0 || !resolution.is_finite() {
        return Err(OtError::InvalidResolution);
    }

    Ok(OtHeader {
        id,
        size: size.unwrap_or(0),
        resolution,
        body: &data[pos..],
    })
}

pub(crate) fn format_ot_header(tree_type: &str, size: usize, resolution: f64) -> String {
    format!(
        "{OT_FILE_HEADER}\n\
         # (feel free to add / change comments, but leave the first line as it is!)\n\
         #\n\
         id {tree_type}\n\
         size {size}\n\
         res {resolution}\n\
         data\n"
    )
}

impl OcTree {
    /// Serializes the full probabilistic tree (exact `f32` `log_odds` for every node)
    /// into upstream-compatible `.ot` bytes using `OctetBlock` fast traversal.
    pub fn to_ot_bytes(&self) -> Vec<u8> {
        let size = self.len();
        let mut out = Vec::with_capacity(128 + size * 5);
        let header = format_ot_header("OcTree", size, self.resolution());
        out.extend_from_slice(header.as_bytes());

        if self.storage.root_exists {
            let root = (MortonKey::ROOT, self.storage.root_log_odds);
            self.storage
                .write_nodes(root, &mut out, |(key, log_odds), out, split| {
                    self.write_ot_node(key, log_odds, out, split);
                });
        }

        out
    }

    fn write_ot_node(
        &self,
        key: MortonKey,
        log_odds: f32,
        out: &mut Vec<u8>,
        mut split: Option<&mut SplitList<(MortonKey, f32)>>,
    ) {
        if key.depth() == SHARD_DEPTH {
            if let Some(split) = split {
                split.push((out.len(), (key, log_odds)));
                return;
            }
        }
        out.extend_from_slice(&log_odds.to_le_bytes());

        let Some(blk) = self.storage.get_block(key) else {
            out.push(0);
            return;
        };

        out.push(blk.child_mask);

        let mut m = blk.child_mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            m &= m - 1;
            let child_lo = blk.log_odds[i as usize];
            if blk.is_internal(i) {
                self.write_ot_node(key.child(i), child_lo, out, split.as_deref_mut());
            } else {
                // Leaf child: emit directly from OctetBlock with ZERO extra hash lookups!
                out.extend_from_slice(&child_lo.to_le_bytes());
                out.push(0);
            }
        }
    }

    /// Parses an upstream-compatible `.ot` byte slice (`id OcTree`) directly into `OctetBlock`s.
    pub fn from_ot_bytes(data: &[u8]) -> Result<Self, OtError> {
        let hdr = parse_ot_header(data)?;
        if hdr.id != "OcTree" {
            return Err(OtError::TreeTypeMismatch {
                expected: String::from("OcTree"),
                actual: String::from(hdr.id),
            });
        }

        // Guard against untrusted headers claiming huge `size` on a tiny payload (OOM DoS).
        // Every `.ot` OcTree node occupies exactly 5 bytes (f32 log_odds + u8 child_mask).
        if hdr.size > hdr.body.len() / 5 {
            return Err(OtError::UnexpectedEof);
        }

        let mut tree = Self::with_capacity(hdr.resolution, hdr.size);
        if hdr.size > 0 {
            let mut cursor = 0usize;
            let (root_lo, has_kids) = tree.read_ot_node(MortonKey::ROOT, hdr.body, &mut cursor)?;
            tree.storage.root_exists = true;
            tree.storage.root_log_odds = root_lo;
            if !has_kids {
                tree.storage.adjust_top_pruned(0, false, true);
                tree.storage.expand_bbox_for_morton(MortonKey::ROOT);
            }
        }

        let actual = tree.len();
        if actual != hdr.size {
            return Err(OtError::SizeMismatch {
                expected: hdr.size,
                actual,
            });
        }

        Ok(tree)
    }

    fn read_ot_node(
        &mut self,
        key: MortonKey,
        body: &[u8],
        cursor: &mut usize,
    ) -> Result<(f32, bool), OtError> {
        if *cursor + 5 > body.len() {
            return Err(OtError::UnexpectedEof);
        }
        let log_odds = LittleEndian::read_f32(&body[*cursor..*cursor + 4]);
        let child_mask = body[*cursor + 4];
        *cursor += 5;

        let depth = key.depth();
        if depth >= TREE_DEPTH && child_mask != 0 {
            return Err(OtError::MaxDepthExceeded);
        }

        if child_mask == 0 {
            return Ok((log_odds, false));
        }

        let mut blk = OctetBlock::empty();
        blk.child_mask = child_mask;
        let child_depth = depth + 1;

        let mut m = child_mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            m &= m - 1;
            let ck = key.child(i);
            let (child_lo, child_has_kids) = self.read_ot_node(ck, body, cursor)?;
            blk.log_odds[i as usize] = child_lo;
            if child_has_kids {
                blk.internal_mask |= 1u8 << i;
            } else {
                self.storage.expand_bbox_for_morton(ck);
                if child_depth < TREE_DEPTH {
                    if child_depth <= SHARD_DEPTH {
                        self.storage.adjust_top_pruned(child_depth, false, true);
                    } else {
                        self.storage.shards[shard_id_for_key(key)].adjust_pruned(
                            child_depth,
                            false,
                            true,
                        );
                    }
                }
            }
        }

        self.storage.insert_block(key, blk);
        Ok((log_odds, true))
    }

    /// Encodes the raw full-probability `.ot` payload (without ASCII header) directly compatible
    /// with ROS 2 `octomap_msgs/msg/Octomap.data` when `binary = false`.
    pub fn to_ros_msg_full(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len() * 5);
        if self.storage.root_exists {
            let root = (MortonKey::ROOT, self.storage.root_log_odds);
            self.storage
                .write_nodes(root, &mut out, |(key, log_odds), out, split| {
                    self.write_ot_node(key, log_odds, out, split);
                });
        }
        out
    }

    /// Decodes a ROS 2 `octomap_msgs/msg/Octomap` full-probability payload (`binary = false`).
    pub fn from_ros_msg_full(resolution: f64, data: &[u8]) -> Result<Self, OtError> {
        if resolution <= 0.0 || !resolution.is_finite() {
            return Err(OtError::InvalidResolution);
        }
        let mut tree = Self::with_capacity(resolution, data.len() / 5);
        if !data.is_empty() {
            let mut cursor = 0usize;
            let (root_lo, has_kids) = tree.read_ot_node(MortonKey::ROOT, data, &mut cursor)?;
            tree.storage.root_exists = true;
            tree.storage.root_log_odds = root_lo;
            if !has_kids {
                tree.storage.adjust_top_pruned(0, false, true);
                tree.storage.expand_bbox_for_morton(MortonKey::ROOT);
            }
        }
        Ok(tree)
    }

    #[cfg(feature = "std")]
    pub fn write_ot<W: std::io::Write>(&self, mut writer: W) -> Result<(), OtError> {
        let bytes = self.to_ot_bytes();
        writer.write_all(&bytes)?;
        Ok(())
    }

    #[cfg(feature = "std")]
    pub fn read_ot<R: std::io::Read>(mut reader: R) -> Result<Self, OtError> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        Self::from_ot_bytes(&buf)
    }

    #[cfg(feature = "std")]
    pub fn write_ot_file<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), OtError> {
        let file = std::fs::File::create(path)?;
        self.write_ot(std::io::BufWriter::new(file))
    }

    #[cfg(feature = "std")]
    pub fn read_ot_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self, OtError> {
        let bytes = std::fs::read(path)?;
        Self::from_ot_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3A;

    #[test]
    fn test_ot_roundtrip_preserves_exact_log_odds() {
        let mut tree = OcTree::new(0.1);
        tree.insert_ray(
            Vec3A::new(0.05, 0.05, 0.05),
            Vec3A::new(1.05, 0.25, -0.35),
            -1.0,
            false,
        );
        tree.update_node_coord(Vec3A::new(1.05, 0.25, -0.35), true, false);
        let before = tree.search(Vec3A::new(1.05, 0.25, -0.35)).unwrap();

        let bytes = tree.to_ot_bytes();
        let parsed = OcTree::from_ot_bytes(&bytes).unwrap();
        assert_eq!(parsed.len(), tree.len());
        assert_eq!(parsed.num_leaf_nodes(), tree.num_leaf_nodes());

        let after = parsed.search(Vec3A::new(1.05, 0.25, -0.35)).unwrap();
        assert_eq!(before.log_odds.to_bits(), after.log_odds.to_bits());
        assert_eq!(bytes, parsed.to_ot_bytes());
    }
}
