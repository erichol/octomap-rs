//! Bit-packed `.bt` (Binary Tree) serialization and deserialization compatible with
//! upstream OctoMap 1.10 (`octovis`, ROS 2 `octomap_server`, MoveIt).
//!
//! Powered directly by [`OctetBlock`]s: each internal node emits 2 bytes from **1 single hash
//! lookup** (9× fewer lookups than per-node hash maps) and parses into **1 block insertion**.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use byteorder::{ByteOrder, LittleEndian};
use core::fmt;

use crate::key::TREE_DEPTH;
use crate::morton::MortonKey;
use crate::octree::OcTree;
use crate::storage::{shard_id_for_key, OctetBlock, SplitList, SHARD_DEPTH};

/// Exact upstream `.bt` file header magic line.
pub const BT_FILE_HEADER: &str = "# Octomap OcTree binary file";

/// Errors returned during `.bt` binary serialization or deserialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BtError {
    InvalidHeader,
    MalformedHeader(String),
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

impl fmt::Display for BtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => write!(f, "invalid .bt header magic"),
            Self::MalformedHeader(msg) => write!(f, "malformed .bt header: {msg}"),
            Self::InvalidResolution => write!(f, "invalid resolution in .bt header"),
            Self::UnexpectedEof => write!(f, "unexpected EOF while reading .bt binary body"),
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
impl std::error::Error for BtError {}

#[cfg(feature = "std")]
impl From<std::io::Error> for BtError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(format!("{err}"))
    }
}

/// 2-bit child state encodings matching upstream `OccupancyOcTreeBase::writeBinaryNode`.
const CODE_UNKNOWN: u8 = 0b00;
const CODE_FREE_LEAF: u8 = 0b01;
const CODE_OCCUPIED_LEAF: u8 = 0b10;
const CODE_INTERNAL: u8 = 0b11;

impl OcTree {
    /// Converts the tree to maximum likelihood, prunes lossless octets, and serializes
    /// to upstream-compatible `.bt` bytes (mirroring `OcTree::writeBinary`).
    pub fn to_bt_bytes(&mut self) -> Vec<u8> {
        self.to_max_likelihood();
        self.prune();
        self.to_bt_bytes_const()
    }

    /// Serializes the current tree state to `.bt` bytes without mutating the tree
    /// (mirroring `OcTree::writeBinaryConst`).
    pub fn to_bt_bytes_const(&self) -> Vec<u8> {
        let size = self.len();
        let mut out = Vec::with_capacity(128 + size / 2);

        let header = format!(
            "{BT_FILE_HEADER}\n\
             # (feel free to add / change comments, but leave the first line as it is!)\n\
             #\n\
             id OcTree\n\
             size {size}\n\
             res {}\n\
             data\n",
            self.resolution()
        );
        out.extend_from_slice(header.as_bytes());

        if self.storage.root_exists {
            self.storage
                .write_nodes(MortonKey::ROOT, &mut out, |key, out, split| {
                    self.write_bt_node(key, out, split);
                });
        }

        out
    }

    /// Single-lookup `OctetBlock` preorder encoder (zero child hash lookups!).
    fn write_bt_node(
        &self,
        key: MortonKey,
        out: &mut Vec<u8>,
        mut split: Option<&mut SplitList<MortonKey>>,
    ) {
        if key.depth() == SHARD_DEPTH {
            if let Some(split) = split {
                split.push((out.len(), key));
                return;
            }
        }
        let Some(blk) = self.storage.get_block(key) else {
            out.push(0);
            out.push(0);
            return;
        };

        let child_mask = blk.child_mask;
        let internal_mask = blk.internal_mask;
        let thres = self.occ_prob_thres_log;

        let mut b0 = 0u8;
        let mut b1 = 0u8;

        for i in 0..4u8 {
            let bit = 1u8 << i;
            let code = if (child_mask & bit) == 0 {
                CODE_UNKNOWN
            } else if (internal_mask & bit) != 0 {
                CODE_INTERNAL
            } else if blk.log_odds[i as usize] >= thres {
                CODE_OCCUPIED_LEAF
            } else {
                CODE_FREE_LEAF
            };
            b0 |= code << (i * 2);
        }

        for i in 0..4u8 {
            let c = i + 4;
            let bit = 1u8 << c;
            let code = if (child_mask & bit) == 0 {
                CODE_UNKNOWN
            } else if (internal_mask & bit) != 0 {
                CODE_INTERNAL
            } else if blk.log_odds[c as usize] >= thres {
                CODE_OCCUPIED_LEAF
            } else {
                CODE_FREE_LEAF
            };
            b1 |= code << (i * 2);
        }

        out.push(b0);
        out.push(b1);

        let mut m = internal_mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            m &= m - 1;
            self.write_bt_node(key.child(i), out, split.as_deref_mut());
        }
    }

    /// Parses an upstream-compatible `.bt` byte slice directly into sharded `OctetBlock`s.
    pub fn from_bt_bytes(data: &[u8]) -> Result<Self, BtError> {
        let (expected_size, resolution, body) = parse_bt_header(data)?;
        // Guard against untrusted headers claiming huge `size` on a tiny payload (OOM DoS).
        // Each 2-byte record can add at most 8 children, plus 1 for the root.
        let max_possible = (body.len() / 2).saturating_mul(8).saturating_add(1);
        if expected_size > max_possible {
            return Err(BtError::UnexpectedEof);
        }
        let mut tree = Self::with_capacity(resolution, expected_size);

        if expected_size > 0 {
            let mut cursor = 0usize;
            tree.storage.root_exists = true;
            tree.storage.root_log_odds = tree.clamping_thres_max;
            let (_max_lo, has_children) = tree.read_bt_node(MortonKey::ROOT, body, &mut cursor)?;
            if !has_children {
                tree.storage.adjust_top_pruned(0, false, true);
                tree.storage.expand_bbox_for_morton(MortonKey::ROOT);
            }
        }

        let actual = tree.len();
        if actual != expected_size {
            return Err(BtError::SizeMismatch {
                expected: expected_size,
                actual,
            });
        }

        Ok(tree)
    }

    fn read_bt_node(
        &mut self,
        node_key: MortonKey,
        body: &[u8],
        cursor: &mut usize,
    ) -> Result<(f32, bool), BtError> {
        if *cursor + 2 > body.len() {
            return Err(BtError::UnexpectedEof);
        }
        let b0 = body[*cursor];
        let b1 = body[*cursor + 1];
        *cursor += 2;

        let depth = node_key.depth();
        if depth >= TREE_DEPTH && (b0 != 0 || b1 != 0) {
            return Err(BtError::MaxDepthExceeded);
        }

        if b0 == 0 && b1 == 0 {
            return Ok((self.clamping_thres_max, false));
        }

        let mut blk = OctetBlock::empty();
        let child_depth = depth + 1;

        for i in 0..8u8 {
            let code = if i < 4 {
                (b0 >> (i * 2)) & 0b11
            } else {
                (b1 >> ((i - 4) * 2)) & 0b11
            };

            let bit = 1u8 << i;
            match code {
                CODE_UNKNOWN => {}
                CODE_FREE_LEAF => {
                    blk.child_mask |= bit;
                    blk.log_odds[i as usize] = self.clamping_thres_min;
                    let ck = node_key.child(i);
                    self.storage.expand_bbox_for_morton(ck);
                    if child_depth < TREE_DEPTH {
                        if child_depth <= SHARD_DEPTH {
                            self.storage.adjust_top_pruned(child_depth, false, true);
                        } else {
                            self.storage.shards[shard_id_for_key(node_key)].adjust_pruned(
                                child_depth,
                                false,
                                true,
                            );
                        }
                    }
                }
                CODE_OCCUPIED_LEAF => {
                    blk.child_mask |= bit;
                    blk.log_odds[i as usize] = self.clamping_thres_max;
                    let ck = node_key.child(i);
                    self.storage.expand_bbox_for_morton(ck);
                    if child_depth < TREE_DEPTH {
                        if child_depth <= SHARD_DEPTH {
                            self.storage.adjust_top_pruned(child_depth, false, true);
                        } else {
                            self.storage.shards[shard_id_for_key(node_key)].adjust_pruned(
                                child_depth,
                                false,
                                true,
                            );
                        }
                    }
                }
                CODE_INTERNAL => {
                    blk.child_mask |= bit;
                    blk.internal_mask |= bit;
                }
                _ => unreachable!(),
            }
        }

        // Recurse into internal children in preorder `0..8` and record their max log-odds.
        let mut m = blk.internal_mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            m &= m - 1;
            let ck = node_key.child(i);
            let (child_lo, child_has_kids) = self.read_bt_node(ck, body, cursor)?;
            blk.log_odds[i as usize] = child_lo;
            if !child_has_kids {
                // Degenerate internal child with 0 children -> treat as leaf
                blk.internal_mask &= !(1u8 << i);
                if child_depth < TREE_DEPTH {
                    if child_depth <= SHARD_DEPTH {
                        self.storage.adjust_top_pruned(child_depth, false, true);
                    } else {
                        self.storage.shards[shard_id_for_key(node_key)].adjust_pruned(
                            child_depth,
                            false,
                            true,
                        );
                    }
                }
            }
        }

        let max_lo = blk.max_log_odds();
        self.storage.insert_block(node_key, blk);
        Ok((max_lo, true))
    }

    /// Encodes the raw binary `.bt` tree payload (without ASCII header) directly compatible with
    /// ROS 2 `octomap_msgs/msg/Octomap.data` when `binary = true`.
    ///
    /// Same bytes as `octomap_msgs::binaryMapToMsg`, and like there, the tree keeps its
    /// probabilities. For a smaller message, call `to_max_likelihood()` and `prune()` on a copy.
    pub fn to_ros_msg_binary(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len() / 2);
        if self.storage.root_exists {
            self.storage
                .write_nodes(MortonKey::ROOT, &mut out, |key, out, split| {
                    self.write_bt_node(key, out, split);
                });
        }
        out
    }

    /// Same as [`to_ros_msg_binary`](Self::to_ros_msg_binary).
    pub fn to_ros_msg_binary_const(&self) -> Vec<u8> {
        self.to_ros_msg_binary()
    }

    /// Decodes a ROS 2 `octomap_msgs/msg/Octomap` binary payload (`binary = true`, raw `.bt` body).
    pub fn from_ros_msg_binary(resolution: f64, data: &[u8]) -> Result<Self, BtError> {
        if resolution <= 0.0 || !resolution.is_finite() {
            return Err(BtError::InvalidResolution);
        }
        let mut tree = Self::with_capacity(resolution, data.len() * 2);
        if !data.is_empty() {
            let mut cursor = 0usize;
            tree.storage.root_exists = true;
            tree.storage.root_log_odds = tree.clamping_thres_max;
            let (_max_lo, has_children) = tree.read_bt_node(MortonKey::ROOT, data, &mut cursor)?;
            if !has_children {
                tree.storage.adjust_top_pruned(0, false, true);
                tree.storage.expand_bbox_for_morton(MortonKey::ROOT);
            }
        }
        Ok(tree)
    }

    #[cfg(feature = "std")]
    pub fn write_bt<W: std::io::Write>(&mut self, mut writer: W) -> Result<(), BtError> {
        let bytes = self.to_bt_bytes();
        writer.write_all(&bytes)?;
        Ok(())
    }

    #[cfg(feature = "std")]
    pub fn write_bt_const<W: std::io::Write>(&self, mut writer: W) -> Result<(), BtError> {
        let bytes = self.to_bt_bytes_const();
        writer.write_all(&bytes)?;
        Ok(())
    }

    #[cfg(feature = "std")]
    pub fn read_bt<R: std::io::Read>(mut reader: R) -> Result<Self, BtError> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        Self::from_bt_bytes(&buf)
    }

    #[cfg(feature = "std")]
    pub fn write_bt_file<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), BtError> {
        let file = std::fs::File::create(path)?;
        self.write_bt(std::io::BufWriter::new(file))
    }

    #[cfg(feature = "std")]
    pub fn read_bt_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self, BtError> {
        let bytes = std::fs::read(path)?;
        Self::from_bt_bytes(&bytes)
    }
}

fn parse_bt_header(data: &[u8]) -> Result<(usize, f64, &[u8]), BtError> {
    if let Some(first_nl) = data.iter().position(|&b| b == b'\n') {
        let first_line = core::str::from_utf8(&data[..first_nl])
            .unwrap_or("")
            .trim_end_matches('\r');

        if first_line.starts_with(BT_FILE_HEADER)
            || first_line.starts_with("# OctoMap OcTree binary file")
        {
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
                    .map_err(|_| BtError::MalformedHeader(String::from("non-UTF8 header line")))?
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
                        id = parts.next();
                    }
                    "size" => {
                        let raw = parts.next().ok_or_else(|| {
                            BtError::MalformedHeader(String::from("missing size"))
                        })?;
                        size = Some(raw.parse::<usize>().map_err(|_| {
                            BtError::MalformedHeader(String::from("invalid size integer"))
                        })?);
                    }
                    "res" => {
                        let raw = parts
                            .next()
                            .ok_or_else(|| BtError::MalformedHeader(String::from("missing res")))?;
                        res = Some(raw.parse::<f64>().map_err(|_| {
                            BtError::MalformedHeader(String::from("invalid res float"))
                        })?);
                    }
                    _ => {}
                }
            }

            if !saw_data {
                return Err(BtError::MalformedHeader(String::from(
                    "missing data marker",
                )));
            }
            if id.is_none() {
                return Err(BtError::MalformedHeader(String::from("missing id field")));
            }
            let resolution = res.ok_or(BtError::InvalidResolution)?;
            if resolution <= 0.0 || !resolution.is_finite() {
                return Err(BtError::InvalidResolution);
            }
            let expected_size = size.unwrap_or(0);
            return Ok((expected_size, resolution, &data[pos..]));
        }
    }

    if data.len() >= 16 {
        let tree_type = LittleEndian::read_i32(&data[0..4]);
        if tree_type == 3 {
            let res = LittleEndian::read_f64(&data[4..12]);
            if res <= 0.0 || !res.is_finite() {
                return Err(BtError::InvalidResolution);
            }
            let size = LittleEndian::read_u32(&data[12..16]) as usize;
            return Ok((size, res, &data[16..]));
        }
    }

    Err(BtError::InvalidHeader)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3A;

    #[test]
    fn test_bt_roundtrip_empty() {
        let mut tree = OcTree::new(0.1);
        let bytes = tree.to_bt_bytes();
        let parsed = OcTree::from_bt_bytes(&bytes).unwrap();
        assert_eq!(parsed.len(), 0);
        assert_eq!(parsed.resolution(), 0.1);
    }

    #[test]
    fn test_bt_roundtrip_populated() {
        let mut tree = OcTree::new(0.1);
        for i in 0..20 {
            tree.insert_ray(
                Vec3A::new(0.05, 0.05, 0.05),
                Vec3A::new(1.05 + i as f32 * 0.1, 0.55, 0.25),
                -1.0,
                false,
            );
        }
        let bytes1 = tree.to_bt_bytes();
        let mut parsed = OcTree::from_bt_bytes(&bytes1).unwrap();
        assert_eq!(parsed.len(), tree.len());
        assert_eq!(parsed.num_leaf_nodes(), tree.num_leaf_nodes());

        let bytes2 = parsed.to_bt_bytes();
        assert_eq!(bytes1, bytes2, ".bt roundtrip must be bit-identical");
    }
}
