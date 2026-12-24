//! `octomap-mcap`: read ROS 2 `.mcap` recordings in pure Rust, without a ROS installation.
//!
//! - [`McapReader`] streams messages from disk, touching only the chunks that overlap the
//!   requested time range and channels (zstd, lz4 and uncompressed chunks).
//! - [`cdr`] decodes ROS 2 CDR; [`pointcloud2`] turns `sensor_msgs/msg/PointCloud2` into
//!   `Vec<Vec3A>`; [`tf`] decodes `/tf` + `/tf_static` and looks up chained transforms.
//! - [`window::load_window`] combines them: the frames of one time window in a world frame.
//! - [`McapWriter`] writes small MCAP files; [`demo`] writes a synthetic drone flight.
//!
//! ```no_run
//! use octomap_mcap::{inspect, McapReader};
//!
//! let mut bag = McapReader::open("flight.mcap")?;
//! let info = inspect(&mut bag)?;
//! println!("{:.1} s, point clouds: {:?}", info.duration_sec(), info.pointcloud_topics);
//! # Ok::<(), octomap_mcap::Error>(())
//! ```

#![forbid(unsafe_code)]

pub mod cdr;
pub mod demo;
mod error;
pub mod pointcloud2;
pub mod reader;
pub mod records;
pub mod tf;
pub mod window;
pub mod writer;

pub use error::{Error, Result};
pub use reader::{Filter, McapReader, Message};
pub use records::{Channel, Schema, Statistics};
pub use window::{load_window, WindowFrames, WindowRequest, WorldFrame};
pub use writer::McapWriter;

/// A topic and how many messages it has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopicInfo {
    pub topic: String,
    pub schema: String,
    pub msg_count: u64,
}

/// Overview of a recording, from [`inspect`].
#[derive(Clone, Debug, PartialEq)]
pub struct BagInfo {
    pub file_size_bytes: u64,
    pub t_start_ns: u64,
    pub t_end_ns: u64,
    pub message_count: u64,
    pub pointcloud_topics: Vec<TopicInfo>,
    pub tf_topics: Vec<TopicInfo>,
    pub other_topics: Vec<TopicInfo>,
    /// Frame names seen in TF (for large files only the static data and the first seconds of
    /// dynamic TF are read).
    pub tf_frames: Vec<String>,
    pub has_tf: bool,
    pub has_tf_static: bool,
    pub indexed: bool,
}

impl BagInfo {
    pub fn duration_sec(&self) -> f64 {
        self.t_end_ns.saturating_sub(self.t_start_ns) as f64 * 1e-9
    }
}

/// Lists topics, message counts, time range and TF frames.
pub fn inspect(reader: &mut McapReader) -> Result<BagInfo> {
    let stats = reader.statistics().clone();
    let mut pcs = Vec::new();
    let mut tfs = Vec::new();
    let mut other = Vec::new();
    let mut has_tf = false;
    let mut has_tf_static = false;
    for ch in reader.channels().values() {
        let schema = reader.schema_name(ch).to_owned();
        let msg_count = stats
            .channel_message_counts
            .get(&ch.id)
            .copied()
            .unwrap_or(0);
        let info = TopicInfo {
            topic: ch.topic.clone(),
            schema: schema.clone(),
            msg_count,
        };
        if schema == pointcloud2::SCHEMA_NAME {
            pcs.push(info);
        } else if schema == tf::SCHEMA_NAME {
            if ch.topic.ends_with("tf_static") {
                has_tf_static |= msg_count > 0;
            } else {
                has_tf |= msg_count > 0;
            }
            tfs.push(info);
        } else {
            other.push(info);
        }
    }
    // Frame names: all static TF plus the first 5 s of dynamic TF.
    let start = stats.message_start_time;
    let tf_frames = if has_tf || has_tf_static {
        window::load_tf(reader, start, start.saturating_add(4_000_000_000), u64::MAX)?
            .frames()
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };
    Ok(BagInfo {
        file_size_bytes: reader.file_size(),
        t_start_ns: stats.message_start_time,
        t_end_ns: stats.message_end_time,
        message_count: stats.message_count,
        pointcloud_topics: pcs,
        tf_topics: tfs,
        other_topics: other,
        tf_frames,
        has_tf,
        has_tf_static,
        indexed: reader.is_indexed(),
    })
}
