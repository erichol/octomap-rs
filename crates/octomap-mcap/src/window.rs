//! Loads the point-cloud frames of one time window, transformed into a world frame.

use std::collections::BTreeSet;

use glam::{Affine3A, DAffine3, Vec3A};

use crate::error::{Error, Result};
use crate::pointcloud2::{self, PointCloud2};
use crate::reader::{Filter, McapReader};
use crate::tf::{self, TfBuffer};

/// What to load. Times are absolute log times in nanoseconds (inclusive).
#[derive(Clone, Debug)]
pub struct WindowRequest {
    pub topic: String,
    pub start_ns: u64,
    pub end_ns: u64,
    pub world_frame: String,
    pub use_tf: bool,
    /// Sensor origin (in world coordinates) used when TF is off or entirely absent; the points
    /// are then treated as sensor-frame offsets from it with no rotation.
    pub fallback_origin: Vec3A,
    /// Frame whose origin is the sensor position when the cloud is already in `world_frame`.
    pub sensor_frame: Option<String>,
    /// Keep at most this many frames (evenly subsampled).
    pub max_frames: usize,
    /// Keep at most this many points in total (every n-th point of each frame).
    pub max_points: usize,
    /// How far a dynamic TF edge may be extrapolated, in nanoseconds.
    pub tf_tolerance_ns: u64,
}

/// One point-cloud frame in world coordinates.
#[derive(Clone, Debug)]
pub struct WorldFrame {
    pub log_time_ns: u64,
    pub stamp_ns: u64,
    pub frame_id: String,
    pub origin: Vec3A,
    pub points: Vec<Vec3A>,
}

/// The frames of a window plus everything worth telling the user about how they were placed.
#[derive(Clone, Debug, Default)]
pub struct WindowFrames {
    pub frames: Vec<WorldFrame>,
    /// Messages on the topic inside the time window, before the frame cap.
    pub messages_in_window: usize,
    /// Frames dropped by `max_frames`.
    pub frames_skipped_cap: usize,
    /// Frames whose TF lookup failed (dropped, or placed at the fallback origin when TF is
    /// entirely missing).
    pub tf_missing_frames: usize,
    /// Frames that failed to decode.
    pub frames_failed_decode: usize,
    pub points_skipped_nonfinite: usize,
    /// Every n-th point was kept (1 = all).
    pub point_stride: usize,
    /// How frames were placed: `"tf"`, `"identity"`, `"fallback_origin"` or a mix.
    pub placement: String,
    pub tf_frames: BTreeSet<String>,
    pub warnings: Vec<String>,
}

fn warn(w: &mut Vec<String>, msg: String) {
    if w.len() < 10 && !w.contains(&msg) {
        w.push(msg);
    }
}

/// Reads all `/tf` and `/tf_static` style channels (any topic with schema `TFMessage`; a topic
/// ending in `tf_static` is treated as static) around `[start_ns, end_ns]`.
pub fn load_tf(
    reader: &mut McapReader,
    start_ns: u64,
    end_ns: u64,
    tolerance_ns: u64,
) -> Result<TfBuffer> {
    let mut buf = TfBuffer::new(tolerance_ns);
    let tf_channels = reader.channels_with_schema(tf::SCHEMA_NAME);
    let (stat, dyn_): (Vec<u16>, Vec<u16>) = tf_channels
        .into_iter()
        .partition(|id| reader.channels()[id].topic.ends_with("tf_static"));
    if !stat.is_empty() {
        reader.for_each_message(&Filter::channels(stat), |_, m| {
            if let Ok(tfs) = tf::parse_tf_message(m.data) {
                for t in tfs {
                    buf.insert(t, true);
                }
            }
            Ok(())
        })?;
    }
    if !dyn_.is_empty() {
        let margin = tolerance_ns.max(1_000_000_000);
        let f = Filter::channels(dyn_).time_range(
            start_ns.saturating_sub(margin),
            end_ns.saturating_add(margin),
        );
        reader.for_each_message(&f, |_, m| {
            if let Ok(tfs) = tf::parse_tf_message(m.data) {
                for t in tfs {
                    buf.insert(t, false);
                }
            }
            Ok(())
        })?;
    }
    Ok(buf)
}

fn to_affine(t: DAffine3) -> Affine3A {
    let c = t.to_cols_array().map(|v| v as f32);
    Affine3A::from_cols_array(&c)
}

/// Streams the requested window from disk and returns world-frame point clouds.
pub fn load_window(reader: &mut McapReader, req: &WindowRequest) -> Result<WindowFrames> {
    let ids = reader.channels_for_topic(&req.topic);
    if ids.is_empty() {
        let pcs: Vec<String> = reader
            .channels_with_schema(pointcloud2::SCHEMA_NAME)
            .iter()
            .map(|id| reader.channels()[id].topic.clone())
            .collect();
        return Err(Error::NotFound(format!(
            "topic '{}' not found; PointCloud2 topics in this file: {:?}",
            req.topic, pcs
        )));
    }
    for id in &ids {
        let ch = &reader.channels()[id];
        let schema = reader.schema_name(ch);
        if schema != pointcloud2::SCHEMA_NAME || ch.message_encoding != "cdr" {
            return Err(Error::Decode(format!(
                "topic '{}' carries {schema} ({}), expected {} (cdr)",
                req.topic,
                ch.message_encoding,
                pointcloud2::SCHEMA_NAME
            )));
        }
    }
    let filter = Filter::channels(ids.iter().copied()).time_range(req.start_ns, req.end_ns);

    // Pass 1: timestamps and point counts only.
    let mut index: Vec<(u64, u32, usize)> = Vec::new();
    reader.for_each_message(&filter, |_, m| {
        let n = PointCloud2::parse(m.data)
            .map(|p| p.num_points())
            .unwrap_or(0);
        index.push((m.log_time, m.sequence, n));
        Ok(())
    })?;
    index.sort_unstable();
    let mut out = WindowFrames {
        messages_in_window: index.len(),
        point_stride: 1,
        ..Default::default()
    };
    if index.is_empty() {
        warn(
            &mut out.warnings,
            "no messages on this topic inside the time window".into(),
        );
        return Ok(out);
    }
    let max_frames = req.max_frames.max(1);
    let selected: Vec<(u64, u32, usize)> = if index.len() > max_frames {
        out.frames_skipped_cap = index.len() - max_frames;
        warn(
            &mut out.warnings,
            format!(
                "window has {} frames; evenly subsampled to max_frames = {max_frames}",
                index.len()
            ),
        );
        (0..max_frames)
            .map(|i| index[i * index.len() / max_frames])
            .collect()
    } else {
        index
    };
    let total: usize = selected.iter().map(|s| s.2).sum();
    if total > req.max_points && req.max_points > 0 {
        out.point_stride = total.div_ceil(req.max_points);
        warn(
            &mut out.warnings,
            format!(
                "window has {total} points; keeping every {}th point (max_points = {})",
                out.point_stride, req.max_points
            ),
        );
    }
    let wanted: BTreeSet<(u64, u32)> = selected.iter().map(|s| (s.0, s.1)).collect();

    // TF.
    let tf = if req.use_tf {
        let b = load_tf(reader, req.start_ns, req.end_ns, req.tf_tolerance_ns)?;
        out.tf_frames = b.frames();
        Some(b)
    } else {
        None
    };
    let tf_absent = tf.as_ref().is_none_or(|b| b.is_empty());
    if req.use_tf && tf_absent {
        warn(
            &mut out.warnings,
            format!(
                "use_tf is true but the file has no /tf or /tf_static data: every frame was placed \
                 at fallback_origin {:?} without rotation. Results are only meaningful if the \
                 sensor did not move.",
                req.fallback_origin.to_array()
            ),
        );
    }

    // Pass 2: decode and place the selected frames.
    let mut frames = Vec::with_capacity(selected.len());
    let mut placements: BTreeSet<&'static str> = BTreeSet::new();
    let world = req.world_frame.trim_start_matches('/').to_owned();
    let stride = out.point_stride;
    let mut errs: Vec<String> = Vec::new();
    reader.for_each_message(&filter, |_, m| {
        if !wanted.contains(&(m.log_time, m.sequence)) {
            return Ok(());
        }
        let pc = match PointCloud2::parse(m.data) {
            Ok(p) => p,
            Err(e) => {
                out.frames_failed_decode += 1;
                errs.push(format!("frame at {} ns failed to decode: {e}", m.log_time));
                return Ok(());
            }
        };
        let mut pts = Vec::new();
        let stats = match pc.read_xyz(stride, &mut pts) {
            Ok(s) => s,
            Err(e) => {
                out.frames_failed_decode += 1;
                errs.push(format!("frame at {} ns failed to decode: {e}", m.log_time));
                return Ok(());
            }
        };
        out.points_skipped_nonfinite += stats.nonfinite;
        let frame_id = tf::clean_frame(pc.frame_id);
        let stamp = if pc.stamp_ns > 0 {
            pc.stamp_ns
        } else {
            m.log_time
        };

        let (xf, origin): (Option<Affine3A>, Vec3A) = match &tf {
            Some(b) if !tf_absent => {
                if frame_id == world {
                    let origin = match &req.sensor_frame {
                        Some(sf) => match b.lookup(&world, sf, stamp) {
                            Ok(t) => Vec3A::from(t.translation.as_vec3()),
                            Err(e) => {
                                out.tf_missing_frames += 1;
                                errs.push(format!("sensor_frame lookup failed: {e}"));
                                return Ok(());
                            }
                        },
                        None => req.fallback_origin,
                    };
                    placements.insert("identity");
                    (None, origin)
                } else {
                    match b.lookup(&world, &frame_id, stamp) {
                        Ok(t) => {
                            placements.insert("tf");
                            let a = to_affine(t);
                            (Some(a), a.translation)
                        }
                        Err(e) => {
                            out.tf_missing_frames += 1;
                            errs.push(format!("TF lookup '{world}' <- '{frame_id}' failed: {e}"));
                            return Ok(());
                        }
                    }
                }
            }
            _ => {
                if req.use_tf {
                    out.tf_missing_frames += 1;
                }
                placements.insert("fallback_origin");
                (
                    Some(Affine3A::from_translation(req.fallback_origin.into())),
                    req.fallback_origin,
                )
            }
        };
        if let Some(a) = xf {
            for p in &mut pts {
                *p = a.transform_point3a(*p);
            }
        }
        frames.push(WorldFrame {
            log_time_ns: m.log_time,
            stamp_ns: stamp,
            frame_id,
            origin,
            points: pts,
        });
        Ok(())
    })?;
    frames.sort_by_key(|f| f.log_time_ns);
    if tf.is_some() && !tf_absent && out.tf_missing_frames > 0 {
        warn(
            &mut out.warnings,
            format!(
                "{} of {} frames were dropped because their TF lookup failed",
                out.tf_missing_frames,
                selected.len()
            ),
        );
    }
    if frames.is_empty() && !tf_absent {
        warn(
            &mut out.warnings,
            "no frame could be placed in the world frame".into(),
        );
    }
    if !req.use_tf {
        warn(
            &mut out.warnings,
            "use_tf is false: points were treated as offsets from fallback_origin with no rotation"
                .into(),
        );
    }
    for e in errs.into_iter().take(3) {
        warn(&mut out.warnings, e);
    }
    out.placement = if placements.is_empty() {
        "none".to_string()
    } else {
        placements.into_iter().collect::<Vec<_>>().join("+")
    };
    out.frames = frames;
    Ok(out)
}
