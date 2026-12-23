//! `inspect_mcap` and `build_voxel_window`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::Vec3A;
use octomap_core::{OcTree, OcTreeKey};
use octomap_mcap::{inspect, load_window, McapReader, WindowRequest};
use rustc_hash::FxHashMap;
use serde_json::{json, Value};

use crate::args::{err, r3, v3, Args, ToolResult};
use crate::state::{HitInfo, WindowCache, WindowEntry};
use crate::Config;

const MAX_LIST: usize = 50;

/// Checks that `raw` names an existing `.mcap` file (inside an allowed directory, if any).
pub fn validate_bag_path(raw: &str, cfg: &Config) -> ToolResult<PathBuf> {
    let expanded = match raw.strip_prefix("~/") {
        Some(rest) => match std::env::var_os("HOME") {
            Some(h) => PathBuf::from(h).join(rest),
            None => PathBuf::from(raw),
        },
        None => PathBuf::from(raw),
    };
    let is_mcap = expanded
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mcap"));
    if !is_mcap {
        return err(format!("bag_path must end in .mcap: {raw}"));
    }
    let path = match expanded.canonicalize() {
        Ok(p) => p,
        Err(_) => return err(format!("bag_path does not exist: {raw}")),
    };
    if !path.is_file() {
        return err(format!("bag_path is not a file: {raw}"));
    }
    if !cfg.allowed_dirs.is_empty() && !cfg.allowed_dirs.iter().any(|d| path.starts_with(d)) {
        return err(format!(
            "bag_path is outside the directories this server may read (--allow-dir): {raw}"
        ));
    }
    Ok(path)
}

fn open(path: &Path) -> ToolResult<McapReader> {
    McapReader::open(path).map_err(|e| crate::args::ToolError(format!("{}: {e}", path.display())))
}

pub fn inspect_mcap(args: &Args, cfg: &Config) -> ToolResult<Value> {
    let path = validate_bag_path(args.str("bag_path")?, cfg)?;
    let mut r = open(&path)?;
    let info = inspect(&mut r)?;
    let topics = |v: &[octomap_mcap::TopicInfo]| -> Vec<Value> {
        v.iter()
            .take(MAX_LIST)
            .map(|t| json!({"topic": t.topic, "schema": t.schema, "msg_count": t.msg_count}))
            .collect()
    };
    let mut out = json!({
        "bag_path": path.display().to_string(),
        "file_size_bytes": info.file_size_bytes,
        "duration_sec": r3(info.duration_sec()),
        "t_start_ns": info.t_start_ns,
        "t_end_ns": info.t_end_ns,
        "message_count": info.message_count,
        "pointcloud_topics": topics(&info.pointcloud_topics),
        "has_tf": info.has_tf,
        "has_tf_static": info.has_tf_static,
        "tf_frames": info.tf_frames.iter().take(MAX_LIST).collect::<Vec<_>>(),
        "other_topics": topics(&info.other_topics),
        "indexed": info.indexed,
    });
    if info.tf_frames.len() > MAX_LIST || info.other_topics.len() > MAX_LIST {
        out["truncated"] = json!(format!("lists capped at {MAX_LIST} entries"));
    }
    if info.pointcloud_topics.is_empty() {
        out["hint"] = json!("no sensor_msgs/msg/PointCloud2 topics: build_voxel_window needs one");
    }
    Ok(out)
}

/// Resolves the window's absolute time range from relative seconds or absolute nanoseconds.
fn time_range(args: &Args, bag_start: u64, bag_end: u64) -> ToolResult<(u64, u64)> {
    let (s, e) = if args.has("t_start_ns") || args.has("t_end_ns") {
        let s = args.opt_u64("t_start_ns")?.unwrap_or(bag_start);
        let e = args.opt_u64("t_end_ns")?.unwrap_or(bag_end);
        (s, e)
    } else {
        let s = args.opt_f64("t_start_sec")?.unwrap_or(0.0);
        let e = args.opt_f64("t_end_sec")?;
        if s < 0.0 || e.is_some_and(|e| e < 0.0) {
            return err("t_start_sec / t_end_sec are seconds since the bag start and must be >= 0");
        }
        let to_ns = |x: f64| bag_start.saturating_add((x * 1e9).round() as u64);
        (to_ns(s), e.map(to_ns).unwrap_or(bag_end))
    };
    if s > bag_end || e < bag_start {
        let rel = |t: u64| t as f64 * 1e-9 - bag_start as f64 * 1e-9;
        return err(format!(
            "window [{:.3}, {:.3}] s lies outside the recording [0, {:.3}] s",
            rel(s),
            rel(e),
            rel(bag_end)
        ));
    }
    if e < s {
        return err("the window ends before it starts (t_end < t_start)");
    }
    Ok((s, e))
}

/// Builds (or reuses) a voxel window and returns its summary.
pub fn build_voxel_window(args: &Args, cfg: &Config, cache: &mut WindowCache) -> ToolResult<Value> {
    let path = validate_bag_path(args.str("bag_path")?, cfg)?;
    let topic = args.str("topic")?.to_owned();
    let res = args.f64_in("resolution_m", 0.1, 0.01, 2.0)?;
    let max_range = args.f64_in("max_range_m", 20.0, 0.1, 500.0)?;
    let min_range = args.f64_in("min_range_m", 0.0, 0.0, 50.0)?;
    let world_frame = args.opt_str("world_frame")?.unwrap_or("map").to_owned();
    let use_tf = args.bool("use_tf", true)?;
    let fallback_origin = args.opt_vec3("fallback_origin")?.unwrap_or(Vec3A::ZERO);
    let sensor_frame = args.opt_str("sensor_frame")?.map(str::to_owned);
    let max_frames = args
        .opt_u64("max_frames")?
        .unwrap_or(200)
        .clamp(1, cfg.max_frames as u64) as usize;
    let max_points = args
        .opt_u64("max_points")?
        .unwrap_or(cfg.max_points as u64)
        .clamp(1, cfg.max_points as u64) as usize;
    let tf_tol = args.f64_in("tf_tolerance_sec", 0.25, 0.0, 60.0)?;

    let t_begin = Instant::now();
    let mut reader = open(&path)?;
    let stats = reader.statistics().clone();
    let (start_ns, end_ns) = time_range(args, stats.message_start_time, stats.message_end_time)?;
    let mtime = std::fs::metadata(&path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let signature = format!(
        "{}|{mtime}|{topic}|{start_ns}|{end_ns}|{res}|{max_range}|{min_range}|{world_frame}|{use_tf}|{:?}|{sensor_frame:?}|{max_frames}|{max_points}|{tf_tol}",
        path.display(),
        fallback_origin.to_array()
    );
    if let Some(e) = cache.find_signature(&signature) {
        let mut s = e.summary.clone();
        s["cached"] = json!(true);
        return Ok(s);
    }

    let req = WindowRequest {
        topic: topic.clone(),
        start_ns,
        end_ns,
        world_frame: world_frame.clone(),
        use_tf,
        fallback_origin,
        sensor_frame,
        max_frames,
        max_points,
        tf_tolerance_ns: (tf_tol * 1e9) as u64,
    };
    let mut win = load_window(&mut reader, &req)?;
    let decode_ms = t_begin.elapsed().as_secs_f64() * 1e3;

    let t_insert = Instant::now();
    let mut tree = OcTree::new(res);
    let mut hits: FxHashMap<OcTreeKey, HitInfo> = FxHashMap::default();
    let mut trajectory = Vec::with_capacity(win.frames.len());
    let mut points_inserted = 0usize;
    let mut points_skipped_min_range = 0usize;
    let max_r2 = (max_range * max_range) as f32;
    let min_r2 = (min_range * min_range) as f32;
    let mut keys: Vec<OcTreeKey> = Vec::new();
    for (fi, f) in win.frames.iter_mut().enumerate() {
        if min_range > 0.0 {
            let before = f.points.len();
            let o = f.origin;
            f.points.retain(|p| p.distance_squared(o) >= min_r2);
            points_skipped_min_range += before - f.points.len();
        }
        tree.insert_point_cloud(&f.points, f.origin, max_range, false, false);
        points_inserted += f.points.len();
        keys.clear();
        keys.extend(
            f.points
                .iter()
                .filter(|p| p.distance_squared(f.origin) <= max_r2)
                .filter_map(|p| tree.coord_to_key_checked(*p)),
        );
        keys.sort_unstable();
        keys.dedup();
        let fi = fi as u32;
        for k in &keys {
            hits.entry(*k)
                .and_modify(|h| {
                    h.frames += 1;
                    h.last = fi;
                })
                .or_insert(HitInfo {
                    frames: 1,
                    first: fi,
                    last: fi,
                });
        }
        trajectory.push((f.log_time_ns, f.origin));
    }
    let insert_ms = t_insert.elapsed().as_secs_f64() * 1e3;

    let (mut occ, mut free) = (0u64, 0u64);
    for (mk, node) in tree.iter_leaves() {
        let w = 1u64 << (3 * (16 - mk.depth() as u64));
        if tree.is_node_occupied(&node) {
            occ += w;
        } else {
            free += w;
        }
    }
    let bounds = tree.get_metric_bounds();
    let path_len: f32 = trajectory.windows(2).map(|w| w[0].1.distance(w[1].1)).sum();
    let rel = |t: u64| r3(t.saturating_sub(stats.message_start_time) as f64 * 1e-9);

    let id = cache.next_id();
    let mut summary = json!({
        "window_id": id,
        "cached": false,
        "topic": topic,
        "world_frame": world_frame,
        "t_start_sec": rel(start_ns),
        "t_end_sec": rel(end_ns),
        "resolution_m": res,
        "max_range_m": max_range,
        "frames_in_window": win.messages_in_window,
        "frames_processed": trajectory.len(),
        "frames_skipped_cap": win.frames_skipped_cap,
        "points_inserted": points_inserted,
        "points_skipped_nonfinite": win.points_skipped_nonfinite,
        "point_stride": win.point_stride,
        "tf_missing_frames": win.tf_missing_frames,
        "placement": win.placement,
        "occupied_voxels": occ,
        "free_voxels": free,
        "world_bounds_min": bounds.map(|b| v3(b.0)),
        "world_bounds_max": bounds.map(|b| v3(b.1)),
        "build_time_ms": r3(decode_ms + insert_ms),
        "decode_time_ms": r3(decode_ms),
        "insert_time_ms": r3(insert_ms),
        "sensor_trajectory_summary": {
            "start_pose": trajectory.first().map(|t| v3(t.1)),
            "end_pose": trajectory.last().map(|t| v3(t.1)),
            "start_time_sec": trajectory.first().map(|t| rel(t.0)),
            "end_time_sec": trajectory.last().map(|t| rel(t.0)),
            "path_length_m": r3(path_len as f64),
            "samples": trajectory.len(),
        },
        "warnings": win.warnings,
    });
    if min_range > 0.0 {
        summary["points_skipped_min_range"] = json!(points_skipped_min_range);
    }
    if trajectory.is_empty() {
        summary["hint"] = json!("no frames were inserted; the map is empty (see warnings)");
    }
    let entry = WindowEntry {
        id: id.clone(),
        signature,
        bag_path: path.display().to_string(),
        topic,
        world_frame,
        bag_start_ns: stats.message_start_time,
        start_ns,
        end_ns,
        max_range,
        tree,
        hits,
        trajectory,
        last_ray: None,
        summary: summary.clone(),
    };
    let evicted = cache.insert(entry);
    if !evicted.is_empty() {
        summary["evicted_windows"] = json!(evicted);
    }
    crate::log(&format!(
        "built {id}: {} frames, {points_inserted} points, {occ} occupied voxels in {:.1} ms",
        summary["frames_processed"],
        decode_ms + insert_ms
    ));
    Ok(summary)
}
