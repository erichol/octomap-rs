//! Tool registry: JSON schemas, descriptions and dispatch.

use serde_json::{json, Value};

use crate::args::{err, Args, ToolResult};
use crate::state::{WindowCache, WindowEntry};
use crate::{render_rrd, spatial, window, Config};

pub const INSTRUCTIONS: &str = "\
octomap-mcp answers 3D spatial questions about ROS 2 .mcap recordings by building a voxel \
occupancy map (OctoMap) of a time window and querying it. Workflow: (1) inspect_mcap to find \
the PointCloud2 topic, duration and TF frames; (2) build_voxel_window for a few seconds around \
the event (times are seconds since the bag start) - it returns a window_id; (3) query it with \
raycast_clearance (is the path/corridor ahead clear? occupied vs unknown), query_region_occupancy \
(what is inside a box, nearest obstacle, clusters) and check_obstacle_persistence (was a hit a \
one-frame ghost or a solid object?); (4) optionally render_anomaly_rrd to save a Rerun 3D clip as \
visual proof. All coordinates are metres in the window's world_frame. To tell a sensor ghost \
from a real obstacle, build a window that extends 1-2 s past the event: later frames clear ghosts.";

fn vec3_schema(desc: &str) -> Value {
    json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": desc})
}

fn window_id_schema() -> Value {
    json!({"type": "string", "description": "Id returned by build_voxel_window, e.g. \"w_1\"."})
}

pub fn list() -> Value {
    let mut tools = vec![
        json!({
            "name": "inspect_mcap",
            "title": "Inspect MCAP recording",
            "description": "List the topics, message counts, duration, start/end time and TF frames of a ROS 2 .mcap file. Call this first to find the PointCloud2 topic and the world frame name.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bag_path": {"type": "string", "description": "Absolute path to the .mcap file."}
                },
                "required": ["bag_path"]
            },
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "build_voxel_window",
            "title": "Build voxel map of a time window",
            "description": "Stream the PointCloud2 frames of [t_start_sec, t_end_sec] (seconds since the bag start; or absolute t_start_ns/t_end_ns) from disk, place them in world_frame using /tf + /tf_static, and build an occupancy voxel map. Returns a window_id for the query tools plus map statistics, the sensor trajectory and warnings (always read them: e.g. missing TF). Identical requests reuse the cached window. A few seconds at 0.1 m resolution typically builds in well under a second.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bag_path": {"type": "string", "description": "Absolute path to the .mcap file."},
                    "topic": {"type": "string", "description": "sensor_msgs/msg/PointCloud2 topic, e.g. /lidar/points."},
                    "t_start_sec": {"type": "number", "description": "Window start, seconds since the bag start (default 0)."},
                    "t_end_sec": {"type": "number", "description": "Window end, seconds since the bag start (default: end of bag)."},
                    "t_start_ns": {"type": "integer", "description": "Alternative: absolute start log time in ns."},
                    "t_end_ns": {"type": "integer", "description": "Alternative: absolute end log time in ns."},
                    "resolution_m": {"type": "number", "description": "Voxel size in metres, 0.01-2 (default 0.1)."},
                    "max_range_m": {"type": "number", "description": "Rays longer than this are truncated (default 20)."},
                    "min_range_m": {"type": "number", "description": "Drop points closer than this to the sensor, e.g. self-hits on the robot body (default 0)."},
                    "world_frame": {"type": "string", "description": "TF frame to build the map in (default \"map\"; use \"odom\" if there is no map frame)."},
                    "use_tf": {"type": "boolean", "description": "Place frames with TF (default true). If false, or the file has no TF at all, points are treated as offsets from fallback_origin without rotation."},
                    "fallback_origin": vec3_schema("Sensor position used without TF (default [0,0,0])."),
                    "sensor_frame": {"type": "string", "description": "Only for clouds already in world_frame: TF frame whose origin is the sensor position."},
                    "max_frames": {"type": "integer", "description": "Subsample to at most this many frames (default 200)."},
                    "max_points": {"type": "integer", "description": "Keep every n-th point so the window has at most this many points (server cap applies)."},
                    "tf_tolerance_sec": {"type": "number", "description": "How far a dynamic transform may be extrapolated past its last sample (default 0.25)."}
                },
                "required": ["bag_path", "topic"]
            },
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "raycast_clearance",
            "title": "Ray / corridor clearance check",
            "description": "Cast a ray, or a bundle of parallel rays filling a cylinder of corridor_radius_m (a robot/drone safety corridor), from origin along direction. Reports the closest occupied voxel (min_clearance_m, hit_point), whether unobserved space comes first (first_blocking, unknown_before_hit, nearest_unknown_m: a blind spot is not an obstacle), and hit_persistence: how many frames actually hit that voxel (class persistent / transient / too_recent / intermittent). status is occupied, unknown (no obstacle but unobserved space) or clear.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "window_id": window_id_schema(),
                    "origin": vec3_schema("Ray start [x,y,z] in metres (e.g. the sensor/robot position)."),
                    "direction": vec3_schema("Ray direction (any length, not zero), e.g. the direction of travel."),
                    "max_distance_m": {"type": "number", "description": "How far to look (default 10)."},
                    "corridor_radius_m": {"type": "number", "description": "Radius of the swept corridor; 0 = a single ray (default 0)."}
                },
                "required": ["window_id", "origin", "direction"]
            },
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "query_region_occupancy",
            "title": "Occupancy inside a box",
            "description": "Count occupied, free and unknown voxels inside an axis-aligned box, find the occupied voxel nearest to reference_point (default: box centre) and the 3 largest obstacle clusters (voxels up to 2 cells apart are joined) with their extent and persistence.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "window_id": window_id_schema(),
                    "min": vec3_schema("Box minimum corner [x,y,z]."),
                    "max": vec3_schema("Box maximum corner [x,y,z]."),
                    "reference_point": vec3_schema("Point to measure the nearest obstacle from (default: box centre).")
                },
                "required": ["window_id", "min", "max"]
            },
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "check_obstacle_persistence",
            "title": "Ghost or real obstacle?",
            "description": "For LiDAR hits within radius_m of point: in how many frames of the window did points land there, when, and is the voxel still occupied. verdict: persistent (solid object), transient (1-2 frames although later frames looked again: dust, bird, multipath ghost, or something that left), too_recent (first seen in the last 2 frames: extend the window), intermittent, or no_hits.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "window_id": window_id_schema(),
                    "point": vec3_schema("Location to check, e.g. a hit_point from raycast_clearance."),
                    "radius_m": {"type": "number", "description": "Search radius (default 0.3)."}
                },
                "required": ["window_id", "point"]
            },
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "render_anomaly_rrd",
            "title": "Export Rerun 3D snapshot",
            "description": "Write a Rerun .rrd file showing the occupied voxels near crop_center (coloured by height; voxels classed transient in magenta), the sensor trajectory and the last raycast corridor with its hit point. Open it with `rerun <file>`. Needs a server built with --features rerun.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "window_id": window_id_schema(),
                    "output_path": {"type": "string", "description": "Absolute path of the .rrd file to write (overwritten if it exists)."},
                    "crop_center": vec3_schema("Centre of the exported sphere (default: last ray origin or last sensor pose)."),
                    "crop_radius_m": {"type": "number", "description": "Radius of the exported sphere (default 10)."},
                    "include_last_ray": {"type": "boolean", "description": "Draw the last raycast_clearance corridor (default true)."}
                },
                "required": ["window_id", "output_path"]
            },
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "openWorldHint": false}
        }),
        json!({
            "name": "list_windows",
            "title": "List cached voxel windows",
            "description": "List the voxel windows currently held in memory (most recently used first) with their bag, topic, time range and resolution.",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
    ];
    if !cfg!(feature = "rerun") {
        tools[5]["description"] = json!(format!(
            "{} (This binary was built WITHOUT Rerun support: calls return an error explaining how to rebuild.)",
            tools[5]["description"].as_str().unwrap()
        ));
    }
    json!({ "tools": tools })
}

pub fn is_known(name: &str) -> bool {
    matches!(
        name,
        "inspect_mcap"
            | "build_voxel_window"
            | "raycast_clearance"
            | "query_region_occupancy"
            | "check_obstacle_persistence"
            | "render_anomaly_rrd"
            | "list_windows"
    )
}

fn list_windows(cache: &WindowCache) -> Value {
    let windows: Vec<Value> = cache
        .iter()
        .map(|e| {
            let rel = |t: u64| crate::args::r3(t.saturating_sub(e.bag_start_ns) as f64 * 1e-9);
            json!({
                "window_id": e.id,
                "bag_path": e.bag_path,
                "topic": e.topic,
                "world_frame": e.world_frame,
                "t_start_sec": rel(e.start_ns),
                "t_end_sec": rel(e.end_ns),
                "resolution_m": e.tree.resolution(),
                "max_range_m": e.max_range,
                "frames_processed": e.frames_processed(),
            })
        })
        .collect();
    json!({ "windows": windows, "max_windows": cache.capacity() })
}

fn window<'a>(args: &Args, cache: &'a mut WindowCache) -> ToolResult<&'a mut WindowEntry> {
    let id = args.str("window_id")?;
    let ids = cache.ids();
    match cache.get_mut(id) {
        Some(e) => Ok(e),
        None => err(format!(
            "unknown window_id '{id}' (it may have been evicted; cached windows: {ids:?}). Call build_voxel_window again."
        )),
    }
}

/// Runs one tool. `Err` becomes an `isError: true` result.
pub fn call(
    name: &str,
    raw_args: &Value,
    cfg: &Config,
    cache: &mut WindowCache,
) -> ToolResult<Value> {
    let empty = json!({});
    let args = Args::new(if raw_args.is_null() { &empty } else { raw_args })?;
    match name {
        "inspect_mcap" => window::inspect_mcap(&args, cfg),
        "build_voxel_window" => window::build_voxel_window(&args, cfg, cache),
        "raycast_clearance" => spatial::raycast_clearance(&args, window(&args, cache)?),
        "query_region_occupancy" => spatial::query_region_occupancy(&args, window(&args, cache)?),
        "check_obstacle_persistence" => {
            spatial::check_obstacle_persistence(&args, window(&args, cache)?)
        }
        "render_anomaly_rrd" => render_rrd::render_anomaly_rrd(&args, window(&args, cache)?, cfg),
        "list_windows" => Ok(list_windows(cache)),
        _ => err(format!("unknown tool '{name}'")),
    }
}
