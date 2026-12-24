//! End-to-end test: writes the synthetic drone-flight `.mcap` (wall at x = 3.0, pole, one-frame
//! ghost at x = 1.52 in the frame at t = 4.0 s), spawns the real `octomap-mcp` binary, drives the
//! MCP handshake and every tool over stdio, and checks the answers.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};

const BIN: &str = env!("CARGO_BIN_EXE_octomap-mcp");
const RES: f64 = 0.05;

struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Client {
    fn spawn(args: &[&str]) -> Self {
        let mut child = Command::new(BIN)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn octomap-mcp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        }
    }

    fn send(&mut self, msg: &Value) {
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Reads one stdout line; every line must be a JSON-RPC 2.0 frame.
    fn recv(&mut self) -> Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        let v: Value = serde_json::from_str(&line)
            .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line:?}"));
        assert_eq!(v["jsonrpc"], "2.0", "{line}");
        v
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let r = self.recv();
        assert_eq!(r["id"], id);
        r
    }

    /// Calls a tool; returns `(is_error, parsed JSON or error text)`.
    fn call(&mut self, name: &str, args: Value) -> (bool, Value) {
        let r = self.request("tools/call", json!({"name": name, "arguments": args}));
        let res = &r["result"];
        let text = res["content"][0]["text"]
            .as_str()
            .expect("text content")
            .to_owned();
        assert!(text.len() < 4096, "{name} output is {} bytes", text.len());
        let is_err = res["isError"].as_bool().unwrap();
        if is_err {
            (true, Value::String(text))
        } else {
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(v, res["structuredContent"]);
            (false, v)
        }
    }

    fn ok(&mut self, name: &str, args: Value) -> Value {
        let (e, v) = self.call(name, args);
        assert!(!e, "{name} failed: {v}");
        v
    }

    fn close(mut self) {
        drop(self.stdin);
        let mut rest = String::new();
        self.stdout.read_line(&mut rest).unwrap();
        assert!(
            rest.is_empty(),
            "unexpected output after the last response: {rest:?}"
        );
        assert!(self.child.wait().unwrap().success());
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("octomap-mcp-e2e-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_bag(path: &Path, no_tf: bool) {
    let mut cmd = Command::new(BIN);
    cmd.arg("--write-demo-bag").arg(path);
    if no_tf {
        cmd.arg("--demo-no-tf");
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty(), "--write-demo-bag wrote to stdout");
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn handshake(c: &mut Client) {
    let r = c.request(
        "initialize",
        json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "0"}}),
    );
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(r["result"]["serverInfo"]["name"], "octomap-mcp");
    assert!(r["result"]["capabilities"]["tools"].is_object());
    c.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    let tools = c.request("tools/list", json!({}));
    let names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    for n in [
        "inspect_mcap",
        "build_voxel_window",
        "raycast_clearance",
        "query_region_occupancy",
        "check_obstacle_persistence",
        "render_anomaly_rrd",
        "list_windows",
    ] {
        assert!(names.contains(&n), "missing tool {n}");
    }
    assert_eq!(c.request("ping", json!({}))["result"], json!({}));
}

#[test]
fn full_workflow_on_synthetic_flight() {
    let dir = tmpdir("flight");
    let bag = dir.join("flight.mcap");
    write_bag(&bag, false);
    let bag_s = bag.to_str().unwrap();

    let mut c = Client::spawn(&[]);
    handshake(&mut c);

    // inspect_mcap
    let info = c.ok("inspect_mcap", json!({"bag_path": bag_s}));
    assert_eq!(f(&info["duration_sec"]), 6.0);
    assert_eq!(info["pointcloud_topics"][0]["topic"], "/lidar/points");
    assert_eq!(info["pointcloud_topics"][0]["msg_count"], 60);
    assert_eq!(info["has_tf"], true);
    assert_eq!(info["has_tf_static"], true);
    assert_eq!(
        info["tf_frames"],
        json!(["base_link", "lidar_link", "map", "odom"])
    );
    assert_eq!(info["other_topics"][0]["topic"], "/abort");

    let build = |c: &mut Client, t0: f64, t1: f64| {
        c.ok(
            "build_voxel_window",
            json!({"bag_path": bag_s, "topic": "/lidar/points", "t_start_sec": t0, "t_end_sec": t1,
                   "resolution_m": RES, "max_range_m": 20.0, "world_frame": "map"}),
        )
    };

    // Window holding only the ghost frame: the ghost is the closest obstacle ahead.
    let w1 = build(&mut c, 4.0, 4.0);
    assert_eq!(w1["window_id"], "w_1");
    assert_eq!(w1["frames_processed"], 1);
    assert_eq!(w1["tf_missing_frames"], 0);
    assert_eq!(w1["placement"], "tf");
    assert!(f(&w1["points_skipped_nonfinite"]) > 0.0);
    let pose = &w1["sensor_trajectory_summary"]["end_pose"];
    assert_eq!(pose, &json!([0.8, 0.0, 1.5]));
    let r = c.ok(
        "raycast_clearance",
        json!({"window_id": "w_1", "origin": [0.8, 0.0, 1.5], "direction": [2.0, 0.0, 0.0], "max_distance_m": 5.0}),
    );
    assert_eq!(r["status"], "occupied");
    let hit_x = f(&r["hit_point"][0]);
    assert!((1.5..=1.55).contains(&hit_x), "ghost hit at x = {hit_x}");
    assert!((f(&r["min_clearance_m"]) - 0.7).abs() <= RES, "{r}");
    assert_eq!(r["hit_persistence"]["hit_frames"], 1);
    assert_eq!(r["hit_persistence"]["class"], "too_recent");
    assert_eq!(r["unknown_before_hit"], false);

    // Window that extends 1 s past the ghost: later frames saw through it.
    let w2 = build(&mut c, 3.5, 5.0);
    assert_eq!(w2["window_id"], "w_2");
    assert_eq!(w2["frames_processed"], 16);
    // Offset 0.5 m sideways so the ray misses the pole and the ghost: it must hit the wall.
    let r = c.ok(
        "raycast_clearance",
        json!({"window_id": "w_2", "origin": [0.8, 0.5, 1.5], "direction": [1.0, 0.0, 0.0], "max_distance_m": 8.0}),
    );
    assert_eq!(r["status"], "occupied");
    assert!((f(&r["hit_point"][0]) - 3.0).abs() <= RES, "{r}");
    assert!((f(&r["min_clearance_m"]) - 2.2).abs() <= RES, "{r}");
    assert_eq!(r["hit_persistence"]["class"], "persistent");
    // The swept corridor through the ghost location also reports the wall now.
    let r = c.ok(
        "raycast_clearance",
        json!({"window_id": "w_2", "origin": [0.8, 0.0, 1.5], "direction": [1.0, 0.0, 0.0],
               "max_distance_m": 8.0, "corridor_radius_m": 0.35}),
    );
    assert_eq!(r["status"], "occupied");
    assert!(f(&r["rays_cast"]) > 50.0);
    assert!((f(&r["min_clearance_m"]) - 2.2).abs() <= RES, "{r}");
    assert_eq!(f(&r["hit_lateral_offset_m"]), 0.0);
    // Behind the sensor nothing was ever observed.
    let r = c.ok(
        "raycast_clearance",
        json!({"window_id": "w_2", "origin": [0.8, 0.0, 1.5], "direction": [-1.0, 0.0, 0.0], "max_distance_m": 3.0}),
    );
    assert_eq!(r["status"], "unknown");
    assert!(r["hit_point"].is_null());
    assert!(
        r["origin_unknown"].is_null(),
        "the origin itself was observed: {r}"
    );
    // An origin in never-observed space gets a hint towards the trajectory.
    let r = c.ok(
        "raycast_clearance",
        json!({"window_id": "w_2", "origin": [-5.0, 8.0, 6.0], "direction": [1.0, 0.0, 0.0], "max_distance_m": 3.0}),
    );
    assert_eq!(r["origin_unknown"], true, "{r}");
    assert!(r["hint"].as_str().unwrap().contains("sensor pose"), "{r}");

    // Ghost vs wall vs pole.
    let g = c.ok(
        "check_obstacle_persistence",
        json!({"window_id": "w_2", "point": [1.52, 0.0, 1.5]}),
    );
    assert_eq!(g["verdict"], "transient");
    assert_eq!(g["strongest_voxel_persistence"]["hit_frames"], 1);
    assert_eq!(f(&g["strongest_voxel_persistence"]["first_hit_sec"]), 4.0);
    assert_eq!(g["voxels_occupied_now"], 0);
    let w = c.ok(
        "check_obstacle_persistence",
        json!({"window_id": "w_2", "point": [3.0, 0.5, 1.5]}),
    );
    assert_eq!(w["verdict"], "persistent");
    assert_eq!(w["strongest_voxel_occupied_now"], true);
    let p = c.ok(
        "check_obstacle_persistence",
        json!({"window_id": "w_2", "point": [2.15, -1.0, 1.5], "radius_m": 0.1}),
    );
    assert_eq!(p["verdict"], "persistent");
    let empty = c.ok(
        "check_obstacle_persistence",
        json!({"window_id": "w_2", "point": [1.0, 0.0, 2.5], "radius_m": 0.1}),
    );
    assert_eq!(empty["verdict"], "no_hits");

    // Region in front of the drone: wall and pole, nearest is the pole.
    let q = c.ok(
        "query_region_occupancy",
        json!({"window_id": "w_2", "min": [1.0, -1.5, 0.5], "max": [3.2, 1.5, 2.5], "reference_point": [0.8, 0.0, 1.5]}),
    );
    assert_eq!(q["cluster_count"], 2, "{q}");
    let pole_d = ((2.2f64 - 0.05 - 0.8).powi(2) + 1.0).sqrt();
    assert!(
        (f(&q["nearest_occupied_distance_m"]) - pole_d).abs() <= RES,
        "{q}"
    );
    let tot = f(&q["occupied_voxels"]) + f(&q["free_voxels"]) + f(&q["unknown_voxels"]);
    assert!(f(&q["occupied_voxels"]) > 0.0 && f(&q["unknown_voxels"]) > 0.0 && tot > 0.0);
    let wall = &q["clusters_top3"][0];
    assert!((f(&wall["centroid"][0]) - 3.025).abs() <= RES, "{wall}");
    assert_eq!(wall["persistence"]["class"], "persistent");
    assert_eq!(q["cluster_centroids_top3"][0], wall["centroid"]);

    // Identical request -> cached window.
    let again = build(&mut c, 3.5, 5.0);
    assert_eq!(again["window_id"], "w_2");
    assert_eq!(again["cached"], true);

    // A 5-second window (~420k points) builds fast in release.
    let w3 = build(&mut c, 1.0, 6.0);
    assert_eq!(w3["frames_processed"], 50);
    let pts = f(&w3["points_inserted"]);
    assert!((100_000.0..=500_000.0).contains(&pts), "{pts}");
    // Wall-clock limits fail on a busy machine, so the 500 ms budget is only
    // enforced when asked for (CI sets OCTOMAP_MCP_ASSERT_PERF=1).
    eprintln!("5 s window build: {} ms", w3["build_time_ms"]);
    if !cfg!(debug_assertions) && std::env::var_os("OCTOMAP_MCP_ASSERT_PERF").is_some() {
        assert!(f(&w3["build_time_ms"]) < 500.0, "{w3}");
    }

    let lw = c.ok("list_windows", json!({}));
    assert_eq!(lw["windows"][0]["window_id"], "w_3");
    assert_eq!(lw["windows"].as_array().unwrap().len(), 3);

    // render_anomaly_rrd
    c.ok(
        "raycast_clearance",
        json!({"window_id": "w_2", "origin": [0.8, 0.0, 1.5], "direction": [1.0, 0.0, 0.0], "corridor_radius_m": 0.35}),
    );
    let rrd = dir.join("abort.rrd");
    let (is_err, v) = c.call(
        "render_anomaly_rrd",
        json!({"window_id": "w_2", "output_path": rrd.to_str().unwrap(), "crop_radius_m": 5.0}),
    );
    if cfg!(feature = "rerun") {
        assert!(!is_err, "{v}");
        assert!(f(&v["voxels_logged"]) > 1000.0);
        assert_eq!(v["last_ray_included"], true);
        let bytes = std::fs::read(&rrd).unwrap();
        assert!(bytes.len() > 1000);
        assert_eq!(&bytes[..4], b"RRF2", "not an .rrd file");
    } else {
        assert!(is_err);
        assert!(v.as_str().unwrap().contains("--features rerun"), "{v}");
    }

    // Input validation.
    let (e, v) = c.call(
        "raycast_clearance",
        json!({"window_id": "w_2", "origin": [0, 0, 1], "direction": [0, 0, 0]}),
    );
    assert!(e && v.as_str().unwrap().contains("non-zero"), "{v}");
    let (e, v) = c.call(
        "raycast_clearance",
        json!({"window_id": "w_99", "origin": [0, 0, 1], "direction": [1, 0, 0]}),
    );
    assert!(
        e && v.as_str().unwrap().contains("unknown window_id"),
        "{v}"
    );
    let (e, _) = c.call(
        "raycast_clearance",
        json!({"window_id": "w_2", "origin": [0, 1], "direction": [1, 0, 0]}),
    );
    assert!(e);
    let (e, v) = c.call(
        "inspect_mcap",
        json!({"bag_path": dir.join("missing.mcap").to_str().unwrap()}),
    );
    assert!(e && v.as_str().unwrap().contains("does not exist"), "{v}");
    let (e, v) = c.call(
        "build_voxel_window",
        json!({"bag_path": bag_s, "topic": "/nope"}),
    );
    assert!(e && v.as_str().unwrap().contains("/lidar/points"), "{v}");
    let (e, v) = c.call(
        "build_voxel_window",
        json!({"bag_path": bag_s, "topic": "/lidar/points", "t_start_sec": 100.0}),
    );
    assert!(
        e && v.as_str().unwrap().contains("outside the recording"),
        "{v}"
    );
    let (e, _) = c.call(
        "query_region_occupancy",
        json!({"window_id": "w_2", "min": [1, 1, 1], "max": [0, 0, 0]}),
    );
    assert!(e);
    // Unknown method and garbage lines get JSON-RPC errors, and the server keeps going.
    assert!(c.request("does/not/exist", json!({}))["error"]["code"] == -32601);
    c.send(&Value::String("not a request".into()));
    assert_eq!(c.recv()["error"]["code"], -32600);
    assert_eq!(c.request("ping", json!({}))["result"], json!({}));
    c.close();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn missing_tf_is_reported_not_hidden() {
    let dir = tmpdir("notf");
    let bag = dir.join("notf.mcap");
    write_bag(&bag, true);
    let mut c = Client::spawn(&[]);
    handshake(&mut c);
    let info = c.ok("inspect_mcap", json!({"bag_path": bag.to_str().unwrap()}));
    assert_eq!(info["has_tf"], false);
    assert_eq!(info["tf_frames"], json!([]));
    let w = c.ok(
        "build_voxel_window",
        json!({"bag_path": bag.to_str().unwrap(), "topic": "/lidar/points", "t_start_sec": 3.5, "t_end_sec": 4.0,
               "resolution_m": RES, "fallback_origin": [0.8, 0.0, 1.5]}),
    );
    assert_eq!(w["frames_processed"], 6);
    assert_eq!(w["tf_missing_frames"], 6);
    assert_eq!(w["placement"], "fallback_origin");
    let warn = w["warnings"][0].as_str().unwrap();
    assert!(warn.contains("no /tf"), "{warn}");
    c.close();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn allow_dir_restricts_paths() {
    let dir = tmpdir("allow");
    let other = tmpdir("other");
    let bag = other.join("x.mcap");
    write_bag(&bag, true);
    let mut c = Client::spawn(&["--allow-dir", dir.to_str().unwrap(), "--max-windows", "1"]);
    handshake(&mut c);
    let (e, v) = c.call("inspect_mcap", json!({"bag_path": bag.to_str().unwrap()}));
    assert!(e && v.as_str().unwrap().contains("--allow-dir"), "{v}");
    c.close();
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&other).ok();
}
