# octomap-mcp

**Ask an LLM 3D questions about a robot recording.** `octomap-mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server for Claude Desktop, Claude Code, Cursor and other MCP clients. Point it at a ROS 2 `.mcap` file and ask things like:

> *"At 4.0 s the drone aborted. Was there really an obstacle in its braking corridor, or was it a sensor glitch?"*

The LLM never sees the point clouds. The server reads only the requested time window from disk, places each LiDAR frame in the world with `/tf`, builds an [OctoMap](../../README.md) voxel map with `octomap-core`, and answers ray-cast and region queries in milliseconds with small JSON replies (each under 4 KB). It can also save a [Rerun](https://rerun.io) `.rrd` 3D clip as visual proof.

- Pure Rust, one binary. No ROS installation, no Python, no database.
- Reads zstd, lz4 and uncompressed MCAP. Files with a summary section (everything `ros2 bag record` writes) are read chunk by chunk, so the size of the file does not matter.
- Tells a **real obstacle** apart from a **blind spot** (occupied vs never observed) and from a **one-frame ghost** (dust, birds, multipath): it counts how many frames actually hit each voxel.
- stdout carries only JSON-RPC frames. Logs go to stderr.

## Quick start

```bash
# From a checkout of this repository (add --features rerun for .rrd export, slower first build):
cargo install --path crates/octomap-mcp --features rerun

# No recording at hand? Write the synthetic demo flight used by the tests:
octomap-mcp --write-demo-bag /tmp/demo_flight.mcap
```

Then register the server with your client.

**Claude Code**

```bash
claude mcp add octomap -- octomap-mcp
```

**Claude Desktop** (`claude_desktop_config.json`) or **Cursor** (`~/.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "octomap": {
      "command": "/Users/you/.cargo/bin/octomap-mcp",
      "args": ["--allow-dir", "/Users/you/bags", "--allow-dir", "/tmp"]
    }
  }
}
```

Use the absolute path that `which octomap-mcp` prints. `--allow-dir` is optional; without it the server may read any `.mcap` file and write `.rrd` files anywhere the user can.

## Example prompts

1. *"Open /tmp/demo_flight.mcap. The drone logged an abort at about 4 s. Was there an obstacle inside a 0.35 m corridor ahead of it, or was it a sensor glitch? Check whether the hit persists, and save a Rerun clip to /tmp/abort.rrd."*
2. *"In /data/run_17.mcap, build a 0.1 m map of 40–45 s in `odom`. What is the closest obstacle to the robot at the end of the window, and is anything unobserved within 1 m of its path?"*
3. *"Between 12 and 14 s the planner reported a blocked doorway at about (4.2, 1.0, 0.8). Count occupied vs unknown voxels in a 1 m box there, and tell me whether the obstacle was there in most frames or just a few."*

## What a session looks like

Output of the real server on the demo flight. The drone flies along +x at 1.5 m height toward a wall at x = 3.0, past a thin pole; one LiDAR frame (t = 4.0 s) contains a ghost return at x ≈ 1.52.

```text
build_voxel_window  t 3.5–5.0 s, 0.05 m      -> w_2: 16 frames, 141,013 points, 7,297 occupied voxels, 100 ms
raycast_clearance   w_2 from [0.8,0,1.5] +x, corridor 0.35 m
                    -> status occupied, min_clearance_m 2.2, hit_point [3.025, 0.025, 1.525],
                       hit_persistence {hit_frames 16 of 16, class persistent}
check_obstacle_persistence  at the ghost [1.52, 0, 1.5]
                    -> verdict transient: hit in 1 frame (t = 4.0 s), 11 later frames saw through it,
                       occupied now: false
check_obstacle_persistence  at the wall  -> verdict persistent, occupied now
query_region_occupancy  box ahead of the drone
                    -> 2 clusters: wall (2,440 voxels, centroid x = 3.025) and pole (121 voxels);
                       nearest obstacle the pole, 1.69 m away
```

So the answer is: the abort was triggered by a one-frame ghost; the nearest real obstacle in the corridor was the wall 2.2 m ahead.

## Tools

| Tool | What it does |
| :--- | :--- |
| `inspect_mcap` | Topics, message counts, duration, start/end time, TF frames. Call it first. |
| `build_voxel_window` | Builds the voxel map of `[t_start_sec, t_end_sec]` (seconds since the bag start, or absolute `t_start_ns`/`t_end_ns`) in `world_frame`. Returns a `window_id`, map statistics, the sensor trajectory and warnings. Identical requests reuse the cached window. |
| `raycast_clearance` | One ray, or parallel rays filling a corridor of `corridor_radius_m`. Closest occupied hit, whether unknown space comes first, and the hit's persistence. `status` is `occupied`, `unknown` or `clear`. |
| `query_region_occupancy` | Occupied / free / unknown voxel counts in a box, the nearest occupied voxel to a reference point, and the 3 largest obstacle clusters. |
| `check_obstacle_persistence` | Ghost or real? How many frames hit voxels near a point, when, and whether they are still occupied. |
| `render_anomaly_rrd` | Saves a cropped Rerun `.rrd`: voxels coloured by height, transient voxels in magenta, the sensor trajectory, the last corridor and its hit. Needs `--features rerun`. |
| `list_windows` | The windows currently in memory. |

Full argument schemas are in [`src/tools.rs`](src/tools.rs); MCP clients show them automatically.

### Persistence classes

Each voxel remembers in how many frames a LiDAR point landed in it.

| Class | Meaning |
| :--- | :--- |
| `persistent` | Hit in at least 3 frames and in at least half of the frames since it was first hit: a solid object. |
| `transient` | Hit in only 1–2 frames although later frames looked again: dust, a bird, a multipath ghost, or something that moved away. |
| `too_recent` | First hit in the last 2 frames of the window. Build a window that ends 1–2 s later to decide. |
| `intermittent` | Anything else: partly occluded, at the edge of the field of view, or moving. |

Counting frames does not know whether a voxel was inside the field of view in every frame, so a real object that the sensor only glimpsed can look `transient`. Treat the class as evidence, not a verdict; `hit_frames`, `first_hit_sec` and `last_hit_sec` are always included.

### Placing frames with TF

Each cloud is transformed from its `header.frame_id` to `world_frame` at its header stamp, through chained `/tf` and `/tf_static` transforms (for example `map -> odom -> base_link -> lidar_link`), interpolating dynamic transforms in time. Nothing is dropped silently:

- If TF exists but a frame cannot be placed (unknown frame, or no transform within `tf_tolerance_sec`), that frame is **dropped**, counted in `tf_missing_frames`, and the reason is in `warnings`.
- If the file has **no TF at all**, every frame is placed at `fallback_origin` without rotation and a warning says so. This is only meaningful for a sensor that did not move.
- Clouds already in `world_frame` (for example deskewed clouds in `map`) need `sensor_frame` so the ray origin is known.

## Server options

```text
octomap-mcp [--max-windows N] [--max-points N] [--max-frames N] [--allow-dir DIR]...
octomap-mcp --write-demo-bag PATH [--demo-no-tf]
```

| Option | Default | |
| :--- | :--- | :--- |
| `--max-windows` | 4 | Voxel windows kept in memory; the least recently used one is evicted. |
| `--max-points` | 5,000,000 | Most points per window; larger windows keep every n-th point (with a warning). |
| `--max-frames` | 2,000 | Upper limit for the `max_frames` argument (default 200; frames are subsampled evenly). |
| `--allow-dir` | none | Restrict bag reads and `.rrd` writes to these directories (repeatable). |

`.rrd` files are written by Rerun SDK 0.46; open them with a matching viewer (`pip install "rerun-sdk==0.46.*"`, then `rerun file.rrd`).

## Performance

Measured on an Apple M1 Pro (8 cores), release build, demo flight (241 × 41 beams at 10 Hz):

| Window | Points | Resolution | Build time |
| :--- | ---: | ---: | ---: |
| 0.5 s (6 frames) | 51,621 | 0.05 m | 35 ms |
| 1.5 s (16 frames) | 141,013 | 0.05 m | 100 ms |
| 5 s (50 frames) | 422,955 | 0.05 m | 343 ms |

Queries take under 5 ms. Build time grows with points × ray length / resolution: long outdoor ranges at fine resolution are slower, so the defaults are 0.1 m and 20 m.

## Testing

```bash
cargo test -p octomap-mcp                        # unit tests + end-to-end stdio test
cargo test -p octomap-mcp --features rerun --release   # also checks the .rrd export
```

[`tests/e2e_stdio.rs`](tests/e2e_stdio.rs) writes the synthetic flight, spawns the real binary, runs the MCP handshake and every tool over stdio, checks that every stdout line is a JSON-RPC frame, and asserts the answers: the wall is found at x = 3.0 within one voxel, the ghost is `too_recent` in a window that ends at it and `transient` in one that extends past it, the area behind the sensor is `unknown`, a bag without TF produces an explicit warning, and a 5 s window (~420k points) builds in under 500 ms in release mode (this timing check runs when `OCTOMAP_MCP_ASSERT_PERF=1` is set, as in CI, because a busy machine would fail it).

The server has also been run by hand on a real ROS 2 recording: the public [NUWAY](https://huggingface.co/datasets/xrkong/nuway_rosbag) campus-shuttle bag (1.3 GB, 9 `PointCloud2` topics, `/tf` with `map -> base_link`):

- `inspect_mcap` reads the 1.3 GB file in about 0.25 s (from the summary section; no message data is read).
- `build_voxel_window` on `/lidar/localisation_merged/cloud` places frames through TF: 320k points from 12 frames in about 0.7 s at 0.1 m.
- In this file `/tf` has gaps and `/tf_static` is empty, so frames without a TF sample within 0.25 s are dropped and counted (31 of 43), and the per-sensor Velodyne topic fails with `frame 'lidar_velodyne_front' never appears in TF`. With `use_tf: false` the Velodyne data builds in the sensor frame.
- `raycast_clearance`, `query_region_occupancy`, `check_obstacle_persistence` and `render_anomaly_rrd` all answer on the real map.

These runs are not part of the automated tests, which use the synthetic flight and small files written by the official MCAP writer (see [`octomap-mcap`](../octomap-mcap)). Reports from other robot bags are very welcome.

## How it works

```text
MCP client (LLM) ──stdin/stdout JSON-RPC──▶ octomap-mcp
                                              ├─ octomap-mcap: MCAP chunks → CDR → PointCloud2 + TF → world-frame points
                                              ├─ octomap-core: OcTree insert (Morton-coded, multi-core), cast_ray_detailed,
                                              │                bbx_occupancy_counts
                                              ├─ per-window hit counts (frames per voxel) for persistence
                                              └─ Rerun SDK (optional): .rrd snapshot
```
