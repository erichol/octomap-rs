# octomap-mcap

Read ROS 2 `.mcap` recordings in pure Rust, without a ROS installation. Used by [`octomap-mcp`](../octomap-mcp).

- **`McapReader`** streams messages from disk. With a summary section it reads only the chunks that overlap the requested time range and contain a requested channel; files without one are scanned once on open. Chunks may be zstd, lz4 or uncompressed. `#![forbid(unsafe_code)]`.
- **`cdr`**: ROS 2 CDR reader/writer (little- and big-endian, alignment relative to the 4-byte encapsulation header).
- **`pointcloud2`**: `sensor_msgs/msg/PointCloud2` → `Vec<Vec3A>` (FLOAT32/FLOAT64 `x`, `y`, `z`; NaN/Inf points skipped and counted).
- **`tf`**: `tf2_msgs/msg/TFMessage` decoding and a `TfBuffer` that looks up chained transforms through the common ancestor, interpolating dynamic edges in time.
- **`window::load_window`**: the frames of one time window, transformed into a world frame, with explicit warnings when TF is missing.
- **`McapWriter`** and **`demo`**: write small MCAP files and a synthetic drone flight for tests.

```rust
use octomap_mcap::{inspect, McapReader};

let mut bag = McapReader::open("flight.mcap")?;
let info = inspect(&mut bag)?;
println!("{:.1} s, point clouds: {:?}", info.duration_sec(), info.pointcloud_topics);
```

```bash
cargo run -p octomap-mcap --example mcap_info -- flight.mcap
```

The reader is tested against files written by the official `mcap` Python writer (zstd, lz4, unchunked, and without index or statistics): see [`tests/fixtures/make_fixtures.py`](tests/fixtures/make_fixtures.py). Files written by `McapWriter` open in the official reader.

Not supported: XCDR2 encapsulation, non-CDR message encodings, attachments and metadata records (they are skipped).
