# Benchmarks & Verification

![Speedup vs C++ OctoMap 1.10](assets/speedup.svg)

![Peak memory vs C++ OctoMap 1.10](assets/memory.svg)

## Method

- **Machine:** Apple M1 Pro (8 cores: 6 performance + 2 efficiency), macOS 15.8, Apple clang 17, Rust 1.100. Idle machine, one process at a time, 5 s pause between runs.
- **C++ baseline:** upstream OctoMap 1.10 and `dynamicEDT3D`, built from source by [`verification/golden-master/CMakeLists.txt`](../verification/golden-master/CMakeLists.txt) with `-O3 -DNDEBUG` on the library *and* every runner. It is single-threaded because upstream's OpenMP option (`OCTOMAP_OMP`) is off by default.
- **Same work on both sides:** both sides get identical inputs and parameters, and the final maps match. Every insertion scenario below ends with the same node count in C++ and Rust (on the GrandTour scans the maps are identical node for node). `-ffp-contract=off` keeps C++ from fusing multiply-adds, which Rust never does. Without it, large scans drift by a few voxels.
- **What is timed:** only the operation itself. Building inputs and tearing down maps afterwards happen outside the clock, in every language.
- **1 core vs 8 cores:** "1 core" pins `octomap-rs` to one thread, the same as C++, so this column shows the gain from data layout and algorithms alone. "8 cores" adds parallelism and is compared against single-threaded C++.
- Synthetic scenes report the median of 3–5 runs. Streaming benchmarks report per-frame mean and p95.

---

## 1. Real LiDAR: ETH Zurich RSL GrandTour (ANYmal D, Livox Mid-360)

Mission `2024-10-01-11-29-55`, frames `1000..1200` (200 scans at 10 Hz, about 10,321 points each, an 18.7 m walk), `max_range = 25 m`. Each engine runs in a separate process, and peak RAM is the OS peak RSS from `/usr/bin/time -l`. "Dropped" simulates a ROS 2 `BestEffort` subscriber with `queue_size=1`: a scan arriving while the mapper is busy is lost.

| Resolution | Engine | Mean / p95 per scan | Speedup | Dropped @ 10 Hz | Peak RAM | Nodes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 5 cm | C++ OctoMap 1.10 | 287.7 / 456.0 ms | 1.0× | 132/200 (66%) | 2,304 MiB | 32,875,848 |
| 5 cm | **octomap-rs, 1 core** | **51.3 / 66.9 ms** | **5.6×** | **0/200** | **676 MiB** (−71%) | 32,875,848 |
| 5 cm | **octomap-rs, 8 cores** | **10.4 / 14.0 ms** | **27.6×** | **0/200** | **672 MiB** (−71%) | 32,875,848 |
| 10 cm | C++ OctoMap 1.10 | 67.1 / 103.4 ms | 1.0× | 11/200 (5.5%) | 202 MiB | 6,151,328 |
| 10 cm | **octomap-rs, 1 core** | **18.2 / 24.0 ms** | **3.7×** | **0/200** | **157 MiB** (−22%) | 6,151,328 |
| 10 cm | **octomap-rs, 8 cores** | **3.9 / 5.3 ms** | **17.1×** | **0/200** | **146 MiB** (−28%) | 6,151,328 |

### Peak memory for the other charted workloads

Each workload runs alone in a fresh process and is measured the same way ([`bench_memory.py`](../benchmarks/python/bench_memory.py)). Both sides produce identical results: node counts, hits and ESDF output match.

| Workload | C++ OctoMap | octomap-rs, 1 core | octomap-rs, 8 cores |
| :--- | ---: | ---: | ---: |
| Freiburg scan, 2 cm (22.6M nodes) | 1,773 MiB | **1,098 MiB** (−38%) | **1,256 MiB** (−29%) |
| Temporal decay (`OcTreeStamped`, 50k rays) | 181 MiB | **94 MiB** (−48%) | **111 MiB** (−39%) |
| 3D ESDF `12×12×4 m` @ 5 cm, incl. building the map | 323 MiB | **117 MiB** (−64%) | **136 MiB** (−58%) |
| Ray casting × 100k on `geb079.bt` | 18.4 MiB | 18.6 MiB (+1%) | 19.2 MiB (+4%) |

8-core runs can use a little more memory than 1 core, for per-thread working memory.

## 2. Freiburg `scan.dat` and Bonxai

Freiburg `scan.dat` is the 88,206-point laser scan that ships with OctoMap; the other three are synthetic scenes. Bonxai always merges duplicate endpoints before ray casting, so OctoMap and `octomap-rs` run with `discretize=true` here, which does the same.

| Scene | C++ OctoMap (1c) | Bonxai (1c) | **octomap-rs (1c)** | **octomap-rs (8c)** | Map memory, Octo / Bonxai / rs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Freiburg scan, 5 cm | 2,398 ms | 98 ms | **321 ms** | **66 ms** | 99.7 / 39.2 / 47.4 MiB |
| Freiburg scan, 2 cm | 15,035 ms | 391 ms | **1,276 ms** | **282 ms** | 790 / 489 / 448 MiB |
| Outdoor 131k rays, 10 cm | 10,126 ms | 355 ms | **1,206 ms** | **239 ms** | 582 / 234 / 315 MiB |
| Office 80k rays, 5 cm | 2,125 ms | 93 ms | **314 ms** | **65 ms** | 121 / 51 / 60 MiB |
| Tabletop 100k, 1 cm | 182 ms | 21 ms | **70 ms** | **19 ms** | 2.30 / 2.37 / 0.97 MiB |

Map memory is what each library reports for its own data structure, not OS RSS.

**Bonxai is faster on one core.** It is a flat VDB-style voxel grid with no octree hierarchy, no pruning, no `.bt`/`.ot` files and no ESDF, and that makes it 3–4× faster than `octomap-rs` on a single core for raw insertion. `octomap-rs` keeps a full, pruned, OctoMap-compatible octree. With all 8 cores it inserts faster than single-threaded Bonxai in all five scenes.

## 3. Robotics workloads (vs OctoMap + `dynamicEDT3D` + `OcTreeStamped`)

| Workload | C++ (1c) | **octomap-rs (1c)** | **octomap-rs (8c)** |
| :--- | :---: | :---: | :---: |
| UAV: 3D ESDF `10×10×4 m` on `geb079.bt` (810k voxels) | 116.8 ms | **15.3 ms** (7.6×) | **5.7 ms** (20.5×) |
| UAV: 3D ESDF `12×12×4 m` @ 5 cm (4.7M voxels) | 837.1 ms | **95.7 ms** (8.7×) | **47.7 ms** (17.5×) |
| UAV: full tick (15k scan + ESDF + 10k gradient queries) | 648.6 ms | **93.7 ms** (6.9×) | **29.2 ms** (22.2×) |
| Nav2: 2D grid from `geb079.bt` | 3.0 ms | 3.2 ms (0.9×) | — |
| Nav2: 2D grid from 3.7M-node office | 23.8 ms | **12.3 ms** (1.9×) | — |
| AMR: `OcTreeStamped` 50k rays + decay + prune | 1,752.5 ms | **192.1 ms** (9.1×) | **42.5 ms** (41.2×) |
| AMR: full tick (20k stamped + decay + 2D grid) | 985.8 ms | **104.0 ms** (9.5×) | **29.8 ms** (33.0×) |
| MoveIt: tabletop 1 cm + change detection (100k) | 196.5 ms | **83.5 ms** (2.4×) | **38.1 ms** (5.2×) |
| MoveIt: tabletop ESDF (1.2M voxels) + 50k queries | 118.6 ms | **8.5 ms** (14.0×) | **5.1 ms** (23.4×) |
| RL: 64 agents × 2,048 rays on `geb079.bt` | 179.6 ms | **85.2 ms** (2.1×) | **13.7 ms** (13.1×) |

OctoMap has no 2D-grid API, so the C++ side uses the usual hand-written leaf projection, as in `octomap_server`.

## 4. Stress suite (16 scenarios)

| Scenario | C++ (1c) | **octomap-rs (1c)** | **octomap-rs (8c)** |
| :--- | :---: | :---: | :---: |
| S1 outdoor 131k rays, 10 cm, 60 m (16.6M nodes) | 10,316.6 ms | **1,250.9 ms** (8.2×) | **240.9 ms** (42.8×) |
| S2 tabletop 1 cm, 100k points | 540.5 ms | **446.5 ms** (1.2×) | **82.0 ms** (6.6×) |
| S2b tabletop 1 cm, `ColorOcTree` | 477.0 ms | **452.6 ms** (1.1×) | **90.5 ms** (5.3×) |
| S3 cluttered office 80k, 5 cm (3.7M nodes) | 2,180.5 ms | **338.6 ms** (6.4×) | **65.3 ms** (33.4×) |
| S4 dynamic obstacles, 20 × 15k rays | 5,425.0 ms | **1,223.1 ms** (4.4×) | **269.9 ms** (20.1×) |
| S5 `max_range = 4 m` on 80k rays | 662.8 ms | **189.6 ms** (3.5×) | **59.7 ms** (11.1×) |
| S6 coordinates at ±400 m (23.1M nodes) | 15,544.8 ms | **938.8 ms** (16.6×) | **213.2 ms** (72.9×) |
| S7 `castRay` × 100k on `geb079.bt` | 139.9 ms | **65.8 ms** (2.1×) | **11.5 ms** (12.2×) |
| S8 200 bounding-box leaf queries ¹ | 14.2 ms | **10.7 ms** (1.3×) | **1.9 ms** (7.4×) |
| S9 `search` × 200k | 3.4 ms | **2.0 ms** (1.7×) | **0.6 ms** (5.7×) |
| S10 tabletop 1 cm, `discretize=true` | 235.2 ms | **99.0 ms** (2.4×) | **23.2 ms** (10.1×) |
| S11 drone tunnel, 30 poses × 10k rays | 3,208.5 ms | **641.8 ms** (5.0×) | **160.1 ms** (20.0×) |
| S12 VGA RGB-D `ColorOcTree` (307k points) | 1,795.8 ms | **1,143.5 ms** (1.6×) | **200.5 ms** (9.0×) |
| S13 `castRay` × 25k on the 16.6M-node map | 451.5 ms | **154.5 ms** (2.9×) | **25.6 ms** (17.6×) |
| S14 100k points into a 0.5 m cube | 77.3 ms | **73.2 ms** (1.1×) | **14.7 ms** (5.3×) |
| S15 expand + prune + write/read `.ot`/`.bt` (3.7M nodes) | 726.5 ms | — | **236.3 ms** (3.1×) |

¹ Upstream `leaf_bbx_iterator` also yields coarse leaves that lie entirely outside the box. Its range test is off by one key at depths below 16, so C++ visits 1–3% more leaves here. `octomap-rs` returns only leaves that touch the box.

The Python bindings call the same engine and run within a few percent of the 8-core Rust column; see `benchmarks/python/bench_python.py`.

## 5. Fixed-rate sensor replay (Freiburg building 079, 5 cm)

Simulated 32-beam and 64-beam LiDAR scans played back on a fixed 10 Hz or 20 Hz clock. Both engines insert every scan, and "dropped" counts the scans a single-slot (`BestEffort`, `queue_size=1`) subscriber would miss.

| Stream | Engine | Mean / p95 | Dropped @ 10 Hz | Dropped @ 20 Hz |
| :--- | :--- | :---: | :---: | :---: |
| 32-beam (50 × 31.6k points) | C++ OctoMap 1.10 | 108.7 / 153.8 ms | 16/50 | 31/50 |
| 32-beam | **octomap-rs, 1 core** | **43.3 / 45.8 ms** | **0/50** | **0/50** |
| 32-beam | **octomap-rs, 8 cores** | **8.0 / 8.6 ms** | **0/50** | **0/50** |
| 64-beam (30 × 63.1k points) | C++ OctoMap 1.10 | 189.9 / 255.9 ms | 16/30 | 23/30 |
| 64-beam | **octomap-rs, 1 core** | **82.7 / 87.2 ms** | **0/30** | 15/30 |
| 64-beam | **octomap-rs, 8 cores** | **14.6 / 15.3 ms** | **0/30** | **0/30** |

---

## Verification

- **Golden master** ([`golden_master.rs`](../verification/tests/golden_master.rs)): `.bt`/`.ot` files, keys and ray traces are compared byte for byte against C++ OctoMap 1.10 in CI.
- **Differential fuzzing** ([`diff_fuzz.rs`](../verification/diff_fuzz.rs)): random command streams (inserts, updates, deletes, prune and expand, bounding-box limits, clamping changes, `search`, `castRay`) run on both implementations. Every episode must produce byte-identical `.ot` and `.bt` files.
- **Exhaustive checks** ([`proofs.rs`](../crates/octomap-core/src/proofs.rs)): every 16-bit axis value is checked for the Morton encode/decode and DDA stepping, plus shard disjointness and the storage invariants. Optional [Kani](https://github.com/model-checking/kani) harnesses are included.
- **Hardening:** `#![forbid(unsafe_code)]`, size guards on untrusted `.bt`/`.ot` headers, NaN/Inf inputs, a soak fuzzer, and the C++ wrapper tested under ASan and UBSan.

## Reproducing

```bash
# C++ reference build (OctoMap 1.10 + dynamicEDT3D; add -DBONXAI_DIR=... for the Bonxai runner)
git clone --depth 1 --branch v1.10.0 https://github.com/OctoMap/octomap /tmp/octomap-cpp
cmake -S verification/golden-master -B verification/golden-master/build -DOCTOMAP_CPP_DIR=/tmp/octomap-cpp
cmake --build verification/golden-master/build -j

# Correctness
cargo test --workspace --release
cargo run --release --example diff_fuzz -- 1000

# Stress suite and robotics workloads (run from the repo root)
verification/golden-master/build/bench_stress && cargo run --release --example bench_stress
verification/golden-master/build/bench_stacks && cargo run --release --example bench_stacks

# Freiburg / Bonxai (expects the OctoMap scan at /tmp/freiburg_scan.dat)
bzcat /tmp/octomap-cpp/octomap/share/data/scan.dat.bz2 > /tmp/freiburg_scan.dat
verification/golden-master/build/bench_vs_bonxai && cargo run --release --example bench_vs_bonxai

# Python bindings
pip install maturin numpy && (cd crates/octomap-py && maturin develop --release)
python3 benchmarks/python/replay_sensor_rate.py --geb079 --frames 50 --rays 32768 --res 0.05 --hz 10 20

# GrandTour (download dlio_map_odometry.tar + livox_points_undistorted_filtered.tar of mission
# 2024-10-01-11-29-55 from huggingface.co/datasets/leggedrobotics/grand_tour_dataset and untar them)
cargo build --release --example bench_mcap_rs
python3 benchmarks/python/bench_mcap.py --grandtour-dir path/to/mission --start-frame 1000 --frames 200 --res 0.05 --max-range 25

# Peak memory per workload (one process each)
cargo build --release --example bench_memory
python3 benchmarks/python/bench_memory.py

# Charts
python3 benchmarks/python/make_charts.py
```
