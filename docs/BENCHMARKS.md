# Benchmarks & Verification

![Speedup vs C++ OctoMap 1.10](assets/speedup.svg)

![Peak memory vs C++ OctoMap 1.10](assets/memory.svg)

## How to read this page

Every benchmark gives the same input to C++ OctoMap 1.10 and to `octomap-rs` and compares the time.

- **C++** is always one core, because upstream OctoMap is single-threaded by default.
- **octomap-rs, 1 core** is the like-for-like comparison: it shows the gain from the data layout and algorithms.
- **octomap-rs, 8 cores** adds parallelism and is still compared with C++ on one core.
- **(5.0×)** means five times faster than C++. Below 1× means slower.
- **Real or synthetic:** the GrandTour and Freiburg scans were recorded by real sensors. Everything else is generated data, or simulated scans of a real building map.

## Method

- **Machine:** one Apple M1 Pro (6 performance + 2 efficiency cores), macOS 15.8, Apple clang 17, Rust 1.100, measured on 2026-12-30. Only the ROS server (section 8) was measured on x86 Linux.
- **Conditions:** benchmarks ran one at a time with 5 s pauses. Normal desktop apps were open, so expect about 10% variation, and more for 8 cores and for times of a few milliseconds.
- **C++ build:** OctoMap 1.10 and `dynamicEDT3D`, built from source with `-O3 -DNDEBUG` ([CMakeLists.txt](../verification/golden-master/CMakeLists.txt)). `-ffp-contract=off` stops C++ from fusing multiply-adds, which Rust never does; without it, large scans differ by a few voxels.
- **Same result:** all node, hit and changed-voxel counts that the benchmarks report are equal in C++ and Rust, except for the box query marked ¹.
- **What is timed:** only the operation itself, not preparing the input or freeing the map.
- **Repeats:** GrandTour is the median of 3 full rounds, and the other workloads are the median of 3–5 repeats. Sensor replay and peak memory are single runs.
- **Raw output** of every run: [`benchmarks/results/2026-12-30`](../benchmarks/results/2026-12-30).

---

## 1. Real robot data: GrandTour

**What it measures:** the time to add each LiDAR scan to a growing map while a robot walks 18.7 m.

ETH Zurich RSL GrandTour, ANYmal D robot with a Livox Mid-360, mission `2024-10-01-11-29-55`, scans 1000–1199: 200 scans at 10 Hz, about 10,321 points each, 25 m maximum range.

| Voxel size | Engine | Mean per scan | 95th percentile | Speedup | Dropped at 10 Hz (simulated) | Peak RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 5 cm | C++ OctoMap, 1 core | 315.8 ms | 497.8 ms | 1.0× | 136 of 200 (68%) | 1,877 MiB |
| 5 cm | **octomap-rs, 1 core** | **52.7 ms** | 69.0 ms | **6.0×** | 0 of 200 (0%) | 741 MiB (−61%) |
| 5 cm | **octomap-rs, 8 cores** | **10.7 ms** | 14.3 ms | **29.4×** | 0 of 200 (0%) | 677 MiB (−64%) |
| 10 cm | C++ OctoMap, 1 core | 76.1 ms | 121.1 ms | 1.0× | 30 of 200 (15%) | 223 MiB |
| 10 cm | **octomap-rs, 1 core** | **18.9 ms** | 25.1 ms | **4.0×** | 0 of 200 (0%) | 173 MiB (−22%) |
| 10 cm | **octomap-rs, 8 cores** | **4.2 ms** | 5.7 ms | **18.0×** | 0 of 200 (0%) | 146 MiB (−34%) |

Both engines build the same map: 32,875,848 nodes at 5 cm and 6,151,328 at 10 cm.

- **Spread over the 3 rounds:** at 5 cm, 5.6–6.0× on 1 core and 27.1–29.8× on 8. At 10 cm, 3.9–4.2× and 16.1–19.4×.
- **Dropped scans are simulated** from the measured times: a scan that arrives while the previous one is still being inserted counts as lost, as with a ROS 2 subscriber that keeps only the latest message. No ROS system was running.
- **Peak RAM** is the whole process, measured by the operating system. C++ at 5 cm varied between 1,736 and 2,354 MiB from round to round, and its slower rounds were the ones with less RAM in use, so the Mac was probably short of free memory.

## 2. Peak memory of other workloads

**What it measures:** the most RAM the whole process uses, with each workload in its own process.

| Workload | C++, 1 core | octomap-rs, 1 core | octomap-rs, 8 cores |
| :--- | ---: | ---: | ---: |
| Build a map from the Freiburg scan at 2 cm (22.6M nodes) | 1,773.0 MiB | 1,126.7 MiB (−36%) | 1,267.6 MiB (−29%) |
| Build a timestamped map from 50,000 rays, then fade old data | 182.8 MiB | 95.2 MiB (−48%) | 110.4 MiB (−40%) |
| Build an office map, then a 12×12×4 m distance field at 5 cm | 316.8 MiB | 121.3 MiB (−62%) | 138.8 MiB (−56%) |
| Load a map and cast 100,000 rays | 18.4 MiB | 18.7 MiB (+2%) | 19.3 MiB (+5%) |

8-core runs can need more memory than 1-core runs because each thread has its own working memory.

## 3. One large scan, compared with OctoMap and Bonxai

**What it measures:** the time to insert one scan into an empty map. [Bonxai](https://github.com/facontidavide/Bonxai) is another fast C++ mapping library.

Bonxai always merges duplicate points first, so the other two do the same here (`discretize=true`). The Freiburg scan (88,206 points) ships with OctoMap; the other scenes are synthetic. Speedups are relative to C++ OctoMap.

| Scene | C++ OctoMap, 1 core | Bonxai, 1 core | octomap-rs, 1 core | octomap-rs, 8 cores |
| :--- | ---: | ---: | ---: | ---: |
| Freiburg scan (real), 5 cm | 2,682 ms | 103.5 ms | **322.7 ms** (8.3×) | **66.1 ms** (40.6×) |
| Freiburg scan (real), 2 cm | 16,814 ms | 405.5 ms | **1,328 ms** (12.7×) | **283.7 ms** (59.3×) |
| Outdoor, 131k points, 10 cm | 10,102 ms | 367.8 ms | **1,214 ms** (8.3×) | **243.9 ms** (41.4×) |
| Office, 80k points, 5 cm | 2,709 ms | 99.3 ms | **316.7 ms** (8.6×) | **65.4 ms** (41.4×) |
| Tabletop, 100k points, 1 cm | 206.8 ms | 22.1 ms | **70.8 ms** (2.9×) | **18.0 ms** (11.5×) |

**On one core, Bonxai is 3.1–3.3× faster than octomap-rs.** It is a flat voxel grid without an octree, pruning, `.bt`/`.ot` files or distance fields. With 8 cores, octomap-rs is faster than single-core Bonxai in all five scenes.

Size of the finished map, as reported by each library:

| Scene | C++ OctoMap | Bonxai | octomap-rs |
| :--- | ---: | ---: | ---: |
| Freiburg scan (real), 5 cm | 99.7 MiB | 39.2 MiB | 47.4 MiB |
| Freiburg scan (real), 2 cm | 790.2 MiB | 489.5 MiB | 448.0 MiB |
| Outdoor, 131k points, 10 cm | 582.3 MiB | 234.2 MiB | 315.0 MiB |
| Office, 80k points, 5 cm | 121.1 MiB | 51.2 MiB | 60.3 MiB |
| Tabletop, 100k points, 1 cm | 2.3 MiB | 2.4 MiB | 1.0 MiB |

## 4. Robotics tasks

**What it measures:** complete steps that robots typically run. These are synthetic workloads modelled on such tasks; they do not run MoveIt, Nav2 or a real robot. Distance fields are compared with `dynamicEDT3D`.

| Task | What happens | C++, 1 core | octomap-rs, 1 core | octomap-rs, 8 cores |
| :--- | :--- | ---: | ---: | ---: |
| **Distance field, real building** | 3D distance-to-obstacle field (ESDF), 10×10×4 m at 8 cm, on the Freiburg building map | 113.5 ms | **17.2 ms** (6.6×) | **6.3 ms** (18.1×) |
| **Distance field, office** | The same at 5 cm over 12×12×4 m (4.7M voxels) | 957.1 ms | **107.2 ms** (8.9×) | **50.6 ms** (18.9×) |
| **Drone planning step** | Insert a 15k-point scan into an empty map, build a distance field, look up 10k points. octomap-rs also returns gradients | 710.4 ms | **119.0 ms** (6.0×) | **43.6 ms** (16.3×) |
| **2D grid, real building** | Flatten the building map into a 2D occupancy grid | 3.1 ms | **4.7 ms** (0.66×) | single-threaded |
| **2D grid, office** | The same for a 3.7M-node map | 24.5 ms | **16.9 ms** (1.4×) | single-threaded |
| **Fading old data** | Insert 50k rays into a timestamped map, fade outdated voxels, prune | 1,944 ms | **204.6 ms** (9.5×) | **42.6 ms** (45.6×) |
| **Mobile robot step** | Insert 20k rays with timestamps, fade, flatten to a 2D grid | 1,083 ms | **107.4 ms** (10.1×) | **32.1 ms** (33.8×) |
| **Robot arm: tabletop scan** | Insert 100k points at 1 cm and record which voxels changed | 217.3 ms | **90.1 ms** (2.4×) | **41.7 ms** (5.2×) |
| **Robot arm: distance field** | Distance field over the tabletop (1.2M voxels), then 50k lookups | 143.8 ms | **8.8 ms** (16.3×) | **5.7 ms** (25.2×) |
| **Simulated LiDAR** | Cast 131k rays into the building map, as in training 64 simulated robots | 183.4 ms | **89.9 ms** (2.0×) | **14.1 ms** (13.1×) |

- **2D grids:** OctoMap has no function for this, so the C++ side uses the usual hand-written projection, as in `octomap_server`. On the small building map, octomap-rs is slower.
- **Timestamps:** `octomap::OcTreeStamped` always uses the current time, so the C++ side needs an extra pass to set the test's timestamps. That pass is included in its time.

## 5. Stress tests

**What it measures:** 16 single operations, chosen to include cases where octomap-rs gains little. The Python column calls the same engine through the Python package on 8 cores.

| Operation | C++, 1 core | octomap-rs, 1 core | octomap-rs, 8 cores | Python, 8 cores |
| :--- | ---: | ---: | ---: | ---: |
| Outdoor LiDAR, 131k rays, 10 cm, 60 m range (16.6M nodes) | 11,064 ms | **1,329 ms** (8.3×) | **243.9 ms** (45.4×) | 251.5 ms |
| Tabletop, 100k points, 1 cm | 630.6 ms | **476.3 ms** (1.3×) | **89.8 ms** (7.0×) | 86.8 ms |
| Tabletop with colour | 560.6 ms | **457.1 ms** (1.2×) | **93.2 ms** (6.0×) | 94.5 ms |
| Cluttered office, 80k rays, 5 cm (3.7M nodes) | 2,698 ms | **338.4 ms** (8.0×) | **71.2 ms** (37.9×) | 68.7 ms |
| Moving obstacles, 20 scans of 15k rays | 6,210 ms | **1,219 ms** (5.1×) | **283.7 ms** (21.9×) | 273.6 ms |
| Office with a 4 m range limit | 681.0 ms | **188.0 ms** (3.6×) | **45.1 ms** (15.1×) | 41.1 ms |
| Map 400 m away from the origin, 40k rays (23.1M nodes) | 16,511 ms | **968.4 ms** (17.1×) | **296.1 ms** (55.8×) | 236.1 ms |
| Cast 100k rays in the Freiburg building | 139.7 ms | **70.5 ms** (2.0×) | **12.0 ms** (11.7×) | 12.3 ms |
| Read 200 small boxes of the map ¹ | 14.3 ms | **12.1 ms** (1.2×) | **2.6 ms** (5.4×) | 10.5 ms |
| Look up 200k points | 3.4 ms | **2.1 ms** (1.6×) | **1.4 ms** (2.5×) | 0.6 ms |
| Tabletop, duplicate points merged first | 238.0 ms | **105.4 ms** (2.3×) | **25.7 ms** (9.2×) | 22.2 ms |
| Drone in a tunnel, 30 scans of 10k rays | 3,208 ms | **652.0 ms** (4.9×) | **158.3 ms** (20.3×) | 143.4 ms |
| Depth camera image with colour, 307k points | 1,818 ms | **1,188 ms** (1.5×) | **303.8 ms** (6.0×) | 207.2 ms |
| Cast 25k rays in the 16.6M-node outdoor map | 457.4 ms | **184.1 ms** (2.5×) | **27.0 ms** (16.9×) | 27.0 ms |
| 100k points into a 0.5 m cube | 77.8 ms | **77.7 ms** (1.0×) | **16.7 ms** (4.7×) | 12.2 ms |
| Expand, prune, write and read `.ot` and `.bt` (3.7M nodes) | 702.7 ms | not measured | **279.9 ms** (2.5×) | 249.4 ms |

¹ OctoMap's box iterator also returns some large leaves that lie completely outside the box, so C++ visits more leaves (381,269 occupied leaves instead of 359,570). octomap-rs returns only leaves that touch the box.

Python generates its own input with NumPy, so its maps can differ from the others by a few voxels. For the 200 boxes it returns the voxels as arrays, which is more work than the counting done in C++ and Rust.

## 6. Keeping up with a LiDAR sensor

**What it measures:** whether scans are lost at a fixed sensor rate. Simulated LiDAR scans of the Freiburg building map, 5 cm voxels, 15 m range. octomap-rs runs through its Python package.

| Sensor | Engine | Mean per scan | 95th percentile | Dropped at 10 Hz (simulated) | Dropped at 20 Hz (simulated) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 32 beams, 50 scans of 31.6k points | C++ OctoMap, 1 core | 126.5 ms | 176.9 ms | 25 of 50 | 34 of 50 |
| 32 beams, 50 scans of 31.6k points | **octomap-rs, 1 core** | 44.5 ms | 47.3 ms | 0 of 50 | 0 of 50 |
| 32 beams, 50 scans of 31.6k points | **octomap-rs, 8 cores** | 8.1 ms | 8.8 ms | 0 of 50 | 0 of 50 |
| 64 beams, 30 scans of 63.1k points | C++ OctoMap, 1 core | 193.2 ms | 262.7 ms | 16 of 30 | 23 of 30 |
| 64 beams, 30 scans of 63.1k points | **octomap-rs, 1 core** | 82.9 ms | 87.6 ms | 0 of 30 | 15 of 30 |
| 64 beams, 30 scans of 63.1k points | **octomap-rs, 8 cores** | 14.7 ms | 15.6 ms | 0 of 30 | 0 of 30 |

Dropped scans are counted as in section 1.

## 7. Converting to and from `octomap::OcTree`

**What it measures:** the extra cost when a library needs OctoMap's own type. **No other benchmark on this page includes a conversion.**

The maps from section 1 are converted in memory with `octomap_rs_convert.hpp`. Conversion runs on one core.

| Map | Nodes | to `octomap::OcTree` | from `octomap::OcTree` | Peak RAM, mapping only | Peak RAM, mapping + one conversion to `octomap::OcTree` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GrandTour, 5 cm | 32,875,848 | 1,892 ms | 1,279 ms | 677 MiB | 1,745 MiB |
| GrandTour, 10 cm | 6,151,328 | 297 ms | 203 ms | 146 MiB | 335 MiB |

Each conversion copies the whole map. Converting after every scan can cost more time than octomap-rs saves, so convert only when a library needs the map.

---

## 8. Whole ROS 2 server

**What it measures:** the time `octomap_server` needs for one scan, from receiving the point cloud to having sent all maps. This includes the ROS parts that are the same in both servers, such as transforming and filtering points.

| Scene | Topics | octomap_server 2.3.1, 1 core | octomap_rs_server, 1 core | octomap_rs_server, 4 cores | Peak RAM, 1 core |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Indoor, 5 cm | Default settings | 475 ms | **81 ms** (5.9×) | **32 ms** (14.8×) | 186 → 146 MiB (−21%) |
| Indoor, 5 cm | 3 map topics | 469 ms | **98 ms** (4.8×) | **42 ms** (11.1×) | 170 → 128 MiB (−25%) |
| Indoor, 5 cm | Binary map only | 324 ms | **62 ms** (5.2×) | **23 ms** (14.2×) | 139 → 106 MiB (−24%) |
| Outdoor, 10 cm | Default settings | 2,427 ms | **427 ms** (5.7×) | **211 ms** (11.5×) | 631 → 433 MiB (−31%) |
| Outdoor, 10 cm | 3 map topics | 2,441 ms | **476 ms** (5.1×) | **243 ms** (10.0×) | 560 → 354 MiB (−37%) |
| Outdoor, 10 cm | Binary map only | 1,870 ms | **297 ms** (6.3×) | **118 ms** (15.8×) | 428 → 227 MiB (−47%) |

- **Machine:** GitHub Actions virtual machines with 4 AMD EPYC cores, Ubuntu 24.04, ROS 2 Jazzy, `octomap_server` from apt (building it with `-O3` gave the same speed). Each row ran on its own machine and all servers of a row on the same one. Machines differ: in another run, indoor with default settings was 456 → 98 → 43 ms (4.7× and 10.6×).
- **Scenes:** both are simulated scans. Indoor: 40 scans of 31,584 points in a real building map. Outdoor: 25 scans of about 15,500 points along a generated street.
- **Default settings** send every topic after every scan. *3 map topics* and *Binary map only* use `latch:=false`, which only sends topics with a subscriber.
- **Method:** one scan at a time through real ROS topics, median of 3 rounds, times logged by the servers. Until a subscriber written in Python has received all maps, it takes 1–48 ms longer; counted that way, the speedup is 4.5–6.2× on one core and 8.9–15.2× on four.
- **Same result:** all maps received after the last scan were byte-identical.

## Verification

- **Golden master** ([`golden_master.rs`](../verification/tests/golden_master.rs)): `.bt`/`.ot` files, keys and ray traces are compared byte for byte against C++ OctoMap 1.10 in CI.
- **Differential fuzzing** ([`diff_fuzz.rs`](../verification/diff_fuzz.rs)): random command streams (inserts, updates, deletes, prune and expand, bounding-box limits, clamping changes, change detection, `search`, `castRay`) run on both implementations. Every episode must produce byte-identical `.ot` and `.bt` files and the same list of changed voxels.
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

# Stress tests and robotics tasks (run from the repo root)
verification/golden-master/build/bench_stress && cargo run --release --example bench_stress
verification/golden-master/build/bench_stacks && cargo run --release --example bench_stacks

# Freiburg / Bonxai (expects the OctoMap scan at /tmp/freiburg_scan.dat)
bzcat /tmp/octomap-cpp/octomap/share/data/scan.dat.bz2 > /tmp/freiburg_scan.dat
verification/golden-master/build/bench_vs_bonxai && cargo run --release --example bench_vs_bonxai

# Python bindings
pip install maturin numpy && (cd crates/octomap-py && maturin develop --release)
python3 benchmarks/python/bench_python.py
python3 benchmarks/python/replay_sensor_rate.py --geb079 --frames 50 --rays 32768 --res 0.05 --hz 10 20
python3 benchmarks/python/replay_sensor_rate.py --geb079 --frames 30 --rays 65536 --res 0.05 --hz 10 20

# GrandTour (download dlio_map_odometry.tar + livox_points_undistorted_filtered.tar of mission
# 2024-10-01-11-29-55 from huggingface.co/datasets/leggedrobotics/grand_tour_dataset and untar them)
cargo build --release --example bench_mcap_rs
python3 benchmarks/python/bench_mcap.py --grandtour-dir path/to/mission --start-frame 1000 --frames 200 --res 0.05 --max-range 25 --json-out gt.json

# Conversion (rebuild the C++ side with the Rust library linked in)
cargo build --release -p octomap-cxx
cmake -S verification/golden-master -B verification/golden-master/build -DOCTOMAP_CPP_DIR=/tmp/octomap-cpp \
      -DOCTOMAP_CXX_LIB=$PWD/target/release/liboctomap_cxx.a
cmake --build verification/golden-master/build -j
python3 benchmarks/python/bench_convert.py --grandtour-dir path/to/mission

# Peak memory per workload (one process each)
cargo build --release --example bench_memory
python3 benchmarks/python/bench_memory.py

# ROS 2 server (in a sourced workspace with octomap_rs_server built; needs ros-<distro>-octomap-server)
python3 ros2/octomap_rs_server/test/compare_with_upstream.py
python3 benchmarks/ros/bench_server.py \
  --server "octomap_server=$(ros2 pkg prefix octomap_server)/lib/octomap_server/octomap_server_node" \
  --server "octomap_rs_server, 1 core=$(ros2 pkg prefix octomap_rs_server)/lib/octomap_rs_server/octomap_server_node@1"

# Charts and GIF
python3 benchmarks/python/make_charts.py
python3 benchmarks/python/make_demo_gif.py --grandtour-dir path/to/mission --times gt.json
```
