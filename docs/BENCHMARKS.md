# Benchmarks & Verification

> **Building the C++ baseline:** `verification/golden-master/CMakeLists.txt` compiles upstream OctoMap 1.10 (and `dynamicEDT3D`) from source with `-O3 -DNDEBUG` applied to the library *and* every runner, single-threaded (upstream's default `OCTOMAP_OMP=OFF`):
>
> ```bash
> git clone --depth 1 --branch v1.10.0 https://github.com/OctoMap/octomap /tmp/octomap-cpp
> cmake -S verification/golden-master -B verification/golden-master/build -DOCTOMAP_CPP_DIR=/tmp/octomap-cpp
> cmake --build verification/golden-master/build -j
> ```

All benchmarks ran strictly sequentially on Apple Silicon (`arm64`), comparing upstream C++ (`-O3`) against Rust (`--release`) and Python (`octomap_rs` via PyO3 + zero-copy NumPy). We report **strict 1-core vs 1-core** alongside **8-core** so algorithmic/memory-layout gains and multi-core scaling are clearly separated.

![octomap-rs vs C++ OctoMap 1.10 + dynamicEDT3D speedup overview](assets/benchmarks_overview.png)

![Peak Memory vs C++ OctoMap 1.10](assets/ram_overview.png)

---

## 0. Public ETH Zurich RSL GrandTour Dataset (ANYmal D Quadruped, Real 10 Hz Livox Mid-360)

Strictly sequential, isolated native processes (`bench_mcap_cpp` `-O3` vs `bench_mcap_rs` `--release`, [bench_mcap.py](../benchmarks/python/bench_mcap.py)) on public **ETH RSL GrandTour** mission `2024-10-01-11-29-55` (frames `1000..1200`: `200` scans × avg `10,321` undistorted 3D LiDAR points over an `18.7 m` walk, `max_range = 25 m`, native `10.0 Hz`, OS Peak RSS measured via `/usr/bin/time -l`):

| Resolution & Engine | Mean / p95 Latency | Speedup | Sustained Rate | Dropped @ 10 Hz | Peak OS RAM | Final Nodes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5 cm`** — C++ OctoMap 1.10 (`-O3`, 1c) | `289.2` / `447.9 ms` | `1.0×` | `3.5 Hz` | `133/200` (**66.5%**) | `1,852.7 MiB` | `32,875,853` |
| **`5 cm`** — **`octomap-rs` (1-core fair)** | **`52.1` / `67.7 ms`** | **5.5×** | **`19.2 Hz`** | **`0/200` (0.0%)** | **`713.1 MiB`** (**−62%**) | `32,875,848` |
| **`5 cm`** — **`octomap-rs` (8-core)** | **`10.4` / `14.1 ms`** | **27.8×** | **`96.1 Hz`** | **`0/200` (0.0%)** | **`667.4 MiB`** (**−64%**) | `32,875,848` |
| **`10 cm`** — C++ OctoMap 1.10 (`-O3`, 1c) | `68.5` / `105.1 ms` | `1.0×` | `14.6 Hz` | `15/200` (**7.5%**) | `212.9 MiB` | `6,151,329` |
| **`10 cm`** — **`octomap-rs` (1-core fair)** | **`18.3` / `24.6 ms`** | **3.7×** | **`54.6 Hz`** | **`0/200` (0.0%)** | **`159.2 MiB`** (**−25%**) | `6,151,328` |
| **`10 cm`** — **`octomap-rs` (8-core)** | **`3.9` / `5.4 ms`** | **17.5×** | **`255.6 Hz`** | **`0/200` (0.0%)** | **`145.7 MiB`** (**−32%**) | `6,151,328` |

---

## 1. Real Freiburg Laser Data (`scan.dat`): OctoMap 1.10 vs Bonxai (2023) vs `octomap-rs`

Head-to-head on the official **real Freiburg `scan.dat` (`88,206` 3D laser points)** and stress scenes ([bench_vs_bonxai.cpp](../benchmarks/cpp/bench_vs_bonxai.cpp), [bench_vs_bonxai.rs](../benchmarks/rust/bench_vs_bonxai.rs)). Because Bonxai always deduplicates endpoints before raycasting, `discretize=true` is the exact apples-to-apples mode against Bonxai's `RayMode::Exact`:

| Dataset / Scene | C++ OctoMap 1.10 (1c) | C++ Bonxai 2023 (1c, Exact) | **Rust `octomap-rs` (1c — Fair)** | **Rust `octomap-rs` (8c)** | Steady RAM (Octo / Bonxai / Rust) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real Freiburg `scan.dat`** (`88,206` pts @ `5cm`) | `3,319.3 ms` | `109.0 ms` | **`343.6 ms`** *(9.7× vs Octo)* | **`84.4 ms`** *(39.3× vs Octo)* | `99.7` / `39.2` / `47.4 MiB` |
| **Real Freiburg `scan.dat`** (`88,206` pts @ `2cm`) | `20,039.9 ms` | `578.4 ms` | **`1,380.8 ms`** *(14.5× vs Octo)* | **`334.1 ms`** *(60.0× vs Octo)* | `790.2` / `489.5` / **`448.0 MiB`** |
| **Outdoor 131k LiDAR** (`10cm`, `60m`) | `13,099.9 ms` | `451.6 ms` | **`1,297.1 ms`** *(10.1× vs Octo)* | **`306.8 ms`** *(42.7× vs Octo)* | `581.8` / `234.2` / `315.0 MiB` |
| **Cluttered Office 80k** (`5cm`) | `3,193.5 ms` | `106.2 ms` | **`335.7 ms`** *(9.5× vs Octo)* | **`83.4 ms`** *(38.3× vs Octo)* | `121.1` / `51.2` / `60.3 MiB` |
| **Tabletop 1cm** (`100k` pts, `1cm`) | `221.1 ms` | `23.7 ms` | **`75.5 ms`** *(2.9× vs Octo)* | **`28.2 ms`** *(7.8× vs Octo)* | `2.30` / `2.37` / **`0.97 MiB`** |

> **Honest trade-off vs. Bonxai:** Bonxai is a flat 3-level VDB voxel grid (single-threaded, no internal octree hierarchy, no pruning, no `.bt`/`.ot`, no ESDF), which makes it ~2.4×–3.2× faster on 1 core for raw insertion. `octomap-rs` maintains a **full lossless pruned octree** (100% OctoMap-compatible, using *less* RAM on prunable maps like `freiburg_2cm` and `tabletop_1cm`) and **beats Bonxai across 8 cores** (`84 ms` vs `109 ms`, `334 ms` vs `578 ms`) while shipping built-in ESDF, 2D grids, and Python/ROS 2 bindings.

---

## 2. Full-Stack Robotics Benchmarks (vs. C++ `OctoMap 1.10` + `dynamicEDT3D` + `OcTreeStamped`)

End-to-end benchmarks across all 4 major robotics stacks ([bench_stacks.cpp](../benchmarks/cpp/bench_stacks.cpp), [bench_stacks.rs](../benchmarks/rust/bench_stacks.rs), [bench_stacks_py.py](../benchmarks/python/bench_stacks_py.py)):

| Robotics Stack & Workload | C++ 1c (`OctoMap` + `dynamicEDT3D`) | **Rust 1c *(Fair 1c)*** | **Rust 8c** | Python `octomap_rs` (8c) |
| :--- | :---: | :---: | :---: | :---: |
| **UAV: 3D ESDF `10×10×4m` @ `8cm`** (`geb079.bt`, `810k` vox) | `133.17 ms` | **`16.71 ms`** (**8.0×**) | **`6.40 ms`** (**20.8×**) | `5.95 ms` (**22.4×**) |
| **UAV: High-Res 3D ESDF `12×12×4m` @ `5cm`** (`4.70M` vox) | `1,161.97 ms` | **`106.84 ms`** (**10.9×**) | **`53.42 ms`** (**21.8×**) | `53.78 ms` (**21.6×**) |
| **UAV: Full Drone Tick** (`15k` scan + `8×8×3m` ESDF + `10k` grads) | `897.44 ms` (`1.1 Hz`) | **`102.97 ms`** (**8.7×**) | **`34.91 ms`** (**28.6 Hz**, **25.7×**) | `33.73 ms` (**29.6 Hz**) |
| **Nav2/AMR: 2D `OccupancyGrid`** (`3.7M`-node office) | `32.09 ms` | **`18.57 ms`** (**1.7×**) | — | `18.30 ms` (**1.75×**) |
| **Nav2/AMR: `OcTreeStamped` `50k` + Temporal Decay** | `2,189.22 ms` | **`205.36 ms`** (**10.7×**) | **`48.64 ms`** (**45.0×**) | `44.33 ms` (**49.4×**) |
| **Nav2/AMR: Full AMR Tick** (`20k` stamped + decay + 2D grid) | `1,271.24 ms` (`0.8 Hz`) | **`118.43 ms`** (**10.7×**) | **`37.58 ms`** (**26.6 Hz**, **33.8×**) | — |
| **MoveIt 2: Tabletop `1cm` + Change Detection** (`100k` pts) | `226.75 ms` | **`88.96 ms`** (**2.6×**) | **`41.18 ms`** (**5.5×**) | `40.00 ms` (**5.7×**) |
| **MoveIt 2: Tabletop `1cm` ESDF (`1.2M` vox) + `50k` Arm Queries** | `161.83 ms` | **`9.32 ms`** (**17.4×**) | **`9.55 ms`** (`10.78 ms` signed) | `5.86 ms` (`8.79 ms` signed) |
| **RL/Sim: 64-Agent Synthetic LiDAR (`131k` rays, `geb079.bt`)** | `197.97 ms` (`5.1 Hz`) | **`88.41 ms`** (**2.2×**) | **`15.02 ms`** (**66.6 Hz**, **13.2×**) | `13.93 ms` (**71.8 Hz**) |

---

## 3. 15-Scenario Stress Benchmark Suite (C++ vs Rust vs Python)

Run sequentially across [bench_stress.cpp](../benchmarks/cpp/bench_stress.cpp), [bench_stress.rs](../benchmarks/rust/bench_stress.rs), and [bench_python.py](../benchmarks/python/bench_python.py):

| Stress Scenario | C++ OctoMap 1.10 (1c) | Rust (1c) | Rust (8c) | Python `octomap_rs` (8c) |
| :--- | :---: | :---: | :---: | :---: |
| **S1: Outdoor 131k LiDAR** (`0.10m`, `60m`, `16.6M` nodes) | `12,859.97 ms` | `1,339.45 ms` (**9.6×**) | `309.22 ms` (**41.6×**) | `302.66 ms` (**42.5×**) |
| **S2a: 1cm Tabletop** (`100k` pts, `discretize=false`) | `603.23 ms` | `459.65 ms` (**1.3×**) | `90.42 ms` (**6.7×**) | `92.87 ms` (**6.5×**) |
| **S2b: 1cm Tabletop `ColorOcTree`** (`100k` RGB-D) | `540.44 ms` | `468.37 ms` (**1.2×**) | `107.01 ms` (**5.1×**) | `99.17 ms` (**5.5×**) |
| **S3: Cluttered Multi-Room Office** (`80k`, `0.05m`, `3.7M` nodes) | `2,917.15 ms` | `360.30 ms` (**8.1×**) | `87.03 ms` (**33.5×**) | `77.08 ms` (**37.8×**) |
| **S4: Dynamic Obstacles** (`20×15k = 300k` rays) | `7,745.13 ms` | `1,277.85 ms` (**6.1×**) | `319.73 ms` (**24.2×**) | `302.91 ms` (**25.6×**) |
| **S5: Short `max_range` Cutoff** (`4m` on `80k` rays) | `756.19 ms` | `192.36 ms` (**3.9×**) | `50.19 ms` (**15.1×**) | `41.44 ms` (**18.2×**) |
| **S6: Extreme Coords `±400m`** (`40k`, `0.10m`, `23.1M` nodes) | `21,395.09 ms` | `1,042.26 ms` (**20.5×**) | `284.57 ms` (**75.2×**) | `271.65 ms` (**78.8×**) |
| **S7: RL `castRay` `100k` rays** (`geb079.bt`, `95,668` hits) | `149.40 ms` | `68.43 ms` (**2.2×**) | `10.45 ms` (**14.3×**) | `10.75 ms` (**13.9×**) |
| **S8: MoveIt 200 BBX Windows** (`geb079.bt`) | `15.31 ms` | `13.38 ms` (**1.14×**) | `2.14 ms` (**7.2×**) | `1.96 ms` count (**7.8×**) / `8.46 ms` vox |
| **S9: `search` `200k` queries** (`geb079.bt`) | `3.48 ms` | `2.09 ms` (**1.7×**) | `0.59 ms` (**5.9×**) | `0.53 ms` into (**6.5×**) / `0.60 ms` 1-arr |
| **S10: 1cm Tabletop `discretize=true`** (`100k` pts) | `271.54 ms` | `103.55 ms` (**2.6×**) | `32.40 ms` (**8.4×**) | `29.90 ms` (**9.1×**) |
| **S11: 30-Pose 3D Drone SLAM Tunnel** (`300k` rays, `3.4M` nodes) | `4,035.10 ms` | `700.44 ms` (**5.8×**) | `205.49 ms` (**19.6×**) | `178.48 ms` (**22.6×**) |
| **S12: Full VGA `640×480` RGB-D `ColorOcTree`** (`307.2k` pts) | `2,163.47 ms` | `1,175.46 ms` (**1.8×**) | `220.79 ms` (**9.8×**) | `218.30 ms` (**9.9×**) |
| **S13: Outdoor `16.6M`-Node Map `castRay`** (`25k` rays, `60m`) | `513.56 ms` | `177.63 ms` (**2.9×**) | `28.56 ms` (**18.0×**) | `29.85 ms` (**17.2×**) |
| **S14: Adversarial Single-Cluster Hotspot** (`100k` → `0.5m` cube) | `81.09 ms` | `75.34 ms` (**1.1×**) | `18.72 ms` (**4.3×**) | `12.33 ms` (**6.6×**) |
| **S15: 3.7M-Node Persistence & Maint. Pipeline** (`expand+prune+.ot+.bt`) | `933.57 ms` | — | `292.34 ms` (**3.2×**) | `299.59 ms` (**3.1×**) |

---

## 4. Isolated Peak OS RSS (`/usr/bin/time -l`) & Steady-State RAM

| Workload (Clean Isolated Process) | C++ Peak RSS (Steady) | `octomap-rs` 1c Peak RSS (Steady) | `octomap-rs` 8c Peak RSS | Peak RSS Delta |
| :--- | :---: | :---: | :---: | :---: |
| **100k-ray scan** (`1.72M` nodes) | 254.8 MiB (44.4 MiB) | **137.9 MiB** (**36.9 MiB**) | 226.7 MiB | **−45.9%** (1c) / **−11.0%** (8c) |
| **10×20k SLAM** (`3.44M` nodes) | 461.6 MiB (82.0 MiB) | **154.5 MiB** (**35.8 MiB**) | **150.2 MiB** | **−66.5%** (1c) / **−67.5%** (8c) |
| **50k RGB-D `ColorOcTree`** (`1.92M` nodes) | 220.6 MiB (53.8 MiB) | — | **130.8 MiB** (**37.1 MiB**) | **−40.7%** |
| **Loaded `geb079.bt`** (`532k` nodes) | 16.3 MiB (14.5 MiB) | **13.8 MiB** (**8.8 MiB**) | — | **−15.0%** (**−39.4%** steady) |

---

## 5. Real-Sensor-Rate Replay (`10 Hz` & `20 Hz` — Frame-Drop Benchmark)

Replaying 32-beam (`32k` rays/scan) and 64-beam (`65k` rays/scan) LiDAR trajectories inside real **Freiburg Building 079** (`geb079.bt` @ `5cm`) on a fixed sensor clock with ROS 2 `BestEffort` (`queue_size=1`) drop-stale-scan semantics ([replay_sensor_rate.py](../benchmarks/python/replay_sensor_rate.py) — also supports real Freiburg `.graph` and KITTI `.bin` + `poses.txt` sequences):

| LiDAR Stream (`5cm`, Freiburg 079) | Engine | Mean / p95 Latency | Sustained Rate | Dropped @ **10 Hz** (`100ms`) | Dropped @ **20 Hz** (`50ms`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **32-beam** (`50×31.6k` hits) | C++ OctoMap 1.10 (1c) | `135.2` / `182.5 ms` | `7.4 Hz` | `25/50` (**50.0%**) | `34/50` (**68.0%**) |
| **32-beam** (`50×31.6k` hits) | **`octomap-rs` (1-core fair)** | **`45.6` / `48.1 ms`** | **`21.9 Hz`** | **`0/50` (0.0%)** | **`0/50` (0.0%)** |
| **32-beam** (`50×31.6k` hits) | **`octomap-rs` (8-core)** | **`8.4` / `9.2 ms`** | **`119.0 Hz`** | **`0/50` (0.0%)** | **`0/50` (0.0%)** |
| **64-beam** (`30×63.1k` hits) | C++ OctoMap 1.10 (1c) | `236.2` / `323.2 ms` | `4.2 Hz` | `19/30` (**63.3%**) | `24/30` (**80.0%**) |
| **64-beam** (`30×63.1k` hits) | **`octomap-rs` (1-core fair)** | **`85.4` / `90.1 ms`** | **`11.7 Hz`** | **`0/30` (0.0%)** | `15/30` (50.0%) |
| **64-beam** (`30×63.1k` hits) | **`octomap-rs` (8-core)** | **`15.2` / `16.8 ms`** | **`65.9 Hz`** | **`0/30` (0.0%)** | **`0/30` (0.0%)** |

---

## 6. Architecture Highlights

| Subsystem | Legacy C++ OctoMap (`1.10`) | `octomap-rs` Engine | Advantage |
| :--- | :--- | :--- | :--- |
| **Spatial Addressing** | `OcTreeKey` (`uint16_t[3]`) + 16 heap pointer hops | Depth-tagged 64-bit Morton code (`MortonKey(u64)`) | O(1) parent (`>> 3`) & child (`<< 3 \| i`), zero pointer chasing |
| **Voxel Storage** | Scattered `OcTreeNode* children[8]` heap nodes | 36-byte `OctetBlock` (`[f32; 8]` + masks, `4.5 B/child`) across **64 depth-11 shards** | 8× fewer hash entries; 1 lookup inspects all 8 siblings; 40%–67% lower Peak RSS |
| **Raycasting & Insertion** | Sequential or lock-contended insertion | Zero-scatter chunk-partitioned dilated-Morton DDA + **32 KB L1 dedup filter** → O(N) LSD radix sort → **64-shard lock-free parallel Phase 2** | Drops 80%–95% of duplicate ray voxels in L1d; lock-free across all cores |
| **Queries, ESDF & Maintenance** | Top-down pointer walk + separate `dynamicEDT3D` | Empty-space skipping `cast_ray`, zero-alloc branchless LCA `BbxLeafIter`, parallel Felzenszwalb–Huttenlocher **3D ESDF**, 2D `OccupancyGrid`, `OcTreeStamped` | `21×–27×` faster ESDF, `49×` faster temporal decay, `14×–18×` faster parallel raycasting |
| **Serialization & Hardening** | Custom C++ stream readers/writers | Single-lookup `OctetBlock` `.bt` & `.ot` + `to_ros_msg_binary/full` with OOM-DoS header guards | 100% drop-in compatibility with `octovis`, ROS 2, and MoveIt 2 |

---

## 7. Formal Proofs, Differential Fuzzing & Reproducing Benchmarks

### Verification & Correctness Proofs
- **Live Stateful Differential Fuzzing vs C++ OctoMap 1.10** ([diff_fuzz.rs](../verification/diff_fuzz.rs), [diff_fuzz_cpp.cpp](../verification/golden-master/diff_fuzz_cpp.cpp)):
  - Verified **5,000 / 5,000** randomized stateful episodes (**183,850** random ops mixing single-threaded & 64-shard Rayon parallel `insertPointCloud`, `insertRay`, `updateNode`, `setNodeValue`, `deleteNode`, `prune`, `expand`, `updateInnerOccupancy`, `toMaxLikelihood`, `setProb*`, `useBBXLimit`, `clear`), **200,000** `search()` queries, **100,000** `castRay()` queries, and **5,000 / 5,000 byte-for-byte identical `.ot` & `.bt` files** (`0` mismatches).
- **Exhaustive Algebraic & Structural Invariant Proofs** ([proofs.rs](../crates/octomap-core/src/proofs.rs)):
  - Complete **$2^{48}$ Morton bijectivity proof** (exhaustive `2^16` per-axis check + disjoint bit-lane partition theorem).
  - Complete **$2^{48}$ dilated-Morton DDA stepping proof** (`step_dilated` exact for all `65,536` values × 3 axes × `±1`).
  - **64-shard disjointness proof** (proving zero cross-shard aliasing across all depth `11..=16` descendants).
  - Exhaustive **256-mask `OctetBlock` invariants** + 500-step **`MortonStorage` structural invariant state machine** (verifying all 7 internal invariants after every step).
  - Ready-to-run AWS **Kani** SMT formal verification harnesses (`#[cfg(kani)]`, `cargo kani -p octomap-core`).

```bash
# Rust tests (45 tests: unit, 6 exhaustive proofs, 7 C++ Golden Master parity, 6 hardening, doc-test)
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo check -p octomap-core --no-default-features

# Live stateful C++ OctoMap 1.10 vs Rust differential fuzzer (5,000 episodes)
cargo run --release --example diff_fuzz -- 5000

# Optional SMT formal verification with AWS Kani
cargo kani -p octomap-core

# Python edge-case & thread-safety suite (9 tests)
python3 -m unittest -v crates/octomap-py/tests/test_octomap_py.py

# Release-mode randomized soak fuzzer (200k DDA rays + 50k codec mutations + 500 tree lifecycles)
cargo run --release --example soak_fuzz

# C++17 ASan + UBSan consumer & drop-in compatibility test
cargo build --release -p octomap-cxx
c++ -O2 -g -std=c++17 -fsanitize=address,undefined -Icrates/octomap-cxx/include \
  crates/octomap-cxx/tests/cpp_consumer_test.cpp target/release/liboctomap_cxx.a -o /tmp/cpp_asan && /tmp/cpp_asan

# Run Rust benchmarks (full-stack & 15-scenario stress suite)
cargo run --release --example bench_stacks
cargo run --release --example bench_stress

# Real-sensor-rate LiDAR replay benchmark (10 Hz & 20 Hz frame-drop rate)
python3 benchmarks/python/replay_sensor_rate.py --geb079 --frames 50 --rays 32768 --res 0.05 --hz 10 20
python3 benchmarks/python/replay_sensor_rate.py --graph path/to/scans.graph --res 0.05 --hz 10 20
python3 benchmarks/python/replay_sensor_rate.py --kitti path/to/kitti/sequences/00 --frames 50 --res 0.10 --hz 10

# Public ETH ASL / RSL / Newer College / ROS 2 .mcap & .pcd benchmark (isolated latency + Peak OS RSS)
bash benchmarks/scripts/setup_mcap_bench.sh
python3 benchmarks/python/bench_mcap.py --mcap /path/to/sequence.mcap --res 0.05 --max-range 30.0 --frames 200
python3 benchmarks/python/bench_mcap.py --pcd-dir /path/to/scans --poses /path/to/gt_poses.csv --res 0.05 --frames 200

# Interactive 3D side-by-side Rerun.io demo
python3 benchmarks/python/rerun_side_by_side_demo.py --frames 45 --points 20000 --res 0.08 --save demo_side_by_side.rrd
rerun demo_side_by_side.rrd
```
