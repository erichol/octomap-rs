# PLAN.md — `octomap-rs`: Cache-Linear, Morton-Coded 3D Probabilistic Occupancy Engine in Rust

## 1. Project Overview & Strategic Goals

### 1.1 Vision
Port the core 3D probabilistic occupancy mapping engine of **OctoMap** (`OctoMap/octomap` C++ 1.10) into modern, memory-safe, cache-linear Rust—leveraging an LLM-assisted, Golden-Master-verified translation workflow.

### 1.2 Core Engineering Goals
1. **Beat Legacy C++ on a Fair 1-to-1 Single-Core Fight:**
   - Legacy C++ OctoMap stores 3D space as heap-allocated pointer trees (`OcTreeNode* children[8]`), causing 8–16 random pointer dereferences per raycast and severe L1/L2 CPU cache thrashing.
   - Replace pointer chasing with **64-bit Morton codes (Z-order curve)** backed by cache-contiguous linear storage and SIMD vector math (`glam::Vec3A`), targeting a **3x–6x single-core speedup** and **>50% lower peak RAM**.
2. **Unlock Lock-Free Multi-Core Scaling:**
   - Legacy C++ OctoMap relies on global tree locks / OpenMP critical sections that stall scaling on modern multi-core CPUs.
   - Leverage Rust's compile-time thread safety (`Send` / `Sync`) and `rayon` work-stealing parallelism to trace 100,000+ LiDAR beams per scan into thread-local buffers before batched log-odds aggregation.
3. **100% Ecosystem & File-Format Compatibility:**
   - Maintain bit-accurate compatibility with OctoMap's quantized `OcTreeKey` coordinate grid, 3D Digital Differential Analyzer (DDA) ray traversal (`computeRayKeys`), probabilistic log-odds clamping, lossless sibling pruning, and `.bt` (Binary Tree) serialization so existing tools (`octovis`, ROS 2, MoveIt) consume generated maps without modification.
4. **Zero-Friction Distribution Across Ecosystems:**
   - Ship simultaneously to Rust robotics (`crates.io` with `#![no_std]` + `alloc` support), existing C++/ROS 2 stacks (`cxx` FFI bridge), and CLI workflows (`cargo-dist` static binaries).

---

## 2. System Architecture

### 2.1 Architectural Transformation (C++ vs. Rust)

| Subsystem | Legacy C++ OctoMap (`1.10`) | `octomap-rs` Linear Engine | Engineering Advantage |
| :--- | :--- | :--- | :--- |
| **Spatial Addressing** | `OcTreeKey` (`uint16_t[3]`) traversed via 16 heap pointers | 64-bit interleaved Morton code (`MortonKey(u64)`) | Converts 16 pointer chases into a single bit-interleave operation |
| **Voxel Storage** | Scattered `OcTreeNode* children[8]` heap allocations | Flat `FxHashMap<MortonKey, VoxelNode>` + contiguous arenas | Spatially adjacent 3D voxels sit in adjacent CPU cache lines |
| **Raycasting Pipeline** | Sequential or OpenMP lock-contended tree traversal | 2-stage lock-free `rayon` raycast → batched scan merge | Zero lock contention across 16+ cores during LiDAR insertion |
| **3D Geometry & Math** | Scalar `octomath::Vector3` loops | 16-byte aligned SIMD `glam::Vec3A` | Vectorizes sensor pose transforms and bounding checks |
| **Serialization** | Custom C++ stream readers/writers | Zero-copy `bytemuck` + bit-packed `.bt` state encoder | Full compatibility with `octovis` and ROS 2 map servers |

### 2.2 Data Representation
* **`OcTreeKey`:** `[u16; 3]` quantized voxel coordinates centered at `TREE_MAX_VAL = 32768` (supporting 16 levels of depth, $65536^3$ resolution grid).
* **`MortonKey(u64)`:**
  * Bits `0..47` (48 bits): Interleaved `x`, `y`, `z` 16-bit coordinates via Z-order curve (`z0 y0 x0 ... z15 y15 x15`).
  * Bits `48..52` (5 bits): Tree depth `d ∈ [0, 16]`, uniquely identifying both leaf voxels and internal parent nodes in a single flat key space.
  * Parent lookup at depth `d - 1` requires only bit-shifting the 48-bit Morton payload right by 3 bits and decrementing the depth tag—zero pointer dereferences.
* **`VoxelNode` (8 bytes, `#[repr(C)]`):**
  * `log_odds: f32` — Clamped occupancy log-odds (`[clamping_thres_min, clamping_thres_max]`, default `[-2.0, 3.5]`).
  * `child_mask: u8` — Bitmask tracking active/pruned children at `d + 1` for fast bottom-up max-occupancy rollups and `.bt` serialization.
  * `flags: u8` — Dirty/updated-in-current-scan bit to enforce OctoMap's single-update-per-voxel-per-scan rule.

### 2.3 Two-Phase Parallel Point Cloud Insertion (`insert_point_cloud`)
1. **Phase 1 — Embarrassingly Parallel Ray Tracing (`rayon`):**
   - Split incoming sensor point cloud (`&[Vec3A]`) into cache-sized chunks across worker threads.
   - Each worker transforms endpoints into world space (`Mat4::transform_point3a`), clamps max range, and runs the fixed-point **3D DDA (`compute_ray_keys`)** algorithm into thread-local `Vec<MortonKey>` buffers (`free_keys` along ray, `hit_keys` at endpoint).
2. **Phase 2 — Batched Log-Odds Update & Lossless Pruning:**
   - Merge thread-local buffers, deduplicating per-scan hits/misses so a single voxel is never double-counted within one LiDAR sweep (matching C++ `OcTree::insertPointCloud` semantics).
   - Apply log-odds deltas (`prob_hit_log = +0.85`, `prob_miss_log = -0.40`), clamp to bounds, propagate `max(child.log_odds)` up ancestor Morton keys, and prune sibling octets when all 8 children share identical state and log-odds.

### 2.4 `.bt` (Binary Tree) Wire Format Compatibility
* Header: ASCII metadata lines (`# OctoMap OcTree binary file`, `id OcTree`, `size <u64>`, `res <f64>`, `data`).
* Body: Depth-first preorder traversal emitting 2 bytes (`u16` little-endian) per internal node—2 bits per child (`0..7`):
  * `00` (`0`): Unknown / unallocated child
  * `01` (`1`): Occupied leaf (pruned)
  * `10` (`2`): Free leaf (pruned)
  * `11` (`3`): Internal node with children (recurse)

---

## 3. Tech Stack

| Layer | Crate / Tool | Purpose |
| :--- | :--- | :--- |
| **Core Math & SIMD** | `glam` (`Vec3A`, `Mat4`, `Affine3A`) | 16-byte aligned SIMD 3D vector/matrix math |
| **Linear Hash Storage** | `rustc-hash` (`FxHashMap`, `FxHashSet`) | Ultra-fast non-cryptographic hashing for `u64` Morton keys |
| **Binary Parsing** | `bytemuck`, `byteorder` | Zero-copy casting and little-endian `.bt` stream I/O |
| **Core Portability** | `libm` | `#![no_std]` floating-point math for embedded drone microcontrollers |
| **Parallelism** | `rayon` (optional `std` feature) | Work-stealing thread pool for parallel 3D DDA raycasting |
| **C++ / ROS 2 Bridge** | `cxx` + `cxx-build` | Safe zero-overhead C++ FFI bindings (`liboctomap_rs`) |
| **CLI & I/O** | `clap`, `memmap2` | Drop-in CLI utility and memory-mapped `.graph` / `.pcd` point cloud reader |
| **Verification & Fuzzing** | `cargo-fuzz` (`libfuzzer-sys`), C++ `liboctomap` | Differential testing & fuzzing against reference C++ binary |
| **Benchmarking & Demo** | `criterion`, `hyperfine`, `perf`, `rerun` | 1-core vs. N-core latency/cache benchmarks and live 3D visual telemetry |
| **Release Automation** | `cargo-dist`, GitHub Actions | Automated cross-platform binaries, Homebrew, and `crates.io` releases |

---

## 4. Repository & File Structure

```text
octomap-rs/
├── Cargo.toml                        # Workspace manifest (core, cli, cxx, benches)
├── PLAN.md                           # This architectural & execution specification
├── README.md                         # Benchmarks, drop-in usage, and architecture notes
├── .github/
│   └── workflows/
│       ├── ci.yml                    # Test, clippy, no_std check, Golden Master diff tests
│       └── release.yml               # cargo-dist cross-platform binary & crates.io publish
├── crates/
│   ├── octomap-core/                 # Pure Rust #![no_std] + alloc core engine
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs                # Public API, feature flags (std, rayon, serde)
│   │       ├── key.rs                # OcTreeKey, coord_to_key, key_to_coord quantization
│   │       ├── morton.rs             # 64-bit Z-order bit interleaving, parent/child bit math
│   │       ├── dda.rs                # Fixed-point 3D Digital Differential Analyzer raycaster
│   │       ├── storage.rs            # Cache-linear Morton voxel store & sibling pruning
│   │       ├── octree.rs             # Probabilistic log-odds updates & point cloud insertion
│   │       └── io_bt.rs              # Bit-packed .bt binary reader & writer
│   ├── octomap-cli/                  # Standalone CLI tool (graph2tree, benchmark, inspect)
│   │   ├── Cargo.toml
│   │   └── src/
│   │       └── main.rs               # Drop-in CLI mirroring OctoMap's graph2tree
│   └── octomap-cxx/                  # C++ FFI bridge for ROS 2 / MoveIt integration
│       ├── Cargo.toml
│       ├── include/
│       │   └── octomap_rs.h          # Generated C++ header
│       └── src/
│           └── lib.rs                # #[cxx::bridge] exposing OcTreeRs to C++
├── golden-master/                    # Ground-truth C++ verification harness
│   ├── CMakeLists.txt                # Links upstream OctoMap/octomap C++ 1.10
│   ├── dump_golden.cpp               # Captures C++ keys, ray traces, and .bt outputs
│   └── fixtures/                     # Freiburg indoor/outdoor laser scans & edge cases
├── fuzz/                             # Differential fuzzing suite
│   ├── Cargo.toml
│   └── fuzz_targets/
│       ├── fuzz_dda_rays.rs          # Compares C++ vs. Rust computeRayKeys on random rays
│       └── fuzz_bt_roundtrip.rs      # Verifies .bt binary encode/decode invariants
└── benches/                          # Fair 1-core & multi-core performance suites
    ├── single_core_vs_cpp.rs         # Criterion 1-thread comparison & cache-miss profiling
    └── multicore_scaling.rs          # Rayon scaling across 1, 2, 4, 8, 16 threads
```
