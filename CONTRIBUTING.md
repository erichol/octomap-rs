# Contributing to `octomap-rs`

Contributions, bug reports, and real-world robotics benchmarks are welcome!

## Design Principles
1. **100% Drop-In Compatibility:** Any change to core occupancy math, 3D DDA, or `.bt`/`.ot` serialization must maintain byte-for-byte parity with upstream C++ OctoMap 1.10 (`cargo test --test golden_master --release`).
2. **`#![no_std]` + `alloc` Core:** `octomap-core` must continue compiling cleanly with `--no-default-features`.
3. **Zero Warnings & Hardened Decoders:** All PRs must pass `clippy -D warnings`, `rustfmt`, `tests/hardening.rs`, Python `unittest`, and C++ ASan/UBSan checks.

## Local Verification Checklist
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo check -p octomap-core --no-default-features
cargo check -p octomap-core --features serde
cargo test --workspace --release

# Python bindings & tests
cd crates/octomap-py && maturin develop --release && cd ../..
python3 -m unittest -v crates/octomap-py/tests/test_octomap_py.py
```
