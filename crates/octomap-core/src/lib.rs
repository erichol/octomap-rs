//! `octomap-core` — Cache-linear, Morton-coded 3D probabilistic occupancy engine in pure Rust.
//!
//! Supports `#![no_std]` + `alloc` out of the box (disable default features for embedded targets),
//! with optional `std`, `rayon` (lock-free 64-shard parallelism), and `serde` support.
//!
//! # Quick Start
//! ```
//! use glam::Vec3A;
//! use octomap_core::{Color, ColorOcTree, OcTree};
//!
//! let mut tree = OcTree::new(0.05);
//! let scan = [Vec3A::new(1.0, 0.0, 0.0), Vec3A::new(0.0, 1.0, 0.0)];
//! tree.insert_point_cloud(&scan, Vec3A::ZERO, 10.0, false, false);
//! assert!(tree.search(Vec3A::new(1.0, 0.0, 0.0)).is_some_and(|n| tree.is_node_occupied(&n)));
//!
//! // Full-probability .ot and binary .bt roundtrips
//! let ot = tree.to_ot_bytes();
//! assert_eq!(OcTree::from_ot_bytes(&ot).unwrap().len(), tree.len());
//!
//! let bt = tree.to_bt_bytes();
//! assert_eq!(OcTree::from_bt_bytes(&bt).unwrap().len(), tree.len());
//!
//! // RGB-D ColorOcTree
//! let mut ctree = ColorOcTree::new(0.05);
//! ctree.insert_colored_point_cloud(
//!     &scan,
//!     &[Color::new(255, 0, 0), Color::new(0, 255, 0)],
//!     Vec3A::ZERO,
//!     10.0,
//!     false,
//!     false,
//! );
//! assert_eq!(ctree.search(Vec3A::new(1.0, 0.0, 0.0)).unwrap().color, Color::new(255, 0, 0));
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod color;
pub mod dda;
pub mod esdf;
pub mod grid2d;
pub mod io_bt;
pub mod io_ot;
pub mod key;
pub mod layers;
pub mod morton;
pub mod octree;
#[cfg(any(test, kani))]
mod proofs;
pub mod query;
pub mod radix;
pub mod stamped;
pub mod storage;

pub use color::{Color, ColorOcTree, ColorVoxelNode};
pub use dda::{compute_ray_keys, compute_ray_morton_append, MAX_RAY_KEYS};
pub use esdf::EsdfGrid;
pub use grid2d::{OccupancyGrid2D, GRID_FREE, GRID_OCCUPIED, GRID_UNKNOWN};
pub use io_bt::{BtError, BT_FILE_HEADER};
pub use io_ot::{parse_ot_header, OtError, OtHeader, OT_FILE_HEADER};
pub use key::{GridParams, OcTreeKey, TREE_DEPTH, TREE_KEY_LIMIT, TREE_MAX_VAL};
pub use layers::{LayerRequest, MapLayers};
pub use morton::{decode_morton_48, encode_morton_48, MortonKey};
pub use octree::{logodds, probability, OcTree};
pub use query::{BbxCounts, RayCastDetail, RayStatus};
pub use radix::{radix_sort_and_dedup, radix_sort_morton};
pub use stamped::{OcTreeStamped, StampedVoxelNode};
pub use storage::{
    BbxLeafIter, LeafIter, MortonMap, MortonSet, MortonStorage, OctetBlock, VoxelNode, FLAG_DIRTY,
    FLAG_UPDATED, NUM_SHARDS, SHARD_DEPTH,
};
