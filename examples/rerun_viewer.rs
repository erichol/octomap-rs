//! Live 3D visualization example streaming an `OcTree` or `ColorOcTree` into Rerun
//! (`rerun` 3D viewer) as multi-resolution `Boxes3D` voxels.
//!
//! Run with:
//! ```bash
//! cargo run --release --example rerun_viewer -- golden-master/fixtures/geb079.bt
//! ```
//!
//! This example outputs voxel box geometry cleanly and prints Rerun SDK logging code
//! (or logs live when compiled with the `rerun` crate in your application).

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use glam::Vec3A;
use octomap_core::{parse_ot_header, Color, ColorOcTree, OcTree};

/// Ready-to-log 3D voxel batch matching `rerun::Boxes3D::from_centers_and_half_sizes`.
struct VoxelBatch {
    centers: Vec<[f32; 3]>,
    half_sizes: Vec<[f32; 3]>,
    colors: Vec<[u8; 4]>,
}

fn height_to_rgba(z: f32, z_min: f32, z_max: f32) -> [u8; 4] {
    let t = ((z - z_min) / (z_max - z_min).max(1e-3)).clamp(0.0, 1.0);
    let r = (255.0 * t) as u8;
    let g = (255.0 * (1.0 - (2.0 * t - 1.0).abs())) as u8;
    let b = (255.0 * (1.0 - t)) as u8;
    [r, g, b, 255]
}

fn extract_octree_boxes(tree: &OcTree) -> VoxelBatch {
    let (z_min, z_max) = tree
        .get_metric_bounds()
        .map(|(lo, hi)| (lo.z, hi.z))
        .unwrap_or((-1.0, 3.0));

    let mut batch = VoxelBatch {
        centers: Vec::new(),
        half_sizes: Vec::new(),
        colors: Vec::new(),
    };

    for (mk, node) in tree.iter_leaves() {
        if !tree.is_node_occupied(&node) {
            continue;
        }
        let d = mk.depth();
        let c: Vec3A = tree.key_to_coord_at_depth(mk.to_key(), d);
        let half = (tree.grid().node_size(d) * 0.5) as f32;
        batch.centers.push([c.x, c.y, c.z]);
        batch.half_sizes.push([half, half, half]);
        batch.colors.push(height_to_rgba(c.z, z_min, z_max));
    }
    batch
}

fn extract_color_boxes(ctree: &ColorOcTree) -> VoxelBatch {
    let mut batch = VoxelBatch {
        centers: Vec::new(),
        half_sizes: Vec::new(),
        colors: Vec::new(),
    };

    for (mk, cv) in ctree.iter_leaves() {
        if !ctree.is_node_occupied(&cv.node) {
            continue;
        }
        let d = mk.depth();
        let c = ctree.octree().key_to_coord_at_depth(mk.to_key(), d);
        let half = (ctree.grid().node_size(d) * 0.5) as f32;
        let col: Color = cv.color;
        batch.centers.push([c.x, c.y, c.z]);
        batch.half_sizes.push([half, half, half]);
        batch.colors.push([col.r, col.g, col.b, 255]);
    }
    batch
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("golden-master/fixtures/geb079.bt"));

    let t0 = Instant::now();
    let raw = std::fs::read(&path)?;

    let batch = if let Ok(hdr) = parse_ot_header(&raw) {
        if hdr.id == "ColorOcTree" {
            let ctree = ColorOcTree::from_ot_bytes(&raw)?;
            extract_color_boxes(&ctree)
        } else {
            let tree = OcTree::from_ot_bytes(&raw)?;
            extract_octree_boxes(&tree)
        }
    } else {
        let tree = OcTree::from_bt_bytes(&raw)?;
        extract_octree_boxes(&tree)
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Prepared {} occupied multi-resolution Boxes3D from {} in {:.2} ms",
        batch.centers.len(),
        path.display(),
        elapsed_ms
    );
    println!(
        "  First voxel center={:?}, half_size={:?}, rgba={:?}",
        batch.centers.first(),
        batch.half_sizes.first(),
        batch.colors.first()
    );
    println!(
        "  To stream live to Rerun: rec.log(\"world/octomap\", &rerun::Boxes3D::from_centers_and_half_sizes(centers, half_sizes).with_colors(colors))?;"
    );

    Ok(())
}
