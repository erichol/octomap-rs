//! `render_anomaly_rrd`: exports a cropped 3D snapshot of a window to a Rerun `.rrd` file.

use std::path::PathBuf;

use serde_json::Value;

use crate::args::{Args, ToolResult};
use crate::state::WindowEntry;
use crate::Config;

/// Validates `output_path`: absolute or `~/`, ends in `.rrd`, parent directory exists.
pub fn validate_output_path(raw: &str, cfg: &Config) -> ToolResult<PathBuf> {
    let p = match raw.strip_prefix("~/") {
        Some(rest) => match std::env::var_os("HOME") {
            Some(h) => PathBuf::from(h).join(rest),
            None => PathBuf::from(raw),
        },
        None => PathBuf::from(raw),
    };
    if !p.is_absolute() {
        return crate::args::err(format!("output_path must be an absolute path: {raw}"));
    }
    if p.extension().and_then(|e| e.to_str()) != Some("rrd") {
        return crate::args::err(format!("output_path must end in .rrd: {raw}"));
    }
    let Some(parent) = p.parent().and_then(|d| d.canonicalize().ok()) else {
        return crate::args::err(format!(
            "the directory of output_path does not exist: {raw}"
        ));
    };
    if !cfg.allowed_dirs.is_empty() && !cfg.allowed_dirs.iter().any(|d| parent.starts_with(d)) {
        return crate::args::err(format!(
            "output_path is outside the directories this server may write (--allow-dir): {raw}"
        ));
    }
    if p.is_dir() {
        return crate::args::err(format!("output_path is a directory: {raw}"));
    }
    Ok(parent.join(p.file_name().unwrap()))
}

#[cfg(not(feature = "rerun"))]
pub fn render_anomaly_rrd(args: &Args, _e: &WindowEntry, cfg: &Config) -> ToolResult<Value> {
    validate_output_path(args.str("output_path")?, cfg)?;
    crate::args::err(
        "this octomap-mcp binary was built without Rerun support. Rebuild it with: \
         cargo install --path crates/octomap-mcp --features rerun \
         (or cargo build --release -p octomap-mcp --features rerun)",
    )
}

#[cfg(feature = "rerun")]
pub fn render_anomaly_rrd(args: &Args, e: &WindowEntry, cfg: &Config) -> ToolResult<Value> {
    imp::render(args, e, cfg)
}

#[cfg(feature = "rerun")]
mod imp {
    use glam::Vec3A;
    use serde_json::{json, Value};

    use super::*;
    use crate::args::{err, r3, v3};

    const MAX_BOXES: usize = 250_000;

    /// Turbo-like colormap for `t` in `[0, 1]`.
    fn colormap(t: f32) -> [u8; 3] {
        let t = t.clamp(0.0, 1.0);
        let stops: [[f32; 3]; 5] = [
            [48.0, 18.0, 59.0],
            [40.0, 160.0, 230.0],
            [90.0, 220.0, 90.0],
            [250.0, 180.0, 40.0],
            [180.0, 30.0, 10.0],
        ];
        let x = t * 4.0;
        let i = (x.floor() as usize).min(3);
        let f = x - i as f32;
        let c = |k: usize| (stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f) as u8;
        [c(0), c(1), c(2)]
    }

    pub fn render(args: &Args, e: &WindowEntry, cfg: &Config) -> ToolResult<Value> {
        let path = validate_output_path(args.str("output_path")?, cfg)?;
        let center = match args.opt_vec3("crop_center")? {
            Some(c) => c,
            None => e
                .last_ray
                .as_ref()
                .map(|r| r.origin)
                .or_else(|| e.trajectory.last().map(|t| t.1))
                .unwrap_or(Vec3A::ZERO),
        };
        let radius = args.f64_in("crop_radius_m", 10.0, 0.1, 500.0)? as f32;
        let include_ray = args.bool("include_last_ray", true)?;
        let tree = &e.tree;

        let mut centers = Vec::new();
        let mut halves = Vec::new();
        let mut zs = Vec::new();
        let mut transient_c = Vec::new();
        let mut transient_h = Vec::new();
        let lo = center - Vec3A::splat(radius);
        let hi = center + Vec3A::splat(radius);
        let mut truncated = false;
        for (mk, node) in tree.iter_leaves_bbx(lo, hi) {
            if !tree.is_node_occupied(&node) {
                continue;
            }
            let d = mk.depth();
            let c = tree.key_to_coord_at_depth(mk.to_key(), d);
            if c.distance(center) > radius {
                continue;
            }
            if centers.len() >= MAX_BOXES {
                truncated = true;
                break;
            }
            let h = (tree.grid().node_size(d) * 0.5) as f32;
            let few_hits =
                d == 16 && crate::spatial::persistence(e, mk.to_key())["class"] == "transient";
            if few_hits {
                transient_c.push([c.x, c.y, c.z]);
                transient_h.push([h, h, h]);
            } else {
                centers.push([c.x, c.y, c.z]);
                halves.push([h, h, h]);
                zs.push(c.z);
            }
        }
        let (zmin, zmax) = zs
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &z| (a.min(z), b.max(z)));
        let span = (zmax - zmin).max(1e-3);
        let colors: Vec<[u8; 3]> = zs.iter().map(|z| colormap((z - zmin) / span)).collect();

        let io = |r: Result<(), rerun::RecordingStreamError>| {
            r.map_err(|x| crate::args::ToolError(format!("writing {}: {x}", path.display())))
        };
        let rec = rerun::RecordingStreamBuilder::new("octomap_mcp")
            .save(&path)
            .map_err(|x| {
                crate::args::ToolError(format!("cannot create {}: {x}", path.display()))
            })?;
        io(rec.log_static("world", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP()))?;
        io(rec.log_static(
            "world/occupied",
            &rerun::Boxes3D::from_centers_and_half_sizes(centers.clone(), halves)
                .with_colors(
                    colors
                        .iter()
                        .map(|c| rerun::Color::from_rgb(c[0], c[1], c[2])),
                )
                .with_fill_mode(rerun::FillMode::Solid),
        ))?;
        if !transient_c.is_empty() {
            io(rec.log_static(
                "world/transient_hits",
                &rerun::Boxes3D::from_centers_and_half_sizes(transient_c.clone(), transient_h)
                    .with_colors([rerun::Color::from_rgb(255, 0, 255)])
                    .with_fill_mode(rerun::FillMode::Solid),
            ))?;
        }
        let traj: Vec<[f32; 3]> = e.trajectory.iter().map(|t| [t.1.x, t.1.y, t.1.z]).collect();
        if traj.len() >= 2 {
            io(rec.log_static(
                "world/sensor_trajectory",
                &rerun::LineStrips3D::new([traj.clone()])
                    .with_colors([rerun::Color::from_rgb(255, 255, 255)]),
            ))?;
        }
        if !traj.is_empty() {
            io(rec.log_static(
                "world/sensor_poses",
                &rerun::Points3D::new(traj).with_radii([0.04]),
            ))?;
        }
        let mut ray_logged = false;
        if include_ray {
            if let Some(r) = &e.last_ray {
                let end = r.origin + r.direction * r.max_distance;
                let mut strips = vec![vec![r.origin.to_array(), end.to_array()]];
                if r.radius > 0.0 {
                    let (u, v) = r.direction.any_orthonormal_pair();
                    for k in 0..8 {
                        let a = k as f32 / 8.0 * std::f32::consts::TAU;
                        let off = (u * a.cos() + v * a.sin()) * r.radius;
                        strips.push(vec![(r.origin + off).to_array(), (end + off).to_array()]);
                    }
                }
                let color = match r.status {
                    "occupied" => rerun::Color::from_rgb(255, 60, 60),
                    "unknown" => rerun::Color::from_rgb(255, 200, 0),
                    _ => rerun::Color::from_rgb(60, 255, 120),
                };
                io(rec.log_static(
                    "world/query/corridor",
                    &rerun::LineStrips3D::new(strips).with_colors([color]),
                ))?;
                if let Some(h) = r.hit {
                    io(rec.log_static(
                        "world/query/hit",
                        &rerun::Points3D::new([h.to_array()])
                            .with_radii([0.08])
                            .with_colors([rerun::Color::from_rgb(255, 0, 0)]),
                    ))?;
                }
                ray_logged = true;
            }
        }
        rec.flush_blocking()
            .map_err(|x| crate::args::ToolError(format!("flushing {}: {x}", path.display())))?;
        drop(rec);
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if size == 0 {
            return err(format!("{} was not written", path.display()));
        }
        let mut out = json!({
            "rrd_path": path.display().to_string(),
            "voxels_logged": centers.len() + transient_c.len(),
            "transient_voxels_highlighted": transient_c.len(),
            "file_size_bytes": size,
            "crop_center": v3(center),
            "crop_radius_m": r3(radius as f64),
            "last_ray_included": ray_logged,
            "open_hint": format!("rerun {}", path.display()),
        });
        if truncated {
            out["warning"] = json!(format!(
                "crop holds more than {MAX_BOXES} occupied voxels; the rest were left out"
            ));
        }
        Ok(out)
    }
}
