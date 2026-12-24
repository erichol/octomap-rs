//! Spatial queries on a built window: corridor ray casts, box occupancy and hit persistence.

use std::collections::{HashSet, VecDeque};

use glam::Vec3A;
use octomap_core::{OcTreeKey, RayStatus, TREE_DEPTH};
use serde_json::{json, Value};

use crate::args::{err, r3, v3, Args, ToolResult};
use crate::state::{LastRay, WindowEntry};

/// Most voxels a region query enumerates individually (for nearest/cluster analysis).
const MAX_REGION_VOXELS: usize = 200_000;
/// Most rays in one corridor.
const MAX_RAYS: usize = 2_000;

/// Persistence class of a voxel from how many frames hit it.
///
/// - `persistent`: hit in >= 3 frames and in at least half the frames since it was first hit.
/// - `too_recent`: first hit in the last 2 frames of the window; extend the window to tell a
///   ghost from a new obstacle.
/// - `transient`: hit in only 1-2 frames although later frames looked again (ghost, dust, bird,
///   multipath, or something that moved away).
/// - `intermittent`: everything else (partly occluded, at the edge of the field of view, moving).
pub fn persistence(e: &WindowEntry, key: OcTreeKey) -> Value {
    let total = e.frames_processed();
    match e.hits.get(&key) {
        None => json!({"hit_frames": 0, "frames_processed": total, "class": "no_direct_hits"}),
        Some(h) => {
            let since_first = total - h.first;
            let class = if h.frames >= 3 && h.frames * 2 >= since_first {
                "persistent"
            } else if since_first <= 2 {
                "too_recent"
            } else if h.frames <= 2 {
                "transient"
            } else {
                "intermittent"
            };
            json!({
                "hit_frames": h.frames,
                "frames_processed": total,
                "frames_since_first_hit": since_first,
                "first_hit_sec": r3(e.frame_time_sec(h.first)),
                "last_hit_sec": r3(e.frame_time_sec(h.last)),
                "class": class,
            })
        }
    }
}

/// Offsets (perpendicular to `dir`) of the parallel rays covering a corridor of `radius`.
fn corridor_offsets(dir: Vec3A, radius: f32, spacing: f32) -> Vec<Vec3A> {
    if radius <= 0.0 {
        return vec![Vec3A::ZERO];
    }
    let (u, v) = dir.any_orthonormal_pair();
    let mut s = spacing;
    while std::f32::consts::PI * (radius / s).powi(2) + 2.0 * std::f32::consts::PI * radius / s
        > MAX_RAYS as f32
    {
        s *= 1.25;
    }
    let n = (radius / s).floor() as i32;
    let mut out = Vec::new();
    for i in -n..=n {
        for j in -n..=n {
            let (a, b) = (i as f32 * s, j as f32 * s);
            if a * a + b * b <= radius * radius * (1.0 + 1e-4) {
                out.push(u * a + v * b);
            }
        }
    }
    let ring = ((2.0 * std::f32::consts::PI * radius / s).ceil() as usize).max(8);
    for k in 0..ring {
        let ang = k as f32 / ring as f32 * std::f32::consts::TAU;
        out.push((u * ang.cos() + v * ang.sin()) * radius);
    }
    out
}

pub fn raycast_clearance(args: &Args, e: &mut WindowEntry) -> ToolResult<Value> {
    let origin = args.vec3("origin")?;
    let dir_in = args.vec3("direction")?;
    let max_d = args.f64_in("max_distance_m", 10.0, 0.01, 500.0)?;
    let radius = args.f64_in("corridor_radius_m", 0.0, 0.0, 5.0)? as f32;
    let len = dir_in.length();
    if !len.is_finite() || len <= 1e-6 {
        return err("direction must be a non-zero vector");
    }
    let dir = dir_in / len;
    let res = e.tree.resolution() as f32;

    let offsets = corridor_offsets(dir, radius, res);
    let mut n_occ = 0usize;
    let mut n_unknown = 0usize;
    let mut n_clear = 0usize;
    let mut best: Option<(f64, Vec3A, f32, Vec3A)> = None; // (distance, center, log-odds, offset)
    let mut nearest_unknown: Option<f64> = None;
    let mut n_unknown_first = 0usize;
    for off in &offsets {
        let Some(r) = e.tree.cast_ray_detailed(origin + *off, dir, max_d) else {
            return err("ray origin is outside the map's addressable range");
        };
        match r.status {
            RayStatus::Occupied => n_occ += 1,
            RayStatus::Unknown => n_unknown += 1,
            RayStatus::Clear => n_clear += 1,
        }
        if r.unknown_before_hit() && r.occupied_distance.is_some() {
            n_unknown_first += 1;
        }
        if let Some(u) = r.unknown_distance {
            if nearest_unknown.is_none_or(|n| u < n) {
                nearest_unknown = Some(u);
            }
        }
        if let (Some(d), Some(c), Some(lo)) =
            (r.occupied_distance, r.occupied_center, r.occupied_log_odds)
        {
            // Closest hit wins; on (near) ties prefer the ray nearest the corridor axis.
            let better = best.is_none_or(|b| {
                d < b.0 - 1e-6 || ((d - b.0).abs() <= 1e-6 && off.length() < b.3.length())
            });
            if better {
                best = Some((d, c, lo, *off));
            }
        }
    }
    let status = if best.is_some() {
        "occupied"
    } else if n_unknown > 0 {
        "unknown"
    } else {
        "clear"
    };
    let first_blocking = match (best.map(|b| b.0), nearest_unknown) {
        (Some(o), Some(u)) if u < o => "unknown",
        (Some(_), _) => "occupied",
        (None, Some(_)) => "unknown",
        (None, None) => "none",
    };
    let mut out = json!({
        "status": status,
        "first_blocking": first_blocking,
        "min_clearance_m": best.map(|b| r3(b.0)),
        "hit_point": best.map(|b| v3(b.1)),
        "hit_log_odds": best.map(|b| r3(b.2 as f64)),
        "hit_lateral_offset_m": best.map(|b| r3(b.3.length() as f64)),
        "rays_cast": offsets.len(),
        "rays_hitting_occupied": n_occ,
        "rays_hitting_unknown": n_unknown,
        "rays_clear": n_clear,
        "rays_unknown_before_hit": n_unknown_first,
        "unknown_before_hit": match (best, nearest_unknown) {
            (Some(b), Some(u)) => u < b.0,
            _ => false,
        },
        "nearest_unknown_m": nearest_unknown.map(r3),
        "direction": v3(dir),
        "max_distance_m": max_d,
        "corridor_radius_m": r3(radius as f64),
    });
    if let Some(b) = best {
        out["hit_persistence"] = persistence(e, e.tree.coord_to_key(b.1));
    }
    if e.tree.search(origin).is_none() {
        // A ray that starts in unobserved space says nothing about the path.
        // Point the caller at the sensor's own positions, which are known.
        let nearest_pose = e.trajectory.iter().map(|(_, p)| *p).min_by(|a, b| {
            a.distance_squared(origin)
                .total_cmp(&b.distance_squared(origin))
        });
        out["origin_unknown"] = json!(true);
        out["hint"] = match nearest_pose {
            Some(p) => json!(format!(
                "the origin voxel was never observed, so rays start in unknown space; \
                 try an origin on the sensor trajectory, e.g. the nearest sensor pose [{:.2}, {:.2}, {:.2}]",
                p.x, p.y, p.z
            )),
            None => json!("the origin voxel was never observed, so rays start in unknown space"),
        };
    }
    e.last_ray = Some(LastRay {
        origin,
        direction: dir,
        max_distance: max_d as f32,
        radius,
        hit: best.map(|b| b.1),
        status,
    });
    Ok(out)
}

fn finest_keys_of_leaf(
    key: OcTreeKey,
    depth: u8,
    kmin: OcTreeKey,
    kmax: OcTreeKey,
    out: &mut Vec<OcTreeKey>,
) {
    let shift = (TREE_DEPTH - depth) as u32;
    let lo: [u32; 3] =
        std::array::from_fn(|i| (((key.0[i] as u32) >> shift) << shift).max(kmin.0[i] as u32));
    let hi: [u32; 3] = std::array::from_fn(|i| {
        ((((key.0[i] as u32) >> shift) << shift) + (1 << shift) - 1).min(kmax.0[i] as u32)
    });
    for x in lo[0]..=hi[0] {
        for y in lo[1]..=hi[1] {
            for z in lo[2]..=hi[2] {
                if out.len() >= MAX_REGION_VOXELS {
                    return;
                }
                out.push(OcTreeKey::new(x as u16, y as u16, z as u16));
            }
        }
    }
}

/// Voxels up to this many cells apart join one cluster (bridges the empty voxel rows between
/// the scan lines of a sparse LiDAR).
const CLUSTER_GAP: i32 = 2;

/// Connected components of a voxel set (neighbours within [`CLUSTER_GAP`] cells), largest first.
fn clusters(keys: &[OcTreeKey]) -> Vec<Vec<OcTreeKey>> {
    let set: HashSet<OcTreeKey> = keys.iter().copied().collect();
    let mut seen: HashSet<OcTreeKey> = HashSet::with_capacity(set.len());
    let mut out = Vec::new();
    for &start in keys {
        if !seen.insert(start) {
            continue;
        }
        let mut comp = vec![start];
        let mut q = VecDeque::from([start]);
        while let Some(k) = q.pop_front() {
            for dx in -CLUSTER_GAP..=CLUSTER_GAP {
                for dy in -CLUSTER_GAP..=CLUSTER_GAP {
                    for dz in -CLUSTER_GAP..=CLUSTER_GAP {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let n = [k.0[0] as i32 + dx, k.0[1] as i32 + dy, k.0[2] as i32 + dz];
                        if n.iter().any(|&c| !(0..=u16::MAX as i32).contains(&c)) {
                            continue;
                        }
                        let nk = OcTreeKey::new(n[0] as u16, n[1] as u16, n[2] as u16);
                        if set.contains(&nk) && seen.insert(nk) {
                            comp.push(nk);
                            q.push_back(nk);
                        }
                    }
                }
            }
        }
        out.push(comp);
    }
    out.sort_by_key(|c| std::cmp::Reverse(c.len()));
    out
}

pub fn query_region_occupancy(args: &Args, e: &WindowEntry) -> ToolResult<Value> {
    let min = args.vec3("min")?;
    let max = args.vec3("max")?;
    if min.cmpgt(max).any() {
        return err("every component of 'min' must be <= the matching component of 'max'");
    }
    let reference = args
        .opt_vec3("reference_point")?
        .unwrap_or((min + max) * 0.5);
    let tree = &e.tree;
    let counts = tree.bbx_occupancy_counts(min, max);
    let kmin = tree.coord_to_key(min);
    let kmax = tree.coord_to_key(max);

    let mut occ_keys = Vec::new();
    for (mk, node) in tree.iter_leaves_bbx(min, max) {
        if tree.is_node_occupied(&node) {
            finest_keys_of_leaf(mk.to_key(), mk.depth(), kmin, kmax, &mut occ_keys);
        }
    }
    let truncated = occ_keys.len() >= MAX_REGION_VOXELS;
    let nearest = occ_keys
        .iter()
        .map(|&k| {
            let c = tree.key_to_coord(k);
            (c.distance(reference), c, k)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0));

    let comps = clusters(&occ_keys);
    let top: Vec<Value> = comps
        .iter()
        .take(3)
        .map(|c| {
            let mut sum = Vec3A::ZERO;
            let mut lo = Vec3A::splat(f32::MAX);
            let mut hi = Vec3A::splat(f32::MIN);
            let mut best_key = c[0];
            let mut best_hits = 0;
            for &k in c {
                let p = tree.key_to_coord(k);
                sum += p;
                lo = lo.min(p);
                hi = hi.max(p);
                let h = e.hits.get(&k).map(|h| h.frames).unwrap_or(0);
                if h > best_hits {
                    best_hits = h;
                    best_key = k;
                }
            }
            let half = Vec3A::splat(tree.resolution() as f32 * 0.5);
            json!({
                "centroid": v3(sum / c.len() as f32),
                "voxels": c.len(),
                "extent_min": v3(lo - half),
                "extent_max": v3(hi + half),
                "persistence": persistence(e, best_key),
            })
        })
        .collect();

    let total = counts.total().max(1) as f64;
    let mut out = json!({
        "occupied_voxels": counts.occupied,
        "free_voxels": counts.free,
        "unknown_voxels": counts.unknown,
        "occupancy_ratio": (counts.occupied as f64 / total * 1e4).round() / 1e4,
        "known_ratio": (((counts.occupied + counts.free) as f64) / total * 1e4).round() / 1e4,
        "reference_point": v3(reference),
        "nearest_occupied_voxel": nearest.map(|n| v3(n.1)),
        "nearest_occupied_distance_m": nearest.map(|n| r3(n.0 as f64)),
        "nearest_occupied_persistence": nearest.map(|n| persistence(e, n.2)),
        "cluster_count": comps.len(),
        "cluster_centroids_top3": top.iter().map(|c| c["centroid"].clone()).collect::<Vec<_>>(),
        "clusters_top3": top,
    });
    if truncated {
        out["warning"] = json!(format!(
            "more than {MAX_REGION_VOXELS} occupied voxels in the box: nearest/cluster results cover only the first {MAX_REGION_VOXELS}"
        ));
    }
    Ok(out)
}

pub fn check_obstacle_persistence(args: &Args, e: &WindowEntry) -> ToolResult<Value> {
    let point = args.vec3("point")?;
    let radius = args.f64_in("radius_m", 0.3, 0.0, 10.0)? as f32;
    let tree = &e.tree;
    let r = radius.max(tree.resolution() as f32 * 0.5);
    let mut voxels: Vec<(OcTreeKey, u32, f32)> = Vec::new();
    for (k, h) in &e.hits {
        let d = tree.key_to_coord(*k).distance(point);
        if d <= r {
            voxels.push((*k, h.frames, d));
        }
    }
    if voxels.is_empty() {
        let state = match tree.search(point) {
            None => "unknown",
            Some(n) if tree.is_node_occupied(&n) => "occupied",
            Some(_) => "free",
        };
        return Ok(json!({
            "voxels_with_hits": 0,
            "frames_processed": e.frames_processed(),
            "state_at_point": state,
            "verdict": "no_hits",
            "note": "no LiDAR point landed within radius_m of this point in this window",
        }));
    }
    // Strongest evidence first: most hit frames, then closest.
    voxels.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.total_cmp(&b.2)));
    let mut classes = std::collections::BTreeMap::<String, usize>::new();
    let mut occupied_now = 0usize;
    for (k, _, _) in &voxels {
        let p = persistence(e, *k);
        *classes
            .entry(p["class"].as_str().unwrap_or("").to_owned())
            .or_default() += 1;
        if tree
            .search_key(*k, TREE_DEPTH)
            .is_some_and(|n| tree.is_node_occupied(&n))
        {
            occupied_now += 1;
        }
    }
    let (bk, _, bd) = voxels[0];
    let best = persistence(e, bk);
    let node = tree.search_key(bk, TREE_DEPTH);
    Ok(json!({
        "voxels_with_hits": voxels.len(),
        "voxels_occupied_now": occupied_now,
        "frames_processed": e.frames_processed(),
        "strongest_voxel": v3(tree.key_to_coord(bk)),
        "strongest_voxel_distance_m": r3(bd as f64),
        "strongest_voxel_log_odds_now": node.map(|n| r3(n.log_odds as f64)),
        "strongest_voxel_occupied_now": node.is_some_and(|n| tree.is_node_occupied(&n)),
        "strongest_voxel_persistence": best,
        "class_counts": classes,
        "verdict": best["class"],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corridor_covers_disk_and_ring() {
        let o = corridor_offsets(Vec3A::X, 0.35, 0.05);
        assert!(o
            .iter()
            .all(|v| v.x.abs() < 1e-6 && v.length() <= 0.35 + 1e-4));
        assert!(o.contains(&Vec3A::ZERO));
        assert!(o.iter().any(|v| (v.length() - 0.35).abs() < 1e-4));
        assert!(o.len() <= MAX_RAYS + 100);
        assert_eq!(corridor_offsets(Vec3A::Z, 0.0, 0.1), vec![Vec3A::ZERO]);
        assert!(corridor_offsets(Vec3A::Y, 5.0, 0.01).len() <= MAX_RAYS + 200);
    }

    #[test]
    fn clusters_split_components() {
        let k = |x, y, z| OcTreeKey::new(x, y, z);
        // (10,10,10)-(11,11,11) touch, (13,11,11) is 2 cells away (bridged), (20,..) is apart.
        let keys = [k(10, 10, 10), k(11, 11, 11), k(13, 11, 11), k(20, 20, 20)];
        let c = clusters(&keys);
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].len(), 3);
        assert_eq!(c[1].len(), 1);
    }
}
