//! A synthetic drone flight recorded as a ROS 2 `.mcap`, for tests and demos.
//!
//! The scene (world frame `map`, z up):
//! - a wall at `x = 3.0` (y in `[-3, 3]`, z in `[0, 3]`) and a floor at `z = 0`;
//! - a thin pole at `(2.2, -1.0)` with radius 0.05 m;
//! - a one-frame "ghost" return (a dust/LiDAR artefact) at about `(1.52, 0.0, 1.5)` in the frame
//!   at [`GHOST_TIME_SEC`] only.
//!
//! The drone flies along `+x` at 0.2 m/s and 1.4 m height for [`DURATION_SEC`]. The LiDAR
//! (`lidar_link`) sits 0.1 m above `base_link`, yawed +90 degrees, and scans a 120 x 60 degree
//! field of view centred on the direction of flight at 10 Hz. Beams without a return are NaN.
//! An `/abort` message is logged at [`GHOST_TIME_SEC`].
//!
//! TF: `map -> odom` (static, identity), `odom -> base_link` (dynamic, 20 Hz),
//! `base_link -> lidar_link` (static).

use std::io::{self, Write};

use glam::{DAffine3, DQuat, DVec3};

use crate::cdr::CdrWriter;
use crate::pointcloud2;
use crate::tf::{self, TransformStamped};
use crate::writer::McapWriter;

/// Bag start time (epoch nanoseconds).
pub const T0_NS: u64 = 1_700_000_000_000_000_000;
pub const DURATION_SEC: f64 = 6.0;
pub const LIDAR_HZ: f64 = 10.0;
pub const GHOST_TIME_SEC: f64 = 4.0;
pub const WALL_X: f64 = 3.0;
pub const POLE_XY: [f64; 2] = [2.2, -1.0];
pub const POLE_RADIUS: f64 = 0.05;
pub const GHOST_CENTER: [f64; 3] = [1.52, 0.0, 1.5];

/// Options for [`write_demo_bag`].
#[derive(Clone, Debug)]
pub struct DemoOptions {
    /// Write `/tf` and `/tf_static` (otherwise the points stay in `lidar_link` with no TF).
    pub with_tf: bool,
    /// Azimuth / elevation beam spacing in degrees.
    pub azimuth_step_deg: f64,
    pub elevation_step_deg: f64,
}

impl Default for DemoOptions {
    fn default() -> Self {
        Self {
            with_tf: true,
            azimuth_step_deg: 0.5,
            elevation_step_deg: 1.5,
        }
    }
}

/// Drone `base_link` position in `map` at time `t` seconds after the start.
pub fn base_position(t: f64) -> DVec3 {
    DVec3::new(0.2 * t, 0.0, 1.4)
}

/// `base_link -> lidar_link` mounting.
pub fn lidar_mount() -> DAffine3 {
    DAffine3::from_rotation_translation(
        DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        DVec3::new(0.0, 0.0, 0.1),
    )
}

/// LiDAR position in `map` at time `t`.
pub fn lidar_position(t: f64) -> DVec3 {
    base_position(t) + DVec3::new(0.0, 0.0, 0.1)
}

/// Nearest intersection of a beam with the scene, if within 30 m.
fn trace(o: DVec3, d: DVec3) -> Option<DVec3> {
    let mut best = f64::INFINITY;
    // Wall x = WALL_X, |y| <= 3, 0 <= z <= 3.
    if d.x > 1e-9 {
        let t = (WALL_X - o.x) / d.x;
        let p = o + d * t;
        if t > 0.0 && p.y.abs() <= 3.0 && (0.0..=3.0).contains(&p.z) {
            best = best.min(t);
        }
    }
    // Floor z = 0, x <= WALL_X, |y| <= 3.
    if d.z < -1e-9 {
        let t = -o.z / d.z;
        let p = o + d * t;
        if t > 0.0 && p.x <= WALL_X && p.y.abs() <= 3.0 {
            best = best.min(t);
        }
    }
    // Pole: infinite vertical cylinder clipped to 0 <= z <= 3.
    let (cx, cy) = (POLE_XY[0], POLE_XY[1]);
    let (ox, oy) = (o.x - cx, o.y - cy);
    let a = d.x * d.x + d.y * d.y;
    if a > 1e-12 {
        let b = 2.0 * (ox * d.x + oy * d.y);
        let c = ox * ox + oy * oy - POLE_RADIUS * POLE_RADIUS;
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let t = (-b - disc.sqrt()) / (2.0 * a);
            let z = o.z + d.z * t;
            if t > 0.0 && (0.0..=3.0).contains(&z) {
                best = best.min(t);
            }
        }
    }
    (best <= 30.0).then(|| o + d * best)
}

/// One simulated scan at time `t`, in `lidar_link` coordinates.
pub fn scan(t: f64, opts: &DemoOptions) -> Vec<[f32; 3]> {
    let world_from_lidar = DAffine3::from_translation(base_position(t)) * lidar_mount();
    let lidar_from_world = world_from_lidar.inverse();
    let o = lidar_position(t);
    let mut pts = Vec::new();
    let n_az = (120.0 / opts.azimuth_step_deg).round() as i64;
    let n_el = (60.0 / opts.elevation_step_deg).round() as i64;
    for ie in 0..=n_el {
        let el = (-30.0 + ie as f64 * opts.elevation_step_deg).to_radians();
        for ia in 0..=n_az {
            let az = (-60.0 + ia as f64 * opts.azimuth_step_deg).to_radians();
            let d = DVec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
            match trace(o, d) {
                Some(p) => {
                    let l = lidar_from_world.transform_point3(p);
                    pts.push([l.x as f32, l.y as f32, l.z as f32]);
                }
                None => pts.push([f32::NAN; 3]),
            }
        }
    }
    if (t - GHOST_TIME_SEC).abs() < 1e-6 {
        for dy in [-0.02, 0.0, 0.02] {
            for dz in [-0.02, 0.0, 0.02] {
                let p = DVec3::new(GHOST_CENTER[0], GHOST_CENTER[1] + dy, GHOST_CENTER[2] + dz);
                let l = lidar_from_world.transform_point3(p);
                pts.push([l.x as f32, l.y as f32, l.z as f32]);
            }
        }
    }
    pts
}

fn ns(t: f64) -> u64 {
    T0_NS + (t * 1e9).round() as u64
}

/// Writes the demo recording to `out`.
pub fn write_demo_bag<W: Write>(out: W, opts: &DemoOptions) -> io::Result<W> {
    let mut w = McapWriter::new(out)?;
    let pc_schema = w.add_schema(pointcloud2::SCHEMA_NAME, "ros2msg", b"")?;
    let pc = w.add_channel(pc_schema, "/lidar/points", "cdr")?;
    let str_schema = w.add_schema("std_msgs/msg/String", "ros2msg", b"string data")?;
    let abort = w.add_channel(str_schema, "/abort", "cdr")?;
    let (tf_dyn, tf_static) = if opts.with_tf {
        let s = w.add_schema(tf::SCHEMA_NAME, "ros2msg", b"")?;
        (
            Some(w.add_channel(s, "/tf", "cdr")?),
            Some(w.add_channel(s, "/tf_static", "cdr")?),
        )
    } else {
        (None, None)
    };

    if let Some(ch) = tf_static {
        let m = lidar_mount();
        let (_, rot, tr) = m.to_scale_rotation_translation();
        let msg = tf::encode_tf_message(&[
            TransformStamped {
                stamp_ns: T0_NS,
                parent: "map".into(),
                child: "odom".into(),
                translation: DVec3::ZERO,
                rotation: DQuat::IDENTITY,
            },
            TransformStamped {
                stamp_ns: T0_NS,
                parent: "base_link".into(),
                child: "lidar_link".into(),
                translation: tr,
                rotation: rot,
            },
        ]);
        w.write_message(ch, 0, T0_NS, T0_NS, &msg)?;
    }

    // Interleave 20 Hz TF and 10 Hz LiDAR in log-time order.
    let n_tf = (DURATION_SEC * 20.0).round() as u32;
    let n_scan = (DURATION_SEC * LIDAR_HZ).round() as u32;
    let mut events: Vec<(u64, u8, u32)> = Vec::new();
    if tf_dyn.is_some() {
        events.extend((0..=n_tf).map(|i| (ns(i as f64 / 20.0), 0u8, i)));
    }
    events.extend((0..n_scan).map(|i| (ns(i as f64 / LIDAR_HZ), 1u8, i)));
    events.sort();
    for (t_ns, kind, i) in events {
        if kind == 0 {
            let t = i as f64 / 20.0;
            let msg = tf::encode_tf_message(&[TransformStamped {
                stamp_ns: t_ns,
                parent: "odom".into(),
                child: "base_link".into(),
                translation: base_position(t),
                rotation: DQuat::IDENTITY,
            }]);
            w.write_message(tf_dyn.unwrap(), i, t_ns, t_ns, &msg)?;
        } else {
            let t = i as f64 / LIDAR_HZ;
            let msg = pointcloud2::encode_xyz(t_ns, "lidar_link", &scan(t, opts));
            w.write_message(pc, i, t_ns, t_ns, &msg)?;
            if (t - GHOST_TIME_SEC).abs() < 1e-6 {
                let mut s = CdrWriter::new();
                s.string("EMERGENCY_STOP: obstacle inside braking corridor");
                w.write_message(abort, 0, t_ns + 1_000_000, t_ns + 1_000_000, &s.finish())?;
            }
        }
    }
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_hits_the_scene() {
        let opts = DemoOptions::default();
        let pts = scan(0.0, &opts);
        assert_eq!(pts.len(), 241 * 41);
        let world = DAffine3::from_translation(base_position(0.0)) * lidar_mount();
        let mut wall = 0;
        let mut pole = 0;
        for p in pts.iter().filter(|p| p[0].is_finite()) {
            let q = world.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
            if (q.x - WALL_X).abs() < 1e-4 {
                wall += 1;
            }
            if ((q.x - POLE_XY[0]).hypot(q.y - POLE_XY[1]) - POLE_RADIUS).abs() < 1e-4 {
                pole += 1;
            }
        }
        assert!(wall > 1000, "{wall}");
        assert!(pole > 10, "{pole}");
        assert_eq!(scan(GHOST_TIME_SEC, &opts).len(), pts.len() + 9);
    }
}
