//! `tf2_msgs/msg/TFMessage` decoding and a small transform buffer.
//!
//! TF frames form a tree (every child has one parent). A lookup walks both frames up to their
//! common ancestor and composes the edge transforms, interpolating dynamic edges in time
//! (linear translation, spherical rotation). No `tf2` or ROS installation is needed.

use std::collections::{BTreeSet, HashMap};

use glam::{DAffine3, DQuat, DVec3};

use crate::cdr::{CdrReader, CdrWriter};
use crate::error::Result;

pub const SCHEMA_NAME: &str = "tf2_msgs/msg/TFMessage";

/// One `geometry_msgs/msg/TransformStamped`: the pose of `child` expressed in `parent`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformStamped {
    pub stamp_ns: u64,
    pub parent: String,
    pub child: String,
    pub translation: DVec3,
    pub rotation: DQuat,
}

/// Decodes the CDR payload of a `TFMessage`.
pub fn parse_tf_message(payload: &[u8]) -> Result<Vec<TransformStamped>> {
    let mut r = CdrReader::new(payload)?;
    let n = r.u32()? as usize;
    let mut out = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let stamp_ns = r.time_ns()?;
        let parent = clean_frame(r.string()?);
        let child = clean_frame(r.string()?);
        let translation = DVec3::new(r.f64()?, r.f64()?, r.f64()?);
        let (x, y, z, w) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?);
        out.push(TransformStamped {
            stamp_ns,
            parent,
            child,
            translation,
            rotation: normalize(DQuat::from_xyzw(x, y, z, w)),
        });
    }
    Ok(out)
}

/// Serializes a `TFMessage`.
pub fn encode_tf_message(transforms: &[TransformStamped]) -> Vec<u8> {
    let mut w = CdrWriter::new();
    w.u32(transforms.len() as u32);
    for t in transforms {
        w.time_ns(t.stamp_ns);
        w.string(&t.parent);
        w.string(&t.child);
        for v in t.translation.to_array() {
            w.f64(v);
        }
        for v in t.rotation.to_array() {
            w.f64(v);
        }
    }
    w.finish()
}

/// tf2 ignores a leading `/` in frame ids.
pub fn clean_frame(s: &str) -> String {
    s.trim_start_matches('/').to_owned()
}

fn normalize(q: DQuat) -> DQuat {
    let len = q.length();
    if len.is_finite() && len > 1e-9 {
        q / len
    } else {
        DQuat::IDENTITY
    }
}

#[derive(Clone, Debug)]
struct Edge {
    parent: String,
    is_static: bool,
    /// Sorted by time.
    samples: Vec<(u64, DVec3, DQuat)>,
}

/// Stores transforms from `/tf` and `/tf_static` and answers time-stamped lookups.
#[derive(Clone, Debug)]
pub struct TfBuffer {
    edges: HashMap<String, Edge>,
    tolerance_ns: u64,
}

impl TfBuffer {
    /// `tolerance_ns`: how far outside a dynamic edge's sample range a lookup may be and still
    /// use the nearest sample.
    pub fn new(tolerance_ns: u64) -> Self {
        Self {
            edges: HashMap::new(),
            tolerance_ns,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Every frame name that appears as a parent or child.
    pub fn frames(&self) -> BTreeSet<String> {
        let mut s = BTreeSet::new();
        for (child, e) in &self.edges {
            s.insert(child.clone());
            s.insert(e.parent.clone());
        }
        s
    }

    /// Adds one transform. A child that switches parent replaces its old edge (as tf2 does).
    pub fn insert(&mut self, t: TransformStamped, is_static: bool) {
        if t.parent.is_empty() || t.child.is_empty() || t.parent == t.child {
            return;
        }
        if !(t.translation.is_finite() && t.rotation.is_finite()) {
            return;
        }
        let edge = self.edges.entry(t.child.clone()).or_insert_with(|| Edge {
            parent: t.parent.clone(),
            is_static,
            samples: Vec::new(),
        });
        if edge.parent != t.parent || edge.is_static != is_static {
            *edge = Edge {
                parent: t.parent.clone(),
                is_static,
                samples: Vec::new(),
            };
        }
        if is_static {
            edge.samples.clear();
            edge.samples.push((t.stamp_ns, t.translation, t.rotation));
        } else {
            let i = edge.samples.partition_point(|s| s.0 <= t.stamp_ns);
            edge.samples
                .insert(i, (t.stamp_ns, t.translation, t.rotation));
        }
    }

    fn chain(&self, frame: &str) -> Vec<String> {
        let mut out = vec![frame.to_owned()];
        let mut cur = frame;
        while let Some(e) = self.edges.get(cur) {
            if out.len() > 256 || out.contains(&e.parent) {
                break; // cycle guard
            }
            out.push(e.parent.clone());
            cur = &e.parent;
        }
        out
    }

    fn edge_at(&self, child: &str, t: u64) -> std::result::Result<DAffine3, String> {
        let e = &self.edges[child];
        let s = &e.samples;
        let (tr, rot) = if e.is_static || s.len() == 1 {
            let (st, tr, rot) = s[s.len() - 1];
            if !e.is_static && st.abs_diff(t) > self.tolerance_ns {
                return Err(self.range_err(e, child, t));
            }
            (tr, rot)
        } else {
            let i = s.partition_point(|x| x.0 <= t);
            if i == 0 {
                if s[0].0 - t > self.tolerance_ns {
                    return Err(self.range_err(e, child, t));
                }
                (s[0].1, s[0].2)
            } else if i == s.len() {
                let last = s[s.len() - 1];
                if t - last.0 > self.tolerance_ns {
                    return Err(self.range_err(e, child, t));
                }
                (last.1, last.2)
            } else {
                let (t0, p0, q0) = s[i - 1];
                let (t1, p1, q1) = s[i];
                let a = if t1 > t0 {
                    (t - t0) as f64 / (t1 - t0) as f64
                } else {
                    0.0
                };
                (p0.lerp(p1, a), q0.slerp(q1, a).normalize())
            }
        };
        Ok(DAffine3::from_rotation_translation(rot, tr))
    }

    fn range_err(&self, e: &Edge, child: &str, t: u64) -> String {
        let s = &e.samples;
        format!(
            "transform {} -> {child} has no sample within {:.3} s of the requested time \
             (requested {:.3} s, data covers {:.3}..{:.3} s, epoch seconds)",
            e.parent,
            self.tolerance_ns as f64 * 1e-9,
            t as f64 * 1e-9,
            s[0].0 as f64 * 1e-9,
            s[s.len() - 1].0 as f64 * 1e-9
        )
    }

    /// Transform that maps points in `source` frame coordinates into `target` frame
    /// coordinates at time `t_ns` (tf2's `lookupTransform(target, source, t)`).
    pub fn lookup(
        &self,
        target: &str,
        source: &str,
        t_ns: u64,
    ) -> std::result::Result<DAffine3, String> {
        let target = target.trim_start_matches('/');
        let source = source.trim_start_matches('/');
        if target == source {
            return Ok(DAffine3::IDENTITY);
        }
        let sc = self.chain(source);
        let tc = self.chain(target);
        let Some((si, ti)) = sc
            .iter()
            .enumerate()
            .find_map(|(i, f)| tc.iter().position(|g| g == f).map(|j| (i, j)))
        else {
            let known = self.frames();
            let missing: Vec<&str> = [source, target]
                .into_iter()
                .filter(|f| !known.contains(*f))
                .collect();
            return Err(if missing.is_empty() {
                format!("frames '{source}' and '{target}' are in disconnected TF trees")
            } else {
                format!("frame '{}' never appears in TF", missing.join("', '"))
            });
        };
        // ancestor <- source
        let mut a_s = DAffine3::IDENTITY;
        for f in sc[..si].iter().rev() {
            a_s *= self.edge_at(f, t_ns)?;
        }
        let mut a_t = DAffine3::IDENTITY;
        for f in tc[..ti].iter().rev() {
            a_t *= self.edge_at(f, t_ns)?;
        }
        Ok(a_t.inverse() * a_s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ts(t: u64, parent: &str, child: &str, tr: [f64; 3], rot: DQuat) -> TransformStamped {
        TransformStamped {
            stamp_ns: t,
            parent: parent.into(),
            child: child.into(),
            translation: DVec3::from_array(tr),
            rotation: rot,
        }
    }

    #[test]
    fn encode_parse_roundtrip() {
        let tfs = vec![
            ts(
                5,
                "/map",
                "odom",
                [1.0, 2.0, 3.0],
                DQuat::from_rotation_z(0.5),
            ),
            ts(6, "odom", "base_link", [0.0, 0.0, 0.1], DQuat::IDENTITY),
        ];
        let parsed = parse_tf_message(&encode_tf_message(&tfs)).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].parent, "map"); // leading slash stripped
        assert_eq!(parsed[0].translation, DVec3::new(1.0, 2.0, 3.0));
        assert!(parsed[0]
            .rotation
            .abs_diff_eq(DQuat::from_rotation_z(0.5), 1e-12));
    }

    #[test]
    fn chained_lookup_with_interpolation() {
        let mut b = TfBuffer::new(100);
        b.insert(
            ts(0, "map", "odom", [10.0, 0.0, 0.0], DQuat::IDENTITY),
            true,
        );
        b.insert(
            ts(0, "odom", "base_link", [0.0, 0.0, 0.0], DQuat::IDENTITY),
            false,
        );
        b.insert(
            ts(
                1000,
                "odom",
                "base_link",
                [2.0, 0.0, 0.0],
                DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            ),
            false,
        );
        b.insert(
            ts(0, "base_link", "lidar", [0.0, 0.0, 1.0], DQuat::IDENTITY),
            true,
        );

        let t = b.lookup("map", "lidar", 500).unwrap();
        let o = t.transform_point3(DVec3::ZERO);
        assert!(o.abs_diff_eq(DVec3::new(11.0, 0.0, 1.0), 1e-9), "{o}");
        // A point 1 m ahead of the lidar, base rotated 45 degrees at t = 500.
        let p = t.transform_point3(DVec3::X);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert!(p.abs_diff_eq(DVec3::new(11.0 + h, h, 1.0), 1e-9), "{p}");
        // Inverse direction.
        let inv = b.lookup("lidar", "map", 500).unwrap();
        assert!(inv.transform_point3(o).abs_diff_eq(DVec3::ZERO, 1e-9));
        // Sibling lookup through the common ancestor.
        let s = b.lookup("odom", "lidar", 0).unwrap();
        assert!(s
            .transform_point3(DVec3::ZERO)
            .abs_diff_eq(DVec3::new(0.0, 0.0, 1.0), 1e-9));
        assert_eq!(b.frames().len(), 4);
    }

    #[test]
    fn lookup_errors_are_explicit() {
        let mut b = TfBuffer::new(100);
        b.insert(
            ts(1000, "odom", "base_link", [0.0; 3], DQuat::IDENTITY),
            false,
        );
        b.insert(
            ts(2000, "odom", "base_link", [0.0; 3], DQuat::IDENTITY),
            false,
        );
        assert!(b.lookup("odom", "base_link", 950).is_ok()); // within tolerance
        let e = b.lookup("odom", "base_link", 5000).unwrap_err();
        assert!(e.contains("no sample within"), "{e}");
        let e = b.lookup("map", "base_link", 1500).unwrap_err();
        assert!(e.contains("'map' never appears"), "{e}");
        b.insert(ts(0, "world", "other", [0.0; 3], DQuat::IDENTITY), true);
        let e = b.lookup("world", "base_link", 1500).unwrap_err();
        assert!(e.contains("disconnected"), "{e}");
    }
}
