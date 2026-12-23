//! `sensor_msgs/msg/PointCloud2` decoding to `Vec<Vec3A>`.

use glam::Vec3A;

use crate::cdr::{CdrReader, CdrWriter};
use crate::error::{decode_err, Result};

pub const SCHEMA_NAME: &str = "sensor_msgs/msg/PointCloud2";

/// `sensor_msgs/msg/PointField` datatypes.
pub mod datatype {
    pub const INT8: u8 = 1;
    pub const UINT8: u8 = 2;
    pub const INT16: u8 = 3;
    pub const UINT16: u8 = 4;
    pub const INT32: u8 = 5;
    pub const UINT32: u8 = 6;
    pub const FLOAT32: u8 = 7;
    pub const FLOAT64: u8 = 8;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointField {
    pub name: String,
    pub offset: u32,
    pub datatype: u8,
    pub count: u32,
}

/// A decoded `PointCloud2` whose `data` borrows the message buffer.
#[derive(Clone, Debug)]
pub struct PointCloud2<'a> {
    pub stamp_ns: u64,
    pub frame_id: &'a str,
    pub height: u32,
    pub width: u32,
    pub fields: Vec<PointField>,
    pub is_bigendian: bool,
    pub point_step: u32,
    pub row_step: u32,
    pub data: &'a [u8],
    pub is_dense: bool,
}

/// Counts from [`PointCloud2::read_xyz`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct XyzStats {
    /// Points examined (after the stride).
    pub examined: usize,
    /// Points dropped because a coordinate was NaN or infinite.
    pub nonfinite: usize,
}

impl<'a> PointCloud2<'a> {
    /// Decodes the CDR payload of a `PointCloud2` message (header included).
    pub fn parse(payload: &'a [u8]) -> Result<Self> {
        let mut r = CdrReader::new(payload)?;
        let stamp_ns = r.time_ns()?;
        let frame_id = r.string()?;
        let height = r.u32()?;
        let width = r.u32()?;
        let n_fields = r.u32()? as usize;
        if n_fields > 1024 {
            return decode_err(format!("PointCloud2 claims {n_fields} fields"));
        }
        let mut fields = Vec::with_capacity(n_fields);
        for _ in 0..n_fields {
            fields.push(PointField {
                name: r.string()?.to_owned(),
                offset: r.u32()?,
                datatype: r.u8()?,
                count: r.u32()?,
            });
        }
        let is_bigendian = r.bool()?;
        let point_step = r.u32()?;
        let row_step = r.u32()?;
        let data = r.byte_seq()?;
        let is_dense = r.bool().unwrap_or(false);
        Ok(Self {
            stamp_ns,
            frame_id,
            height,
            width,
            fields,
            is_bigendian,
            point_step,
            row_step,
            data,
            is_dense,
        })
    }

    /// Number of points claimed by the header (`width * height`).
    pub fn num_points(&self) -> usize {
        self.width as usize * self.height as usize
    }

    fn field(&self, name: &str) -> Result<(usize, u8)> {
        match self.fields.iter().find(|f| f.name == name) {
            Some(f) if f.datatype == datatype::FLOAT32 || f.datatype == datatype::FLOAT64 => {
                Ok((f.offset as usize, f.datatype))
            }
            Some(f) => decode_err(format!(
                "PointCloud2 field '{name}' has datatype {} (only FLOAT32/FLOAT64 are supported)",
                f.datatype
            )),
            None => decode_err(format!("PointCloud2 has no '{name}' field")),
        }
    }

    /// Appends every `stride`-th point's `(x, y, z)` to `out`, skipping NaN/Inf points.
    pub fn read_xyz(&self, stride: usize, out: &mut Vec<Vec3A>) -> Result<XyzStats> {
        let stride = stride.max(1);
        let fx = self.field("x")?;
        let fy = self.field("y")?;
        let fz = self.field("z")?;
        let step = self.point_step as usize;
        let row_step = self.row_step as usize;
        let max_off = [fx, fy, fz]
            .iter()
            .map(|&(o, t)| o + if t == datatype::FLOAT64 { 8 } else { 4 })
            .max()
            .unwrap();
        if max_off > step {
            return decode_err("PointCloud2 point_step is smaller than its x/y/z fields");
        }
        let w = self.width as usize;
        let h = self.height as usize;
        if h > 0 && w > 0 && (h - 1) * row_step + w * step > self.data.len() {
            return decode_err(format!(
                "PointCloud2 data is {} bytes, header needs {}",
                self.data.len(),
                (h - 1) * row_step + w * step
            ));
        }
        let be = self.is_bigendian;
        let read = |p: &[u8], (off, ty): (usize, u8)| -> f32 {
            if ty == datatype::FLOAT64 {
                let b: [u8; 8] = p[off..off + 8].try_into().unwrap();
                (if be {
                    f64::from_be_bytes(b)
                } else {
                    f64::from_le_bytes(b)
                }) as f32
            } else {
                let b: [u8; 4] = p[off..off + 4].try_into().unwrap();
                if be {
                    f32::from_be_bytes(b)
                } else {
                    f32::from_le_bytes(b)
                }
            }
        };
        let mut stats = XyzStats::default();
        out.reserve(self.num_points() / stride);
        let mut idx = 0usize;
        for row in 0..h {
            let row_start = row * row_step;
            for col in 0..w {
                let take = idx.is_multiple_of(stride);
                idx += 1;
                if !take {
                    continue;
                }
                let p = &self.data[row_start + col * step..row_start + (col + 1) * step];
                let v = Vec3A::new(read(p, fx), read(p, fy), read(p, fz));
                stats.examined += 1;
                if v.is_finite() {
                    out.push(v);
                } else {
                    stats.nonfinite += 1;
                }
            }
        }
        Ok(stats)
    }
}

/// Serializes an unorganized `PointCloud2` with `FLOAT32` x/y/z (12-byte points).
pub fn encode_xyz(stamp_ns: u64, frame_id: &str, points: &[[f32; 3]]) -> Vec<u8> {
    let mut w = CdrWriter::new();
    w.time_ns(stamp_ns);
    w.string(frame_id);
    w.u32(1);
    w.u32(points.len() as u32);
    w.u32(3);
    for (i, name) in ["x", "y", "z"].iter().enumerate() {
        w.string(name);
        w.u32(i as u32 * 4);
        w.u8(datatype::FLOAT32);
        w.u32(1);
    }
    w.u8(0);
    w.u32(12);
    w.u32(points.len() as u32 * 12);
    let mut data = Vec::with_capacity(points.len() * 12);
    for p in points {
        for c in p {
            data.extend_from_slice(&c.to_le_bytes());
        }
    }
    w.byte_seq(&data);
    w.u8(1);
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_roundtrip() {
        let pts = [
            [1.0, 2.0, 3.0],
            [f32::NAN, 0.0, 0.0],
            [4.0, 5.0, 6.0],
            [7.0, f32::INFINITY, 0.0],
        ];
        let msg = encode_xyz(1_500_000_000, "lidar", &pts);
        let pc = PointCloud2::parse(&msg).unwrap();
        assert_eq!(pc.stamp_ns, 1_500_000_000);
        assert_eq!(pc.frame_id, "lidar");
        assert_eq!(pc.num_points(), 4);
        let mut out = Vec::new();
        let s = pc.read_xyz(1, &mut out).unwrap();
        assert_eq!(
            s,
            XyzStats {
                examined: 4,
                nonfinite: 2
            }
        );
        assert_eq!(
            out,
            vec![Vec3A::new(1.0, 2.0, 3.0), Vec3A::new(4.0, 5.0, 6.0)]
        );
        out.clear();
        let s = pc.read_xyz(2, &mut out).unwrap();
        assert_eq!(s.examined, 2);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn rejects_truncated_data() {
        let msg = encode_xyz(0, "lidar", &[[1.0, 2.0, 3.0]; 4]);
        let pc = PointCloud2::parse(&msg).unwrap();
        let short = PointCloud2 {
            data: &pc.data[..20],
            ..pc.clone()
        };
        assert!(short.read_xyz(1, &mut Vec::new()).is_err());
        assert!(PointCloud2::parse(&msg[..30]).is_err());
    }
}
