//! Typed access to tool arguments with clear error messages, plus output rounding.

use glam::Vec3A;
use serde_json::{Map, Value};

/// A tool failure reported to the client as `isError: true`.
#[derive(Debug)]
pub struct ToolError(pub String);

pub type ToolResult<T> = Result<T, ToolError>;

pub fn err<T>(msg: impl Into<String>) -> ToolResult<T> {
    Err(ToolError(msg.into()))
}

impl From<octomap_mcap::Error> for ToolError {
    fn from(e: octomap_mcap::Error) -> Self {
        ToolError(e.to_string())
    }
}

pub struct Args<'a>(pub &'a Map<String, Value>);

impl<'a> Args<'a> {
    pub fn new(v: &'a Value) -> ToolResult<Self> {
        match v {
            Value::Object(m) => Ok(Self(m)),
            _ => err("tool arguments must be a JSON object"),
        }
    }

    fn get(&self, k: &str) -> Option<&'a Value> {
        self.0.get(k).filter(|v| !v.is_null())
    }

    pub fn has(&self, k: &str) -> bool {
        self.get(k).is_some()
    }

    pub fn str(&self, k: &str) -> ToolResult<&'a str> {
        match self.get(k) {
            Some(Value::String(s)) if !s.trim().is_empty() => Ok(s),
            Some(_) => err(format!("argument '{k}' must be a non-empty string")),
            None => err(format!("missing required argument '{k}'")),
        }
    }

    pub fn opt_str(&self, k: &str) -> ToolResult<Option<&'a str>> {
        if self.has(k) {
            self.str(k).map(Some)
        } else {
            Ok(None)
        }
    }

    pub fn f64(&self, k: &str) -> ToolResult<f64> {
        match self.get(k) {
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() => Ok(x),
                _ => err(format!("argument '{k}' must be a finite number")),
            },
            None => err(format!("missing required argument '{k}'")),
        }
    }

    pub fn opt_f64(&self, k: &str) -> ToolResult<Option<f64>> {
        if self.has(k) {
            self.f64(k).map(Some)
        } else {
            Ok(None)
        }
    }

    /// A number that must lie in `[lo, hi]`, with a default.
    pub fn f64_in(&self, k: &str, default: f64, lo: f64, hi: f64) -> ToolResult<f64> {
        let v = self.opt_f64(k)?.unwrap_or(default);
        if v < lo || v > hi {
            return err(format!(
                "argument '{k}' = {v} is outside the allowed range [{lo}, {hi}]"
            ));
        }
        Ok(v)
    }

    pub fn opt_u64(&self, k: &str) -> ToolResult<Option<u64>> {
        match self.get(k) {
            None => Ok(None),
            Some(v) => match v.as_u64() {
                Some(x) => Ok(Some(x)),
                None => match v.as_f64() {
                    Some(x) if x >= 0.0 && x.fract() == 0.0 && x < 1.8e19 => Ok(Some(x as u64)),
                    _ => err(format!("argument '{k}' must be a non-negative integer")),
                },
            },
        }
    }

    pub fn bool(&self, k: &str, default: bool) -> ToolResult<bool> {
        match self.get(k) {
            None => Ok(default),
            Some(Value::Bool(b)) => Ok(*b),
            Some(_) => err(format!("argument '{k}' must be true or false")),
        }
    }

    pub fn vec3(&self, k: &str) -> ToolResult<Vec3A> {
        let bad = || {
            err(format!(
                "argument '{k}' must be an array of 3 finite numbers [x, y, z]"
            ))
        };
        match self.get(k) {
            Some(Value::Array(a)) if a.len() == 3 => {
                let mut out = [0f32; 3];
                for (i, v) in a.iter().enumerate() {
                    match v.as_f64() {
                        Some(x) if x.is_finite() && x.abs() < 1e6 => out[i] = x as f32,
                        _ => return bad(),
                    }
                }
                Ok(Vec3A::from_array(out))
            }
            Some(_) => bad(),
            None => err(format!("missing required argument '{k}'")),
        }
    }

    pub fn opt_vec3(&self, k: &str) -> ToolResult<Option<Vec3A>> {
        if self.has(k) {
            self.vec3(k).map(Some)
        } else {
            Ok(None)
        }
    }
}

/// Rounds to millimetres so outputs stay short and deterministic.
pub fn r3(x: f64) -> f64 {
    if x.is_finite() {
        // `+ 0.0` turns a rounded -0.0 into 0.0 so JSON never shows "-0.0".
        (x * 1000.0).round() / 1000.0 + 0.0
    } else {
        0.0
    }
}

pub fn v3(v: Vec3A) -> Value {
    Value::from(vec![r3(v.x as f64), r3(v.y as f64), r3(v.z as f64)])
}
