//! Server state: an LRU cache of built voxel windows.

use std::collections::VecDeque;

use glam::Vec3A;
use octomap_core::{OcTree, OcTreeKey};
use rustc_hash::FxHashMap;

/// How often a voxel was hit (a point ended in it), across the frames of one window.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HitInfo {
    /// Number of frames with at least one point in this voxel.
    pub frames: u32,
    /// Index of the first and last such frame.
    pub first: u32,
    pub last: u32,
}

/// The last ray query, kept so the `.rrd` export can draw it.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "rerun"), allow(dead_code))]
pub struct LastRay {
    pub origin: Vec3A,
    pub direction: Vec3A,
    pub max_distance: f32,
    pub radius: f32,
    pub hit: Option<Vec3A>,
    pub status: &'static str,
}

/// One built voxel window.
pub struct WindowEntry {
    pub id: String,
    /// Identifies the build request so identical requests reuse the cached window.
    pub signature: String,
    pub bag_path: String,
    pub topic: String,
    pub world_frame: String,
    pub bag_start_ns: u64,
    pub start_ns: u64,
    pub end_ns: u64,
    pub max_range: f64,
    pub tree: OcTree,
    pub hits: FxHashMap<OcTreeKey, HitInfo>,
    /// Log time (ns) and sensor origin of each inserted frame.
    pub trajectory: Vec<(u64, Vec3A)>,
    pub last_ray: Option<LastRay>,
    /// The JSON summary returned when the window was built.
    pub summary: serde_json::Value,
}

impl WindowEntry {
    pub fn frames_processed(&self) -> u32 {
        self.trajectory.len() as u32
    }

    /// Seconds since the bag start for a frame index.
    pub fn frame_time_sec(&self, idx: u32) -> f64 {
        self.trajectory
            .get(idx as usize)
            .map(|(t, _)| t.saturating_sub(self.bag_start_ns) as f64 * 1e-9)
            .unwrap_or(f64::NAN)
    }
}

/// Least-recently-used cache; the front is the most recently used entry.
pub struct WindowCache {
    max: usize,
    entries: VecDeque<WindowEntry>,
    next_id: u64,
}

impl WindowCache {
    pub fn new(max: usize) -> Self {
        Self {
            max: max.max(1),
            entries: VecDeque::new(),
            next_id: 1,
        }
    }

    pub fn next_id(&mut self) -> String {
        let id = format!("w_{}", self.next_id);
        self.next_id += 1;
        id
    }

    /// Inserts an entry and returns the ids evicted to make room.
    pub fn insert(&mut self, e: WindowEntry) -> Vec<String> {
        self.entries.push_front(e);
        let mut evicted = Vec::new();
        while self.entries.len() > self.max {
            if let Some(old) = self.entries.pop_back() {
                evicted.push(old.id);
            }
        }
        evicted
    }

    fn touch(&mut self, idx: usize) -> &mut WindowEntry {
        let e = self.entries.remove(idx).unwrap();
        self.entries.push_front(e);
        &mut self.entries[0]
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut WindowEntry> {
        let idx = self.entries.iter().position(|e| e.id == id)?;
        Some(self.touch(idx))
    }

    pub fn find_signature(&mut self, sig: &str) -> Option<&mut WindowEntry> {
        let idx = self.entries.iter().position(|e| e.signature == sig)?;
        Some(self.touch(idx))
    }

    pub fn iter(&self) -> impl Iterator<Item = &WindowEntry> {
        self.entries.iter()
    }

    pub fn capacity(&self) -> usize {
        self.max
    }

    pub fn ids(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.id.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str) -> WindowEntry {
        WindowEntry {
            id: id.into(),
            signature: format!("sig-{id}"),
            bag_path: String::new(),
            topic: String::new(),
            world_frame: String::new(),
            bag_start_ns: 0,
            start_ns: 0,
            end_ns: 0,
            max_range: 1.0,
            tree: OcTree::new(0.1),
            hits: FxHashMap::default(),
            trajectory: Vec::new(),
            last_ray: None,
            summary: serde_json::Value::Null,
        }
    }

    #[test]
    fn lru_evicts_least_recently_used() {
        let mut c = WindowCache::new(2);
        assert!(c.insert(entry("a")).is_empty());
        assert!(c.insert(entry("b")).is_empty());
        assert!(c.get_mut("a").is_some()); // a is now most recent
        assert_eq!(c.insert(entry("c")), vec!["b".to_string()]);
        assert_eq!(c.ids(), vec!["c", "a"]);
        assert!(c.find_signature("sig-a").is_some());
        assert!(c.get_mut("b").is_none());
        assert_eq!(c.next_id(), "w_1");
        assert_eq!(c.next_id(), "w_2");
    }
}
