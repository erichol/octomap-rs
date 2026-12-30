//! Safe zero-overhead C++ FFI bridge exposing `OcTree` and `ColorOcTree` to C++ / ROS 2 / MoveIt.

use glam::Vec3A;
use octomap_core::{Color, ColorOcTree, EsdfGrid, OcTree, OcTreeStamped};

/// Opaque Rust handle exposed across the C++ boundary as `octomap_rs::OcTreeRs`.
pub struct OcTreeRs {
    inner: OcTree,
}

/// Opaque Rust handle exposed across the C++ boundary as `octomap_rs::ColorOcTreeRs`.
pub struct ColorOcTreeRs {
    inner: ColorOcTree,
}

/// Opaque Rust handle exposed across the C++ boundary as `octomap_rs::EsdfGridRs`.
pub struct EsdfGridRs {
    inner: EsdfGrid,
}

/// Opaque Rust handle exposed across the C++ boundary as `octomap_rs::OcTreeStampedRs`.
pub struct OcTreeStampedRs {
    inner: OcTreeStamped,
}

#[allow(clippy::too_many_arguments)]
#[cxx::bridge(namespace = "octomap_rs")]
mod ffi {
    /// Leaf voxel descriptor returned by `collect_leaves` / `collect_leaves_bbx` for C++ iterators.
    struct LeafInfo {
        x: f32,
        y: f32,
        z: f32,
        size: f32,
        log_odds: f32,
        depth: u8,
    }

    /// One change-detection record: a finest-level voxel key and whether the voxel was newly created.
    struct ChangedKey {
        key: [u16; 3],
        created: bool,
    }

    extern "Rust" {
        type OcTreeRs;
        type ColorOcTreeRs;
        type EsdfGridRs;
        type OcTreeStampedRs;

        /// Configures the global Rayon worker thread count (must be called before first parallel call).
        /// Returns `true` if successfully set, `false` if the global pool was already initialized.
        fn set_num_threads(num_threads: usize) -> bool;

        /// Returns the active number of Rayon worker threads.
        fn current_num_threads() -> usize;

        // ---- OcTreeRs ----

        /// Creates a new empty `OcTreeRs` with the specified voxel `resolution` (meters).
        /// Returns an error (C++ exception) if `resolution <= 0` or non-finite.
        fn new_octree(resolution: f64) -> Result<Box<OcTreeRs>>;

        /// Loads an `OcTreeRs` from an upstream-compatible `.bt` binary file.
        fn read_bt_file(path: &str) -> Result<Box<OcTreeRs>>;

        /// Loads a full-probability `OcTreeRs` from an upstream-compatible `.ot` file.
        fn read_ot_file(path: &str) -> Result<Box<OcTreeRs>>;

        /// Decodes a full-probability `octomap_msgs/msg/Octomap.data` payload (`binary = false`).
        fn octree_from_ros_msg_full(resolution: f64, data: &[u8]) -> Result<Box<OcTreeRs>>;

        /// Inserts a flat `[x0, y0, z0, x1, y1, z1, ...]` point cloud from `(ox, oy, oz)`.
        fn insert_point_cloud(
            self: &mut OcTreeRs,
            xyz: &[f32],
            ox: f32,
            oy: f32,
            oz: f32,
            max_range: f64,
            lazy_eval: bool,
            discretize: bool,
        );

        /// Inserts a single ray from `(ox, oy, oz)` to `(ex, ey, ez)`.
        fn insert_ray(
            self: &mut OcTreeRs,
            ox: f32,
            oy: f32,
            oz: f32,
            ex: f32,
            ey: f32,
            ez: f32,
            max_range: f64,
            lazy_eval: bool,
        ) -> bool;

        /// Updates a single voxel at metric coordinate `(x, y, z)`.
        fn update_node(
            self: &mut OcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            occupied: bool,
            lazy_eval: bool,
        ) -> bool;

        /// Searches for the voxel at `(x, y, z)`, writing its log-odds to `out_log_odds`.
        fn search(self: &OcTreeRs, x: f32, y: f32, z: f32, out_log_odds: &mut f32) -> bool;

        /// Returns `true` if `(x, y, z)` exists and is occupied.
        fn is_occupied(self: &OcTreeRs, x: f32, y: f32, z: f32) -> bool;

        /// Casts a ray from `(ox, oy, oz)` along `(dx, dy, dz)`, writing the hit center to `out_hit`.
        fn cast_ray(
            self: &OcTreeRs,
            ox: f32,
            oy: f32,
            oz: f32,
            dx: f32,
            dy: f32,
            dz: f32,
            ignore_unknown: bool,
            max_range: f64,
            out_hit: &mut [f32; 3],
        ) -> bool;

        /// Losslessly prunes sibling octets with identical leaf states.
        fn prune(self: &mut OcTreeRs);

        /// Expands all pruned nodes down to maximum depth `16`.
        fn expand(self: &mut OcTreeRs);

        /// Recomputes internal node max-occupancy values.
        fn update_inner_occupancy(self: &mut OcTreeRs);

        /// Clears all nodes from the octree.
        fn clear(self: &mut OcTreeRs);

        /// Writes the octree to an upstream-compatible `.bt` binary file.
        fn write_bt_file(self: &mut OcTreeRs, path: &str) -> Result<()>;

        /// Writes the full-probability octree to an upstream-compatible `.ot` file.
        fn write_ot_file(self: &OcTreeRs, path: &str) -> Result<()>;

        /// Encodes raw binary `.bt` payload compatible with ROS 2 `octomap_msgs/msg/Octomap.data` (`binary = true`).
        fn to_ros_msg_binary(self: &mut OcTreeRs) -> Vec<u8>;

        /// Encodes raw full-probability `.ot` payload compatible with ROS 2 `octomap_msgs/msg/Octomap.data` (`binary = false`).
        fn to_ros_msg_full(self: &OcTreeRs) -> Vec<u8>;

        /// Returns total number of allocated nodes (internal + leaves).
        fn size(self: &OcTreeRs) -> usize;

        /// Returns the number of leaf nodes.
        fn num_leaf_nodes(self: &OcTreeRs) -> usize;

        /// Returns the voxel resolution in meters.
        fn resolution(self: &OcTreeRs) -> f64;

        /// Returns approximate heap memory usage in bytes.
        fn memory_usage(self: &OcTreeRs) -> usize;

        /// Enables or disables incremental change detection.
        fn enable_change_detection(self: &mut OcTreeRs, enable: bool);

        /// Returns the number of changed keys recorded since the last reset.
        fn num_changed_keys(self: &OcTreeRs) -> usize;

        /// Returns whether change detection is enabled.
        fn is_change_detection_enabled(self: &OcTreeRs) -> bool;

        /// Returns all changed keys recorded since the last reset (unordered).
        fn collect_changed_keys(self: &OcTreeRs) -> Vec<ChangedKey>;

        /// Clears all recorded changed keys.
        fn reset_change_detection(self: &mut OcTreeRs);

        /// Computes an exact parallel 3D Euclidean Distance Field over `[min, max]`.
        fn compute_esdf_bbx(
            self: &OcTreeRs,
            min_xyz: [f32; 3],
            max_xyz: [f32; 3],
            max_dist: f32,
            unknown_as_occupied: bool,
        ) -> Box<EsdfGridRs>;

        /// Computes an exact parallel **signed** 3D Euclidean Distance Field over `[min, max]`.
        fn compute_esdf_signed_bbx(
            self: &OcTreeRs,
            min_xyz: [f32; 3],
            max_xyz: [f32; 3],
            max_dist: f32,
            unknown_as_occupied: bool,
        ) -> Box<EsdfGridRs>;

        /// Projects `[z_min, z_max]` over `[min_xy, max_xy]` into ROS 2 `nav_msgs/OccupancyGrid` bytes (`-1/0/100`).
        fn to_occupancy_grid_2d(
            self: &OcTreeRs,
            z_min: f32,
            z_max: f32,
            min_xy: [f32; 2],
            max_xy: [f32; 2],
            out_width: &mut usize,
            out_height: &mut usize,
            out_origin_x: &mut f64,
            out_origin_y: &mut f64,
        ) -> Vec<i8>;

        /// Sensor model probability parameters.
        fn set_occupancy_thres(self: &mut OcTreeRs, prob: f64);
        fn get_occupancy_thres(self: &OcTreeRs) -> f64;
        fn set_prob_hit(self: &mut OcTreeRs, prob: f64);
        fn get_prob_hit(self: &OcTreeRs) -> f64;
        fn set_prob_miss(self: &mut OcTreeRs, prob: f64);
        fn get_prob_miss(self: &OcTreeRs) -> f64;
        fn set_clamping_thres_min(self: &mut OcTreeRs, prob: f64);
        fn get_clamping_thres_min(self: &OcTreeRs) -> f64;
        fn set_clamping_thres_max(self: &mut OcTreeRs, prob: f64);
        fn get_clamping_thres_max(self: &OcTreeRs) -> f64;

        /// Workspace BBX clipping limits.
        fn use_bbx_limit(self: &mut OcTreeRs, enable: bool);
        fn bbx_set(self: &OcTreeRs) -> bool;
        fn set_bbx_min(self: &mut OcTreeRs, min_xyz: [f32; 3]) -> bool;
        fn set_bbx_max(self: &mut OcTreeRs, max_xyz: [f32; 3]) -> bool;
        fn get_bbx_min(self: &OcTreeRs) -> [f32; 3];
        fn get_bbx_max(self: &OcTreeRs) -> [f32; 3];
        fn in_bbx(self: &OcTreeRs, x: f32, y: f32, z: f32) -> bool;

        /// Metric bounding box of all allocated leaves.
        fn get_metric_bounds(
            self: &OcTreeRs,
            out_min: &mut [f32; 3],
            out_max: &mut [f32; 3],
        ) -> bool;

        /// Additional voxel update/delete/maintenance methods.
        fn update_node_log_odds(
            self: &mut OcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            log_odds_update: f32,
            lazy_eval: bool,
        ) -> bool;
        fn set_node_value(
            self: &mut OcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            log_odds_value: f32,
            lazy_eval: bool,
        ) -> bool;
        fn delete_node(self: &mut OcTreeRs, x: f32, y: f32, z: f32) -> bool;
        fn to_max_likelihood(self: &mut OcTreeRs);

        /// Inserts rays individually without per-scan free-cell deduplication.
        fn insert_point_cloud_rays(
            self: &mut OcTreeRs,
            xyz: &[f32],
            ox: f32,
            oy: f32,
            oz: f32,
            max_range: f64,
            lazy_eval: bool,
        );

        /// Traces the 3D DDA ray from origin to end (excluding end), returning flat `[x, y, z, ...]`.
        fn compute_ray(
            self: &OcTreeRs,
            ox: f32,
            oy: f32,
            oz: f32,
            ex: f32,
            ey: f32,
            ez: f32,
        ) -> Vec<f32>;

        /// Collects unknown voxel centers inside `[min_xyz, max_xyz]` at `depth` (`0` = max depth 16).
        fn get_unknown_leaf_centers(
            self: &OcTreeRs,
            min_xyz: [f32; 3],
            max_xyz: [f32; 3],
            depth: u8,
        ) -> Vec<f32>;

        /// Estimates outward unit surface normal(s) at `(x, y, z)` as flat `[nx, ny, nz, ...]`.
        fn get_normals(self: &OcTreeRs, x: f32, y: f32, z: f32, unknown_status: bool) -> Vec<f32>;

        /// Collects all leaves (or leaves overlapping `[min_xyz, max_xyz]`) for C++ `begin_leafs*` iteration.
        fn collect_leaves(self: &OcTreeRs) -> Vec<LeafInfo>;
        fn collect_leaves_bbx(
            self: &OcTreeRs,
            min_xyz: [f32; 3],
            max_xyz: [f32; 3],
        ) -> Vec<LeafInfo>;

        // ---- EsdfGridRs ----

        /// Queries nearest-voxel ESDF distance at `(x, y, z)`.
        fn esdf_distance(self: &EsdfGridRs, x: f32, y: f32, z: f32, out_dist: &mut f32) -> bool;

        /// Queries smooth trilinear ESDF distance and gradient at `(x, y, z)`.
        fn esdf_distance_and_gradient(
            self: &EsdfGridRs,
            x: f32,
            y: f32,
            z: f32,
            out_dist: &mut f32,
            out_grad: &mut [f32; 3],
        ) -> bool;

        /// Returns grid dimensions `[nx, ny, nz]`.
        fn esdf_dims(self: &EsdfGridRs) -> [usize; 3];

        // ---- OcTreeStampedRs ----

        /// Creates a new empty `OcTreeStampedRs` with temporal decay support.
        fn new_stamped_octree(resolution: f64) -> Result<Box<OcTreeStampedRs>>;

        /// Loads an `OcTreeStampedRs` from an `.ot` file (`id OcTreeStamped`).
        fn read_stamped_ot_file(path: &str) -> Result<Box<OcTreeStampedRs>>;

        /// Inserts a point cloud in parallel and stamps obstacle endpoints with `timestamp`.
        fn insert_point_cloud_stamped(
            self: &mut OcTreeStampedRs,
            xyz: &[f32],
            ox: f32,
            oy: f32,
            oz: f32,
            timestamp: u32,
            max_range: f64,
            lazy_eval: bool,
            discretize: bool,
        );

        /// Degrades occupied voxels older than `current_time - time_thres` (deterministic).
        fn degrade_outdated_nodes_at(
            self: &mut OcTreeStampedRs,
            current_time: u32,
            time_thres: u32,
        ) -> usize;

        /// Degrades occupied voxels older than `time_thres` seconds relative to wall-clock time.
        fn degrade_outdated_nodes(self: &mut OcTreeStampedRs, time_thres: u32) -> usize;

        /// Searches for `(x, y, z)` in a stamped tree, writing log-odds and timestamp.
        fn search_stamped(
            self: &OcTreeStampedRs,
            x: f32,
            y: f32,
            z: f32,
            out_log_odds: &mut f32,
            out_timestamp: &mut u32,
        ) -> bool;

        /// Writes `.ot` file (`id OcTreeStamped`).
        fn write_stamped_ot_file(self: &OcTreeStampedRs, path: &str) -> Result<()>;

        /// Returns total node count.
        fn stamped_size(self: &OcTreeStampedRs) -> usize;

        /// Returns latest update timestamp.
        fn last_update_time(self: &OcTreeStampedRs) -> u32;

        // ---- ColorOcTreeRs ----

        /// Creates a new empty RGB `ColorOcTreeRs` with the specified `resolution` (meters).
        fn new_color_octree(resolution: f64) -> Result<Box<ColorOcTreeRs>>;

        /// Loads a `ColorOcTreeRs` from an upstream-compatible `.ot` file (`id ColorOcTree`).
        fn read_color_ot_file(path: &str) -> Result<Box<ColorOcTreeRs>>;

        /// Inserts a colored point cloud (`xyz` flat `[x,y,z,...]`, `rgb` flat `[r,g,b,...]`).
        fn insert_colored_point_cloud(
            self: &mut ColorOcTreeRs,
            xyz: &[f32],
            rgb: &[u8],
            ox: f32,
            oy: f32,
            oz: f32,
            max_range: f64,
            lazy_eval: bool,
            discretize: bool,
        );

        /// Updates occupancy at `(x, y, z)` in a `ColorOcTreeRs`.
        fn update_color_node(
            self: &mut ColorOcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            occupied: bool,
            lazy_eval: bool,
        ) -> bool;

        /// Sets the RGB color of the voxel at `(x, y, z)`.
        fn set_node_color(
            self: &mut ColorOcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            r: u8,
            g: u8,
            b: u8,
        ) -> bool;

        /// Averages an RGB measurement into the voxel at `(x, y, z)`.
        fn average_node_color(
            self: &mut ColorOcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            r: u8,
            g: u8,
            b: u8,
        ) -> bool;

        /// Integrates a probability-weighted RGB measurement into the voxel at `(x, y, z)`.
        fn integrate_node_color(
            self: &mut ColorOcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            r: u8,
            g: u8,
            b: u8,
        ) -> bool;

        /// Searches for the voxel at `(x, y, z)`, writing log-odds and RGB into output pointers.
        fn search_color(
            self: &ColorOcTreeRs,
            x: f32,
            y: f32,
            z: f32,
            out_log_odds: &mut f32,
            out_rgb: &mut [u8; 3],
        ) -> bool;

        /// Updates inner node occupancy and average child colors bottom-up.
        fn update_color_inner_occupancy(self: &mut ColorOcTreeRs);

        /// Prunes identical-occupancy sibling octets (averaging child colors).
        fn prune_color(self: &mut ColorOcTreeRs);

        /// Writes full-probability RGB `.ot` file (`id ColorOcTree`).
        fn write_color_ot_file(self: &ColorOcTreeRs, path: &str) -> Result<()>;

        /// Writes binary occupancy `.bt` file.
        fn write_color_bt_file(self: &mut ColorOcTreeRs, path: &str) -> Result<()>;

        /// Returns total node count.
        fn color_size(self: &ColorOcTreeRs) -> usize;

        /// Returns number of nodes with explicit RGB colors stored.
        fn num_colored_nodes(self: &ColorOcTreeRs) -> usize;
    }
}

fn set_num_threads(num_threads: usize) -> bool {
    if num_threads == 0 {
        return false;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
        .is_ok()
}

fn current_num_threads() -> usize {
    rayon::current_num_threads()
}

fn validate_resolution(resolution: f64) -> Result<(), String> {
    if resolution > 0.0 && resolution.is_finite() {
        Ok(())
    } else {
        Err(format!(
            "resolution must be finite and strictly positive, got {resolution}"
        ))
    }
}

fn new_octree(resolution: f64) -> Result<Box<OcTreeRs>, String> {
    validate_resolution(resolution)?;
    Ok(Box::new(OcTreeRs {
        inner: OcTree::new(resolution),
    }))
}

fn read_bt_file(path: &str) -> Result<Box<OcTreeRs>, String> {
    let inner = OcTree::read_bt_file(path).map_err(|e| e.to_string())?;
    Ok(Box::new(OcTreeRs { inner }))
}

fn read_ot_file(path: &str) -> Result<Box<OcTreeRs>, String> {
    let inner = OcTree::read_ot_file(path).map_err(|e| e.to_string())?;
    Ok(Box::new(OcTreeRs { inner }))
}

fn octree_from_ros_msg_full(resolution: f64, data: &[u8]) -> Result<Box<OcTreeRs>, String> {
    let inner = OcTree::from_ros_msg_full(resolution, data).map_err(|e| e.to_string())?;
    Ok(Box::new(OcTreeRs { inner }))
}

fn new_color_octree(resolution: f64) -> Result<Box<ColorOcTreeRs>, String> {
    validate_resolution(resolution)?;
    Ok(Box::new(ColorOcTreeRs {
        inner: ColorOcTree::new(resolution),
    }))
}

fn read_color_ot_file(path: &str) -> Result<Box<ColorOcTreeRs>, String> {
    let inner = ColorOcTree::read_ot_file(path).map_err(|e| e.to_string())?;
    Ok(Box::new(ColorOcTreeRs { inner }))
}

fn new_stamped_octree(resolution: f64) -> Result<Box<OcTreeStampedRs>, String> {
    validate_resolution(resolution)?;
    Ok(Box::new(OcTreeStampedRs {
        inner: OcTreeStamped::new(resolution),
    }))
}

fn read_stamped_ot_file(path: &str) -> Result<Box<OcTreeStampedRs>, String> {
    let inner = OcTreeStamped::read_ot_file(path).map_err(|e| e.to_string())?;
    Ok(Box::new(OcTreeStampedRs { inner }))
}

impl OcTreeRs {
    #[allow(clippy::too_many_arguments)]
    fn insert_point_cloud(
        &mut self,
        xyz: &[f32],
        ox: f32,
        oy: f32,
        oz: f32,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        let (chunks, _) = xyz.as_chunks::<3>();
        let mut points = Vec::with_capacity(chunks.len());
        for &[x, y, z] in chunks {
            points.push(Vec3A::new(x, y, z));
        }
        self.inner.insert_point_cloud(
            &points,
            Vec3A::new(ox, oy, oz),
            max_range,
            lazy_eval,
            discretize,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_ray(
        &mut self,
        ox: f32,
        oy: f32,
        oz: f32,
        ex: f32,
        ey: f32,
        ez: f32,
        max_range: f64,
        lazy_eval: bool,
    ) -> bool {
        self.inner.insert_ray(
            Vec3A::new(ox, oy, oz),
            Vec3A::new(ex, ey, ez),
            max_range,
            lazy_eval,
        )
    }

    fn update_node(&mut self, x: f32, y: f32, z: f32, occupied: bool, lazy_eval: bool) -> bool {
        self.inner
            .update_node_coord(Vec3A::new(x, y, z), occupied, lazy_eval)
            .is_some()
    }

    fn search(&self, x: f32, y: f32, z: f32, out_log_odds: &mut f32) -> bool {
        if let Some(node) = self.inner.search(Vec3A::new(x, y, z)) {
            *out_log_odds = node.log_odds;
            true
        } else {
            false
        }
    }

    fn is_occupied(&self, x: f32, y: f32, z: f32) -> bool {
        self.inner
            .search(Vec3A::new(x, y, z))
            .map(|n| self.inner.is_node_occupied(&n))
            .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn cast_ray(
        &self,
        ox: f32,
        oy: f32,
        oz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        ignore_unknown: bool,
        max_range: f64,
        out_hit: &mut [f32; 3],
    ) -> bool {
        if let Some(hit) = self.inner.cast_ray(
            Vec3A::new(ox, oy, oz),
            Vec3A::new(dx, dy, dz),
            ignore_unknown,
            max_range,
        ) {
            out_hit[0] = hit.x;
            out_hit[1] = hit.y;
            out_hit[2] = hit.z;
            true
        } else {
            false
        }
    }

    fn prune(&mut self) {
        self.inner.prune();
    }

    fn expand(&mut self) {
        self.inner.expand();
    }

    fn update_inner_occupancy(&mut self) {
        self.inner.update_inner_occupancy();
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn write_bt_file(&mut self, path: &str) -> Result<(), String> {
        self.inner.write_bt_file(path).map_err(|e| e.to_string())
    }

    fn write_ot_file(&self, path: &str) -> Result<(), String> {
        self.inner.write_ot_file(path).map_err(|e| e.to_string())
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_ros_msg_binary(&mut self) -> Vec<u8> {
        self.inner.to_ros_msg_binary()
    }

    fn to_ros_msg_full(&self) -> Vec<u8> {
        self.inner.to_ros_msg_full()
    }

    fn size(&self) -> usize {
        self.inner.len()
    }

    fn num_leaf_nodes(&self) -> usize {
        self.inner.num_leaf_nodes()
    }

    fn resolution(&self) -> f64 {
        self.inner.resolution()
    }

    fn memory_usage(&self) -> usize {
        self.inner.memory_usage()
    }

    fn enable_change_detection(&mut self, enable: bool) {
        self.inner.enable_change_detection(enable);
    }

    fn num_changed_keys(&self) -> usize {
        self.inner.num_changed_keys()
    }

    fn is_change_detection_enabled(&self) -> bool {
        self.inner.is_change_detection_enabled()
    }

    fn collect_changed_keys(&self) -> Vec<ffi::ChangedKey> {
        self.inner
            .changed_keys()
            .iter()
            .map(|(k, &created)| ffi::ChangedKey { key: k.0, created })
            .collect()
    }

    fn reset_change_detection(&mut self) {
        self.inner.reset_change_detection();
    }

    fn compute_esdf_bbx(
        &self,
        min_xyz: [f32; 3],
        max_xyz: [f32; 3],
        max_dist: f32,
        unknown_as_occupied: bool,
    ) -> Box<EsdfGridRs> {
        Box::new(EsdfGridRs {
            inner: self.inner.compute_esdf_bbx(
                Vec3A::from_array(min_xyz),
                Vec3A::from_array(max_xyz),
                max_dist,
                unknown_as_occupied,
            ),
        })
    }

    fn compute_esdf_signed_bbx(
        &self,
        min_xyz: [f32; 3],
        max_xyz: [f32; 3],
        max_dist: f32,
        unknown_as_occupied: bool,
    ) -> Box<EsdfGridRs> {
        Box::new(EsdfGridRs {
            inner: self.inner.compute_esdf_signed_bbx(
                Vec3A::from_array(min_xyz),
                Vec3A::from_array(max_xyz),
                max_dist,
                unknown_as_occupied,
            ),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn to_occupancy_grid_2d(
        &self,
        z_min: f32,
        z_max: f32,
        min_xy: [f32; 2],
        max_xy: [f32; 2],
        out_width: &mut usize,
        out_height: &mut usize,
        out_origin_x: &mut f64,
        out_origin_y: &mut f64,
    ) -> Vec<i8> {
        let g = self
            .inner
            .to_occupancy_grid_2d(z_min, z_max, min_xy, max_xy);
        *out_width = g.width;
        *out_height = g.height;
        *out_origin_x = g.origin_x;
        *out_origin_y = g.origin_y;
        g.data
    }

    fn set_occupancy_thres(&mut self, prob: f64) {
        self.inner.set_occupancy_thres(prob);
    }

    fn get_occupancy_thres(&self) -> f64 {
        self.inner.occupancy_thres()
    }

    fn set_prob_hit(&mut self, prob: f64) {
        self.inner.set_prob_hit(prob);
    }

    fn get_prob_hit(&self) -> f64 {
        self.inner.prob_hit()
    }

    fn set_prob_miss(&mut self, prob: f64) {
        self.inner.set_prob_miss(prob);
    }

    fn get_prob_miss(&self) -> f64 {
        self.inner.prob_miss()
    }

    fn set_clamping_thres_min(&mut self, prob: f64) {
        self.inner.set_clamping_thres_min(prob);
    }

    fn get_clamping_thres_min(&self) -> f64 {
        self.inner.clamping_thres_min()
    }

    fn set_clamping_thres_max(&mut self, prob: f64) {
        self.inner.set_clamping_thres_max(prob);
    }

    fn get_clamping_thres_max(&self) -> f64 {
        self.inner.clamping_thres_max()
    }

    fn use_bbx_limit(&mut self, enable: bool) {
        self.inner.use_bbx_limit(enable);
    }

    fn bbx_set(&self) -> bool {
        self.inner.bbx_set()
    }

    fn set_bbx_min(&mut self, min_xyz: [f32; 3]) -> bool {
        self.inner.set_bbx_min(Vec3A::from_array(min_xyz))
    }

    fn set_bbx_max(&mut self, max_xyz: [f32; 3]) -> bool {
        self.inner.set_bbx_max(Vec3A::from_array(max_xyz))
    }

    fn get_bbx_min(&self) -> [f32; 3] {
        self.inner.bbx_min().to_array()
    }

    fn get_bbx_max(&self) -> [f32; 3] {
        self.inner.bbx_max().to_array()
    }

    fn in_bbx(&self, x: f32, y: f32, z: f32) -> bool {
        self.inner.in_bbx(Vec3A::new(x, y, z))
    }

    fn get_metric_bounds(&self, out_min: &mut [f32; 3], out_max: &mut [f32; 3]) -> bool {
        if let Some((min, max)) = self.inner.get_metric_bounds() {
            *out_min = min.to_array();
            *out_max = max.to_array();
            true
        } else {
            false
        }
    }

    fn update_node_log_odds(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        log_odds_update: f32,
        lazy_eval: bool,
    ) -> bool {
        self.inner
            .update_node_log_odds_coord(Vec3A::new(x, y, z), log_odds_update, lazy_eval)
            .is_some()
    }

    fn set_node_value(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        log_odds_value: f32,
        lazy_eval: bool,
    ) -> bool {
        self.inner
            .set_node_value_coord(Vec3A::new(x, y, z), log_odds_value, lazy_eval)
            .is_some()
    }

    fn delete_node(&mut self, x: f32, y: f32, z: f32) -> bool {
        self.inner.delete_node_coord(Vec3A::new(x, y, z))
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_max_likelihood(&mut self) {
        self.inner.to_max_likelihood();
    }

    fn insert_point_cloud_rays(
        &mut self,
        xyz: &[f32],
        ox: f32,
        oy: f32,
        oz: f32,
        max_range: f64,
        lazy_eval: bool,
    ) {
        let (chunks, _) = xyz.as_chunks::<3>();
        let mut points = Vec::with_capacity(chunks.len());
        for &[x, y, z] in chunks {
            points.push(Vec3A::new(x, y, z));
        }
        self.inner
            .insert_point_cloud_rays(&points, Vec3A::new(ox, oy, oz), max_range, lazy_eval);
    }

    fn compute_ray(&self, ox: f32, oy: f32, oz: f32, ex: f32, ey: f32, ez: f32) -> Vec<f32> {
        match self
            .inner
            .compute_ray(Vec3A::new(ox, oy, oz), Vec3A::new(ex, ey, ez))
        {
            Some(pts) => {
                let mut out = Vec::with_capacity(pts.len() * 3);
                for p in pts {
                    out.push(p.x);
                    out.push(p.y);
                    out.push(p.z);
                }
                out
            }
            None => Vec::new(),
        }
    }

    fn get_unknown_leaf_centers(
        &self,
        min_xyz: [f32; 3],
        max_xyz: [f32; 3],
        depth: u8,
    ) -> Vec<f32> {
        let pts = self.inner.get_unknown_leaf_centers(
            Vec3A::from_array(min_xyz),
            Vec3A::from_array(max_xyz),
            depth,
        );
        let mut out = Vec::with_capacity(pts.len() * 3);
        for p in pts {
            out.push(p.x);
            out.push(p.y);
            out.push(p.z);
        }
        out
    }

    fn get_normals(&self, x: f32, y: f32, z: f32, unknown_status: bool) -> Vec<f32> {
        let norms = self.inner.get_normals(Vec3A::new(x, y, z), unknown_status);
        let mut out = Vec::with_capacity(norms.len() * 3);
        for n in norms {
            out.push(n.x);
            out.push(n.y);
            out.push(n.z);
        }
        out
    }

    fn collect_leaves(&self) -> Vec<ffi::LeafInfo> {
        let grid = self.inner.grid();
        self.inner
            .iter_leaves()
            .map(|(mk, node)| {
                let depth = mk.depth();
                let c = grid.key_to_coord_at_depth(mk.to_key(), depth);
                ffi::LeafInfo {
                    x: c.x,
                    y: c.y,
                    z: c.z,
                    size: grid.node_size(depth) as f32,
                    log_odds: node.log_odds,
                    depth,
                }
            })
            .collect()
    }

    fn collect_leaves_bbx(&self, min_xyz: [f32; 3], max_xyz: [f32; 3]) -> Vec<ffi::LeafInfo> {
        let grid = self.inner.grid();
        self.inner
            .iter_leaves_bbx(Vec3A::from_array(min_xyz), Vec3A::from_array(max_xyz))
            .map(|(mk, node)| {
                let depth = mk.depth();
                let c = grid.key_to_coord_at_depth(mk.to_key(), depth);
                ffi::LeafInfo {
                    x: c.x,
                    y: c.y,
                    z: c.z,
                    size: grid.node_size(depth) as f32,
                    log_odds: node.log_odds,
                    depth,
                }
            })
            .collect()
    }
}

impl EsdfGridRs {
    fn esdf_distance(&self, x: f32, y: f32, z: f32, out_dist: &mut f32) -> bool {
        if let Some(d) = self.inner.distance(Vec3A::new(x, y, z)) {
            *out_dist = d;
            true
        } else {
            false
        }
    }

    fn esdf_distance_and_gradient(
        &self,
        x: f32,
        y: f32,
        z: f32,
        out_dist: &mut f32,
        out_grad: &mut [f32; 3],
    ) -> bool {
        if let Some((d, g)) = self.inner.distance_and_gradient(Vec3A::new(x, y, z)) {
            *out_dist = d;
            out_grad[0] = g.x;
            out_grad[1] = g.y;
            out_grad[2] = g.z;
            true
        } else {
            false
        }
    }

    fn esdf_dims(&self) -> [usize; 3] {
        self.inner.dims()
    }
}

impl OcTreeStampedRs {
    #[allow(clippy::too_many_arguments)]
    fn insert_point_cloud_stamped(
        &mut self,
        xyz: &[f32],
        ox: f32,
        oy: f32,
        oz: f32,
        timestamp: u32,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        let (chunks, _) = xyz.as_chunks::<3>();
        let mut points = Vec::with_capacity(chunks.len());
        for &[x, y, z] in chunks {
            points.push(Vec3A::new(x, y, z));
        }
        self.inner.insert_point_cloud_stamped(
            &points,
            Vec3A::new(ox, oy, oz),
            timestamp,
            max_range,
            lazy_eval,
            discretize,
        );
    }

    fn degrade_outdated_nodes_at(&mut self, current_time: u32, time_thres: u32) -> usize {
        self.inner
            .degrade_outdated_nodes_at(current_time, time_thres)
    }

    fn degrade_outdated_nodes(&mut self, time_thres: u32) -> usize {
        self.inner.degrade_outdated_nodes(time_thres)
    }

    fn search_stamped(
        &self,
        x: f32,
        y: f32,
        z: f32,
        out_log_odds: &mut f32,
        out_timestamp: &mut u32,
    ) -> bool {
        if let Some(sv) = self.inner.search(Vec3A::new(x, y, z)) {
            *out_log_odds = sv.node.log_odds;
            *out_timestamp = sv.timestamp;
            true
        } else {
            false
        }
    }

    fn write_stamped_ot_file(&self, path: &str) -> Result<(), String> {
        self.inner.write_ot_file(path).map_err(|e| e.to_string())
    }

    fn stamped_size(&self) -> usize {
        self.inner.len()
    }

    fn last_update_time(&self) -> u32 {
        self.inner.get_last_update_time()
    }
}

impl ColorOcTreeRs {
    #[allow(clippy::too_many_arguments)]
    fn insert_colored_point_cloud(
        &mut self,
        xyz: &[f32],
        rgb: &[u8],
        ox: f32,
        oy: f32,
        oz: f32,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        let (p_chunks, _) = xyz.as_chunks::<3>();
        let (c_chunks, _) = rgb.as_chunks::<3>();
        let n = p_chunks.len().min(c_chunks.len());
        let mut points = Vec::with_capacity(n);
        let mut colors = Vec::with_capacity(n);
        for i in 0..n {
            let [x, y, z] = p_chunks[i];
            let [r, g, b] = c_chunks[i];
            points.push(Vec3A::new(x, y, z));
            colors.push(Color::new(r, g, b));
        }
        self.inner.insert_colored_point_cloud(
            &points,
            &colors,
            Vec3A::new(ox, oy, oz),
            max_range,
            lazy_eval,
            discretize,
        );
    }

    fn update_color_node(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        occupied: bool,
        lazy_eval: bool,
    ) -> bool {
        self.inner
            .update_node_coord(Vec3A::new(x, y, z), occupied, lazy_eval)
            .is_some()
    }

    fn set_node_color(&mut self, x: f32, y: f32, z: f32, r: u8, g: u8, b: u8) -> bool {
        self.inner
            .set_node_color_coord(Vec3A::new(x, y, z), r, g, b)
            .is_some()
    }

    fn average_node_color(&mut self, x: f32, y: f32, z: f32, r: u8, g: u8, b: u8) -> bool {
        self.inner
            .average_node_color_coord(Vec3A::new(x, y, z), r, g, b)
            .is_some()
    }

    fn integrate_node_color(&mut self, x: f32, y: f32, z: f32, r: u8, g: u8, b: u8) -> bool {
        self.inner
            .integrate_node_color_coord(Vec3A::new(x, y, z), r, g, b)
            .is_some()
    }

    fn search_color(
        &self,
        x: f32,
        y: f32,
        z: f32,
        out_log_odds: &mut f32,
        out_rgb: &mut [u8; 3],
    ) -> bool {
        if let Some(cv) = self.inner.search(Vec3A::new(x, y, z)) {
            *out_log_odds = cv.node.log_odds;
            out_rgb[0] = cv.color.r;
            out_rgb[1] = cv.color.g;
            out_rgb[2] = cv.color.b;
            true
        } else {
            false
        }
    }

    fn update_color_inner_occupancy(&mut self) {
        self.inner.update_inner_occupancy();
    }

    fn prune_color(&mut self) {
        self.inner.prune();
    }

    fn write_color_ot_file(&self, path: &str) -> Result<(), String> {
        self.inner.write_ot_file(path).map_err(|e| e.to_string())
    }

    fn write_color_bt_file(&mut self, path: &str) -> Result<(), String> {
        self.inner.write_bt_file(path).map_err(|e| e.to_string())
    }

    fn color_size(&self) -> usize {
        self.inner.len()
    }

    fn num_colored_nodes(&self) -> usize {
        self.inner.num_colored_nodes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cxx_bridge_api() {
        assert!(new_octree(0.0).is_err());
        assert!(new_octree(-0.1).is_err());
        assert!(new_octree(f64::NAN).is_err());
        assert!(new_color_octree(0.0).is_err());
        assert!(new_stamped_octree(f64::INFINITY).is_err());

        let mut tree = new_octree(0.1).unwrap();
        let pts = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        tree.insert_point_cloud(&pts, 0.0, 0.0, 0.0, -1.0, false, false);
        assert!(tree.size() > 0);
        assert!(tree.is_occupied(1.0, 0.0, 0.0));
        assert!(!tree.is_occupied(0.2, 0.0, 0.0));
        let mut lo = 0.0f32;
        assert!(tree.search(1.0, 0.0, 0.0, &mut lo));
        assert!(lo > 0.0);
    }

    #[test]
    fn test_cxx_color_octree_api() {
        let mut ctree = new_color_octree(0.1).unwrap();
        let pts = [0.55f32, 0.25, 0.15, 0.65, 0.25, 0.15];
        let rgb = [255u8, 0, 128, 0, 200, 50];
        ctree.insert_colored_point_cloud(&pts, &rgb, 0.0, 0.0, 0.0, -1.0, false, false);
        assert!(ctree.color_size() > 0);
        assert!(ctree.num_colored_nodes() >= 2);
        let mut lo = 0.0f32;
        let mut out_rgb = [0u8; 3];
        assert!(ctree.search_color(0.55, 0.25, 0.15, &mut lo, &mut out_rgb));
        assert!(lo > 0.0);
        assert_eq!(out_rgb, [255, 0, 128]);
    }
}
