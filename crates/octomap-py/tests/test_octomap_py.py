"""Comprehensive edge-case, parity, and thread-safety test suite for `octomap_rs` (PyO3 + NumPy).
Compatible with both `python -m unittest` and `pytest`.
"""

import concurrent.futures
import os
import tempfile
import unittest
import numpy as np
import octomap_rs


class TestOctoMapPyHardening(unittest.TestCase):
    def test_invalid_resolution_raises(self):
        for bad in (0.0, -0.05, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                octomap_rs.OcTree(bad)
            with self.assertRaises(ValueError):
                octomap_rs.ColorOcTree(bad)

    def test_empty_and_single_point_clouds(self):
        t = octomap_rs.OcTree(0.05)
        empty = np.zeros((0, 3), dtype=np.float32)
        t.insert_point_cloud(empty, (0.0, 0.0, 0.0), 10.0)
        self.assertEqual(len(t), 0)
        self.assertEqual(t.num_leaf_nodes(), 0)

        one = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        t.insert_point_cloud(one, (0.0, 0.0, 0.0), 10.0)
        self.assertGreater(len(t), 0)

        lo, known, occ = t.search_batch(one)
        self.assertEqual(known.tolist(), [True])
        self.assertEqual(occ.tolist(), [True])
        self.assertGreater(float(lo[0]), 0.0)

    def test_wrong_shapes_and_non_contiguous_views(self):
        t = octomap_rs.OcTree(0.05)
        with self.assertRaises(ValueError):
            t.insert_point_cloud(np.zeros((10, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            t.search_batch(np.zeros((10, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            t.cast_ray_batch((0.0, 0.0, 0.0), np.zeros((5, 2), dtype=np.float32))

        # Non-contiguous strided slice + Fortran-order array must match C-contiguous exactly
        rng = np.random.default_rng(42)
        base = rng.uniform(-3.0, 3.0, size=(1000, 6)).astype(np.float32)
        strided = base[::2, ::2]  # (500, 3), non-contiguous!
        self.assertFalse(strided.flags["C_CONTIGUOUS"])
        contig = np.ascontiguousarray(strided)
        fortran = np.asfortranarray(contig)
        self.assertFalse(fortran.flags["C_CONTIGUOUS"])

        t_c = octomap_rs.OcTree(0.05)
        t_s = octomap_rs.OcTree(0.05)
        t_f = octomap_rs.OcTree(0.05)
        t_c.insert_point_cloud(contig, (0.0, 0.0, 0.0), 5.0)
        t_s.insert_point_cloud(strided, (0.0, 0.0, 0.0), 5.0)
        t_f.insert_point_cloud(fortran, (0.0, 0.0, 0.0), 5.0)
        self.assertEqual(len(t_c), len(t_s))
        self.assertEqual(len(t_c), len(t_f))

        # Test all search_batch variants on both contiguous and non-contiguous inputs
        lo1, k1, o1 = t_c.search_batch(contig)
        lo2, k2, o2 = t_c.search_batch(strided)
        np.testing.assert_array_equal(k1, k2)
        np.testing.assert_array_equal(o1, o2)
        np.testing.assert_array_equal(lo1, lo2)

        lo_single = t_c.search_batch_log_odds(strided)
        out_buf = np.empty(strided.shape[0], dtype=np.float32)
        t_c.search_batch_into(strided, out_buf)
        np.testing.assert_array_equal(np.isnan(lo_single), ~k1)
        np.testing.assert_array_equal(lo_single[k1], lo1[k1])
        np.testing.assert_array_equal(np.isnan(out_buf), ~k1)
        np.testing.assert_array_equal(out_buf[k1], lo1[k1])

        # Wrong output length raises ValueError
        with self.assertRaises(ValueError):
            t_c.search_batch_into(contig, np.empty(3, dtype=np.float32))

    def test_nan_inf_and_out_of_bounds_resilience(self):
        t = octomap_rs.OcTree(0.05)
        pts = np.array(
            [
                [1.0, 0.0, 0.0],
                [float("nan"), 0.0, 0.0],
                [0.0, float("inf"), 0.0],
                [0.0, 0.0, float("-inf")],
                [1e7, -1e7, 1e7],
                [0.5, 0.5, 0.5],
            ],
            dtype=np.float32,
        )
        t.insert_point_cloud(pts, (0.0, 0.0, 0.0), 5.0, False, False)
        self.assertGreater(len(t), 0)

        t_disc = octomap_rs.OcTree(0.05)
        t_disc.insert_point_cloud(pts, (0.0, 0.0, 0.0), 5.0, False, True)
        self.assertGreater(len(t_disc), 0)

        # Search and cast_ray with NaNs/Infs never crash
        lo = t.search_batch_log_odds(pts)
        self.assertTrue(np.isnan(lo[1]))
        self.assertTrue(np.isnan(lo[2]))
        self.assertTrue(np.isnan(lo[3]))
        self.assertTrue(np.isnan(lo[4]))
        self.assertFalse(np.isnan(lo[0]))

        hits, mask = t.cast_ray_batch((0.0, 0.0, 0.0), pts, True, 10.0)
        self.assertEqual(hits.shape, (6, 3))
        self.assertFalse(bool(mask[1]))
        self.assertFalse(bool(mask[2]))
        self.assertFalse(bool(mask[3]))

        # BBX with NaN or inverted bounds returns empty
        c_nan, s_nan = t.get_occupied_voxels_bbx((float("nan"), 0.0, 0.0), (1.0, 1.0, 1.0))
        self.assertEqual(c_nan.shape, (0, 3))
        self.assertEqual(s_nan.shape, (0,))
        c_inv, _ = t.get_occupied_voxels_bbx((2.0, 2.0, 2.0), (1.0, 1.0, 1.0))
        self.assertEqual(c_inv.shape, (0, 3))

    def test_bbx_single_vs_batch_exact_parity_and_copy_isolation(self):
        t = octomap_rs.OcTree.read_bt("verification/golden-master/fixtures/geb079.bt")
        mins = np.array(
            [[-2.0 + i * 0.5, -2.0, 0.0] for i in range(16)], dtype=np.float32
        )
        maxs = mins + np.array([2.5, 2.5, 2.0], dtype=np.float32)

        counts = t.count_bbx_occupied_batch(mins, maxs)
        offsets, all_centers, all_sizes = t.get_occupied_voxels_bbx_batch(mins, maxs)
        self.assertEqual(len(counts), 16)
        self.assertEqual(len(offsets), 17)
        self.assertEqual(int(offsets[-1]), all_centers.shape[0])
        self.assertEqual(int(counts.sum()), all_centers.shape[0])

        for i in range(16):
            c_i, s_i = t.get_occupied_voxels_bbx(tuple(mins[i]), tuple(maxs[i]))
            self.assertEqual(c_i.shape[0], int(counts[i]))
            lo_idx, hi_idx = int(offsets[i]), int(offsets[i + 1])
            np.testing.assert_array_equal(c_i, all_centers[lo_idx:hi_idx])
            np.testing.assert_array_equal(s_i, all_sizes[lo_idx:hi_idx])

        # Copy isolation
        t2 = t.copy()
        orig_len = len(t)
        t2.clear()
        self.assertEqual(len(t2), 0)
        self.assertEqual(len(t), orig_len)

    def test_bt_ot_color_roundtrip_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as td:
            bt_path = os.path.join(td, "test.bt")
            ot_path = os.path.join(td, "test.ot")
            cot_path = os.path.join(td, "color.ot")
            bad_path = os.path.join(td, "bad.bt")

            pts = np.array([[1.0, 0.0, 0.2], [0.0, 1.2, 0.4], [-0.8, 0.5, 0.1]], dtype=np.float32)
            rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)

            t = octomap_rs.OcTree(0.05)
            t.insert_point_cloud(pts, (0.0, 0.0, 0.0), 5.0)
            t.write_ot(ot_path)
            t.write_bt(bt_path)
            t_ot = octomap_rs.OcTree.read_ot(ot_path)
            t_bt = octomap_rs.OcTree.read_bt(bt_path)
            self.assertEqual(len(t_ot), len(t))
            self.assertEqual(len(t_bt), len(t))

            ct = octomap_rs.ColorOcTree(0.05)
            ct.insert_colored_point_cloud(pts, rgb, (0.0, 0.0, 0.0), 5.0)
            ct.write_ot(cot_path)
            ct_loaded = octomap_rs.ColorOcTree.read_ot(cot_path)
            self.assertEqual(len(ct_loaded), len(ct))
            self.assertEqual(ct_loaded.num_colored_nodes(), ct.num_colored_nodes())

            # Corrupt OOM-DoS header must raise OSError cleanly
            with open(bad_path, "wb") as f:
                f.write(b"# Octomap OcTree binary file\nid OcTree\nsize 999999999999\nres 0.05\ndata\n\x00")
            with self.assertRaises(OSError):
                octomap_rs.OcTree.read_bt(bad_path)
            with self.assertRaises(OSError):
                octomap_rs.OcTree.read_ot(bad_path)
            with self.assertRaises(OSError):
                octomap_rs.ColorOcTree.read_ot(bad_path)

    def test_concurrent_python_readers_thread_safety(self):
        t = octomap_rs.OcTree.read_bt("verification/golden-master/fixtures/geb079.bt")
        dirs = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]] * 250,
            dtype=np.float32,
        )
        queries = np.random.default_rng(7).uniform(-5.0, 5.0, size=(2000, 3)).astype(np.float32)

        def worker(_):
            _, mask = t.cast_ray_batch((0.0, 0.0, 1.0), dirs, True, 20.0)
            lo = t.search_batch_log_odds(queries)
            c, _ = t.get_occupied_voxels_bbx((-2.0, -2.0, 0.0), (2.0, 2.0, 2.0))
            return int(mask.sum()), int(np.count_nonzero(~np.isnan(lo))), c.shape[0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(worker, range(16)))
        self.assertEqual(len(set(results)), 1, "concurrent reads must be 100% deterministic")

    def test_esdf_grid2d_change_detection_and_stamped(self):
        t = octomap_rs.OcTree.read_bt("verification/golden-master/fixtures/geb079.bt")

        # 1. Parallel 3D ESDF (unsigned + signed + gradients + numpy volume)
        esdf = t.compute_esdf_bbx((-2.0, -2.0, 0.0), (2.0, 2.0, 2.0), max_dist=3.0, signed=False)
        self.assertGreater(esdf.dims[0], 30)
        vol = esdf.to_numpy()
        self.assertEqual(vol.shape, (esdf.dims[2], esdf.dims[1], esdf.dims[0]))
        self.assertTrue(np.all(vol >= 0.0))

        qs = np.array([[0.0, 0.0, 1.0], [1.0, 0.5, 0.5], [100.0, 0.0, 0.0]], dtype=np.float32)
        d = esdf.query_batch(qs)
        gd, gg = esdf.query_gradient_batch(qs)
        self.assertTrue(np.isfinite(d[0]) and np.isnan(d[2]))
        self.assertEqual(gg.shape, (3, 3))
        self.assertTrue(np.isnan(gd[2]))

        esdf_s = t.compute_esdf_bbx((-2.0, -2.0, 0.0), (2.0, 2.0, 2.0), max_dist=3.0, signed=True)
        self.assertTrue(esdf_s.is_signed)
        svol = esdf_s.to_numpy()
        self.assertTrue(np.any(svol < 0.0) and np.any(svol > 0.0))

        # 2. 2D OccupancyGrid projection (auto & bounded)
        g2d, origin_xy, res = t.to_occupancy_grid_2d(0.1, 1.8)
        self.assertEqual(g2d.dtype, np.int8)
        self.assertAlmostEqual(res, t.resolution, places=6)
        self.assertGreater(int(np.count_nonzero(g2d == 100)), 100)
        self.assertGreater(int(np.count_nonzero(g2d == 0)), 100)
        self.assertEqual(len(origin_xy), 2)

        # 3. Change detection
        t = octomap_rs.OcTree(0.1)  # fresh map: every scanned voxel is new
        t.enable_change_detection(True)
        pts = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]], dtype=np.float32)
        t.insert_point_cloud(pts, (0.0, 0.0, 0.0), 5.0)
        self.assertGreater(t.num_changed_keys(), 0)
        c_pts, c_occ = t.changed_keys_coords()
        self.assertEqual(c_pts.shape[0], t.num_changed_keys())
        self.assertEqual(c_occ.shape[0], t.num_changed_keys())
        t.reset_change_detection()
        self.assertEqual(t.num_changed_keys(), 0)
        t.insert_point_cloud(pts, (0.0, 0.0, 0.0), 5.0)  # same scan again: nothing changes
        self.assertEqual(t.num_changed_keys(), 0)

        # 4. OcTreeStamped + temporal decay + .ot roundtrip
        st = octomap_rs.OcTreeStamped(0.05)
        st.insert_point_cloud_stamped(pts, timestamp=100, origin=(0.0, 0.0, 0.0), max_range=5.0)
        self.assertEqual(st.last_update_time, 100)
        self.assertGreater(st.num_stamped_nodes(), 0)
        degraded = st.degrade_outdated_nodes_at(current_time=200, time_thres=30)
        self.assertGreater(degraded, 0)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "stamped.ot")
            st.write_ot(p)
            st2 = octomap_rs.OcTreeStamped.read_ot(p)
            self.assertEqual(len(st2), len(st))

    def test_upstream_parity_params_bbx_delete_rays_unknown_normals(self):
        self.assertGreaterEqual(octomap_rs.current_num_threads(), 1)
        t = octomap_rs.OcTree(0.1)
        t.prob_hit = 0.8
        t.prob_miss = 0.3
        t.occupancy_thres = 0.55
        t.clamping_thres_min = 0.1
        t.clamping_thres_max = 0.95
        self.assertAlmostEqual(t.prob_hit, 0.8, places=4)
        self.assertAlmostEqual(t.prob_miss, 0.3, places=4)
        self.assertAlmostEqual(t.occupancy_thres, 0.55, places=4)
        self.assertAlmostEqual(t.clamping_thres_min, 0.1, places=4)
        self.assertAlmostEqual(t.clamping_thres_max, 0.95, places=4)

        for ix in range(3):
            for iy in range(3):
                x = ix * 0.1 + 0.05
                y = iy * 0.1 + 0.05
                t.update_node(x, y, 0.05, True)
                t.update_node(x, y, 0.15, False)

        norms = t.get_normals((0.15, 0.15, 0.05), unknown_status=True)
        self.assertEqual(norms.shape, (1, 3))
        self.assertGreater(float(norms[0, 2]), 0.99)

        ray = t.compute_ray((0.05, 0.05, 0.05), (0.55, 0.05, 0.05))
        self.assertIsNotNone(ray)
        self.assertEqual(ray.shape, (5, 3))

        unk = t.get_unknown_leaf_centers((0.05, 0.05, 0.25), (0.25, 0.25, 0.25))
        self.assertEqual(unk.shape, (9, 3))

        bounds = t.get_metric_bounds()
        self.assertIsNotNone(bounds)

        self.assertTrue(t.update_node_log_odds(0.55, 0.55, 0.55, 2.0))
        self.assertTrue(t.is_occupied(0.55, 0.55, 0.55))
        self.assertTrue(t.delete_node(0.55, 0.55, 0.55))
        self.assertIsNone(t.search(0.55, 0.55, 0.55))

        self.assertTrue(t.set_node_value(0.65, 0.65, 0.65, 0.5))
        t.to_max_likelihood()

        self.assertTrue(t.set_bbx_bounds((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)))
        self.assertTrue(t.bbx_set())
        self.assertTrue(t.in_bbx(0.2, 0.2, 0.2))
        self.assertFalse(t.in_bbx(0.9, 0.2, 0.2))
        pt_out = np.array([[0.95, 0.15, 0.15]], dtype=np.float32)
        t.insert_point_cloud(pt_out, (0.15, 0.15, 0.15))
        self.assertIsNone(t.search(0.95, 0.15, 0.15))
        t.use_bbx_limit(False)
        t.insert_point_cloud_rays(pt_out, (0.15, 0.15, 0.15))
        self.assertIsNotNone(t.search(0.95, 0.15, 0.15))


if __name__ == "__main__":
    unittest.main()
