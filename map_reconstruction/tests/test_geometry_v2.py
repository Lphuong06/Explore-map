"""Behavior checks for observation-aware geometry without GPU or a full map."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ma_slam.geometry_v2 import GeometrySettings, geometry_score, VoxelObservationDatabaseV2
from ma_slam.voxel_reobserve import VoxelObservationDatabase
from ma_slam.observation import create_observation_database


class GeometryFormulaTests(unittest.TestCase):
    def test_confidence_and_consistency_proxy_scores(self):
        result = geometry_score(2, [1, 1], confidence=[0.2, 0.6, 0.9], consistency=0.4)
        self.assertAlmostEqual(result["U"], 0.4)
        self.assertAlmostEqual(result["C"], 0.4)
        with self.assertRaises(ValueError):
            geometry_score(2, [1, 1], confidence=[1.2])
        with self.assertRaises(ValueError):
            geometry_score(2, [1, 1], confidence=[0.8], covariance=np.eye(3))

    def test_q_u_c_m_and_full_score(self):
        settings = GeometrySettings(n0=2.0, tau_u=2.0, eta=0.5)
        # tr(P)=1, squared normalized residuals are 1 and 4.
        result = geometry_score(
            2.0, [2, 2, 0, 0], covariance=np.diag([0.25, 0.25, 0.5]),
            residuals=[1.0, 2.0], residual_variances=[1.0, 1.0], settings=settings,
        )
        q = math.exp(-1.0)
        u = 0.5
        c = np.median(np.minimum(1.0, np.array([1.0, 4.0]) / 3.841458820694124))
        # H([.5,.5,0,0])/log(4)=.5; occupied bins fraction=.5.
        m = 0.5
        for key, expected in {"Q": q, "U": u, "C": c, "M": m}.items():
            self.assertAlmostEqual(result[key], expected, places=6, msg=key)
        expected = (q + u + c + m) / 4
        for key in ("score", "lower", "upper"):
            self.assertAlmostEqual(result[key], expected, places=6, msg=key)

    def test_clipping_consistency_and_uncertainty(self):
        result = geometry_score(100, [1, 1], covariance=np.eye(3)*100,
                                residuals=[100.0], residual_variances=[1.0])
        self.assertEqual(result["U"], 1.0)
        self.assertEqual(result["C"], 1.0)
        self.assertEqual(result["M"], 0.0)
        self.assertTrue(all(0 <= result[k] <= 1 for k in ("Q", "U", "C", "M", "score")))

    def test_unknown_components_are_bounds_not_zero_or_renormalized(self):
        result = geometry_score(2, [1, 0, 0, 0])
        self.assertIsNone(result["U"])
        self.assertIsNone(result["C"])
        self.assertIsNone(result["score"])
        expected_m = 1 - (0.5 * 0 + 0.5 * 0.25)
        self.assertAlmostEqual(result["M"], expected_m)
        self.assertAlmostEqual(result["lower"], (math.exp(-2 / 5) + expected_m) / 4)
        self.assertAlmostEqual(result["upper"] - result["lower"], 0.5)

    def test_zero_support_gives_q_one_and_unknown_view_diversity(self):
        result = geometry_score(0, [0, 0, 0, 0])
        self.assertEqual(result["Q"], 1.0)
        self.assertIsNone(result["M"])
        self.assertIsNone(result["U"])
        self.assertIsNone(result["C"])
        self.assertIsNone(result["score"])

    def test_direction_diversity_reduces_view_risk(self):
        one = geometry_score(4, [4, 0, 0, 0])
        spread = geometry_score(4, [1, 1, 1, 1])
        self.assertGreater(one["M"], spread["M"])
        self.assertAlmostEqual(spread["M"], 0.0)


class GeometryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.graph = SimpleNamespace(poses={})
        self.graph.get_pose = lambda key: self.graph.poses[key]
        self.processor = SimpleNamespace(observation_paths={})
        self.base = VoxelObservationDatabase(self.root / "base")
        self.v2 = VoxelObservationDatabaseV2(self.root / "v2")

    def tearDown(self):
        self.base.close()
        self.v2.close()
        self.tmp.cleanup()

    def make_submap(self, fid, *, probabilities=None, pose=None, base=None, target=None):
        probabilities = np.array([.99, .005, .005]) if probabilities is None else np.asarray(probabilities)
        target = np.array([.02, .02, 1.02]) if target is None else np.asarray(target)
        pose = np.eye(4) if pose is None else pose.copy()
        self.graph.poses[fid] = pose.copy()
        path = str(self.root / f"frame_{fid:05d}.png")
        source = self.root / f"sem_{fid}.npz"
        np.savez(source, pixel_indices=np.arange(64),
                 probabilities=np.tile(probabilities, (64, 1)), class_ids=np.ones((8, 8), np.uint16))
        self.processor.observation_paths[path] = source
        return SimpleNamespace(base_id=fid*10 if base is None else base, image_paths=[path],
            frame_ids=[fid], points=np.tile(target, (1, 8, 8, 1)), conf=np.ones((1, 8, 8)),
            conf_threshold=.5, colors=np.zeros((1, 8, 8, 3), np.uint8),
            poses_local=pose[None], mask=None, key=lambda i: fid)

    def test_semantic_decisions_identical_and_one_count_per_frame(self):
        for fid, probs in enumerate(([.99,.005,.005], [.005,.99,.005], [.99,.005,.005])):
            sm = self.make_submap(fid, probabilities=probs)
            original = self.base.add_submap(sm, self.graph, self.processor)[0]
            new = self.v2.add_submap(sm, self.graph, self.processor)[0]
            self.assertEqual(new["semantic_decision"], original["semantic_decision"])
            self.assertEqual(new["region_decisions"][0]["semantic_evidence"], original["region_decisions"][0]["semantic_evidence"])
            # 64 pixels in the same world voxel do not become 64 observations.
            q = new["geometry_v2"]["components"]["Q"]
            self.assertAlmostEqual(q, math.exp(-(fid + 1) / 5.0), places=6)
        # Repeated overlapping submap with same frame is ignored.
        same = self.make_submap(2, base=900)
        self.assertEqual(self.v2.add_submap(same, self.graph, self.processor), [])
        self.assertEqual(len(next(iter(self.v2.voxels.values()))["frames"]), 3)

    def test_confidence_proxy_uses_raw_and_preserves_semantic_decisions(self):
        db = VoxelObservationDatabaseV2(self.root / "confidence", geometry_config={"use_confidence_u": True})
        try:
            scores = []
            for fid, value in [(10, 1.0), (11, 3.0)]:
                sm = self.make_submap(fid)
                sm.conf[:] = value
                original = self.base.add_submap(sm, self.graph, self.processor)[0]
                result = db.add_submap(sm, self.graph, self.processor)[0]
                self.assertEqual(result["semantic_decision"], original["semantic_decision"])
                scores.append(result["geometry_v2"]["components"]["U"])
                with np.load(db.root / result["geometry_v2"]["artifact"]) as data:
                    np.testing.assert_array_equal(data["confidence_raw"], np.full(64, value))
                    np.testing.assert_array_equal(data["confidence_pixel_indices"], np.arange(64))
                    self.assertEqual(data["confidence_threshold"], 0.5)
            self.assertAlmostEqual(scores[0], 1 / 3)
            self.assertAlmostEqual(scores[1], 1 / 7)
            self.assertGreater(scores[0], scores[1])
        finally:
            db.close()

    def test_pose_refresh_moves_evidence_and_resume_preserves_it(self):
        self.v2.add_submap(self.make_submap(0), self.graph, self.processor)
        old = next(iter(self.v2.voxels))
        self.graph.poses[0][0, 3] = 1.0
        self.v2.refresh_poses(self.graph)
        self.assertNotIn(old, self.v2.voxels)
        new = next(iter(self.v2.voxels))
        self.assertEqual(new[0], old[0] + 10)
        self.assertEqual(len(self.v2.voxels[new]["frames"]), 1)
        self.v2.close()
        self.v2 = VoxelObservationDatabaseV2(self.root / "v2", resume=True)
        self.assertEqual(set(self.v2.voxels), {new})
        self.assertEqual(len(self.v2.voxels[new]["frames"]), 1)
        with self.assertRaises(ValueError):
            VoxelObservationDatabaseV2(self.root / "v2", geometry_config={"n0": 10.0}, resume=True)

    def test_combined_decision_is_tristate_and_preserves_semantic_result(self):
        # Two identical semantic observations give the v1 semantic decision False.
        # With missing U/C, change only the threshold to exercise all three outcomes.
        for threshold, expected_geometry, expected_final in [
            (.35, True, True), (.6, None, None), (.95, False, False)
        ]:
            with self.subTest(threshold=threshold):
                db = VoxelObservationDatabaseV2(self.root / f"tri_{threshold}",
                                                geometry_config={"threshold": threshold})
                try:
                    first = db.add_submap(self.make_submap(100), self.graph, self.processor)[0]
                    # Semantic insufficiency must win even if geometry is False or unknown.
                    self.assertIs(first["semantic_decision"]["need_more_observation"], True)
                    self.assertIs(first["need_more_observation"], True)
                    row = db.add_submap(self.make_submap(101), self.graph, self.processor)[0]
                    self.assertIs(row["semantic_decision"]["need_more_observation"], False)
                    self.assertIs(row["geometry_decision"]["need_more_observation"], expected_geometry)
                    self.assertIs(row["need_more_observation"], expected_final)
                    self.assertIsNone(row["geometry_v2"]["components"]["U"])
                    self.assertIsNone(row["geometry_v2"]["components"]["C"])
                    self.assertIsNone(row["geometry_decision"]["score"])
                finally:
                    db.close()

    def test_interval_threshold_boundaries(self):
        q = float(np.exp(-1.0 / 5.0))
        cases = [
            # Lower bound equal to threshold is definitely high.
            ({"weight_q": 1.0, "weight_u": 0.0, "weight_c": 0.0, "weight_m": 0.0,
              "threshold": q}, True),
            # Upper bound equal to threshold is still possible high, hence unknown.
            ({"weight_q": 0.5, "weight_u": 0.5, "weight_c": 0.0, "weight_m": 0.0,
              "threshold": 0.5 * q + 0.5}, None),
            ({"weight_q": 0.5, "weight_u": 0.5, "weight_c": 0.0, "weight_m": 0.0,
              "threshold": 0.5 * q + 0.500001}, False),
        ]
        for idx, (config, expected) in enumerate(cases):
            with self.subTest(expected=expected):
                db = VoxelObservationDatabaseV2(self.root / f"boundary_{idx}", geometry_config=config)
                try:
                    row = db.add_submap(self.make_submap(300), self.graph, self.processor)[0]
                    self.assertIs(row["geometry_decision"]["need_more_observation"], expected)
                finally:
                    db.close()

    def test_pose_change_rebins_existing_view_and_next_score_uses_it(self):
        target = np.array([0.02, 0.02, 1.02])
        self.v2.add_submap(self.make_submap(400, target=target), self.graph, self.processor)
        self.v2.add_submap(self.make_submap(401, target=target), self.graph, self.processor)
        self.assertEqual(len(self.v2.directions), 1)
        # Rotate camera pose about the same point so the world voxel stays fixed.
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pose[:3, 3] = target - pose[:3, :3] @ target
        self.graph.poses[401] = pose
        self.v2.refresh_poses(self.graph)
        self.assertEqual(len(self.v2.voxels), 1)
        self.assertEqual(len(self.v2.directions), 2)
        row = self.v2.add_submap(self.make_submap(402, target=target), self.graph, self.processor)[0]
        key = next(iter(self.v2.voxels))
        counts = [len(self.v2.directions[(*key, b)]["frames"])
                  if (*key, b) in self.v2.directions else 0
                  for b in range(int(self.v2.cfg["direction_bins"]))]
        self.assertAlmostEqual(row["geometry_v2"]["components"]["M"],
                               geometry_score(3, counts)["M"])
        self.assertAlmostEqual(row["geometry_v2"]["components"]["Q"], math.exp(-3/5))

    def test_no_observed_geometry_is_unknown_not_zero(self):
        sm = self.make_submap(200)
        source = self.processor.observation_paths[sm.image_paths[0]]
        np.savez(source, pixel_indices=np.arange(64),
                 probabilities=np.tile([.99, .005, .005], (64, 1)),
                 class_ids=np.zeros((8, 8), np.uint16))
        row = self.v2.add_submap(sm, self.graph, self.processor)[0]
        self.assertIsNone(row["geometry_decision"]["need_more_observation"])
        self.assertIsNone(row["geometry_decision"]["score"])
        self.assertEqual(row["geometry_v2"]["observed_voxels"], 0)

    def test_one_high_risk_voxel_cannot_be_hidden_by_many_lower_voxels(self):
        # Eight repeatedly observed voxels share their frame with one new voxel.
        # Mean lower bound falls below threshold, while the new voxel is high risk.
        for fid in range(10):
            sm = self.make_submap(500 + fid)
            xs = .02 + .1 * (np.arange(64) % 8)
            if fid == 9:
                xs[-1] = .92
            sm.points[0, :, :, 0] = xs.reshape(8, 8)
            row = self.v2.add_submap(sm, self.graph, self.processor)[0]
        geom = row["geometry_decision"]
        info = row["geometry_v2"]
        self.assertEqual(info["observed_voxels"], 9)
        self.assertIs(geom["need_more_observation"], True)
        artifact = self.v2.root / info["artifact"]
        self.assertTrue(artifact.is_file())
        with np.load(artifact, allow_pickle=False) as data:
            indices = data["voxel_indices"]
            valid = data["component_valid"]
            components = data["component_values"]
            lower = data["lower"]
            upper = data["upper"]
            decisions = data["decision"]
            self.assertEqual(indices.shape, (9, 3))
            self.assertEqual(components.shape, (9, 4))
            self.assertEqual(valid.shape, (9, 4))
            self.assertTrue(valid[:, [0, 3]].all())
            self.assertFalse(valid[:, [1, 2]].any())
            self.assertFalse(data["score_valid"].any())
            self.assertEqual(sum(decisions == 1), 1)
            self.assertEqual(sum(decisions == -1), 8)
            self.assertLess(float(lower.mean()), geom["threshold"])
            self.assertAlmostEqual(geom["lower"], float(lower.max()))
            self.assertAlmostEqual(geom["upper"], float(upper.max()))
        self.assertEqual(info["decision_counts"], {"true": 1, "false": 0, "unknown": 8})
        self.assertEqual(row["region_decisions"][0]["geometry_v2"]["artifact"], info["artifact"])

    def test_artifact_failure_keeps_existing_evidence_safe_on_retry(self):
        sm = self.make_submap(600)
        with patch("ma_slam.geometry_v2.os.replace", side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(OSError, "disk failure"):
                self.v2.add_submap(sm, self.graph, self.processor)
        output = self.v2.root / "geometry_voxels"
        self.assertEqual(list(output.glob("*")) if output.exists() else [], [])
        row = self.v2.add_submap(sm, self.graph, self.processor)[0]
        state = next(iter(self.v2.voxels.values()))
        self.assertEqual(len(state["frames"]), 1)
        self.assertLessEqual(state["mass"], 1.0)
        self.assertTrue((self.v2.root / row["geometry_v2"]["artifact"]).is_file())
        self.assertEqual(self.v2.db.execute("SELECT COUNT(*) FROM frames").fetchone()[0], 1)

    def test_factory_default_routes_to_v2(self):
        db = create_observation_database(self.root / "factory", {})
        try:
            self.assertIsInstance(db, VoxelObservationDatabaseV2)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
