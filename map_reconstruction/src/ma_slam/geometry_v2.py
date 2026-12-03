"""Observation-aware geometry priority, independent of semantic scoring.

Q uses distinct frames as a count proxy and M uses recorded viewing directions.
Optional uncalibrated U and C proxies use MAV confidence and previous frames.
Missing contributions are represented by an interval, never by zero.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ma_slam.voxel_reobserve import VoxelObservationDatabase


POLICY = "semantic_world_voxel_geometry_v2"
CHI2_1_95 = 3.841458820694124


@dataclass(frozen=True)
class GeometrySettings:
    weight_q: float = 0.25
    weight_u: float = 0.25
    weight_c: float = 0.25
    weight_m: float = 0.25
    n0: float = 5.0
    tau_u: float = 1.0
    eta: float = 0.5
    threshold: float = 0.35

    def __post_init__(self):
        values = asdict(self)
        if any(not np.isscalar(v) or isinstance(v, (str, bytes, bool)) or not np.isfinite(v) for v in values.values()):
            raise ValueError("Geometry settings must be finite numbers")
        weights = [self.weight_q, self.weight_u, self.weight_c, self.weight_m]
        if any(w < 0 for w in weights) or not np.isclose(sum(weights), 1.0, atol=1e-9, rtol=0):
            raise ValueError("Geometry weights must be nonnegative and sum to 1")
        if self.n0 <= 0 or self.tau_u <= 0:
            raise ValueError("n0 and tau_u must be positive")
        if not 0 <= self.eta <= 1 or not 0 <= self.threshold <= 1:
            raise ValueError("eta and threshold must be between 0 and 1")


def geometry_score(observation_count, direction_counts, *, covariance=None,
                   confidence=None, consistency=None,
                   residuals=None, residual_variances=None, settings=None):
    """Score one observed region; missing components remain None.

    Counts are a proxy for effective observations, not a model of statistical
    independence. Residuals must be pre-update point-to-plane residuals with
    their corresponding predicted variances; no residual is inferred here.
    """
    cfg = settings or GeometrySettings()
    if not isinstance(cfg, GeometrySettings):
        raise TypeError("settings must be GeometrySettings")
    q = None
    if observation_count is not None:
        if not np.isscalar(observation_count) or not np.isfinite(observation_count) or observation_count < 0:
            raise ValueError("observation_count must be finite and nonnegative")
        q = float(np.exp(-observation_count / cfg.n0))

    u = None
    if confidence is not None and covariance is not None:
        raise ValueError("Provide covariance or normalized confidence, not both")
    if covariance is not None:
        p = np.asarray(covariance, dtype=np.float64)
        if (p.shape != (3, 3) or not np.isfinite(p).all()
                or not np.allclose(p, p.T, atol=1e-10, rtol=0)
                or np.linalg.eigvalsh(p).min() < -1e-10):
            raise ValueError("covariance must be a finite symmetric PSD 3x3 matrix")
        u = float(np.clip(np.sqrt(max(0.0, np.trace(p))) / cfg.tau_u, 0, 1))
    elif confidence is not None:
        conf = np.asarray(confidence, dtype=np.float64)
        if (conf.ndim != 1 or not len(conf) or not np.isfinite(conf).all()
                or np.any(conf < 0) or np.any(conf > 1)):
            raise ValueError("confidence must be a nonempty 1D array in [0, 1]")
        u = float(1.0 - np.median(conf))

    c = None
    if consistency is not None and (residuals is not None or residual_variances is not None):
        raise ValueError("Provide a consistency proxy or normalized residuals, not both")
    if consistency is not None:
        if not np.isscalar(consistency) or not np.isfinite(consistency) or not 0 <= consistency <= 1:
            raise ValueError("consistency must be between zero and one")
        c = float(consistency)
    if (residuals is None) != (residual_variances is None):
        raise ValueError("residuals and residual_variances must be provided together")
    if residuals is not None:
        nu = np.asarray(residuals, dtype=np.float64)
        variances = np.asarray(residual_variances, dtype=np.float64)
        if (nu.ndim != 1 or nu.shape != variances.shape or not len(nu)
                or not np.isfinite(nu).all() or not np.isfinite(variances).all()
                or np.any(variances <= 0)):
            raise ValueError("residuals require matching finite 1D arrays and positive variances")
        c = float(np.median(np.minimum(1.0, (nu / np.sqrt(variances)) ** 2 / CHI2_1_95)))

    m = None
    if direction_counts is not None:
        counts = np.asarray(direction_counts, dtype=np.float64)
        if counts.ndim != 1 or len(counts) < 2 or not np.isfinite(counts).all() or np.any(counts < 0):
            raise ValueError("direction_counts must be a nonnegative finite 1D histogram with at least two bins")
        if counts.sum() > 0:
            observed = counts[counts > 0]
            probabilities = observed / counts.sum()
            diversity = -float(np.sum(probabilities * np.log(probabilities))) / np.log(len(counts))
            coverage = len(observed) / len(counts)
            m = float(np.clip(1 - (cfg.eta * diversity + (1 - cfg.eta) * coverage), 0, 1))

    components = dict(Q=q, U=u, C=c, M=m)
    weights = dict(Q=cfg.weight_q, U=cfg.weight_u, C=cfg.weight_c, M=cfg.weight_m)
    lower = sum(weights[k] * v for k, v in components.items() if v is not None)
    upper = min(1.0, lower + sum(weights[k] for k, v in components.items() if v is None))
    score = float(lower) if all(v is not None or weights[k] == 0 for k, v in components.items()) else None
    return {**components, "lower": float(lower), "upper": float(upper), "score": score}


class VoxelObservationDatabaseV2(VoxelObservationDatabase):
    """Reuse v1 semantic evidence and replace only the geometry decision."""

    def __init__(self, root, config=None, *, geometry_config=None, resume=False, frame_selection="all"):
        options = dict(geometry_config or {})
        self.use_confidence_u = options.pop("use_confidence_u", False)
        self.use_history_c = options.pop("use_history_c", False)
        if not isinstance(self.use_confidence_u, bool) or not isinstance(self.use_history_c, bool):
            raise ValueError("Geometry proxy options must be booleans")
        self.geometry_settings = GeometrySettings(**options)
        if (config or {}).get("direction_bins", 12) < 2:
            raise ValueError("Geometry v2 requires at least two direction bins")
        metadata = {"policy": POLICY, "settings": asdict(self.geometry_settings)}
        if self.use_confidence_u or self.use_history_c:
            metadata["proxies"] = dict(confidence_u=self.use_confidence_u, history_c=self.use_history_c)
        path = Path(root) / "geometry_v2_config.json"
        if resume and (not path.exists() or json.loads(path.read_text()) != metadata):
            raise ValueError("Cannot resume with different geometry v2 policy/configuration")
        super().__init__(root, config=config, resume=resume, frame_selection=frame_selection)
        path.write_text(json.dumps(metadata, indent=2))

    def add_submap(self, sm, graph, semantic_processor):
        # The base pipeline selects/filters samples and remains responsible for
        # semantic evidence. Keep the un-clipped confidence only for this call.
        self._confidence_sources = {
            str(Path(path).resolve()): (sm.conf[i], float(sm.conf_threshold))
            for i, path in enumerate(sm.image_paths)
        } if self.use_confidence_u else {}
        try:
            return super().add_submap(sm, graph, semantic_processor)
        finally:
            self._confidence_sources = {}

    def _confidence_by_voxel(self, record):
        source = getattr(self, "_confidence_sources", {}).get(record["frame"])
        if source is None:
            return {}
        raw, threshold = source
        if not np.isfinite(threshold) or threshold <= 0:
            return {}
        raw = np.asarray(raw).reshape(-1)[record["pixel_indices"]].astype(np.float64)
        keys, _, _ = self._assign(record, record["pose"])
        if not len(raw):
            return {}
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse, minlength=len(unique))
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        result = {}
        for key, start, count in zip(unique, starts, counts):
            values = raw[order[start:start + count]]
            values = values[np.isfinite(values) & (values >= 0)]
            if len(values):
                result[tuple(map(int, key))] = values / (values + threshold)
        return result

    def _write_geometry_voxels(self, record, scored):
        """Atomically store every scored voxel; validity masks identify missing values."""
        frame = record["frame"]
        folder = self.root / "geometry_voxels"
        folder.mkdir(exist_ok=True)
        name = hashlib.sha256(str(frame).encode("utf-8")).hexdigest() + ".npz"
        dest = folder / name
        components = ("Q", "U", "C", "M")
        values = np.asarray([[s[k] if s[k] is not None else 0.0 for k in components]
                             for s in scored], dtype=np.float64).reshape(-1, 4)
        valid = np.asarray([[s[k] is not None for k in components]
                            for s in scored], dtype=bool).reshape(-1, 4)
        decision = np.asarray([1 if s["lower"] >= self.geometry_settings.threshold
                               else 0 if s["upper"] < self.geometry_settings.threshold
                               else -1 for s in scored], dtype=np.int8)
        confidence_data = {}
        source = getattr(self, "_confidence_sources", {}).get(frame)
        if self.use_confidence_u and source is not None:
            raw, threshold = source
            confidence_data = dict(
                confidence_raw=np.asarray(raw).reshape(-1)[record["pixel_indices"]],
                confidence_pixel_indices=record["pixel_indices"],
                confidence_threshold=np.asarray(threshold),
            )
        fd, temporary = tempfile.mkstemp(prefix=".geometry_", suffix=".tmp", dir=folder)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(
                    stream,
                    voxel_indices=np.asarray([s["voxel"] for s in scored], dtype=np.int64).reshape(-1, 3),
                    component_values=values, component_valid=valid,
                    pose_at_decision=np.asarray(record["pose"], dtype=np.float64),
                    lower=np.asarray([s["lower"] for s in scored], dtype=np.float64),
                    upper=np.asarray([s["upper"] for s in scored], dtype=np.float64),
                    score_values=np.asarray([s["score"] if s["score"] is not None else 0.0 for s in scored], dtype=np.float64),
                    score_valid=np.asarray([s["score"] is not None for s in scored], dtype=bool),
                    decision=decision,
                    **confidence_data,
                )
            os.replace(temporary, dest)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return str(dest.relative_to(self.root)), decision

    def _decide(self, record, states):
        decision = super()._decide(record, states)
        cfg = self.geometry_settings
        bin_count = int(self.cfg["direction_bins"])
        confidences = self._confidence_by_voxel(record) if self.use_confidence_u else {}
        if self.use_history_c:
            from ma_slam.historical_consistency import historical_consistency
            consistency = historical_consistency(record, self.records, self.cfg["voxel_size"])
        else:
            consistency = {}
        scored = []
        for state in states:
            key = tuple(state["voxel"])
            counts = [len(self.directions[(*key, b)]["frames"])
                      if (*key, b) in self.directions else 0 for b in range(bin_count)]
            score = geometry_score(len(self.voxels[key]["frames"]), counts,
                                   confidence=confidences.get(key),
                                   consistency=consistency.get(key), settings=cfg)
            scored.append({"voxel": list(key), **score})

        try:
            artifact, voxel_decisions = self._write_geometry_voxels(record, scored)
        except Exception:
            # _observe applies this frame before _decide; restore it for a safe retry.
            self._apply(record, -1)
            raise
        if scored:
            lower = float(max(s["lower"] for s in scored))
            upper = float(max(s["upper"] for s in scored))
            complete = all(s["score"] is not None for s in scored)
            score = float(max(s["score"] for s in scored)) if complete else None
            geom = True if lower >= cfg.threshold else False if upper < cfg.threshold else None
            reason = "geometry_priority_high" if geom is True else "geometry_priority_low" if geom is False else "geometry_priority_indeterminate"
        else:
            lower = upper = score = None
            geom, reason = None, "no_observed_geometry_voxels"

        components = {}
        for key in ("Q", "U", "C", "M"):
            values = [s[key] for s in scored if s[key] is not None]
            components[key] = float(np.mean(values)) if values else None
        info = dict(
            components=components,
            observed_voxels=len(scored),
            artifact=artifact,
            artifact_component_order=["Q", "U", "C", "M"],
            artifact_missing_values="use component_valid and score_valid masks",
            decision_counts=dict(true=int(np.sum(voxel_decisions == 1)),
                                 false=int(np.sum(voxel_decisions == 0)),
                                 unknown=int(np.sum(voxel_decisions == -1))),
            diagnostic_voxels=sorted(scored, key=lambda s: s["lower"], reverse=True)[:int(self.cfg["diagnostic_samples"])],
            settings=asdict(cfg),
            assumptions=dict(
                calibrated=False,
                q="distinct_frame_count_proxy_not_independent_effective_count",
                m="historical_direction_histogram_without_candidate_occlusion",
                u=("relative_confidence_proxy_raw_over_raw_plus_threshold_after_semantic_and_confidence_filter"
                   if self.use_confidence_u else "unavailable_no_position_covariance"),
                c=("prior_frame_point_to_plane_proxy_not_variance_calibrated"
                   if self.use_history_c else "unavailable_no_frozen_map_point_to_plane_residual_and_variance"),
                scope="currently_observed_voxels_only",
                aggregation="max_voxel_priority_bounds",
            ),
        )
        geometry_decision = dict(need_more_observation=geom, reasons=[reason],
                                 score=score, lower=lower, upper=upper, threshold=cfg.threshold)
        sem = decision["semantic_decision"]["need_more_observation"]
        if sem is True or geom is True:
            final = True
            reasons = (decision["semantic_decision"]["reasons"] if sem is True else []) + ([reason] if geom is True else [])
        elif sem is None or geom is None:
            final = None
            reasons = (decision["semantic_decision"]["reasons"] if sem is None else []) + ([reason] if geom is None else [])
        else:
            final = False
            reasons = ["semantic_and_geometry_supported"]
        region = decision["region_decisions"][0]
        for result in (decision, region):
            result.update(need_more_observation=final, reasons=reasons,
                          geometry_decision=geometry_decision, geometry_v2=info)
        decision.update(policy=POLICY, status="observe_more" if final is True else "sufficient" if final is False else "unknown")
        return decision
