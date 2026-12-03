# Geometry re-observation v2

Version 2 reuses the existing MAV mapping and world-voxel semantic evidence code. It replaces the geometry re-observation decision for the `world_voxel` association. The original project is in `../mav-combined`; v2 is an independent copy.

## What is reused

The original semantic code and its thresholds are unchanged. In particular, semantic comparisons still use the original frame-level geometry confidence as a reliability gate. The field `geometry_confidence` therefore describes that existing gate, not the new geometry score. The overall decision remains a three-state OR of the semantic and geometry decisions.

`legacy_region` keeps its original backend. Geometry v2 applies to the default `world_voxel` association only.

## Score and available evidence

For each currently observed voxel, the intended score is

`S = weight_q * Q + weight_u * U + weight_c * C + weight_m * M`.

A larger value indicates a higher need for observation. The weights sum to one.

| Component | Implementation and data status |
| --- | --- |
| Q | `exp(-n / n0)`, where `n` is the number of distinct frames associated with the voxel. This is a proxy for effective independent observation count. It is not a sensor-weighted independence model. |
| U | `clip(sqrt(trace(P)) / tau_u, 0, 1)` when a valid 3-by-3 position covariance `P` is supplied to the scorer. The current live backend has no such covariance, so U is unknown. |
| C | Median of `min(1, residual**2 / (variance * 3.841458820694124))`, with point-to-plane residuals and predicted variances. The current backend lacks frozen-map residuals, normals and calibrated variances, so C is unknown. |
| M | `1 - (eta * H(p)/log(B) + (1-eta) * K/B)` from the observed direction histogram. This is the historical-coverage version, without candidate-view occlusion. |

By default the live pipeline supplies only Q and M. Two optional proxy inputs can be enabled for an experiment with `{"geometry_v2":{"use_confidence_u":true,"use_history_c":true}}` in the reobserve configuration. These options do not change the existing semantic scoring.

* Confidence U is `1 - median(c / (c + t))`, where `c` is raw MapAnything confidence for accepted points in the voxel and `t` is the submap confidence threshold. This is a relative, uncalibrated proxy, not a position covariance or a probability. The existing semantic and confidence filters exclude points before this calculation; raw accepted confidences are stored in the voxel artifact.
* History C compares accepted current points with fitted planes from up to 10 previously processed frames. It is the median absolute point-to-plane residual divided by 5 cm and clipped to [0, 1]. Correspondence, plane-quality and at least three matches per voxel are required; otherwise C is unknown. The 10 cm correspondence gate can also leave a large mismatch unknown instead of assigning high C. The 5 cm scale and matching thresholds are engineering choices, not calibrated residual variance. Earlier poses can be graph-updated, and proximity does not resolve every occlusion or ambiguous surface. MapAnything jointly processes a submap, so current geometry and pose can depend on later frames in that submap even though the reference records precede the current record. This is not a candidate-view prediction or strict single-frame online inference.

An empty direction histogram leaves M unknown. Existing semantic sampling filters the depth points before voxel association, so the geometry evidence covers only sampled points with valid semantic labels and quality filters. It is not an assessment of every map region or unseen space.

Missing components are not assigned a numeric score. For missing components in [0, 1], v2 returns a score interval:

- `lower`: sum of the available weighted components;
- `upper`: `lower` plus the weights of unavailable components;
- `score`: the full score only if every positively weighted component is known.

The interval is conditional on Q being a raw-frame-count proxy and on using historical M. It is not a statistical confidence interval. The frame decision uses the maximum voxel priority, with bounds given by the maximum voxel lower and upper bounds. It is `true` when any voxel is certainly above the threshold, `false` when every voxel is certainly below it, and `null` otherwise. Full per-voxel results are saved in a compressed sidecar. The diagnostic sample in the decision JSON is limited to the highest-priority voxels. The `geometry_v2.artifact` path points to the full per-frame NPZ. It contains `voxel_indices`, `component_values` ordered Q/U/C/M, `component_valid`, `lower`, `upper`, `score_values`, `score_valid`, and `decision` (`1` true, `0` false, `-1` unknown). Consult the validity masks: zeros in value arrays can be placeholders for missing data. These files, like the existing decisions, record the state at observation time; later pose corrections do not rewrite historical decisions. A frame with no observed voxels is unknown.

These thresholds are starting values, not calibrated probabilities or validated decision thresholds. In particular, do not interpret an early `true` as proof that the map is wrong. With the default weights and threshold and with U and C unavailable, a complete score is always `null`, and a live geometry decision can only be `true` or `null`, never `false`. With the optional proxies enabled, individual components can still be unknown. This code does not implement next-best-view selection.

## Configuration

The optional top-level `GeometryV2` mapping can be supplied when configuring the solver through its Python API. The defaults are:

```yaml
GeometryV2:
  weight_q: 0.25
  weight_u: 0.25
  weight_c: 0.25
  weight_m: 0.25
  n0: 5.0
  tau_u: 1.0
  eta: 0.5
  threshold: 0.35
```

For the existing combined CLI, create a JSON file such as `geometry-v2.json`:

```json
{"geometry_v2": {"threshold": 0.35, "n0": 5.0}}
```

Then pass it through the unchanged runner:

```bash
bash map_reconstruction/tools/run_combined.sh \
  --scene /path/to/scene --depth_scale 1000 --out /path/to/new-output \
  --reobserve_config geometry-v2.json
```

`n0` is in distinct-frame-count units, while `tau_u` uses the position units of the supplied covariance. Configure and validate these values for the actual sensor and data. Weights must be nonnegative and sum to one. Geometry v2 configuration is saved in `geometry_v2_config.json`, and resuming with different settings is rejected. As in the original project, use a new output directory for a new run.

## Run and verify

Use the original setup and combined runner described in [README.md](README.md). Run it from this v2 directory. A normal world-voxel run automatically uses the v2 geometry decision.

```bash
python -B -m unittest discover -s map_reconstruction/tests -v
bash -n map_reconstruction/tools/run_combined.sh
```

To replay existing saved voxel observations without rerunning models, use:

```bash
python tools/replay_v2_observations.py /path/to/existing/reobserve --frames 3
```

The script reads the existing SQLite records and saved frame artifacts, reconstructs the same sequential evidence in temporary original and v2 databases, and checks that the semantic decision matches. It uses poses saved in the source database, which may have been optimized after the original decision, so it is a consistency check on replayed evidence, not a reproduction of historical arrival-time decisions. It does not modify the source run and does not establish geometry accuracy against ground truth.
