"""Causal point-to-plane consistency proxy for the geometry priority.

Only earlier frames are reference observations. The output is a dictionary
from world voxel key to a bounded score; missing keys mean unknown. The proxy
is not an uncertainty-normalized statistical residual.
"""
import numpy as np
from scipy.spatial import cKDTree


def _world_points(record):
    points = np.asarray(record["points"], dtype=np.float64)
    pose = np.asarray(record["pose"], dtype=np.float64)
    return points @ pose[:3, :3].T + pose[:3, 3]


def historical_consistency(record, prior_records, voxel_size, *,
                           history_frames=10, reference_spacing=0.01,
                           max_match_distance=0.10, neighborhood_radius=0.12,
                           plane_neighbors=12, min_matches=3, residual_scale=0.05):
    """Compare current points with planes fitted using prior frame points.

    Earlier frames use their currently available graph poses. Neighbor and
    planar-quality gates reject ambiguous local structure; these gates can
    also hide large displacements or thin structures. The 5 cm scale is a
    configurable engineering choice, not a calibrated noise model. Inputs are
    already sampled/filtered by the observation pipeline, so results apply
    only to that sampled geometry.
    """
    current = _world_points(record)
    if not len(current) or not prior_records:
        return {}
    # `prior_records` is append-ordered and excludes the frame being decided.
    # Check the ID as a safeguard against repeated observations on replay.
    prior = [r for r in prior_records[-history_frames:]
             if r["frame_id"] != record["frame_id"] and len(r["points"])]
    if not prior:
        return {}
    reference = np.concatenate([_world_points(r) for r in prior], axis=0)
    reference = reference[np.isfinite(reference).all(axis=1)]
    if len(reference) < plane_neighbors:
        return {}
    # Repeated frames can contain almost identical samples. Deduplicate before
    # fitting a plane so those repeats do not create an artificial point cloud.
    cells = np.floor(reference / reference_spacing).astype(np.int64)
    _, keep = np.unique(cells, axis=0, return_index=True)
    reference = reference[keep]
    if len(reference) < plane_neighbors:
        return {}
    tree = cKDTree(reference)
    finite = np.isfinite(current).all(axis=1)
    finite_indices = np.flatnonzero(finite)
    if not len(finite_indices):
        return {}
    distance, nearest = tree.query(current[finite], k=1,
                                   distance_upper_bound=max_match_distance)
    matched = np.isfinite(distance)
    if not matched.any():
        return {}
    point_indices = finite_indices[matched]
    nearest = nearest[matched]
    # A fitted neighborhood is reused by all samples that share a reference.
    anchors, anchor_inverse = np.unique(nearest, return_inverse=True)
    neighbor_d, neighbor_i = tree.query(reference[anchors], k=plane_neighbors,
                                        distance_upper_bound=neighborhood_radius)
    supported = np.isfinite(neighbor_d).all(axis=1)
    if not supported.any():
        return {}
    valid_anchors = np.flatnonzero(supported)
    neighborhoods = reference[neighbor_i[valid_anchors]]
    centers = neighborhoods.mean(axis=1)
    centered = neighborhoods - centers[:, None, :]
    covariance = np.einsum("nki,nkj->nij", centered, centered) / plane_neighbors
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # Require two spatially extended directions and a sufficiently thin plane.
    planar = ((eigenvalues[:, 1] > 1e-5)
              & (eigenvalues[:, 1] > 0.01 * eigenvalues[:, 2])
              & (eigenvalues[:, 0] < 0.25 * eigenvalues[:, 1]))
    good = np.zeros(len(anchors), dtype=bool)
    good[valid_anchors] = planar
    usable = good[anchor_inverse]
    if not usable.any():
        return {}
    normal_by_anchor = np.zeros((len(anchors), 3), dtype=np.float64)
    center_by_anchor = np.zeros((len(anchors), 3), dtype=np.float64)
    normal_by_anchor[valid_anchors] = eigenvectors[:, :, 0]
    center_by_anchor[valid_anchors] = centers
    point_indices = point_indices[usable]
    assigned_anchor = anchor_inverse[usable]
    residuals = np.abs(np.einsum(
        "ij,ij->i", current[point_indices] - center_by_anchor[assigned_anchor],
        normal_by_anchor[assigned_anchor]))
    priorities = np.clip(residuals / residual_scale, 0.0, 1.0)
    keys = np.floor(current[point_indices] / voxel_size).astype(np.int64)
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True,
                                        return_counts=True)
    return {tuple(map(int, key)): float(np.median(priorities[inverse == i]))
            for i, key in enumerate(unique) if counts[i] >= min_matches}
