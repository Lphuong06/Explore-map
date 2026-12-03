#!/usr/bin/env python3
"""Replay saved MAV voxel observations through the original and v2 decisions."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'map_reconstruction' / 'src'))
from ma_slam.voxel_reobserve import VoxelObservationDatabase
from ma_slam.observation import create_observation_database


def replay(source, count):
    source = Path(source).resolve()
    connection = sqlite3.connect((source / 'observations.sqlite').as_uri() + '?mode=ro', uri=True)
    rows = connection.execute(
        'SELECT frame, graph_key, artifact, decision, pose FROM frames ORDER BY rowid LIMIT ?',
        (count,),
    ).fetchall()
    connection.close()
    if not rows:
        raise ValueError('No saved frame observations')
    results = []
    with tempfile.TemporaryDirectory(prefix='mav-v2-replay-') as temp:
        original = VoxelObservationDatabase(Path(temp) / 'original')
        updated = create_observation_database(Path(temp) / 'v2', {})
        try:
            for frame, key, artifact, previous_decision, pose in rows:
                with np.load(source / artifact) as saved:
                    record = dict(frame=frame, key=key,
                        frame_id=int(json.loads(previous_decision)['frame_id']),
                        points=saved['camera_points'].copy(),
                        probs=saved['probabilities'].copy(),
                        weights=saved['geometry_weights'].copy(),
                        pixel_indices=saved['pixel_indices'].copy(),
                        pose=np.asarray(json.loads(pose)),
                        geometry=json.loads(str(saved['geometry_metrics'])))
                decisions = []
                for db in (original, updated):
                    current = record.copy()
                    db._check_classes(current)
                    current['contribution'] = db._contribution(current, current['pose'])
                    decision, _ = db._observe(current)
                    decisions.append(decision)
                if decisions[0]['semantic_decision'] != decisions[1]['semantic_decision']:
                    raise AssertionError('semantic decision changed at frame ' + frame)
                results.append(dict(frame_id=record['frame_id'],
                    semantic=decisions[1]['semantic_decision'],
                    geometry=decisions[1]['geometry_decision'],
                    v2_overall=decisions[1]['need_more_observation'],
                    observed_voxels=decisions[1]['observed_voxels']))
        finally:
            original.close()
            updated.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='saved reobserve directory (read-only)')
    parser.add_argument('--frames', type=int, default=3)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error('--frames must be positive')
    print(json.dumps(replay(args.source, args.frames), indent=2))


if __name__ == '__main__':
    main()
