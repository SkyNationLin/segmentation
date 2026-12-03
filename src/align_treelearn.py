#!/usr/bin/env python3
"""Align TreeLearn output labels to GT row order (rounded-coord map, NN fill)."""
import sys
import numpy as np
from scipy.spatial import cKDTree

gt_path, pred_path, out_path = sys.argv[1:4]
gt = np.loadtxt(gt_path)
pred = np.loadtxt(pred_path)
pd = {}
for row in pred:
    pd[tuple(np.round(row[:3], 3))] = int(row[3])
keys = [tuple(np.round(r, 3)) for r in gt[:, :3]]
aligned = np.array([pd.get(k, -1) for k in keys])
miss = aligned < 0
if miss.any():
    tree = cKDTree(pred[:, :3])
    _, idx = tree.query(gt[miss, :3], k=1)
    aligned[miss] = pred[idx, 3].astype(int)
    print(f"NN-filled {int(miss.sum())} unmatched points", file=sys.stderr)
np.savetxt(out_path, np.hstack([gt[:, :3], aligned[:, None]]), fmt='%.4f')
print(f"aligned {len(gt)} points, {len(set(aligned.tolist()) - {0})} instances", file=sys.stderr)
