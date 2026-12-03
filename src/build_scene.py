#!/usr/bin/env python3
"""Build a small synthetic multi-tree plot for smoke tests.

Output:
  <out>/scene.txt      x y z instance_id   (ground = 0, trees = 1..N)
  <out>/scene_meta.json  per-tree truth (position, height, crown radius)

Deterministic for a given --seed. Kept small so the smoke test runs in seconds.
"""
import argparse
import json
import os
import numpy as np


def ground_z(xy):
    return 0.03 * xy[:, 0] - 0.02 * xy[:, 1] + 0.15


def make_tree(rng, x, y, height, crown_r, pts, trunk_keep=1.0):
    """Crown ellipsoid shell + trunk cylinder. Returns (N,3), grounded."""
    n_trunk = int(0.10 * pts)
    n_crown = pts - n_trunk
    base = ground_z(np.array([[x, y]]))[0]

    # trunk (trunk_keep < 1 simulates scan occlusion of the stem)
    th = rng.uniform(0, 2 * np.pi, n_trunk)
    rad = 0.14 + 0.012 * height * rng.uniform(0.7, 1.0, n_trunk)
    tz = rng.uniform(0, 0.55 * height, n_trunk)
    trunk = np.stack([x + rad * np.cos(th), y + rad * np.sin(th), base + tz], 1)
    if trunk_keep < 1.0:
        trunk = trunk[rng.uniform(size=len(trunk)) < trunk_keep]

    # crown: ellipsoid shell (radial bias 0.65..1.0)
    v = rng.normal(size=(n_crown, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = rng.uniform(0.65, 1.0, n_crown) ** (1 / 3)
    cz = base + 0.72 * height
    crown = np.stack([
        x + v[:, 0] * r * crown_r,
        y + v[:, 1] * r * crown_r,
        cz + v[:, 2] * r * 0.45 * height,
    ], 1)
    # keep only plausible heights (above ground)
    pts3 = np.vstack([trunk, crown])
    return pts3[pts3[:, 2] > base - 0.1]


def build(out, seed, plot, n_trees, pts_per_tree, n_ground,
          close_pairs=3, pair_dist=2.1, hmin=6.0, hmax=18.0,
          trunk_keep=1.0, noise=0.0):
    rng = np.random.default_rng(seed)
    # jittered grid placement, then close pairs (crown overlap cases)
    cols = int(np.ceil(np.sqrt(n_trees)))
    xs, ys = [], []
    step = (plot - 12.0) / max(cols - 1, 1)
    for i in range(n_trees):
        gx = 6.0 + step * (i % cols)
        gy = 6.0 + step * (i // cols)
        xs.append(gx + rng.uniform(-1.8, 1.8))
        ys.append(gy + rng.uniform(-1.8, 1.8))
    xs, ys = np.array(xs), np.array(ys)
    for k in range(min(close_pairs, n_trees // 2)):  # overlapping crowns
        i, j = 2 * k, 2 * k + 1
        ang = rng.uniform(0, 2 * np.pi)
        xs[j] = xs[i] + pair_dist * np.cos(ang)
        ys[j] = ys[i] + pair_dist * np.sin(ang)

    heights = rng.uniform(hmin, hmax, n_trees)
    crown_rs = np.clip(heights * rng.uniform(0.14, 0.20, n_trees), 1.2, 3.2)

    all_pts, all_ids, meta = [], [], []
    for i in range(n_trees):
        p = make_tree(rng, xs[i], ys[i], heights[i], crown_rs[i],
                      int(pts_per_tree * heights[i] / 12.0), trunk_keep)
        all_pts.append(p)
        all_ids.append(np.full(len(p), i + 1))
        meta.append({"id": i + 1, "x": float(xs[i]), "y": float(ys[i]),
                     "height": float(heights[i]), "crown_radius": float(crown_rs[i])})

    gx = rng.uniform(0, plot, n_ground)
    gy = rng.uniform(0, plot, n_ground)
    gz = ground_z(np.stack([gx, gy], 1)) + rng.normal(0, 0.04, n_ground)
    ground = np.stack([gx, gy, gz], 1)

    pts = np.vstack([ground] + all_pts)
    ids = np.concatenate([np.zeros(n_ground, int)] + all_ids)
    if noise > 0:
        pts = pts + rng.normal(0, noise, pts.shape)
    os.makedirs(out, exist_ok=True)
    np.savetxt(os.path.join(out, "scene.txt"),
               np.hstack([pts, ids[:, None]]), fmt="%.4f")
    with open(os.path.join(out, "scene_meta.json"), "w") as f:
        json.dump({"seed": seed, "plot": plot, "n_trees": n_trees,
                   "n_points": int(len(pts)), "trees": meta}, f, indent=1)
    print(f"scene: {len(pts)} points, {n_trees} trees -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot", type=float, default=40.0)
    ap.add_argument("--trees", type=int, default=24)
    ap.add_argument("--pts-per-tree", type=int, default=2500)
    ap.add_argument("--ground", type=int, default=20000)
    ap.add_argument("--close-pairs", type=int, default=3)
    ap.add_argument("--pair-dist", type=float, default=2.1)
    ap.add_argument("--hmin", type=float, default=6.0)
    ap.add_argument("--hmax", type=float, default=18.0)
    ap.add_argument("--trunk-keep", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.0)
    a = ap.parse_args()
    build(a.out, a.seed, a.plot, a.trees, a.pts_per_tree, a.ground,
          a.close_pairs, a.pair_dist, a.hmin, a.hmax, a.trunk_keep, a.noise)
