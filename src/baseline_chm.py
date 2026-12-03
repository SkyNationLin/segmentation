#!/usr/bin/env python3
"""Simplest classical tree-instance baseline: CHM + local maxima + watershed.

Steps: ground plane fit -> canopy height model (0.5 m grid) -> local-maxima seeds
-> marker-controlled watershed over CHM -> each point inherits its cell label.

Input:  scene.txt (x y z instance_id), same row order preserved in output.
Output: pred.txt  (x y z pred_id; 0 = not assigned to a tree).
"""
import argparse
import os
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.morphology import h_maxima as sk_h_maxima
from sklearn.cluster import HDBSCAN


def fit_ground(xy, z, frac=0.25):
    k = max(int(frac * len(z)), 300)
    idx = np.argsort(z)[:k]
    A = np.hstack([xy[idx], np.ones((k, 1))])
    coef, *_ = np.linalg.lstsq(A, z[idx], rcond=None)
    return coef  # z = a*x + b*y + c


def build_chm(xy, h, res, plot):
    n = int(plot / res) + 1
    ix = np.clip((xy[:, 0] / res).astype(int), 0, n - 1)
    iy = np.clip((xy[:, 1] / res).astype(int), 0, n - 1)
    chm = np.zeros((n, n))
    np.maximum.at(chm, (iy, ix), h)
    # fill empty cells by local max so watershed sees a connected canopy
    for _ in range(3):
        hole = chm == 0
        if not hole.any():
            break
        chm[hole] = ndimage.maximum_filter(chm, size=3)[hole]
    return chm


def detect_seeds(chm, mode, res, min_dist, seed_h_min, h_prom, sam_ckpt=None):
    if mode == "hmaxima":
        # module: prominence-based crown-apex seeds (skimage h_maxima)
        seed_mask = sk_h_maxima(chm, h_prom) & (chm > seed_h_min)
        mx = ndimage.maximum_filter(chm, size=3)
        seed_mask &= chm == mx
    elif mode in ("sam", "felsz"):
        # module: image-domain crown proposals -> apex markers
        if mode == "sam":
            labels = _sam_masks(chm, sam_ckpt)
        else:
            img = (np.clip(chm / max(chm.max(), 1e-6), 0, 1) * 255).astype(np.uint8)
            from skimage.segmentation import felzenszwalb
            labels = felzenszwalb(np.stack([img] * 3, -1), scale=30, sigma=0.8)
        seed_mask = np.zeros_like(chm, bool)
        for lab in np.unique(labels):
            m = labels == lab
            apex = np.unravel_index(np.argmax(np.where(m, chm, -1)), chm.shape)
            if chm[apex] > seed_h_min:
                seed_mask[apex] = True
        if not seed_mask.any():
            seed_mask = sk_h_maxima(chm, h_prom) & (chm > seed_h_min)
    elif mode == "heatmap":
        # module: CenterPoint-style learned tree-top heatmap -> NMS peaks
        seed_mask = _heatmap_seeds(chm, sam_ckpt, seed_h_min)
    else:  # localmax (v0 baseline)
        size = int(min_dist / res) * 2 + 1
        mx = ndimage.maximum_filter(chm, size=size)
        seed_mask = (chm == mx) & (chm > seed_h_min)
    return ndimage.label(seed_mask)


def _heatmap_seeds(chm, ckpt, seed_h_min, thr=0.3):
    import sys as _sys
    import torch
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from center_head import TinyUNet
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = TinyUNet().to(dev)
    net.load_state_dict(torch.load(ckpt, map_location=dev))
    net.eval()
    x = (chm / 20.0)[None, None].astype("float32")
    p0, p1 = (8 - chm.shape[0] % 8) % 8, (8 - chm.shape[1] % 8) % 8
    xt = torch.nn.functional.pad(torch.from_numpy(x).to(dev), (0, p1, 0, p0))
    with torch.no_grad():
        hmap = net(xt)[0, 0, :chm.shape[0], :chm.shape[1]].cpu().numpy()
    mx = ndimage.maximum_filter(hmap, size=5)
    return (hmap == mx) & (hmap > thr) & (chm > seed_h_min)


def _sam_masks(chm, ckpt, upsample=4):
    import torch
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    lo, hi = np.percentile(chm, 2), np.percentile(chm, 98)
    img = (np.clip((chm - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    img = np.repeat(np.repeat(img, upsample, 0), upsample, 1)  # SAM likes bigger input
    rgb = np.stack([img] * 3, -1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=ckpt).to(dev)
    gen = SamAutomaticMaskGenerator(sam, points_per_side=16,
                                    pred_iou_thresh=0.8, stability_score_thresh=0.85)
    out_big = np.zeros(img.shape, int)
    for i, mk in enumerate(gen.generate(rgb), start=1):
        y0, y1 = mk["bbox"][1], mk["bbox"][1] + mk["bbox"][3]
        x0, x1 = mk["bbox"][0], mk["bbox"][0] + mk["bbox"][2]
        out_big[y0:y1, x0:x1][mk["segmentation"][y0:y1, x0:x1]] = i
    return out_big[::upsample, ::upsample]


def split_by_trunks(pred, xy, h, trunk_h=2.5, min_size=40):
    """module: split merged instances via HDBSCAN on trunk-zone stems."""
    out = pred.copy()
    next_id = int(pred.max()) + 1
    for inst in np.unique(pred):
        if inst == 0:
            continue
        m = pred == inst
        trunk = m & (h < trunk_h)
        if trunk.sum() < min_size:
            continue
        cl = HDBSCAN(min_cluster_size=min_size).fit_predict(xy[trunk])
        n_cl = len(set(cl.tolist()) - {-1})
        if n_cl < 2:
            continue
        centers = np.array([xy[trunk][cl == c].mean(0) for c in range(n_cl)
                            if (cl == c).any()])
        d = ((xy[m][:, None, :] - centers[None]) ** 2).sum(-1)
        assign = d.argmin(1)
        new = np.zeros(int(m.sum()), int)
        for c in range(len(centers)):
            new[assign == c] = next_id + c
        out[m] = new
        next_id += len(centers)
    return out


def run(scene_path, out_path, res, min_dist, seed_h_min,
        seeds_mode="localmax", h_prom=1.5, split="none", sam_ckpt=None):
    d = np.loadtxt(scene_path)
    xy, z = d[:, :2], d[:, 2]
    coef = fit_ground(xy, z)
    h = z - (coef[0] * xy[:, 0] + coef[1] * xy[:, 1] + coef[2])

    plot = float(max(xy[:, 0].max(), xy[:, 1].max()))
    chm = build_chm(xy, h, res, plot)

    markers, n_seed = detect_seeds(chm, seeds_mode, res, min_dist,
                                   seed_h_min, h_prom, sam_ckpt)

    lab = watershed(-chm, markers, mask=chm > 1.5)
    ix = np.clip((xy[:, 0] / res).astype(int), 0, chm.shape[0] - 1)
    iy = np.clip((xy[:, 1] / res).astype(int), 0, chm.shape[1] - 1)
    pred = lab[iy, ix]

    if split == "hdbscan":
        pred = split_by_trunks(pred, xy, h)

    np.savetxt(out_path, np.hstack([d[:, :3], pred[:, None]]), fmt="%.4f")
    print(f"baseline({seeds_mode}+{split}): {n_seed} seeds -> "
          f"{pred.max()} instances, saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.5)
    ap.add_argument("--min-dist", type=float, default=2.5)
    ap.add_argument("--seed-h-min", type=float, default=3.0)
    ap.add_argument("--seeds-mode", choices=["localmax", "hmaxima", "sam", "felsz", "heatmap"],
                    default="localmax")
    ap.add_argument("--h-prom", type=float, default=1.5)
    ap.add_argument("--split", choices=["none", "hdbscan"], default="none")
    ap.add_argument("--sam-ckpt", default="data/sam/sam_vit_b_01ec64.pth")
    a = ap.parse_args()
    run(a.scene, a.out, a.res, a.min_dist, a.seed_h_min,
        a.seeds_mode, a.h_prom, a.split, a.sam_ckpt)
