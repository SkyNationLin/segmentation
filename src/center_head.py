#!/usr/bin/env python3
"""CenterPoint-style learnable tree-top heatmap (iteration 9).

Minimal faithful version: tiny U-Net over the CHM raster regresses a Gaussian
heatmap at tree (x, y). Inference = NMS on the predicted heatmap -> watershed
markers (wired into baseline_chm.py --seeds-mode heatmap).

Data: synthetic scenes from build_scene.build() with randomized difficulty
(trunk_keep / noise / pair_dist / heights) so the net learns crown priors, not
one scene layout. Usage:
  python3 src/center_head.py gen      # generate train scenes
  python3 src/center_head.py train    # train -> runs/train/center_head.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from build_scene import build  # noqa: E402
from baseline_chm import fit_ground, build_chm  # noqa: E402

GRID_RES = 0.5
SIGMA = 1.5


class TinyUNet(nn.Module):
    def __init__(self, ch=16):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(ch, ch * 2, 3, padding=1), nn.ReLU())
        self.bott = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(ch * 2, ch * 4, 3, padding=1), nn.ReLU(),
                                  nn.ConvTranspose2d(ch * 4, ch * 2, 2, stride=2))
        self.dec2 = nn.Sequential(nn.Conv2d(ch * 4, ch * 2, 3, padding=1), nn.ReLU(),
                                  nn.ConvTranspose2d(ch * 2, ch, 2, stride=2))
        self.dec1 = nn.Sequential(nn.Conv2d(ch * 2, ch, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(ch, 1, 1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bott(e2)
        d2 = self.dec2(torch.cat([b, e2], 1))
        return self.dec1(torch.cat([d2, e1], 1))


def chm_of(scene_path):
    d = np.loadtxt(scene_path)
    xy, z = d[:, :2], d[:, 2]
    coef = fit_ground(xy, z)
    h = z - (coef[0] * xy[:, 0] + coef[1] * xy[:, 1] + coef[2])
    plot = float(max(xy[:, 0].max(), xy[:, 1].max()))
    return build_chm(xy, h, GRID_RES, plot), h


def gaussian_target(meta, n):
    tgt = np.zeros((n, n), np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    for t in meta["trees"]:
        cx, cy = t["x"] / GRID_RES, t["y"] / GRID_RES
        tgt += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * SIGMA ** 2))
    return np.clip(tgt, 0, 1)


def gen(out_root, n_scenes, seed0=1000):
    os.makedirs(out_root, exist_ok=True)
    rng = np.random.default_rng(seed0)
    for i in range(n_scenes):
        s = seed0 + i
        d = os.path.join(out_root, f"seed{s}")
        if os.path.exists(os.path.join(d, "scene.txt")):
            continue
        build(d, s, 40.0, 24, 2500, 20000,
              close_pairs=int(rng.integers(3, 9)),
              pair_dist=float(rng.uniform(1.6, 2.8)),
              hmin=float(rng.uniform(3.5, 6.0)),
              hmax=float(rng.uniform(11.0, 18.0)),
              trunk_keep=float(rng.uniform(0.25, 1.0)),
              noise=float(rng.uniform(0.0, 0.05)))
    print(f"generated scenes under {out_root}")


class SceneDS(torch.utils.data.Dataset):
    def __init__(self, root):
        self.root = root
        self.dirs = sorted(d for d in os.listdir(root)
                           if os.path.exists(os.path.join(root, d, "scene.txt")))

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        d = os.path.join(self.root, self.dirs[i])
        chm, _ = chm_of(os.path.join(d, "scene.txt"))
        meta = json.load(open(os.path.join(d, "scene_meta.json")))
        tgt = gaussian_target(meta, chm.shape[0])
        n = 88  # fixed grid: pad (80-81 varies per scene); multiple of 8 for U-Net
        x2, y2 = np.zeros((1, n, n), np.float32), np.zeros((1, n, n), np.float32)
        h, w = chm.shape
        x2[:, :h, :w] = chm / 20.0
        y2[:, :h, :w] = tgt
        return torch.from_numpy(x2), torch.from_numpy(y2)


def train(root, out_pt, epochs=15, bs=8, lr=1e-3):
    ds = SceneDS(root)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = TinyUNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.MSELoss()
    for ep in range(epochs):
        tot, nb = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            pad = (8 - x.shape[2] % 8) % 8, (8 - x.shape[3] % 8) % 8
            if pad[0] or pad[1]:
                x = nn.functional.pad(x, (0, pad[1], 0, pad[0]))
                y = nn.functional.pad(y, (0, pad[1], 0, pad[0]))
            pred = net(x)
            loss = lossf(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        print(f"epoch {ep:02d} loss {tot / max(nb, 1):.5f}", flush=True)
    torch.save(net.state_dict(), out_pt)
    print("saved", out_pt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "train"])
    ap.add_argument("--root", default="runs/train")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="runs/train/center_head.pt")
    a = ap.parse_args()
    if a.mode == "gen":
        gen(a.root, a.n)
    else:
        train(a.root, a.out, a.epochs)
