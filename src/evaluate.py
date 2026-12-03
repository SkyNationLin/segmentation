#!/usr/bin/env python3
"""Instance-level evaluation: Hungarian matching on point-count IoU.

Primary metric (printed to stdout as the only number): instance F1@0.5.
Also writes metrics.json with mean IoU, detection rate and count error.
"""
import argparse
import json
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(gt, pred):
    gi = [i for i in np.unique(gt) if i > 0]
    pi = [j for j in np.unique(pred) if j > 0]
    M = np.zeros((len(gi), len(pi)))
    gt_pos = {i: int((gt == i).sum()) for i in gi}
    pred_pos = {j: int((pred == j).sum()) for j in pi}
    for a, i in enumerate(gi):
        m = gt == i
        for b, j in enumerate(pi):
            inter = int((m & (pred == j)).sum())
            if inter:
                M[a, b] = inter / (gt_pos[i] + pred_pos[j] - inter)
    return gi, pi, M


def main(gt_path, pred_path, out_path, iou_thr):
    g = np.loadtxt(gt_path)[:, 3].astype(int)
    p = np.loadtxt(pred_path)[:, 3].astype(int)
    assert len(g) == len(p), "gt/pred point count mismatch"

    gi, pi, M = iou_matrix(g, p)
    rows, cols = linear_sum_assignment(-M) if M.size else ([], [])
    pairs = [(gi[r], pi[c], float(M[r, c])) for r, c in zip(rows, cols)]

    tp = sum(1 for _, _, v in pairs if v >= iou_thr)
    fp, fn = len(pi) - tp, len(gi) - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    matched = [v for _, _, v in pairs if v > 0]
    metrics = {
        "f1@%.1f" % iou_thr: round(float(f1), 4),
        "tp": tp, "fp": fp, "fn": fn,
        "miou_matched": round(float(np.mean(matched)), 4) if matched else 0.0,
        "detection_rate_iou0.3": round(
            sum(1 for v in matched if v >= 0.3) / max(len(gi), 1), 4),
        "count_gt": len(gi), "count_pred": len(pi),
        "pairs": [{"gt": int(a), "pred": int(b), "iou": round(v, 4)}
                  for a, b, v in pairs],
    }
    if out_path:
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=1)
    print(f"F1@{iou_thr}={f1:.4f} tp={tp} fp={fp} fn={fn} "
          f"mIoU={metrics['miou_matched']}", file=__import__('sys').stderr)
    print(f"{f1:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    a = ap.parse_args()
    main(a.gt, a.pred, a.out, a.iou_thr)
