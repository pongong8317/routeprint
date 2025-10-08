import argparse
from pathlib import Path
import torch
import numpy as np
from compute_cka import CudaCKA

MAX_ROWS = 1000

def load_feature(path):
    feat = torch.load(path, map_location="cpu").float()
    if feat.dim() == 3:
        n, s, d = feat.shape
        feat = feat.reshape(n * s, d)
    feat = feat[:MAX_ROWS]
    return feat

def linear_cka(x, y, device="cpu"):
    return CudaCKA(device).linear_CKA(x.to(device), y.to(device)).item()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir1", type=Path, required=True)
    parser.add_argument("--dir2", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--layers", nargs="+", type=int, required=True)
    args = parser.parse_args()

    scores = []
    for task in args.tasks:
        for layer in args.layers:
            p1 = args.dir1 / task / f"layer_{layer}.pth"
            p2 = args.dir2 / task / f"layer_{layer}.pth"
            if not (p1.exists() and p2.exists()):
                continue
            x = load_feature(p1)
            y = load_feature(p2)
            if x.shape[0] != y.shape[0]:
                rows = min(x.size(0), y.size(0))
                x, y = x[:rows], y[:rows]
            scores.append(linear_cka(x, y, args.device))

    if not scores:
        raise RuntimeError("No matching feature files found.")

    mean_score = np.mean(scores)
    verdict = "same origin" if mean_score >= args.threshold else "different origin"
    print(f"Average CKA: {mean_score:.6f}  ->  {verdict}")

if __name__ == "__main__":
    main()
