
import argparse
from pathlib import Path
import torch
import numpy as np
from scipy.spatial.distance import cdist, jensenshannon
from compute_cka import CKA


ROW_TEMP = 0.6
ALPHA_JS = 0.5

def topk_mask(vec, k):
    if k is None or k >= vec.size:
        return vec
    idx = np.argpartition(-np.abs(vec), k)[:k]
    mask = np.zeros_like(vec, dtype=float)
    mask[idx] = 1.0
    return mask

def diff_fingerprint(F, centered="mean", scale="zscore", positive_only=False):
    if centered == "mean":
        center = F.mean(dim=1, keepdim=True)
        diff = F - center
    elif centered == "median":
        center = F.median(dim=1, keepdim=True).values
        diff = F - center
    else:
        diff = F.clone()
    if scale == "zscore":
        std = F.std(dim=1, keepdim=True) + 1e-6
        diff = diff / std
    elif scale == "max":
        maxabs = diff.abs().amax(dim=(0, 1), keepdim=True) + 1e-6
        diff = diff / maxabs
    if positive_only:
        diff = diff.clamp(min=0)
    return diff

def load_expert_fps(directory, last_layers=6, centered="mean", scale="zscore", positive_only=False, apply_softmax=False):
    files = sorted(Path(directory).glob("*_fp.pt"))
    if not files:
        raise FileNotFoundError
    tensors, names = [], []
    for p in files:
        name = p.stem.rsplit("_fp", 1)[0]
        t = torch.load(p, map_location="cpu")
        t = t[:, -last_layers:]
        tensors.append(t)
        names.append(name)
    F = torch.stack(tensors, dim=1)
    if apply_softmax:
        F = torch.softmax(F, dim=1)
    F = diff_fingerprint(F, centered=centered, scale=scale, positive_only=positive_only)
    return {names[e]: F[:, e, :].numpy() for e in range(len(names))}

def compute_js(p, q):
    minv = min(p.min(), q.min())
    if minv < 0:
        p = p - minv
        q = q - minv
    if p.sum() == 0:
        p = p + 1e-6
    if q.sum() == 0:
        q = q + 1e-6
    p_prob = np.exp(p) / np.exp(p).sum()
    q_prob = np.exp(q) / np.exp(q).sum()
    d = jensenshannon(p_prob, q_prob, base=2)
    return 1.0 - d * d

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirA", type=Path, required=True)
    parser.add_argument("--dirB", type=Path, required=True)
    parser.add_argument("--metric", choices=["js","linear_cka","kernel_cka","cosine","cityblock","euclidean","chebyshev"], default="js")
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--out", type=Path, required=True, help="output similarity matrix path")
    parser.add_argument("--positive_only", action="store_true")
    parser.add_argument("--centered", choices=["mean","median","none"], default="mean")
    parser.add_argument("--scale", choices=["zscore","max","none"], default="zscore")
    parser.add_argument("--last_layers", type=int, default=6)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--two_channel", action="store_true")
    parser.add_argument("--temp", type=float, default=ROW_TEMP)
    parser.add_argument("--alpha", type=float, default=ALPHA_JS)
    parser.add_argument("--softmax", action="store_true")
    args = parser.parse_args()

    fpsA = load_expert_fps(args.dirA, last_layers=args.last_layers,
                           centered=None if args.centered=="none" else args.centered,
                           scale=None if args.scale=="none" else args.scale,
                           positive_only=args.positive_only,
                           apply_softmax=args.softmax)
    fpsB = load_expert_fps(args.dirB, last_layers=args.last_layers,
                           centered=None if args.centered=="none" else args.centered,
                           scale=None if args.scale=="none" else args.scale,
                           positive_only=args.positive_only,
                           apply_softmax=args.softmax)

    EXPERT_ORDER = ["sun397","cars","resisc45","eurosat","svhn","gtsrb","mnist","dtd"]
    namesA = [e for e in EXPERT_ORDER if e in fpsA]
    namesB = [e for e in EXPERT_ORDER if e in fpsB]
    fpsA = {k: fpsA[k] for k in namesA}
    fpsB = {k: fpsB[k] for k in namesB}

    mat = np.zeros((len(namesA), len(namesB)), dtype=float)
    row_js = np.zeros_like(mat) if args.two_channel else None
    if args.metric in ("linear_cka","kernel_cka"): 
        cka = CKA()

    for i, a in enumerate(namesA):
        for j, b in enumerate(namesB):
            X, Y = fpsA[a], fpsB[b]
            if args.topk:
                X_vec = topk_mask(X.flatten(), args.topk)
                Y_vec = topk_mask(Y.flatten(), args.topk)
            else:
                X_vec, Y_vec = X.flatten(), Y.flatten()
            dist = cdist(X_vec[None,:], Y_vec[None,:], metric="cosine").item()
            base_cos = 1.0 - dist / 2.0

            if args.two_channel:
                rowX, rowY = X.sum(axis=1), Y.sum(axis=1)
                p = np.exp(rowX/args.temp - rowX.max()/args.temp)
                p /= p.sum()
                q = np.exp(rowY/args.temp - rowY.max()/args.temp)
                q /= q.sum()
                js = 1.0 - jensenshannon(p, q, base=2)**2
                mat[i, j] = args.alpha * js + (1 - args.alpha) * base_cos
                row_js[i, j] = js
                continue

            if args.metric == "js":
                mat[i, j] = compute_js(X_vec, Y_vec)
            elif args.metric == "linear_cka":
                mat[i, j] = cka.linear_CKA(X, Y)
            elif args.metric == "kernel_cka":
                mat[i, j] = cka.kernel_CKA(X, Y, args.sigma)
            elif args.metric == "cosine":
                mat[i, j] = base_cos
            else:
                d = cdist(X_vec[None,:], Y_vec[None,:], metric=args.metric).item()
                mat[i, j] = 1.0 / (1.0 + d)

    np.save(args.out, mat)

if __name__ == '__main__':
    main()
