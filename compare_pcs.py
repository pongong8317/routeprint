import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np

EXPERT_ORDER = [
    "sun397_pcs", "stanford-cars_pcs", "resisc45_pcs",
    "eurosat_pcs", "svhn_pcs", "gtsrb_pcs", "mnist_pcs", "dtd_pcs"
]

def load_vec(path: Path):
    t = torch.load(path, map_location="cpu")
    return t.flatten().to(torch.float32)

def list_vec_files(d: Path):
    return sorted(p for p in d.glob("*.pt") if p.is_file())

def align(a, b, mode="truncation"):
    if a.numel() == b.numel():
        return a, b
    la, lb = a.numel(), b.numel()
    if mode == "truncation":
        return (a[:lb], b) if la > lb else (a, b[:la])
    if mode == "padding":
        pad = torch.zeros(abs(la - lb), dtype=a.dtype)
        return (a, torch.cat([b, pad])) if la > lb else (torch.cat([a, pad]), b)
    if mode == "random_sampling":
        g = torch.Generator().manual_seed(42)
        if la > lb:
            idx = torch.randperm(la, generator=g)[:lb]
            a = a[idx]
        else:
            idx = torch.randperm(lb, generator=g)[:la]
            b = b[idx]
        return a, b
    raise ValueError

def cosine(a, b):
    return F.cosine_similarity(a.double(), b.double(), dim=0).item()

def pair_files(dirA, dirB):
    filesA = {p.name: p for p in list_vec_files(dirA)}
    filesB = {p.name: p for p in list_vec_files(dirB)}
    common = sorted(set(filesA) & set(filesB))
    if not common:
        raise FileNotFoundError
    return [(filesA[n], filesB[n]) for n in common]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["expert", "model"], required=True)
    p.add_argument("--dirA", type=Path, required=True)
    p.add_argument("--dirB", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--align", choices=["truncation", "padding", "random_sampling"], default="truncation")
    args = p.parse_args()

    if args.mode == "expert":
        filesA = list_vec_files(args.dirA)
        filesB = list_vec_files(args.dirB)
        vecsA = {p.stem: load_vec(p) for p in filesA}
        vecsB = {p.stem: load_vec(p) for p in filesB}
        namesA = [n for n in EXPERT_ORDER if n in vecsA]
        namesB = [n for n in EXPERT_ORDER if n in vecsB]
        if not namesA or not namesB:
            raise FileNotFoundError
        mat = np.zeros((len(namesA), len(namesB)), dtype=float)
        for i, na in enumerate(namesA):
            for j, nb in enumerate(namesB):
                a, b = vecsA[na], vecsB[nb]
                if a.numel() != b.numel():
                    raise ValueError
                mat[i, j] = cosine(a, b)
        np.save(args.out, mat)
        for i, na in enumerate(namesA):
            row = " ".join(f"{v:.3f}" for v in mat[i])
            print(f"{na} {row}")

    else:
        pairs = pair_files(args.dirA, args.dirB)
        sims = []
        for a, b in pairs:
            v1, v2 = load_vec(a), load_vec(b)
            v1, v2 = align(v1, v2, args.align)
            sims.append(cosine(v1, v2))
            print(f"{a.name} {sims[-1]:.4f}")
        print(f"Mean similarity: {np.mean(sims):.4f}")

if __name__ == "__main__":
    main()
