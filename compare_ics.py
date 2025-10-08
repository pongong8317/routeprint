import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def list_vec_files(directory: Path):
    return sorted(p for p in directory.glob("*.pt") if p.is_file())

def load_vec(path: Path):
    t = torch.load(path, map_location="cpu")
    return t.flatten().to(torch.float32)

def pair_files(dirA: Path, dirB: Path):
    filesA = {p.name: p for p in list_vec_files(dirA)}
    filesB = {p.name: p for p in list_vec_files(dirB)}
    common = sorted(set(filesA) & set(filesB))
    if not common:
        raise FileNotFoundError("No matching .pt files")
    return [(filesA[n], filesB[n]) for n in common]

def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a, b, dim=0).item()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirA",  type=Path, required=True)
    parser.add_argument("--dirB",  type=Path, required=True)
    parser.add_argument("--mode",  choices=["task","expert"], default="task")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--exp_dir", type=str, required=True)
    args = parser.parse_args()

    outdir = args.out_dir / args.exp_dir
    outdir.mkdir(parents=True, exist_ok=True)
    meta = outdir / f"{args.exp_dir}_results.txt"
    lines = []

    if args.mode == "task":
        pairs = pair_files(args.dirA, args.dirB)
        scores = []
        for a, b in pairs:
            vA, vB = load_vec(a), load_vec(b)
            if vA.numel() != vB.numel():
                raise ValueError("Dimension mismatch")
            s = cosine_sim(vA.double(), vB.double())
            scores.append(s)
            lines.append(f"{a.name} {s:.4f}")
        lines.append(f"Mean similarity: {np.mean(scores):.4f}")
    else:
        filesA = list_vec_files(args.dirA)
        filesB = list_vec_files(args.dirB)
        namesA = [p.stem for p in filesA]
        namesB = [p.stem for p in filesB]
        ORDER = [
            "sun397_ics","stanford-cars_ics","resisc45_ics",
            "eurosat_ics","svhn_ics","gtsrb_ics","mnist_ics","dtd_ics"
        ]
        namesA = [n for n in ORDER if n in namesA]
        namesB = [n for n in ORDER if n in namesB]
        vecsA = [load_vec(args.dirA / f"{n}.pt") for n in namesA]
        vecsB = [load_vec(args.dirB / f"{n}.pt") for n in namesB]

        mat = np.zeros((len(vecsA), len(vecsB)), dtype=float)
        for i, va in enumerate(vecsA):
            for j, vb in enumerate(vecsB):
                if va.numel() != vb.numel():
                    raise ValueError("Dimension mismatch")
                mat[i, j] = cosine_sim(va, vb)

        for i, name in enumerate(namesA):
            row = " ".join(f"{val:.3f}" for val in mat[i])
            lines.append(f"{name} {row}")

    meta.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
