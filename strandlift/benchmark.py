"""Matched trajectories and synchronized host timings. Run from the project root."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .reference import Rods
from .scene import bust, hair, motion
from .solver import MODES, WEIGHTS, StrandLift

CASES = {"bob": 31, "straight": 32, "wave": 33, "curl": 34}


def time_steps(solvers, initial, drive, vertices, ends, repeats):
    """Interleave methods per step. Pre-stage both input sources on the GPU."""
    order = list(solvers)
    rng = np.random.default_rng(111)
    samples = []
    for rep in range(-2, repeats):
        for solver in solvers.values():
            solver.reset(initial)
        torch.cuda.synchronize()
        for t, mat in enumerate(drive):
            rng.shuffle(order)
            for mode in order:
                solver = solvers[mode]
                start = perf_counter_ns()
                solver.step(mat, vertices)
                torch.cuda.synchronize()
                ms = (perf_counter_ns() - start) * 1e-6
                if rep >= 0:
                    samples.append(
                        {"mode": mode, "replay": rep, "frame": t + 1, "ms": ms}
                    )
        for mode, solver in solvers.items():
            if not torch.equal(ends[mode], solver.out):
                raise AssertionError(
                    f"Timing replay differs from scoring for {mode}, replay {rep}"
                )
    return samples


def simulate(style, n, frames, modes, repeats, weights=WEIGHTS):
    seed = CASES[style]
    verts, tri = bust()
    rest = hair(n, seed, style)
    sub, avg, _, _ = motion(seed, frames)
    sub, avg, vertices = [torch.tensor(x, device="cuda") for x in (sub, avg, verts)]
    teacher = Rods(rest, verts, tri)
    initial = teacher.settle().cpu().numpy()
    if not np.isfinite(initial).all():
        raise ValueError("Unstable initial state")
    solvers = {
        k: StrandLift(rest, verts, tri, k, weights=weights, settled=initial)
        for k in modes
    }
    scores = []
    pins = torch.tensor(rest[:, :2], device="cuda")
    length = torch.tensor(rest, device="cuda").diff(dim=1).norm(dim=2).sum(1)
    for t, matrix in enumerate(avg):
        target = teacher.step(sub[t])
        for mode, solver in solvers.items():
            y = solver.step(matrix, vertices)
            if not torch.equal(y[:, :2], pins):
                raise AssertionError("Pin drift")
            error = (y - target).norm(dim=-1) * 1000
            drift = (y.diff(dim=1).norm(dim=2).sum(1) - length).abs() * 1000
            teacher.launch(
                "planes", n * 25, n * 25, y.float(), teacher.skin, teacher.planes
            )
            gap = teacher.planes[:, 2:, 3]
            vals = torch.stack(
                (
                    error.mean(),
                    error[:, 2:].mean(),
                    error[:, -1].mean(),
                    drift.max(),
                    (gap < -2).sum(),
                    (gap < -4).sum(),
                )
            ).tolist()
            if not np.isfinite(vals).all():
                raise FloatingPointError((style, mode, t))
            scores.append(
                {
                    "style": style,
                    "mode": mode,
                    "frame": t + 1,
                    "mean_mm": vals[0],
                    "free_mm": vals[1],
                    "tip_mm": vals[2],
                    "length_max_mm": vals[3],
                    "points_2mm": int(vals[4]),
                    "points_4mm": int(vals[5]),
                }
            )
    ends = {k: v.out.clone() for k, v in solvers.items()}
    results = time_steps(solvers, initial, avg, vertices, ends, repeats)
    for r in results:
        r["style"] = style
    return scores, results


def summarize(scores, timings):
    rows = []
    styles = list(dict.fromkeys(r["style"] for r in scores))
    for style in styles + ["pooled"]:
        for mode in dict.fromkeys(r["mode"] for r in scores):

            def matched(r, style=style, mode=mode):
                return (style == "pooled" or r["style"] == style) and r["mode"] == mode

            acc = [r for r in scores if matched(r)]
            ms = [float(r["ms"]) for r in timings if matched(r)]
            row = {
                "style": style,
                "mode": mode,
                "frames": len(acc),
                "samples": len(ms),
                "ms": np.mean(ms),
                "p95_ms": np.percentile(ms, 95),
                "updates_s": 1000 / np.mean(ms),
            }
            for metric in (
                "mean_mm",
                "free_mm",
                "tip_mm",
                "length_max_mm",
                "points_2mm",
                "points_4mm",
            ):
                op = (
                    sum
                    if metric.startswith("points_")
                    else max
                    if metric == "length_max_mm"
                    else np.mean
                )
                row[metric] = op([float(r[metric]) for r in acc])
            rows.append(row)
    return rows


def save(folder, name, rows):
    with (folder / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strands", type=int, default=120000)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--styles", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    args = parser.parse_args()
    if min(args.frames, args.replays, args.strands) < 1 or args.strands % 4:
        parser.error("Use positive counts and a multiple of four strands")
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(
        vars(args),
        out=None,
        platform=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        warmups=2,
        hz=30,
        reference_substeps=20,
        reference_iterations=64,
    )
    del config["out"], config["weights"]
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    scores, times = [], []
    for style in args.styles:
        print("Scoring and timing", style, flush=True)
        a, b = simulate(
            style, args.strands, args.frames, args.modes, args.replays, args.weights
        )
        scores.extend(a)
        times.extend(b)
        save(args.out, "scores.csv", scores)
        save(args.out, "times.csv", times)
        summary = summarize(scores, times)
        save(args.out, "summary.csv", summary)
    for r in summary:
        if r["style"] == "pooled":
            print(
                f"{r['mode']:10}  {r['mean_mm']:6.2f} mm   {r['updates_s']:7.1f} updates/s   p95 {r['p95_ms']:.3f} ms"
            )


if __name__ == "__main__":
    main()
