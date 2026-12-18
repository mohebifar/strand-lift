"""Train from a random initialization on procedurally generated Cosserat trajectories."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .reference import Rods
from .scene import bust, hair, motion


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(176, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
        )

    def forward(self, features, memory):
        y = self.layers(torch.cat([features, memory], dim=1))
        return y[:, :24].float().reshape(-1, 8, 3), y[:, 24:44].float().clamp(-10, 10)


def dataset(seeds, n=1536, frames=60):
    data, shapes, drives = [], [], []
    for seed in seeds:
        scale = [0.94, 1.0, 1.05][seed % 3]
        sub, avg, _, _ = motion(seed, frames)
        for style in ("bob", "straight", "wave", "curl"):
            solver = Rods(hair(n, seed, style, scale), *bust(scale))
            x, planes = [solver.settle()[:, 3::3]], []
            for m in torch.tensor(sub, device="cuda"):
                planes.append(solver.contacts()[:, 3::3].clone())
                x.append(solver.step(m)[:, 3::3].clone())
            x = torch.stack(x) * 1000
            v = x.diff(dim=0, prepend=x[:1])
            q = x - x[:1]
            data.append(
                torch.cat((q[:-1], v[:-1], torch.stack(planes), q[1:]), -1).half()
            )
            rest = solver.rest * 1000
            arc = rest[:, 1:].diff(dim=1).norm(dim=-1).cumsum(1)[:, 1::3]
            arc = arc.diff(dim=1, prepend=torch.zeros_like(arc[:, :1]))
            shapes.append(
                torch.cat((rest[:, 3::3], x[0] - rest[:, 3::3], arc[:, :, None]), -1)
            )
            drives.append(torch.tensor(avg, device="cuda"))
            if not torch.isfinite(data[-1]).all():
                raise FloatingPointError((style, seed))
            del solver
        print(f"Generated four grooms for motion {seed}", flush=True)
    return torch.stack(data), torch.stack(shapes), torch.stack(drives)


def loss(net, dataset, horizon, batch=512, noise=True):
    seq, geometry, drive = dataset
    clips, frames, strands = seq.shape[:3]

    def sample(n):
        return torch.randint(n, (batch,), device="cuda")

    clip, strand, first = sample(clips), sample(strands), sample(frames - horizon + 1)
    t = first[:, None] + torch.arange(horizon, device="cuda")
    states = seq[clip[:, None], t, strand[:, None]].float()
    r, e, arc = geometry[clip, strand].split([3, 3, 1], 2)
    m = drive[clip[:, None], t]
    acc = 0.001 * r[:, None] @ m[:, :, :, :3].transpose(2, 3) + m[:, :, :, 6].unsqueeze(
        2
    )
    acc[:, :, :, 2] += 9.81
    inertial = (acc / 28).clamp(-4, 4).flatten(2)
    material = torch.zeros(batch, 4, device="cuda")
    geom = torch.cat([r.flatten(1) / 150, e.flatten(1) / 60], 1)
    x, v = states[:, 0, :, :6].split(3, 2)
    if noise:
        x, v = x + torch.randn_like(x) * 0.18, v + torch.randn_like(v) * 0.11
    memory = torch.zeros(batch, 20, device="cuda")
    points, speeds = [], []
    for i in range(horizon):
        q, _, normal, gap, _ = states[:, i].split([3, 3, 3, 1, 3], 2)
        sd = (gap + (normal * (x - q)).sum(2, keepdim=True)).clamp(-12.5, 12.5)
        body = torch.cat([normal * (1 - sd / 12.5), sd / 12.5], 2).flatten(1)
        inp = torch.cat(
            [
                geom,
                x.flatten(1) / 60,
                v.flatten(1) / 15,
                inertial[:, i],
                material,
                body,
            ],
            1,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            residual, memory = net(inp, memory)
        pred = 0.96 * x + 0.85 * v + 8 * residual
        # Local contact and reach surrogate with a straight-through gradient.
        with torch.no_grad():
            g = gap + (normal * (pred - q)).sum(2, keepdim=True)
            pos = pred + r + e + 0.72 * normal * (3.5 - g).clamp(0, 9)
            d = pos.diff(dim=1)
            shift = (
                d
                * (1 - arc[:, 1:] / d.norm(dim=2, keepdim=True).clamp_min(0.001)).relu()
                * 0.48
            )
            pad = torch.zeros_like(pos[:, :1])
            fixed = (
                pos + torch.cat([shift, pad], 1) - torch.cat([pad, shift], 1) - r - e
            )
        pred = pred + (fixed - pred).detach()
        v, x = pred - x, pred
        points.append(x)
        speeds.append(v)
    y, dy = torch.stack(points, 1), torch.stack(speeds, 1)
    q, _, normal, gap, target = states.split([3, 3, 3, 1, 3], 3)
    ref, delta = target - q, y - target

    def robust(p):
        return (p.square() + 1).sqrt().mean() - 1

    def speed(p):
        return (p.square().sum(-1) + 0.01).sqrt()

    def depth(p):
        return (-gap - ((p - q) * normal).sum(3, keepdim=True)).relu()

    ds = speed(dy) - speed(ref)
    err = (
        1.5 * robust(delta)
        + 0.65 * robust(delta.diff(dim=2))
        + 0.9 * robust(dy - ref)
        + 1.66 * robust(ds)
        + 0.18 * robust(delta[:, :, -1])
        + 0.45 * robust((depth(y) - depth(target)).relu())
        + 0.15 * robust(delta.diff(n=2, dim=2))
        + 0.35 * robust((dy - ref).diff(dim=1))
        + 1.5 * robust(ds.mean(1))
    )
    return err, delta.detach().norm(dim=3).mean()


def train(out, steps):
    if steps < 12:
        raise ValueError("Use at least 12 updates")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = perf_counter()
    tr, va = dataset(range(12)), dataset([21, 22])
    torch.manual_seed(3215)
    net = Predictor().cuda()
    lr = torch.tensor(0.0008, device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr, fused=True, capturable=True, weight_decay=0.0001
    )

    @torch.no_grad()
    def validation():
        state = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(772)
        mm = loss(net, va, 32, 1024, False)[1].item()
        torch.cuda.set_rng_state(state)
        return mm

    print("Initial validation mm", validation(), flush=True)
    step, best, history = 0, float("inf"), []
    for horizon, end in [
        (4, steps // 6),
        (8, steps // 3),
        (16, 2 * steps // 3),
        (24, steps),
    ]:

        def update(horizon=horizon):
            opt.zero_grad(set_to_none=True)
            err, mm = loss(net, tr, horizon)
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            return err, mm

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                update()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _, mm = update()
        while step < end:
            lr.fill_(0.00002 + 0.00078 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            graph.replay()
            step += 1
            if step == 1 or step == end or step % (steps // 12) == 0:
                val = validation()
                if not math.isfinite(val):
                    raise FloatingPointError(step)
                history.append(
                    {
                        "step": step,
                        "horizon": horizon,
                        "train_mm": mm.item(),
                        "val32_mm": val,
                    }
                )
                print(history[-1], flush=True)
                if val < best:
                    best, best_step = val, step
                    np.savez(
                        out / "procedural.npz",
                        **{
                            k: v.detach().cpu().numpy()
                            for k, v in net.state_dict().items()
                        },
                    )
        del graph
    report = {
        "initialization": "random",
        "seed": 3215,
        "steps": steps,
        "warmup_updates": 16,
        "best_step": best_step,
        "sha256": hashlib.sha256((out / "procedural.npz").read_bytes()).hexdigest(),
        "parameters": sum(x.numel() for x in net.parameters()),
        "history": history,
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Elapsed seconds", perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/trained"))
    parser.add_argument("--steps", type=int, default=12000)
    args = parser.parse_args()
    train(args.out, args.steps)
