"""Check the archived artifacts on CPU and exercise native kernels when available."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from strandlift.benchmark import summarize
from strandlift.reference import Rods
from strandlift.scene import bust, hair, motion
from strandlift.solver import MODES, StrandLift, load_model
from strandlift.train import Predictor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "procedural"


def rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


class Artifacts(unittest.TestCase):
    def test_fixture(self):
        points, faces = bust()
        self.assertEqual(len(points) * 2 - 4, len(faces))
        edges = np.concatenate([faces[:, [j, (j + 1) % 3]] for j in range(3)])
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertTrue((counts == 2).all())
        for style in ("bob", "straight", "wave", "curl"):
            x = hair(64, seed=33, style=style)
            self.assertEqual(x.shape, (64, 25, 3))
            self.assertTrue((np.linalg.norm(np.diff(x, axis=1), axis=2) > 0).all())
        sub, avg, R, p = motion(33, 60)
        self.assertEqual(sub.shape, (60, 20, 3, 7))
        self.assertEqual(avg.shape, (60, 3, 7))
        self.assertEqual(p.shape, (60, 3))
        np.testing.assert_allclose(
            R @ R.transpose(0, 2, 1), np.tile(np.eye(3), (60, 1, 1)), atol=1e-10
        )

    def test_checkpoint(self):
        model = load_model()
        self.assertEqual(sum(t.size for t in model.values()), 18608)
        net = Predictor()
        net.load_state_dict({k: torch.from_numpy(v) for k, v in model.items()})
        y, mem = net(torch.zeros(1, 156), torch.zeros(1, 20))
        self.assertEqual(tuple(y.shape), (1, 8, 3))
        self.assertTrue(torch.isfinite(y).all() and torch.isfinite(mem).all())
        record = json.loads((ROOT / "weights" / "training.json").read_text())
        cfg = json.loads((RESULTS / "config.json").read_text())
        self.assertEqual(record["sha256"], cfg["weights_sha256"])

    def test_reports(self):
        scores, timings = rows("scores.csv"), rows("times.csv")
        self.assertEqual(len(scores), 4 * 7 * 60)
        self.assertEqual(len(timings), len(scores) * 10)
        data = summarize(scores, timings)
        saved = rows("summary.csv")
        self.assertEqual(len(saved), len(data))
        for actual, expected in zip(data, saved):
            for k, v in actual.items():
                if isinstance(v, str):
                    self.assertEqual(v, expected[k])
                else:
                    self.assertAlmostEqual(float(v), float(expected[k]), places=7)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
    "Ampere or newer CUDA GPU required",
)
class CUDA(unittest.TestCase):
    def test_replay(self):
        rest = hair(68)
        body, tri = bust()
        teacher = Rods(rest, body, tri)
        initial = teacher.settle()
        sub, avg, *_ = motion(33, 3)
        self.assertTrue(
            torch.isfinite(teacher.step(torch.tensor(sub[0], device="cuda"))).all()
        )
        inputs = torch.tensor(avg, device="cuda")
        for mode in MODES:
            with self.subTest(mode=mode):
                sim = StrandLift(rest, body, tri, mode, settled=initial)
                for drive in inputs:
                    y = sim.step(drive)
                expected = y.clone()
                self.assertTrue(torch.isfinite(y).all())
                np.testing.assert_array_equal(y[:, :2].cpu().numpy(), rest[:, :2])
                lengths = np.linalg.norm(np.diff(rest, axis=1), axis=-1).sum(1)
                np.testing.assert_allclose(
                    y.diff(dim=1).norm(dim=-1).sum(1).cpu().numpy(), lengths, atol=6e-6
                )
                sim.reset(initial)
                for drive in inputs:
                    y = sim.step(drive)
                self.assertTrue(torch.equal(y, expected))

    def test_tensor_core_layers(self):
        n = 36
        sim = StrandLift(hair(n), *bust())
        x = torch.randn((n, 176), device="cuda", dtype=torch.float16) * 0.2
        for i, name in enumerate(("input_layer", "hidden_layer", "output_layer")):
            w, b = sim.layers[2 * i : 2 * i + 2]
            out = torch.empty((n, len(b)), device="cuda", dtype=torch.float16)
            sim.launch(name, 128, x, w, b, out, n)
            expected = torch.nn.functional.linear(x, w, b)
            if i < 2:
                expected = torch.nn.functional.silu(expected)
            torch.testing.assert_close(out, expected, atol=0.002, rtol=0.005)
            x = out
