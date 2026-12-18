"""Stateful 30 Hz CUDA solver. One graph replay per simulation update."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .contact import fit, packed
from .device import Fields, ptr, scalar

MODES = ("raw", "ears", "display", "protect", "motion", "combined", "full")
WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "procedural.npz"


def oct8(v):
    """Two-byte octahedral unit vectors, reserving code 255."""
    length = np.abs(v).sum(-1, keepdims=True)
    if not np.isfinite(v).all() or np.any(length < 1e-9):
        raise ValueError("Every link and chord must be finite and nonzero")
    u = v / length
    xy = u[:, :, :2]
    uv = np.where(u[:, :, 2:] < 0, np.copysign(1 - np.abs(xy[:, :, ::-1]), xy), xy)
    code = np.rint(uv * 127 + 127).astype(np.int32)
    return code[:, :, 0] | (code[:, :, 1] << 8)


def load_model(path=WEIGHTS):
    path = Path(path)
    if path == WEIGHTS:
        record = json.loads(path.with_name("training.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
    model = {}
    with np.load(path, allow_pickle=False) as data:
        for layer, (width, depth) in enumerate(((64, 176), (64, 64), (48, 64))):
            for part, shape in (("weight", (width, depth)), ("bias", (width,))):
                key = f"layers.{layer * 2}.{part}"
                value = data[key]
                if (
                    value.shape != shape
                    or value.dtype != np.float32
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"Invalid tensor {key}")
                model[key] = value
        if set(data.files) != set(model):
            raise ValueError("Unexpected checkpoint fields")
    return model


def gpu(x, dtype):
    return torch.as_tensor(
        np.ascontiguousarray(x), device="cuda", dtype=dtype
    ).contiguous()


class StrandLift(Fields):
    """One simulation per instance. The returned GPU output is reused on the next call."""

    def __init__(
        self, rest, vertices, triangles, mode="ears", weights=WEIGHTS, settled=None
    ):
        rest = np.asarray(rest, dtype=np.float64)
        n = len(rest)
        if rest.shape != (n, 25, 3) or n < 4 or n % 4 or mode not in MODES:
            raise ValueError(
                "Expected N x 25 x 3, N a positive multiple of four, and a supported mode"
            )
        if not np.isfinite(rest).all():
            raise ValueError("Expected finite coordinates")
        super().__init__(n, vertices, triangles)
        self.mode = mode
        self.layers = [gpu(v, torch.float16) for v in load_model(weights).values()]
        self.drive = torch.zeros((3, 7), device="cuda", dtype=torch.float32)
        self.out = torch.empty((n, 25, 3), device="cuda", dtype=torch.float64)
        # Output is dead at entry. Reuse the same bytes for all three matrix products.
        scratch = self.out.view(torch.float16).flatten()
        self.a0, self.a1 = scratch[: 176 * n], scratch[176 * n :]
        self.velocity = torch.empty((n, 8, 3), device="cuda", dtype=torch.float16)
        self.memory = torch.empty((n, 20), device="cuda", dtype=torch.float16)
        self.eq = torch.empty_like(self.velocity)
        self.stats = torch.zeros(4, device="cuda", dtype=torch.int32)
        self.pins = gpu(rest[:, :2], torch.float64)
        edges = np.diff(rest[:, 1:], axis=1)
        ell = np.rint(np.linalg.norm(edges, axis=2) * 2e6)
        if ell.min() <= 0 or ell.max() >= 65536:
            raise ValueError("Link lengths must fit the 0.5 micrometre length encoding")
        code = oct8(edges)
        if mode == "full":
            self.ell = gpu(ell.astype("u2").view("i2"), torch.int16)
            self.rest = gpu(code.astype("u2").view("i2"), torch.int16)
            self.index = torch.arange(n, device="cuda", dtype=torch.int32)
            self.dirs = torch.empty_like(self.rest)
            self.nodes = rest[:, 3::3].copy()
            header = [
                self.dirs,
                self.rest,
                None,
                None,
                None,
                self.ell,
                None,
                self.index,
                None,
                None,
                self.velocity,
                self.eq,
                self.memory,
                self.pins,
                self.pressure,
                self.drag,
                self.skin,
                self.skin,
                self.stats,
            ]
        else:
            self.detail = gpu(
                (code.astype("u4") + (ell.astype("u4") << 16)).view("i4"), torch.int32
            )
            xy = np.stack([code & 255, code >> 8], 2) / 127.0 - 1.0
            z = 1.0 - np.abs(xy).sum(2, keepdims=True)
            xyz = np.concatenate(
                [np.where(z < 0, np.copysign(1 - np.abs(xy[:, :, ::-1]), xy), xy), z], 2
            )
            unpacked = xyz * (ell / 2.0e6 / np.linalg.norm(xyz, axis=2))[:, :, None]
            chords = np.add.reduceat(
                unpacked, [0, 2, 5, 8, 11, 14, 17, 20], axis=1
            ).astype("e")
            self.nodes = rest[:, 1:2] + chords.astype("f").cumsum(1)
            self.rest = gpu(chords, torch.float16)
            self.dirs = torch.empty((n, 8), device="cuda", dtype=torch.int16)
            header = [
                self.dirs,
                self.rest,
                self.eq,
                self.velocity,
                self.memory,
                self.pins,
                self.detail,
                self.skin,
                self.skin,
                self.pressure,
                self.drag,
                self.stats,
            ]
            self._surfaces(np.asarray(vertices))
        h = np.zeros(512, "u1")
        addresses = [t.data_ptr() if t is not None else 0 for t in header] + [n]
        h.view("u8")[: len(addresses)] = addresses
        if mode == "full":
            h[448:].view("f")[:8] = [0, 0, 0, 0, 0.85, 0.00265, 0, 0]
        self.header = gpu(h, torch.uint8)
        self.reset(rest if settled is None else settled)
        self.graph = self.record(self._step)

    def _surfaces(self, vertices):
        self.ears = (scalar * 8)(*packed(fit(vertices)))
        x, y, z = vertices.T
        mask = (np.abs(x) < 0.022) & (z > 0.004) & (z < 0.067)
        if not mask.any() or -y[mask].min() <= 0.036:
            raise ValueError(
                "Front surface is missing. Expected -Y forward, Z up, in metres"
            )
        shape = [
            -0.036,
            0.044,
            0.078 * 0.97,
            (-float(y[mask].min()) - 0.036) * 0.97,
            0.116 * 0.97,
        ]
        active = self.mode in ("protect", "combined")
        readout = active or self.mode == "display"
        motion = self.mode in ("motion", "combined")
        self.face = (scalar * 5)(*(shape if readout else [0.0] * 5))
        self.tune = (scalar * 11)(
            *shape,
            0.0,
            0.0,
            45.0,
            float(active),
            20.0 if motion else 0.0,
            0.8 if motion else 0.0,
        )
        self.gain, self.carry = (1.15, 0.74) if motion else (1.0, 0.85)

    def reset(self, settled):
        if isinstance(settled, torch.Tensor):
            settled = settled.detach().cpu().numpy()
        settled = np.asarray(settled, dtype=np.float64)
        if settled.shape != (self.n, 25, 3) or not np.isfinite(settled).all():
            raise ValueError("Invalid initial positions")
        pose = (
            settled
            if self.mode == "full"
            else settled[:, [0, 1, 3, 6, 9, 12, 15, 18, 21, 24]]
        )
        state = oct8(np.diff(pose[:, 1:], axis=1)).astype("u2").view("i2")
        self.dirs.copy_(gpu(state, torch.int16))
        self.eq.copy_(gpu(settled[:, 3::3] - self.nodes, torch.float16))
        self.velocity.zero_()
        self.memory.zero_()
        self.stats.zero_()

    def _step(self):
        n, L, h = self.n, self.launch, self.header
        self.build()
        self.pressure.zero_()
        full = self.mode == "full"
        if full:
            L("drive13", 21, h, self.drive)
            L("deposit13", n * 32, h, self.pressure)
        else:
            L("deposit17", n * 8, h, self.pressure)
        self.couple()
        if full:
            L("feature15", n * 32, h, 0, n, self.a0)
        else:
            L("feature17", n * 8, h, 0, n, self.a0, self.drive, 0)
        x, y = self.a0, self.a1
        for j, fn in enumerate(("input_layer", "hidden_layer", "output_layer")):
            L(
                fn,
                ((n + 31) // 32) * 64,
                x,
                self.layers[2 * j],
                self.layers[2 * j + 1],
                y,
                n,
            )
            x, y = y, x
        if full:
            L("finish15", n * 32, h, 0, n, x, 0.42, 1.0, 0.00325)
            L("gather13", n * 32, h, ptr(), n, self.out)
        else:
            L(
                "finish26",
                n * 8,
                h,
                0,
                n,
                x,
                self.drive,
                0,
                0.00325,
                0.42,
                self.gain,
                self.carry,
                self.tune,
            )
            if self.mode == "raw":
                L("gather17", n * 32, h, n, ptr(), self.out)
            else:
                L("view26", n * 32, h, n, ptr(), self.out, self.ears, self.face)

    def step(self, drive, vertices=None):
        if drive.shape != self.drive.shape:
            raise ValueError("Expected a 3 x 7 inertial map")
        self.drive.copy_(drive)
        if vertices is not None:
            if vertices.shape != self.vertices.shape:
                raise ValueError("Changing mesh topology is unsupported")
            self.vertices.copy_(vertices)
        self.graph.replay()
        return self.out
