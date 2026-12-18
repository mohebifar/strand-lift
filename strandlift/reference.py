"""Procedural teacher. 20 substeps, 64 relaxed block descent sweeps per substep."""

import torch

from .device import Fields


class Rods(Fields):
    def __init__(self, rest, vertices, triangles, iterations=64):
        super().__init__(len(rest), vertices, triangles)
        if len(rest) < 1 or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("Positive strand and iteration counts required")
        self.build()
        self.iterations = iterations
        self.rest = torch.as_tensor(
            rest, device="cuda", dtype=torch.float32
        ).contiguous()
        if self.rest.shape != (self.n, 25, 3) or not torch.isfinite(self.rest).all():
            raise ValueError("Expected finite N x 25 x 3 rest positions")
        if self.rest.diff(dim=1).norm(dim=2).min().item() < 1.0e-8:
            raise ValueError("Degenerate link in rest pose")
        self.x = self.rest.clone()
        self.v = torch.zeros_like(self.x)
        self.q = torch.zeros((self.n, 24, 4), device="cuda", dtype=torch.float32)
        self.q[:, :, 3] = 1
        self.drive = torch.zeros(20, 3, 7, device="cuda", dtype=torch.float32)
        self.drive[:, 2, 6] = -9.81
        self.planes = torch.empty((self.n, 25, 4), device="cuda", dtype=torch.float32)
        self.graph = self.record(self._step)

    def _step(self):
        for j in range(20):
            self.pressure.zero_()
            self.launch(
                "scatter", self.n * 25, self.n * 25, self.x, self.v, self.pressure
            )
            self.couple()
            self.launch(
                "rod04",
                self.n * 32,
                self.n,
                self.rest,
                self.x,
                self.v,
                self.q,
                self.skin,
                self.drive[j],
                self.pressure,
                self.drag,
                self.iterations,
                5.0e-5,
            )

    def settle(self):
        for _ in range(15):
            self.graph.replay()
        self.v.zero_()
        return self.x.clone()

    def step(self, drive):
        if drive.shape != self.drive.shape:
            raise ValueError("Expected 20 x 3 x 7 substep inputs")
        self.drive.copy_(drive)
        self.graph.replay()
        return self.x

    def contacts(self):
        self.launch("planes", self.n * 25, self.n * 25, self.x, self.skin, self.planes)
        return self.planes
