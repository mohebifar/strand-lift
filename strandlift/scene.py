"""Procedural training and test fixtures. No character assets or captured motions."""

import numpy as np


def bust(scale=1.0):
    """Closed surface of elliptical rings with procedural shoulders and ears."""
    phi = np.arange(96) * (2 * np.pi / 96)
    w = np.linspace(-1.06, 1.54, 46)
    levels = [
        (-0.30, 0.214, 0.122),
        (-0.20, 0.225, 0.113),
        (-0.157, 0.199, 0.104),
        (-0.132, 0.15, 0.087),
        (-0.103, 0.063, 0.063),
        (-0.074, 0.046, 0.05),
    ]
    levels += [
        (0.055 + 0.115 * np.sin(t), 0.083 * np.cos(t), 0.094 * np.cos(t)) for t in w
    ]
    levels = np.array(levels)
    # Close the ends without a seam or a degenerate fan.
    rings = []
    for z, rx, ry in levels:
        c, s = np.cos(phi), np.sin(phi)
        ear = 0.014 * np.exp(-(((z - 0.042) / 0.034) ** 2) - (s / 0.22) ** 2)
        nose = 0.018 * np.exp(-(((z - 0.039) / 0.024) ** 2) - (c / 0.16) ** 2) * (s < 0)
        rings.append(np.stack([(rx + ear) * c, ry * s - nose, np.full_like(c, z)], -1))
    points = np.concatenate(rings + [np.array([[0, 0, -0.30], [0, 0, 0.17]])])
    faces = []
    m = len(phi)
    for k in range(len(rings) - 1):
        for j in range(m):
            a, b = k * m + j, k * m + (j + 1) % m
            faces.extend([(a, b, a + m), (b, b + m, a + m)])
    for j in range(m):
        k = len(points) - 2 - m
        faces.extend(
            [
                (len(points) - 2, (j + 1) % m, j),
                (len(points) - 1, k + j, k + (j + 1) % m),
            ]
        )
    return (points * scale).astype("f"), np.array(faces, "i")


def hair(n, seed=1, style="wave", scale=1.0):
    """Ellipsoidal cap continuing into a curtain. 25 vertices per strand."""
    rng = np.random.default_rng(seed)
    side = rng.choice([-1.0, 1.0], (n, 1))
    phi = rng.uniform(-0.48, np.pi / 2, (n, 1))
    theta = rng.uniform(0.14, 1.27, (n, 1))
    length, curl = {
        "bob": (0.099, 0.001),
        "straight": (0.218, 0.0),
        "wave": (0.183, 0.010),
        "curl": (0.148, 0.014),
    }[style]
    drop = rng.uniform(0.81, 1.11, (n, 1)) * length
    u = np.linspace(0, 1, 25)
    s = u * (drop + 0.105 * (np.pi / 2 - theta))
    angle = np.minimum(np.pi / 2, theta + s / 0.105)
    down = np.maximum(0, s - 0.105 * (np.pi / 2 - theta))
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    amp = curl * np.minimum(1, down / 0.05)
    radial = np.sin(angle)
    loft = 0.012 * (1 - np.exp(-s / 0.045)) + down * 0.11
    freq = 94 if style == "curl" else 55
    x = (
        side
        * np.cos(phi)
        * ((0.086 + loft) * radial + amp * np.sin(phase + freq * down))
    )
    y = np.sin(phi) * (0.097 + loft) * radial + amp * np.cos(phase + freq * down)
    z = 0.055 + 0.118 * np.cos(angle) - down + 0.007 * (1 - np.exp(-s / 0.028))
    return np.stack([x, y, z], -1) * scale


def motion(seed, frames):
    """Sample an analytic rotating/translating frame at 600 Hz, in SI units."""
    rng = np.random.default_rng(seed)
    t = np.arange(-2, frames * 20 + 1) / 600.0
    f, g, h = rng.uniform(0.7, 2.1, 3)
    a, b, d = rng.uniform(0.65, 1.35, 3)
    ramp = 1 - np.exp(-(np.maximum(t, 0) ** 2) * 42)
    yaw = a * 0.54 * ramp * np.sin(t * 2 * np.pi * f)
    pitch = b * 0.29 * ramp * np.sin(t * 2 * np.pi * g)
    c, s, u, v = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.stack([c, -s * u, s * v, s, c * u, -c * v, c * 0, v, u], -1).reshape(
        -1, 3, 3
    )
    p = ramp[:, None] * np.stack(
        [
            0.077 * d * np.sin(2 * np.pi * h * t),
            0.035 * np.sin(5 * t),
            0.031 * np.sin(4 * np.pi * f * t),
        ],
        -1,
    )

    def sample(jump):
        # Finite difference in the rotating frame. The final column includes gravity.
        hz = 600 / jump
        a = np.exp(-2.5 / hz)
        ids = np.arange(2, frames * 20 + 2, jump)
        rot, pos = R, p
        inv = rot[ids + jump].transpose(0, 2, 1)
        A = (inv @ ((1 + a) * rot[ids] - a * rot[ids - jump]) - np.eye(3)) * hz**2
        B = a * (inv @ rot[ids - jump] - np.eye(3)) * hz**2
        C = (
            inv
            @ (
                ((1 + a) * pos[ids] - a * pos[ids - jump] - pos[ids + jump]) * hz**2
                + [0, 0, -9.81]
            )[:, :, None]
        )
        return np.concatenate((A, B, C), axis=2).astype("f").reshape(frames, -1, 3, 7)

    return sample(1), sample(2).mean(1), R[22::20], p[22::20]
