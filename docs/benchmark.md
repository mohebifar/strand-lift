# Procedural benchmark

[Run configuration](../benchmarks/procedural/config.json) · [Per-frame scores](../benchmarks/procedural/scores.csv) · [Raw timings](../benchmarks/procedural/times.csv) · [All summaries](../benchmarks/procedural/summary.csv)

## Reproduce

```sh
python -m strandlift.benchmark --strands 120000 --frames 60 --replays 10 --out runs/full
```

The recorded system used Windows, an RTX 4090, Python 3.12.9, NumPy 2.5.5 and PyTorch 2.14.1+cu130. The kernels compile locally with NVRTC. Clock rates, driver, system load, compiler and method selection can affect timings. Use the same modes, strand count and replay count when comparing runs.

## Pooled results

| Mode | Mean ms | p95 ms | Updates/s | Mean mm | Free mm | Tip mm | >2 mm | >4 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 0.892 | 1.004 | 1,121 | 10.22 | 11.11 | 22.92 | 548,510 | 112,435 |
| ears | 1.012 | 1.186 | 988 | 10.20 | 11.08 | 22.92 | 0 | 0 |
| display | 1.000 | 1.142 | 1,000 | 10.24 | 11.13 | 22.94 | 0 | 0 |
| protect | 0.992 | 1.149 | 1,008 | 10.35 | 11.25 | 23.18 | 0 | 0 |
| motion | 0.995 | 1.141 | 1,005 | 15.49 | 16.84 | 35.56 | 0 | 0 |
| combined | 1.036 | 1.179 | 965 | 15.79 | 17.17 | 36.16 | 0 | 0 |
| full | 1.402 | 1.517 | 713 | 10.24 | 11.13 | 22.81 | 0 | 0 |

The first six modes share a compact eight-chord state and the same checkpoint. All modes include motion prediction, volumetric coupling and body contact.

| Mode | What changes |
|---|---|
| raw | Reconstruct detailed strands without an extra output correction. |
| ears | Correct reconstructed points against the mesh field and fitted ear regions. |
| display | Add a facial ellipsoid to the output correction. |
| protect | Also apply facial protection to seven dynamic sites. |
| motion | Apply a gated rotational adjustment and change gain and velocity retention in the ears configuration. |
| combined | Apply that motion adjustment in the protect configuration. |
| full | Store 23 individual free link directions and use the full link update without the extra ear or face correction. |

We chose `ears` as the default after looking at these results. The average positional difference between the fastest four compact modes without the rotation adjustment is small compared with the errors themselves. The rotation adjustment raised error, particularly on the bob clip. The full state had the smallest pooled tip error. These are descriptive results from four clips. The timing replays do not increase the number of independent motions.

## Inputs and reference

| Style | Seed | Mean error with ears | Updates/s with ears |
|---|---:|---:|---:|
| Bob | 31 | 9.26 mm | 1,076 |
| Straight | 32 | 11.40 mm | 944 |
| Wave | 33 | 12.88 mm | 937 |
| Curl | 34 | 7.26 mm | 1,007 |

Each clip contains 60 steps at 30 Hz. A single procedural bust at unit scale rotates and translates. Head and shoulders move together. The mesh stays fixed in head coordinates. The rod reference takes 20 substeps per frame at 600 Hz and runs 64 local position and orientation sweeps per substep. It settles under gravity for 15 frames before the motion starts. All modes begin from its settled positions with zero velocity. The reference and predictor use different temporal sampling of the same analytic drive. The reference uses the same collision field model. It cannot independently validate the field.

## Scoring

For every point, compute Euclidean distance to its corresponding reference point in millimetres. `mean_mm` includes both pins, `free_mm` excludes them and `tip_mm` uses the last point. Average over strands and frames. `length_max_mm` gives the largest absolute difference in total arc length relative to rest. The maximum for `ears` was 0.00333 mm. The benchmark also checks exact pin positions.

The last columns count free point samples with signed gaps below −2 and −4 mm across 662,400,000 samples per mode. A repeated penetration can count in multiple frames. The signed distance comes from the 6.25 mm body grid used by the solver. Zero means no sampled gap exceeded the threshold on that grid. These checks can miss surface detail, crossings between adjacent points or between frames, and hair–hair intersections. They do not measure exact triangle penetration.

## Timing

Each mode runs two full warmup replays and ten timed replays per clip. The harness shuffles mode order at each frame, starts the host clock, stages the drive and vertices from GPU memory, replays the CUDA graph and synchronizes before stopping the clock. Every replay must finish with the exact output obtained during scoring.

Timing covers the collision grid rebuild, volume field, neural layers, constraints, reconstruction and writing all 3 million positions. Setup, compilation, settling, reference generation, host uploads, scoring, readback and drawing are excluded. The summary uses 2,400 timed calls per mode. Updates/s is 1,000 divided by pooled mean milliseconds. It measures simulation throughput, independent of the 30 Hz physical step.

The archive describes this procedural release only. It cannot support comparisons to other methods measured on different data or hardware.
