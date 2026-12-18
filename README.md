# StrandLift

**Simulate dense hair with a small recurrent network and CUDA constraints.** Each strand has 25 points. A shared network predicts motion at eight points, then a physics step corrects the motion and reconstructs the full strand. Two points stay fixed at the scalp.

[Model card](MODEL_CARD.md) · [Benchmark protocol](docs/benchmark.md) · [Raw results](benchmarks/procedural) · [Licenses](docs/licenses.md)

This research release contains a **new checkpoint trained from scratch on procedural scenes**. The character, hair and motion come from [scene.py](strandlift/scene.py). The paper used different characters, motions and weights. Use the numbers below only for this release.

## Run the solver

Use a 64-bit Python environment, a CUDA-enabled build of [PyTorch](https://pytorch.org/get-started/locally/), and an NVIDIA GPU with compute capability 8.0 or newer. Install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) with NVRTC support for your GPU. Windows uses `CUDA_PATH` to locate the NVRTC DLL in `bin`. Linux needs `libcuda.so.1` and `libnvrtc.so` on the loader path and has not been tested. Use one GPU and the default PyTorch float32 settings.

Run from the repository root in an activated environment. Install the CUDA build of PyTorch first.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m strandlift.benchmark --styles wave --modes ears --strands 2048 --frames 8 --replays 1 --out runs/smoke
```

The first simulation compiles CUDA kernels. The small run checks the installation. Use the full benchmark for performance comparisons. CPU-only environments can run the artifact tests.

### Minimal example

```python
import torch
from strandlift.scene import bust, hair, motion
from strandlift.solver import StrandLift

vertices, faces = bust()
rest = hair(4096, seed=33, style="wave")
solver = StrandLift(rest, vertices, faces)
_, drives, _, _ = motion(seed=33, frames=60)
for drive in torch.as_tensor(drives, device="cuda"):
    positions = solver.step(drive)
print(positions.shape)  # [4096, 25, 3]
```

This example starts at rest. The benchmark starts both methods from a settled state. See [input and output conventions](MODEL_CARD.md#using-the-solver) before supplying your own data.

## Reproduce the release

```sh
python -m strandlift.benchmark --out runs/benchmark
python -m strandlift.train --steps 12000 --out runs/trained
python -m strandlift.benchmark --weights runs/trained/procedural.npz --out runs/retrained
```

Training generates its own references. No download or existing weights are required. Choose new output directories for each training and benchmark run. Use `--help` to select a smaller workload. The full benchmark holds the rod reference and all selected modes in memory.

## Results on one RTX 4090

Four 60-frame clips, 120,000 strands, one 30 Hz simulation step per update. Timing includes the synchronized solver call and full position output. It excludes rendering and reference generation.

| Mode | Updates/s | Mean error | Tip error | Free points deeper than 4 mm |
|---|---:|---:|---:|---:|
| Raw reconstruction | 1,121 | 10.22 mm | 22.92 mm | 112,435 |
| **Ear correction (default)** | **988** | **10.20 mm** | **22.92 mm** | **0** |
| Face and ear correction | 1,000 | 10.24 mm | 22.94 mm | 0 |
| Full link state | 713 | 10.24 mm | 22.81 mm | 0 |

The corrected modes registered zero deep samples on the solver's own 6.25 mm grid. That check can miss crossings. The [seven-mode comparison](docs/benchmark.md) also reports two rotation adjustments that increased error. The default was chosen after reviewing these four clips.

## License

[Apache License 2.0](LICENSE) covers the original code, weights and benchmark artifacts in this repository. Dependencies have [separate terms](docs/licenses.md).
