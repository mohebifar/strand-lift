# Licenses and provenance

## Included

The original StrandLift Python and CUDA sources, procedural generator, trained parameters and benchmark tables are distributed under the [Apache License 2.0](../LICENSE). The license permits commercial as well as research use, subject to its conditions. Preserve the license and relevant notices when redistributing and identify changes to modified files. See [the full license](https://www.apache.org/licenses/LICENSE-2.0) for terms, patent provisions and limitations.

| Artifact | Source |
|---|---|
| `weights/procedural.npz` | Trained from a random initialization by [train.py](../strandlift/train.py). The archive has six numeric tensors and no optimizer or dataset. |
| `weights/training.json` | Training configuration, validation history and SHA-256 digest. |
| `benchmarks/procedural/` | Measurements from [benchmark.py](../strandlift/benchmark.py) on generated cases. |

The release contains no third-party character packages, recorded motions, licensed grooms, engine source, pretrained models from other projects or paper checkpoint. The procedural release uses a separate training and evaluation pipeline. Authors of new datasets are responsible for checking rights to their own inputs.

## Installed separately

| Component | Role | Terms |
|---|---|---|
| Python | Interpreter and standard library | [PSF license](https://docs.python.org/3/license.html) |
| NumPy | Arrays and serialization | [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| PyTorch | Training, memory and CUDA graphs | [PyTorch license and notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| NVIDIA driver and CUDA Toolkit | CUDA execution and NVRTC compilation | [NVIDIA driver terms](https://www.nvidia.com/en-us/drivers/nvidia-license/) and [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) |

Install compatible versions from their distributors. The repository does not bundle these binaries, headers or packages. Check the licenses and notices for the exact versions before repackaging a runtime.
