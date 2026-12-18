# StrandLift procedural checkpoint

[Weights](weights/procedural.npz) · [Training history](weights/training.json) · [Training code](strandlift/train.py) · [Evaluation](docs/benchmark.md)

This model approximates the motion of procedural hair attached to a moving, rigid bust. It is intended for research on learned strand dynamics. It has no character, groom or motion dependencies beyond the generator in this repository. Its performance on real grooms, articulated shoulders and long sequences is unknown.

## What the network does

One shared multilayer perceptron processes each strand independently. It takes 176 values, including 20 recurrent values, and has two 64-unit SiLU layers. Of 48 outputs, 24 predict three displacement components at eight sites, 20 update memory and four are unused padding. The six float32 tensors contain 18,608 parameters. Inference converts them to half precision. The 76,014-byte archive contains weights only. Solver state, grids, output buffers and CUDA context memory are additional costs.

| Input | Values |
|---|---:|
| Rest positions and offsets from rest to initial equilibrium | 48 |
| Position relative to equilibrium and displacement since last step | 48 |
| Head motion evaluated at rest sites | 24 |
| Reserved material channels, set to zero | 4 |
| Local contact normal features and signed gaps | 32 |
| Recurrent state | 20 |

The CUDA solver computes density, pressure and drag, samples the body surface and projects length constraints. Its compact modes store eight chord directions per strand. The reconstruction restores the detailed rest links and can correct contact at output without feeding that correction into the next step. The solver reuses the output allocation for intermediate neural activations. See [the kernels](strandlift/cuda/predict.cuh) and [the Python driver](strandlift/solver.py).

## Training

* Random initialization with PyTorch seed 3215. No imported checkpoint, motion capture, scanned surface or external simulation cache.
* Each motion seed generates four 60-frame clips with 1,536 strands each. The styles are bob, straight, wave and curl. Body and hair scale cycle through 0.94, 1.0 and 1.05. Training uses seeds 0–11 (48 clips). Validation uses seeds 21–22 (8 clips).
* [The rod solver](strandlift/reference.py) provides positions and contact planes. The optimizer samples batches of 512 strand windows. Rollout lengths increase from 4 to 8, 16 and 24 frames. Training uses a differentiable approximation with local plane contacts and a straight-through correction for reach.
* AdamW uses a cosine schedule from 0.0008 toward 0.00002, weight decay 0.0001 and gradient norm clipping at 1. The run used 12,000 scheduled updates plus four optimizer warmups per horizon (16 more). The loss combines position, shape, speed, displacement, temporal variation and contact terms. [The loss function](strandlift/train.py) gives the exact weights.
* A fixed sample of 1,024 validation windows measures 32-frame error at the eight sites. Error fell from 52.41 mm at initialization to 12.90 mm at the selected step, 12,000. The full solver benchmark uses a different state, horizon, density and metric. Its results should be read separately.

The [checkpoint](weights/procedural.npz) has SHA-256 `4b4c5771b1817c8510e367779557d9ba19cf255ffb230affebe2f29dee4d10fb`. The loader disables pickle and checks the tensor names, dimensions, types and finiteness. It checks the bundled checkpoint against the training record. Retraining on another system can change the result.

## Using the solver

* Supply NumPy rest positions of shape `(N, 25, 3)`, with N a positive multiple of four. Positions are in metres in the head frame, +Z up, −Y forward. The first two points are pins. Successive free links use half-micrometre length units in a 16-bit field. Each link and each chord must have nonzero length.
* Use a closed triangle surface with zero-based indices. The grid bounds and protection heuristics assume an adult-sized, centred head in the frame returned by `bust()`. The surface fit is computed once. Arbitrary character coordinates need adaptation.
* Call `StrandLift(rest, vertices, faces, mode="ears", weights=path, settled=initial)`. Omit `weights` for the bundled model. Omit `settled` to start at rest. Use `reset(initial)` to zero velocity and memory and set equilibrium again.
* Pass a float32 CUDA tensor of shape `(3, 7)` to `step`. The rows map position, displacement and a constant into an inertial drive including gravity. See `motion()` in [scene.py](strandlift/scene.py) for the exact finite differences. Use the second return value for StrandLift and the first for the rod solver. A step advances 1/30 second.
* Optional `step(drive, vertices)` updates the surface coordinates without changing connectivity. The output is a reused float64 CUDA tensor of shape `(N, 25, 3)`. Call `.clone()` before the next step to retain a frame. Internal state uses lower precision.

## Limits

The four evaluation cases use different seeds from training, with the same generator and style families. One style per motion confounds style and motion effects. The teacher is a numerical approximation. Pointwise error against it cannot establish perceptual realism. No continuous collision guarantee, generalization to other characters or equivalence to the paper checkpoint has been established.
