# DAD location-finding policy architecture audit

Source: ae-foster/dad at `4b1008174e1531d1f14601d83cef481c0f586f36`.

| Operation | Pinned upstream | Run 2 |
|---|---|---|
| Input | Flatten one 1×2 design and concatenate its scalar observation, with design first | Concatenate the two design coordinates and scalar observation, with design first |
| Encoder | Linear 3→256, ReLU, then linear 256→16. The instantiated Softplus is unused | Same layers and activation |
| Pooling | Sum of the 16-dimensional encodings. Empty history uses a length-16 zero vector | Batched sum over the history dimension. Empty history uses zeros for each batch item |
| Emitter | Linear 16→2. Reshape to 1×2 with no output scaling or activation | Linear 16→2. Drop the singleton design dimension for the TorchOED API |
| Empty input parameter | A 1×2 parameter initialized to 0.01 supplies dtype/device for a zero tensor and a prototype for the lazy Pyro delta. Its value never enters the forward output | No prototype or unused parameter. The input history supplies dtype/device |

Sources: [encoder and emitter](https://github.com/ae-foster/dad/blob/4b1008174e1531d1f14601d83cef481c0f586f36/location_finding.py#L31-L66), [location-finding wiring](https://github.com/ae-foster/dad/blob/4b1008174e1531d1f14601d83cef481c0f586f36/location_finding.py#L229-L242), [sum and empty history](https://github.com/ae-foster/dad/blob/4b1008174e1531d1f14601d83cef481c0f586f36/neural/modules.py#L61-L94), and [published command's widths](https://github.com/ae-foster/dad/blob/4b1008174e1531d1f14601d83cef481c0f586f36/README.md#L31-L62).

The run-2 policy already represents the upstream forward function. Batched reduction versus successive sums can change floating-point rounding. Tensor layout and the Pyro prototype do not introduce a different architecture. There is no architecture delta to isolate in run 3. The GPU experiment was not allocated.

## Intra-stage checkpoint equivalence

Frozen driver commit `6c149c3ab9771a341641aea7718e1d8953a24330`. The driver writes a policy, optimizer and CPU/CUDA RNG checkpoint every 2,000 training steps. It publishes the SHA-256 and step in the stage manifest after the checkpoint is in place.

CPU self-check (python reports/p7-dad-location-3/driver.py --self-check, Python 3.14.6 and torch 2.15.0+cpu) passed. The 600-step uninterrupted reference and a 200-step run followed by a checkpoint restore and 400 more steps matched bit-for-bit on all parameters and the training generator state. No GPU was allocated for this check.
