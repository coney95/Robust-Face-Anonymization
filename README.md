# Robust Face Anonymization via Adversarial Watermarking in Diffusion Models

This repository provides reference implementations of selected components from the study. The public editor suppresses identity cues in face images. A watermark lets the service check whether a query matches its registered marker. Identity information for restoration resides in a protected mapper. The marker itself carries no facial identity.

## Architecture

The image and conditioning streams have separate projections and residual updates. Joint attention lets the two streams exchange information.

![Dual-stream MM-DiT block showing the separate projections and shared attention](figures/mmdit.png)

## Run the example

Use a Python 3.10 environment. The example and unit tests use synthetic tensors and require no face images or checkpoints.

```bash
python -m pip install -r requirements.txt
python examples/marker_gate.py
python -m unittest discover -s tests -v
```

The example compares three synthetic ten-bit queries with a reference marker at a 90% agreement threshold. A query exactly at the threshold passes.

```text
100% bit agreement -> accept
90% bit agreement -> accept
80% bit agreement -> reject
```

## Code guide

| Component | Source |
| --- | --- |
| Flow interpolation and numerical solvers | [diffusion](src/privacy_reconstruction/diffusion) |
| Reciprocal angular loss and two hinge alternatives | [identity.py](src/privacy_reconstruction/losses/identity.py) |
| Compact transformer for tensor-level experiments | [compact_mmdit.py](src/privacy_reconstruction/models/compact_mmdit.py) |
| FLUX interface and token packing | [flux_pretrained.py](src/privacy_reconstruction/models/flux_pretrained.py) |
| Latent marker embedding and extraction | [watermark.py](src/privacy_reconstruction/models/watermark.py) |
| Authorization decision and latent restoration modules | [restoration.py](src/privacy_reconstruction/models/restoration.py) |
| Temporal refiners | [temporal.py](src/privacy_reconstruction/models/temporal.py) |

## Results reported in the manuscript

| Evaluation | Measure | Reported result |
| --- | --- | --- |
| Original image evaluation | Unauthorized Rank-1 identification | Below 1.5% |
| Original image evaluation | SSIM / PSNR | 0.854 / 28.90 dB |
| 5,000 matched queries | Marker acceptance | 4,747 / 5,000 (94.94%) |
| 5,000 matched queries | End-to-end restoration Rank-1, W600K-R50 | 94.84% |
| 5,000 matched queries | End-to-end restoration Rank-1, MobileFaceNet | 93.32% |
| 100,000 mismatched queries | Observed false acceptances | 0 / 100,000 |

End-to-end Rank-1 counts a rejected matched query as a failure. The separate marker-only evaluation on 19,962 CelebA test images measured 95.71% acceptance.

### Diversity experiment

![t-SNE plots for two sets of source identities with and without the diversity penalty](figures/diversity.png)

Panels (a) and (c) omit the diversity penalty. Panels (b) and (d) include it. Each color denotes a source identity.

## Scope and dependencies

The release includes reconstructed research modules, adapters, and component tests. The example illustrates the authorization decision only. Reproducing the reported metrics requires the original training and evaluation pipelines, datasets, trained checkpoints, and server-side mapper state, which are outside this release.

The core tests were run with Python 3.10 and PyTorch 2.7.1. Optional modules have additional requirements. The Mamba refiner needs a compatible CUDA environment and `mamba_ssm`. Its test checks how the missing dependency is handled when Mamba is unavailable. The CelebA loader uses Pillow and torchvision. Some model adapters require external x-flux code, ONNX models, or separately obtained weights. No datasets or third-party weights are bundled.
