# VestEdit

VestEdit is a lightweight, model-agnostic velocity refinement module for text-guided video editing with flow-matching or diffusion-style samplers.

It refines the source-to-target edit velocity before each sampler update, with three mechanisms:

1. **Semantic support estimation** identifies where an edit should occur from conditional prediction disagreement, edit magnitude, and accumulated latent drift.
2. **Source-guided temporal projection** projects the edit velocity onto a low-frequency basis of a frame-similarity graph built from the source-video latent.
3. **Energy redistribution and background anchoring** preserve local edit strength while pulling unedited areas back toward the source latent after every update.

This repository intentionally contains only the VestEdit core module. It does **not** include FiVE-Bench, Wan-Edit, model code, model weights, datasets, videos, experiment outputs, evaluation scripts, or personal paths.

## Installation

```bash
pip install -e .
```

The only runtime dependency is PyTorch.

## Minimal use

```python
from vestedit import VestEditConfig, VestEditVelocityRefiner

config = VestEditConfig()
refiner = VestEditVelocityRefiner(config)
refiner.prepare_source(source_clean_latent)

corrected_delta, support_mask, stats = refiner.refine_velocity(
    raw_delta=raw_delta,
    cond_src=conditional_source_prediction,
    cond_tgt=conditional_target_prediction,
    source_clean_latent=source_clean_latent,
    edited_latent=current_edited_latent,
    previous_mask=previous_mask,
    previous_velocity=previous_velocity,
    step_ratio=step_ratio,
)

candidate_latent = scheduler_step(corrected_delta, current_edited_latent)
next_edited_latent = refiner.anchor_background(
    candidate_latent, source_clean_latent, support_mask, step_ratio
)
```

See [INTEGRATION.md](INTEGRATION.md) for the required tensor convention and sampler integration.

## Reproducibility scope

The default configuration is the released implementation setting. Benchmark claims require rerunning the target benchmark with a matched baseline: sampling steps, skipped steps, guidance scales, frame count, seed policy, resolution, and checkpoints must be identical.

## License

No license has been selected in this export. Before publishing publicly, the copyright holder must add an explicit license; see [LICENSE-STATUS.md](LICENSE-STATUS.md).
