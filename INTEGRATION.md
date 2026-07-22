# Integration guide

## Scope

This package plugs into a video editor that already provides source/target conditional predictions and a scheduler update. It is not a standalone video-generation system.

## Tensor convention

All latent and velocity tensors passed to VestEdit must have shape `[C, T, H, W]`:

- `raw_delta`: target-guided velocity minus source-guided velocity.
- `cond_src`, `cond_tgt`: source and target conditional model predictions before classifier-free guidance.
- `source_clean_latent`: VAE encoding of the unedited source video.
- `edited_latent`: current edited latent state.

They must reside on the same PyTorch device. The source tensor must remain fixed for the full sampling trajectory.

## Sampler insertion point

In a standard source-target velocity-difference editor, replace the direct scheduler call:

```python
raw_delta = guided_target_velocity - guided_source_velocity
next_latent = scheduler.step(raw_delta, timestep, current_latent)
```

with:

```python
corrected_delta, support_mask, _ = refiner.refine_velocity(
    raw_delta=raw_delta,
    cond_src=conditional_source_velocity,
    cond_tgt=conditional_target_velocity,
    source_clean_latent=source_clean_latent,
    edited_latent=current_latent,
    previous_mask=previous_mask,
    previous_velocity=previous_velocity,
    step_ratio=used_edit_steps / total_edit_steps,
)
candidate_latent = scheduler.step(corrected_delta, timestep, current_latent)
next_latent = refiner.anchor_background(
    candidate_latent, source_clean_latent, support_mask,
    step_ratio=used_edit_steps / total_edit_steps,
)
previous_mask = support_mask.detach()
previous_velocity = corrected_delta.detach()
```

For schedulers that expect a batch dimension, add it around the velocity and latent before the scheduler call and remove it afterward.

## What VestEdit changes

VestEdit builds a support mask from semantic disagreement, edit motion, and latent drift. It uses a source-latent frame graph to obtain a temporal low-frequency velocity component, redistributes the original local energy into that direction, and anchors low-support regions to the source latent after each solver step.

The package does not choose prompts, compute classifier-free guidance, encode/decode videos, load weights, or evaluate benchmark metrics. Those responsibilities remain in the host project.

## Important configuration switches

- `enable_spatial_projection`: enables support-mask estimation and spatially selective background anchoring.
- `enable_temporal_projection`: enables frame-graph spectral projection and energy redistribution.
- `replace_temporal_with_naive_avg`: diagnostic-only alternative that uses temporal averaging instead of graph projection.
- `spectral_rank`: number of low-frequency frame-graph basis vectors.

For ablations, change one switch at a time and keep all host-model inference parameters identical.
