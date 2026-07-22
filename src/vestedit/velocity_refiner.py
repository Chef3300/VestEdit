from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import VestEditConfig


class VestEditVelocityRefiner:
    """Refine a video edit velocity while preserving temporal coherence."""

    def __init__(self, config: VestEditConfig):
        self.config = config.clamp_()
        self._cached_basis: Optional[torch.Tensor] = None
        self._cached_norm_adj: Optional[torch.Tensor] = None
        self._cached_source_shape: Optional[Tuple[int, int, int, int]] = None

    def prepare_source(self, source_clean_latent: torch.Tensor) -> None:
        source_shape = tuple(source_clean_latent.shape)
        if self._cached_source_shape == source_shape and self._cached_basis is not None:
            return

        _, frames, _, _ = source_clean_latent.shape
        frame_features = source_clean_latent.mean(dim=(-1, -2)).transpose(0, 1).float()
        frame_features = F.normalize(frame_features, dim=-1, eps=self.config.eps)
        similarity = frame_features @ frame_features.transpose(0, 1)
        similarity = torch.softmax(similarity / self.config.graph_temperature, dim=-1)

        eye = torch.eye(frames, device=source_clean_latent.device, dtype=similarity.dtype)
        adjacency = (1.0 - self.config.graph_mix) * eye + self.config.graph_mix * similarity
        degree = adjacency.sum(dim=-1).clamp_min(self.config.eps)
        inv_sqrt_degree = torch.rsqrt(degree)
        norm_adj = inv_sqrt_degree[:, None] * adjacency * inv_sqrt_degree[None, :]
        laplacian = eye - norm_adj

        _, eigenvectors = torch.linalg.eigh(laplacian)
        self._cached_basis = eigenvectors[:, : min(self.config.spectral_rank, frames)]
        self._cached_norm_adj = norm_adj
        self._cached_source_shape = source_shape

    def refine_velocity(
        self,
        raw_delta: torch.Tensor,
        cond_src: torch.Tensor,
        cond_tgt: torch.Tensor,
        source_clean_latent: torch.Tensor,
        edited_latent: torch.Tensor,
        previous_mask: Optional[torch.Tensor] = None,
        previous_velocity: Optional[torch.Tensor] = None,
        step_ratio: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        self.prepare_source(source_clean_latent)
        mid_focus = max(0.0, min(4.0 * step_ratio * (1.0 - step_ratio), 1.0))
        edge_focus = 1.0 - mid_focus

        if self.config.enable_spatial_projection:
            support = self._build_support_mask(
                raw_delta, cond_src, cond_tgt, source_clean_latent, edited_latent,
                previous_mask, step_ratio,
            )
        else:
            support = torch.ones_like(raw_delta.mean(dim=0, keepdim=True))

        spectral_ratio = self.config.spectral_strength * (0.15 + 0.85 * mid_focus)
        if self.config.replace_temporal_with_naive_avg:
            projected = self._naive_temporal_average(raw_delta)
            redistributed = projected
        elif self.config.enable_temporal_projection:
            projected = torch.lerp(raw_delta, self._spectral_project(raw_delta), spectral_ratio)
            redistributed = self._redistribute_energy(raw_delta, projected)
        else:
            projected = raw_delta
            redistributed = raw_delta

        late_detail_ratio = max(0.0, (step_ratio - 0.35) / 0.65)
        detail_residual = raw_delta - projected
        refined_target = redistributed + (0.04 + 0.08 * edge_focus + 0.08 * late_detail_ratio) * detail_residual
        boost = 1.08 + 0.12 * edge_focus + 0.05 * late_detail_ratio
        correction_mix = 0.08 + 0.10 * mid_focus
        corrected = boost * raw_delta + correction_mix * (0.72 + 0.28 * support) * (refined_target - raw_delta)

        if previous_velocity is not None:
            history_blend = self.config.velocity_history_blend * (0.15 + 0.35 * mid_focus)
            corrected = torch.lerp(corrected, previous_velocity, history_blend)

        raw_norm = raw_delta.float().norm().clamp_min(self.config.eps)
        corrected_norm = corrected.float().norm().clamp_min(self.config.eps)
        max_norm = raw_norm * 1.20
        if corrected_norm > max_norm:
            corrected = corrected * (max_norm / corrected_norm).to(corrected.dtype)

        stats = {
            "mask_mean": float(support.mean().item()),
            "mask_max": float(support.max().item()),
            "delta_norm": float(raw_delta.float().norm().item()),
            "corrected_norm": float(corrected.float().norm().item()),
            "spectral_ratio": float(spectral_ratio),
            "edge_focus": float(edge_focus),
        }
        return corrected, support, stats

    def anchor_background(
        self,
        candidate_latent: torch.Tensor,
        source_clean_latent: torch.Tensor,
        support_mask: torch.Tensor,
        step_ratio: float = 0.0,
    ) -> torch.Tensor:
        mid_focus = max(0.0, min(4.0 * step_ratio * (1.0 - step_ratio), 1.0))
        anchor_strength = self.config.background_anchor * (0.30 + 0.70 * mid_focus)
        background_mix = anchor_strength * (1.0 - support_mask).clamp(0.0, 1.0).pow(3)
        return torch.lerp(candidate_latent, source_clean_latent, background_mix)

    def _build_support_mask(
        self,
        raw_delta: torch.Tensor,
        cond_src: torch.Tensor,
        cond_tgt: torch.Tensor,
        source_clean_latent: torch.Tensor,
        edited_latent: torch.Tensor,
        previous_mask: Optional[torch.Tensor],
        step_ratio: float,
    ) -> torch.Tensor:
        mid_focus = max(0.0, min(4.0 * step_ratio * (1.0 - step_ratio), 1.0))
        edge_focus = 1.0 - mid_focus
        semantic_seed = (cond_tgt - cond_src).abs().mean(dim=0, keepdim=True)
        motion_seed = raw_delta.abs().mean(dim=0, keepdim=True)
        drift_seed = (edited_latent - source_clean_latent).abs().mean(dim=0, keepdim=True)
        support_seed = self._normalize_map(0.67 * semantic_seed + 0.23 * motion_seed + 0.10 * drift_seed)

        flat = support_seed.flatten(2)
        threshold = torch.quantile(flat, max(0.68, self.config.mask_quantile - 0.04 * edge_focus), dim=-1, keepdim=True)
        threshold = threshold.view(support_seed.shape[0], support_seed.shape[1], 1, 1)
        support = self._smooth_mask(torch.sigmoid((support_seed - threshold) * self.config.mask_temperature))
        if previous_mask is not None:
            history_blend = self.config.support_history_blend * (0.15 + 0.35 * mid_focus)
            support = torch.lerp(support, previous_mask, history_blend)
        floor = self.config.mask_floor
        return (support * (1.0 - floor) + floor).clamp(floor, 1.0).to(raw_delta.dtype)

    def _spectral_project(self, raw_delta: torch.Tensor) -> torch.Tensor:
        if self._cached_basis is None or self._cached_norm_adj is None:
            return raw_delta
        channels, frames, height, width = raw_delta.shape
        flat_delta = raw_delta.permute(1, 0, 2, 3).reshape(frames, -1).float()
        projected = self._cached_basis @ (self._cached_basis.transpose(0, 1) @ flat_delta)
        for _ in range(self.config.temporal_passes - 1):
            projected = self._cached_norm_adj @ projected
        return projected.reshape(frames, channels, height, width).permute(1, 0, 2, 3).to(raw_delta.dtype)

    def _redistribute_energy(self, raw_delta: torch.Tensor, projected_delta: torch.Tensor) -> torch.Tensor:
        raw_energy = raw_delta.float().pow(2).mean(dim=0, keepdim=True).sqrt()
        projected_energy = projected_delta.float().pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(self.config.eps)
        energy_matched = projected_delta.float() / projected_energy * raw_energy
        return torch.lerp(projected_delta.float(), energy_matched, self.config.energy_mix).to(raw_delta.dtype)

    def _naive_temporal_average(self, raw_delta: torch.Tensor) -> torch.Tensor:
        kernel = self.config.naive_temporal_kernel
        if kernel <= 1 or raw_delta.shape[1] <= 1:
            return raw_delta
        pad = kernel // 2
        delta = raw_delta.float().permute(0, 2, 3, 1).reshape(-1, 1, raw_delta.shape[1])
        averaged = F.avg_pool1d(F.pad(delta, (pad, pad), mode="replicate"), kernel_size=kernel, stride=1)
        return averaged.reshape(raw_delta.shape[0], raw_delta.shape[2], raw_delta.shape[3], raw_delta.shape[1]).permute(0, 3, 1, 2).to(raw_delta.dtype)

    def _smooth_mask(self, support: torch.Tensor) -> torch.Tensor:
        kernel = (self.config.mask_temporal_kernel, self.config.mask_spatial_kernel, self.config.mask_spatial_kernel)
        padding = tuple(k // 2 for k in kernel)
        smoothed = F.avg_pool3d(support.unsqueeze(0), kernel_size=kernel, stride=1, padding=padding)
        dilated = F.max_pool3d(smoothed, kernel_size=kernel, stride=1, padding=padding)
        return (0.70 * smoothed + 0.30 * dilated).squeeze(0)

    def _normalize_map(self, value: torch.Tensor) -> torch.Tensor:
        flat = value.flatten(1)
        min_value = flat.min(dim=1).values.view(-1, 1, 1, 1)
        max_value = flat.max(dim=1).values.view(-1, 1, 1, 1)
        return (value - min_value) / (max_value - min_value + self.config.eps)
