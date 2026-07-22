from dataclasses import dataclass


@dataclass(slots=True)
class VestEditConfig:
    """Hyperparameters for VestEdit velocity refinement."""

    enable_spatial_projection: bool = True
    enable_temporal_projection: bool = True
    replace_temporal_with_naive_avg: bool = False
    naive_temporal_kernel: int = 3
    mask_quantile: float = 0.88
    mask_temperature: float = 12.0
    mask_floor: float = 0.01
    mask_spatial_kernel: int = 3
    mask_temporal_kernel: int = 3
    support_history_blend: float = 0.03
    background_anchor: float = 0.18
    spectral_rank: int = 3
    spectral_strength: float = 0.18
    graph_temperature: float = 0.35
    graph_mix: float = 0.15
    temporal_passes: int = 1
    energy_mix: float = 0.35
    velocity_history_blend: float = 0.03
    eps: float = 1e-6

    def clamp_(self) -> "VestEditConfig":
        self.mask_quantile = min(max(self.mask_quantile, 0.50), 0.98)
        self.naive_temporal_kernel = max(int(self.naive_temporal_kernel), 1)
        if self.naive_temporal_kernel % 2 == 0:
            self.naive_temporal_kernel += 1
        self.mask_temperature = max(self.mask_temperature, 1.0)
        self.mask_floor = min(max(self.mask_floor, 0.0), 0.45)
        self.support_history_blend = min(max(self.support_history_blend, 0.0), 0.95)
        self.background_anchor = min(max(self.background_anchor, 0.0), 1.0)
        self.spectral_rank = max(int(self.spectral_rank), 1)
        self.spectral_strength = min(max(self.spectral_strength, 0.0), 1.0)
        self.graph_temperature = max(self.graph_temperature, 1e-3)
        self.graph_mix = min(max(self.graph_mix, 0.0), 1.0)
        self.temporal_passes = max(int(self.temporal_passes), 1)
        self.energy_mix = min(max(self.energy_mix, 0.0), 1.0)
        self.velocity_history_blend = min(max(self.velocity_history_blend, 0.0), 0.95)
        self.mask_spatial_kernel = max(int(self.mask_spatial_kernel), 1)
        self.mask_temporal_kernel = max(int(self.mask_temporal_kernel), 1)
        if self.mask_spatial_kernel % 2 == 0:
            self.mask_spatial_kernel += 1
        if self.mask_temporal_kernel % 2 == 0:
            self.mask_temporal_kernel += 1
        return self
