"""Configuration dataclasses and JSON helpers for Stage-1 distributed UAV localization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


SPEED_OF_LIGHT = 3.0e8


@dataclass(frozen=True)
class SimulationConfig:
    """Benchmark configuration matching MD Section VI (Stage 1: Static Buoys)."""

    carrier_freq_hz: float = 150.0e6
    sea_area_size_m: float = 500.0
    num_subarrays: int = 4
    elements_per_subarray: int = 8
    min_element_spacing_m: float = 1.5
    aperture_min_m: float = 8.0
    aperture_max_m: float = 12.0
    comm_radius_m: float = 420.0
    master_positions_m: tuple[tuple[float, float, float], ...] = (
        (-180.0, -170.0, 0.0),
        (180.0, -180.0, 0.0),
        (175.0, 180.0, 0.0),
        (-175.0, 175.0, 0.0),
    )
    frame_interval_s: float = 0.5
    num_frames: int = 31
    uav_initial_pos_m: tuple[float, float, float] = (-120.0, -90.0, 180.0)
    uav_velocity_mps: tuple[float, float, float] = (16.0, 12.0, 0.0)
    num_snapshots: int = 150
    snr_db: float = 15.0
    snr_mode: str = "fixed_snr"
    path_loss_ref_range_m: float = 250.0
    signal_power: float = 1.0
    consensus_iterations: int = 20
    music_theta_step_deg: float = 1.0
    music_phi_step_deg: float = 1.0
    music_refine: bool = True
    music_top_k_peaks: int = 3
    seed: int = 42

    def __post_init__(self) -> None:
        if self.carrier_freq_hz <= 0.0:
            raise ValueError("carrier_freq_hz must be positive.")
        if self.num_subarrays < 2:
            raise ValueError("num_subarrays must be at least 2.")
        if self.elements_per_subarray < 4:
            raise ValueError(
                "elements_per_subarray must be >= 4 for sufficient 3D/2D-MUSIC degrees of freedom."
            )
        if len(self.master_positions_m) != self.num_subarrays:
            raise ValueError("master_positions_m length must equal num_subarrays.")
        if self.min_element_spacing_m <= 0.5 * self.wavelength:
            raise ValueError(
                f"min_element_spacing_m ({self.min_element_spacing_m}) must be > lambda/2 ({0.5 * self.wavelength})."
            )
        if not (0.0 < self.aperture_min_m <= self.aperture_max_m):
            raise ValueError("Invalid aperture bounds.")
        if self.uav_initial_pos_m[2] <= 0.0:
            raise ValueError("uav_initial_pos_m z coordinate must be > 0.")
        if self.snr_mode not in ("fixed_snr", "path_loss"):
            raise ValueError("snr_mode must be 'fixed_snr' or 'path_loss'.")
        if self.num_snapshots < 1 or self.num_frames < 1 or self.consensus_iterations < 1:
            raise ValueError("num_snapshots, num_frames, and consensus_iterations must be >= 1.")

    @property
    def wavelength(self) -> float:
        return SPEED_OF_LIGHT / float(self.carrier_freq_hz)

    @property
    def total_buoys(self) -> int:
        return self.num_subarrays * self.elements_per_subarray

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["master_positions_m"] = [list(pos) for pos in self.master_positions_m]
        data["uav_initial_pos_m"] = list(self.uav_initial_pos_m)
        data["uav_velocity_mps"] = list(self.uav_velocity_mps)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationConfig:
        parsed = dict(data)
        if "master_positions_m" in parsed:
            parsed["master_positions_m"] = tuple(
                tuple(float(v) for v in pos) for pos in parsed["master_positions_m"]
            )
        if "uav_initial_pos_m" in parsed:
            parsed["uav_initial_pos_m"] = tuple(float(v) for v in parsed["uav_initial_pos_m"])
        if "uav_velocity_mps" in parsed:
            parsed["uav_velocity_mps"] = tuple(float(v) for v in parsed["uav_velocity_mps"])
        return cls(**parsed)

    def save_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> SimulationConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
