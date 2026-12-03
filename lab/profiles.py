"""Definitions of the mosaic "profiles" that can be trained separately.

A profile describes how a clean frame is degraded into a mosaic frame.  Each
profile has its own training config / checkpoint, so you can train a specialist
model for one kind of mosaic without touching the others.

Block sizes are expressed in pixels **at the training resolution** (256 px).
At inference Lada crops the mosaic region and resizes it to 256 px as well, so
the numbers stay comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class MosaicProfile:
    name: str
    label: str
    # Pixelation block size range (square blocks unless mode == rect_avg).
    block_range: tuple[int, int] = (3, 18)
    # Fraction of the 256x256 frame covered by the mosaic mask.
    area_range: tuple[float, float] = (0.20, 0.65)
    # Mask shapes: rect, round_rect, ellipse, polygon, double
    shapes: Sequence[str] = ("rect", "round_rect", "ellipse", "polygon")
    # addmosaic_base modes: squa_mid, squa_avg, squa_random, rect_avg
    modes: Sequence[str] = ("squa_mid", "squa_avg")
    mode_weights: Sequence[float] = (0.6, 0.4)
    feather_prob: float = 0.35
    # Soft blur mosaic (no pixel blocks). If > 0, Gaussian blur sigma range.
    blur_sigma_range: tuple[float, float] = (0.0, 0.0)
    # Whole-frame degradation applied after the mosaic (mimics video coding).
    jpeg_prob: float = 0.5
    jpeg_quality: tuple[int, int] = (72, 95)
    noise_prob: float = 0.25
    noise_sigma: tuple[float, float] = (0.0, 3.0)
    soft_blur_prob: float = 0.10
    # Small per-frame colour shift inside mosaic blocks (real mosaics do this).
    block_color_jitter: float = 0.0

    def describe(self) -> str:
        if self.blur_sigma_range[1] > 0:
            kind = f"soft blur sigma {self.blur_sigma_range[0]:g}-{self.blur_sigma_range[1]:g}px"
        else:
            kind = f"pixel blocks {self.block_range[0]}-{self.block_range[1]}px @256"
        return f"{self.name}: {kind}, mask {self.area_range[0]:.0%}-{self.area_range[1]:.0%}"


PROFILES: dict[str, MosaicProfile] = {
    # Strong / classic JAV mosaic: large squares, heavy detail loss.
    "pixel_coarse": MosaicProfile(
        name="pixel_coarse",
        label="粗马赛克 / 大块像素",
        block_range=(10, 18),
        area_range=(0.25, 0.70),
        modes=("squa_mid", "squa_avg", "rect_avg"),
        mode_weights=(0.45, 0.35, 0.20),
        feather_prob=0.30,
        jpeg_prob=0.45,
        noise_prob=0.20,
        soft_blur_prob=0.08,
    ),
    # Most common mosaic in older / compressed material.
    "pixel_medium": MosaicProfile(
        name="pixel_medium",
        label="中等马赛克 / 中块像素",
        block_range=(6, 11),
        area_range=(0.22, 0.65),
        modes=("squa_mid", "squa_avg", "rect_avg"),
        mode_weights=(0.5, 0.35, 0.15),
        feather_prob=0.35,
    ),
    # Thin / high-resolution mosaic, hardest and most detail-dependent.
    "pixel_fine": MosaicProfile(
        name="pixel_fine",
        label="细马赛克 / 小块像素",
        block_range=(3, 6),
        area_range=(0.20, 0.62),
        modes=("squa_mid", "squa_avg"),
        mode_weights=(0.7, 0.3),
        feather_prob=0.40,
        jpeg_prob=0.55,
    ),
    # One model that covers all pixel sizes. Best default if you only train one.
    "mixed": MosaicProfile(
        name="mixed",
        label="混合马赛克（默认，推荐只训一个时使用）",
        block_range=(3, 18),
        area_range=(0.20, 0.68),
        modes=("squa_mid", "squa_avg", "rect_avg"),
        mode_weights=(0.45, 0.35, 0.20),
        feather_prob=0.35,
        jpeg_prob=0.5,
        noise_prob=0.25,
        soft_blur_prob=0.10,
    ),
    # Blurred / "soft" mosaic (no visible square blocks).
    "blur_soft": MosaicProfile(
        name="blur_soft",
        label="柔化马赛克 / 高斯模糊",
        block_range=(0, 0),
        area_range=(0.20, 0.65),
        shapes=("rect", "round_rect", "ellipse", "polygon"),
        blur_sigma_range=(2.5, 7.0),
        feather_prob=0.0,
        jpeg_prob=0.4,
        noise_prob=0.15,
        soft_blur_prob=0.0,
    ),
}


def get_profile(name: str) -> MosaicProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise SystemExit(
            f"Unknown profile '{name}'. Available: {', '.join(PROFILES)}"
        )


def list_profiles() -> str:
    return "\n".join(f"  {p.name:<14} {p.describe()}" for p in PROFILES.values())
