"""Tests for contour-candidate wall detection."""

from __future__ import annotations

import numpy as np
import pytest

from scan2plan.detection.line_detection import (
    _PixelSegment,
    _segment_angle_deg,
    detect_walls_from_contour_candidates,
    merge_segments_locally_without_direction_change,
)
from scan2plan.slicing.density_map import DensityMapResult


def _dmap(width: int = 220, height: int = 160, resolution: float = 0.01) -> DensityMapResult:
    return DensityMapResult(
        image=np.zeros((height, width), dtype=np.uint16),
        x_min=0.0,
        y_min=0.0,
        resolution=resolution,
        width=width,
        height=height,
    )


def _cfg(**overrides: float | int | bool) -> dict[str, float | int | bool]:
    cfg: dict[str, float | int | bool] = {
        "min_component_area_px": 8,
        "approx_epsilon_px": 1.5,
        "candidate_min_length_m": 0.12,
        "candidate_max_raster_distance_m": 0.03,
        "candidate_min_support_ratio": 0.35,
        "candidate_attached_noise_max_length_m": 0.35,
        "candidate_attached_noise_min_anchor_length_m": 0.50,
        "candidate_attached_noise_min_angle_deg": 12.0,
        "candidate_orthogonal_protection_tolerance_deg": 10.0,
        "same_facade_refit_use_orthogonal_regression": False,
    }
    cfg.update(overrides)
    return cfg


def _angles(segments: list[object]) -> list[float]:
    angles = []
    for seg in segments:
        angle = abs(np.degrees(np.arctan2(seg.y2 - seg.y1, seg.x2 - seg.x1))) % 180
        angles.append(min(angle, 180.0 - angle))
    return angles


def test_detect_horizontal_wall() -> None:
    img = np.zeros((160, 220), dtype=np.uint8)
    img[78:83, 30:190] = 255

    segments = detect_walls_from_contour_candidates(img, _dmap(), config=_cfg())

    assert segments
    assert any(angle < 5.0 for angle in _angles(segments))


def test_detect_vertical_wall() -> None:
    img = np.zeros((160, 220), dtype=np.uint8)
    img[20:140, 98:103] = 255

    segments = detect_walls_from_contour_candidates(img, _dmap(), config=_cfg())

    assert segments
    assert any(abs(angle - 90.0) < 5.0 for angle in _angles(segments))


def test_remove_short_attached_non_orthogonal_noise() -> None:
    img = np.zeros((160, 220), dtype=np.uint8)
    img[78:83, 30:190] = 255
    for offset in range(0, 21):
        img[78 - offset, 110 + offset] = 255

    segments = detect_walls_from_contour_candidates(img, _dmap(), config=_cfg())
    oblique = [
        seg for seg in segments
        if 15.0 < min(abs(np.degrees(np.arctan2(seg.y2 - seg.y1, seg.x2 - seg.x1))) % 180, 90.0) < 75.0
    ]

    assert segments
    assert not oblique


def test_preserve_short_real_orthogonal_wall() -> None:
    img = np.zeros((160, 220), dtype=np.uint8)
    img[78:83, 30:190] = 255
    img[50:83, 108:113] = 255

    segments = detect_walls_from_contour_candidates(img, _dmap(), config=_cfg(candidate_min_length_m=0.10))

    assert any(abs(angle - 90.0) < 5.0 for angle in _angles(segments))


def test_merge_collinear_gap_when_bridge_is_supported() -> None:
    binary = np.zeros((80, 160), dtype=np.uint8)
    binary[40, 20:101] = 255
    segments = [_PixelSegment(20, 40, 60, 40), _PixelSegment(70, 40, 100, 40)]

    merged, stats = merge_segments_locally_without_direction_change(
        segments,
        binary,
        opening_image=None,
        resolution_m_per_pixel=0.01,
        config_dict=_cfg(candidate_local_merge_max_gap_m=0.15),
    )

    assert stats["local_merge_count"] == 1
    assert len(merged) == 1
    assert _segment_angle_deg(merged[0]) == pytest.approx(0.0)


def test_do_not_merge_gap_marked_as_opening() -> None:
    binary = np.zeros((80, 160), dtype=np.uint8)
    binary[40, 20:101] = 255
    opening = np.zeros_like(binary)
    opening[38:43, 60:71] = 255
    segments = [_PixelSegment(20, 40, 60, 40), _PixelSegment(70, 40, 100, 40)]

    merged, stats = merge_segments_locally_without_direction_change(
        segments,
        binary,
        opening_image=opening,
        resolution_m_per_pixel=0.01,
        config_dict=_cfg(candidate_local_merge_max_gap_m=0.15),
    )

    assert stats["local_merge_count"] == 0
    assert len(merged) == 2
