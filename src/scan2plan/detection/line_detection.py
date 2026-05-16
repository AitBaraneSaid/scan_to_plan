"""Détection de segments de murs par transformée de Hough probabiliste."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from scan2plan.slicing.density_map import DensityMapResult
from scan2plan.utils.coordinate import pixel_to_metric
from scan2plan.utils.geometry import segment_length

logger = logging.getLogger(__name__)

# Longueur de référence pour la confiance : segments ≥ 1 m → confiance max
_CONFIDENCE_REF_LENGTH = 1.0


@dataclass
class DetectedSegment:
    """Segment de mur détecté, en coordonnées métriques.

    Attributes:
        x1: Coordonnée X du premier point (mètres).
        y1: Coordonnée Y du premier point (mètres).
        x2: Coordonnée X du second point (mètres).
        y2: Coordonnée Y du second point (mètres).
        source_slice: Identifiant de la slice d'origine ("high", "mid", "low").
        confidence: Score de confiance dans [0, 1] basé sur la longueur du segment.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    source_slice: str
    confidence: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        """Retourne le segment sous forme (x1, y1, x2, y2)."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def length(self) -> float:
        """Longueur du segment en mètres."""
        return segment_length(self.as_tuple())


@dataclass(frozen=True)
class _PixelSegment:
    """Candidate segment in image coordinates (x=col, y=row)."""

    x1: float
    y1: float
    x2: float
    y2: float


def detect_lines_hough(
    binary_image: np.ndarray,
    density_map_result: DensityMapResult,
    rho: int = 1,
    theta_deg: float = 0.5,
    threshold: int = 50,
    min_line_length: int = 50,
    max_line_gap: int = 20,
    source_slice: str = "mid",
) -> list[DetectedSegment]:
    """Détecte des segments de murs dans une image binaire par Hough probabiliste.

    Applique ``cv2.HoughLinesP`` sur l'image binaire, puis convertit chaque
    segment pixel → métrique via les métadonnées du ``DensityMapResult``.
    La conversion pixel ↔ métrique est effectuée UNE SEULE FOIS ici.

    Args:
        binary_image: Array 2D uint8 — image binaire (0=vide, 255=occupé).
        density_map_result: Métadonnées du raster (x_min, y_min, résolution, hauteur).
        rho: Résolution spatiale de l'accumulation (pixels). Défaut : 1.
        theta_deg: Résolution angulaire (degrés). Défaut : 0.5.
        threshold: Seuil d'accumulation pour valider une ligne. Défaut : 50.
        min_line_length: Longueur minimale d'un segment valide (pixels). Défaut : 50.
        max_line_gap: Gap maximal autorisé dans un segment (pixels). Défaut : 20.
        source_slice: Identifiant de la slice ("high", "mid", "low"). Défaut : "mid".

    Returns:
        Liste de ``DetectedSegment`` en coordonnées métriques.
        Liste vide si aucun segment n'est détecté.

    Example:
        >>> segments = detect_lines_hough(binary, dmap, threshold=30)
        >>> len(segments)
        4
    """
    import cv2

    theta_rad = np.deg2rad(theta_deg)
    lines = cv2.HoughLinesP(
        binary_image,
        rho=rho,
        theta=float(theta_rad),
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    if lines is None:
        logger.warning("Hough [%s] : aucun segment détecté.", source_slice)
        return []

    raw = lines.reshape(-1, 4)
    dmap = density_map_result
    result: list[DetectedSegment] = []

    for px1, py1, px2, py2 in raw:
        x1, y1 = pixel_to_metric(
            float(px1), float(py1), dmap.x_min, dmap.y_min, dmap.resolution, dmap.height
        )
        x2, y2 = pixel_to_metric(
            float(px2), float(py2), dmap.x_min, dmap.y_min, dmap.resolution, dmap.height
        )
        seg = DetectedSegment(
            x1=x1, y1=y1, x2=x2, y2=y2, source_slice=source_slice, confidence=0.0
        )
        seg.confidence = min(1.0, seg.length / _CONFIDENCE_REF_LENGTH)
        result.append(seg)

    logger.info("Hough [%s] : %d segments détectés.", source_slice, len(result))
    return result


def detect_walls_from_contour_candidates(
    img_walls: np.ndarray,
    density_map_result: DensityMapResult,
    config: dict[str, Any] | None = None,
    opening_image: np.ndarray | None = None,
    source_slice: str = "mid",
) -> list[DetectedSegment]:
    """Detect wall-face segments from raster contours instead of Hough."""
    if img_walls.ndim != 2:
        raise ValueError("detect_walls_from_contour_candidates expects a 2D image.")

    cfg = config or {}
    dmap = density_map_result
    resolution = float(dmap.resolution)
    binary = ((img_walls > 0).astype(np.uint8) * 255).astype(np.uint8, copy=False)
    openings = None
    if opening_image is not None:
        openings = ((opening_image > 0).astype(np.uint8) * 255).astype(np.uint8, copy=False)

    min_component_area_px = int(cfg.get("min_component_area_px", 18))
    epsilon_px = float(cfg.get("approx_epsilon_px", 2.0))
    min_length_px = _m_to_px(cfg.get("candidate_min_length_m", 0.15), resolution)

    raw_segments = _line_family_candidate_segments(
        binary,
        min_segment_length_px=min_length_px,
        min_component_area_px=min_component_area_px,
        epsilon_px=epsilon_px,
    )
    cleaned, _, _ = clean_raw_contour_or_candidate_segments(
        raw_segments,
        binary,
        resolution_m_per_pixel=resolution,
        config_dict=cfg,
    )
    deduped, _, _ = deduplicate_same_facade_segments(
        cleaned,
        binary,
        opening_image=openings,
        resolution_m_per_pixel=resolution,
        config_dict=cfg,
    )
    merged, _ = merge_segments_locally_without_direction_change(
        deduped,
        binary,
        opening_image=openings,
        resolution_m_per_pixel=resolution,
        config_dict=cfg,
    )
    collapsed, _, _ = collapse_same_facade_to_single_line(
        merged,
        binary,
        opening_image=openings,
        resolution_m_per_pixel=resolution,
        config_dict=cfg,
    )
    validated, rejected = _validate_candidate_segments(
        collapsed,
        binary,
        resolution_m_per_pixel=resolution,
        config_dict=cfg,
    )
    segments = _pixel_segments_to_walls(
        validated,
        dmap,
        source_slice=source_slice,
        min_wall_length_m=float(
            cfg.get("final_min_wall_length_m", cfg.get("candidate_min_length_m", 0.15))
        ),
    )
    logger.info(
        "Contour candidates [%s] : raw=%d cleaned=%d deduped=%d merged=%d final=%d rejected=%d.",
        source_slice,
        len(raw_segments),
        len(cleaned),
        len(deduped),
        len(merged),
        len(segments),
        rejected,
    )
    return segments


def _line_family_candidate_segments(
    binary: np.ndarray,
    *,
    min_segment_length_px: float,
    min_component_area_px: int,
    epsilon_px: float,
) -> list[_PixelSegment]:
    import cv2

    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8),
        connectivity=8,
    )
    segments: list[_PixelSegment] = []
    for label in range(1, label_count):
        if int(stats[label, cv2.CC_STAT_AREA]) < min_component_area_px:
            continue
        component_mask = np.zeros_like(binary, dtype=np.uint8)
        component_mask[labels == label] = 255
        contours, _ = cv2.findContours(
            component_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE,
        )
        for contour in contours:
            if contour.shape[0] < 2:
                continue
            approx = cv2.approxPolyDP(contour, epsilon=epsilon_px, closed=True)
            for segment in _polyline_to_segments(_contour_to_polyline(approx), closed=True):
                if _segment_length_px(segment) >= min_segment_length_px:
                    segments.append(segment)
    return _deduplicate_pixel_segments(segments)


def _contour_to_polyline(contour: np.ndarray) -> list[tuple[int, int]]:
    points = contour.reshape(-1, 2)
    polyline: list[tuple[int, int]] = []
    for px, py in points:
        point = (int(px), int(py))
        if not polyline or polyline[-1] != point:
            polyline.append(point)
    if len(polyline) > 1 and polyline[0] == polyline[-1]:
        polyline.pop()
    return polyline


def _polyline_to_segments(
    polyline: list[tuple[int, int]],
    *,
    closed: bool,
) -> list[_PixelSegment]:
    if len(polyline) < 2:
        return []
    limit = len(polyline) if closed else len(polyline) - 1
    output: list[_PixelSegment] = []
    for index in range(limit):
        x1, y1 = polyline[index]
        x2, y2 = polyline[(index + 1) % len(polyline)]
        segment = _PixelSegment(float(x1), float(y1), float(x2), float(y2))
        if _segment_length_px(segment) >= 1.0:
            output.append(segment)
    return output


def clean_raw_contour_or_candidate_segments(
    segments: list[_PixelSegment],
    binary: np.ndarray,
    *,
    resolution_m_per_pixel: float,
    config_dict: dict[str, Any],
) -> tuple[list[_PixelSegment], list[_PixelSegment], dict[str, int]]:
    support_band_px = _candidate_support_band_px(resolution_m_per_pixel, config_dict)
    min_support = float(config_dict.get("candidate_min_support_ratio", 0.40))
    spur_max_px = _m_to_px(config_dict.get("candidate_spur_max_length_m", 0.25), resolution_m_per_pixel)
    attached_max_px = _m_to_px(
        config_dict.get("candidate_attached_noise_max_length_m", 0.35),
        resolution_m_per_pixel,
    )
    anchor_min_px = _m_to_px(
        config_dict.get("candidate_attached_noise_min_anchor_length_m", 0.50),
        resolution_m_per_pixel,
    )
    attach_tol_px = max(
        2.0,
        _m_to_px(
            config_dict.get("candidate_attached_noise_attach_tolerance_m", 0.06),
            resolution_m_per_pixel,
        ),
    )
    angle_min = float(config_dict.get("candidate_attached_noise_min_angle_deg", 12.0))
    ortho_tol = float(config_dict.get("candidate_orthogonal_protection_tolerance_deg", 10.0))
    min_length_px = _m_to_px(config_dict.get("candidate_min_length_m", 0.15), resolution_m_per_pixel)
    endpoint_degrees = _candidate_endpoint_degrees(segments, attach_tol_px)

    kept: list[_PixelSegment] = []
    removed: list[_PixelSegment] = []
    low_support_count = 0
    attached_count = 0
    isolated_count = 0
    for index, segment in enumerate(segments):
        length_px = _segment_length_px(segment)
        support = _segment_support_ratio(segment, binary, band_width_px=support_band_px)
        if length_px < min_length_px:
            removed.append(segment)
            isolated_count += 1
            continue
        if _candidate_is_short_attached_noise(
            index,
            segments,
            max_length_px=attached_max_px,
            min_anchor_length_px=anchor_min_px,
            attach_tolerance_px=attach_tol_px,
            min_angle_deg=angle_min,
            protect_orthogonal=True,
            orthogonal_tolerance_deg=ortho_tol,
        ):
            removed.append(segment)
            attached_count += 1
            continue
        has_continuation = _candidate_has_collinear_continuation(
            index,
            segments,
            max_gap_px=max(attach_tol_px, _m_to_px(0.08, resolution_m_per_pixel)),
            angle_tolerance_deg=float(config_dict.get("candidate_duplicate_max_angle_deg", 4.0)),
        )
        degree_start, degree_end = endpoint_degrees.get(index, (0, 0))
        is_terminal = degree_start + degree_end <= 1
        if support < min_support and (length_px <= spur_max_px or is_terminal) and not has_continuation:
            removed.append(segment)
            low_support_count += 1
            continue
        kept.append(segment)

    return kept, removed, {
        "rejected_by_low_support_count": low_support_count,
        "rejected_by_attached_noise_count": attached_count,
        "rejected_by_isolated_noise_count": isolated_count,
    }


def deduplicate_same_facade_segments(
    segments: list[_PixelSegment],
    binary: np.ndarray,
    *,
    opening_image: np.ndarray | None,
    resolution_m_per_pixel: float,
    config_dict: dict[str, Any],
) -> tuple[list[_PixelSegment], list[_PixelSegment], dict[str, Any]]:
    if len(segments) < 2:
        return list(segments), [], {"same_facade_group_count": len(segments)}

    groups = _group_same_facade_segments(
        segments,
        max_lateral_distance_px=_m_to_px(
            config_dict.get("candidate_duplicate_max_lateral_dist_m", 0.04),
            resolution_m_per_pixel,
        ),
        max_angle_deg=float(config_dict.get("candidate_duplicate_max_angle_deg", 4.0)),
        max_endpoint_gap_px=_m_to_px(
            config_dict.get("candidate_duplicate_max_endpoint_gap_m", 0.08),
            resolution_m_per_pixel,
        ),
        min_overlap_ratio=float(config_dict.get("candidate_same_facade_min_overlap_ratio", 0.35)),
    )
    support_band_px = _candidate_support_band_px(resolution_m_per_pixel, config_dict)
    min_support = float(config_dict.get("candidate_min_support_ratio", 0.40))
    representatives: list[_PixelSegment] = []
    duplicates: list[_PixelSegment] = []
    for group in groups:
        if len(group) == 1:
            representatives.append(group[0])
            continue
        best = select_best_facade_representative(group, binary, support_band_px=support_band_px)
        candidate = _same_facade_representative(group, best)
        if (
            candidate is not None
            and _segment_support_ratio(candidate, binary, band_width_px=support_band_px) >= min_support
            and not _segment_crosses_opening(candidate, opening_image, support_band_px, config_dict)
        ):
            representatives.append(candidate)
        else:
            representatives.append(best)
        duplicates.extend(segment for segment in group if segment != best)
    return representatives, duplicates, {
        "same_facade_group_count": len(groups),
        "same_facade_duplicate_removed_count": len(duplicates),
        "groups": groups,
    }


def merge_segments_locally_without_direction_change(
    segments: list[_PixelSegment],
    binary: np.ndarray,
    *,
    opening_image: np.ndarray | None,
    resolution_m_per_pixel: float,
    config_dict: dict[str, Any],
) -> tuple[list[_PixelSegment], dict[str, int]]:
    if len(segments) < 2:
        return list(segments), {"local_merge_count": 0}

    max_gap_px = _m_to_px(config_dict.get("candidate_local_merge_max_gap_m", 0.15), resolution_m_per_pixel)
    angle_tol = float(config_dict.get("candidate_local_merge_angle_tol_deg", 4.0))
    lateral_px = _m_to_px(config_dict.get("candidate_duplicate_max_lateral_dist_m", 0.04), resolution_m_per_pixel)
    support_band_px = _candidate_support_band_px(resolution_m_per_pixel, config_dict)
    min_support = float(config_dict.get("candidate_min_support_ratio", 0.40))

    working = list(segments)
    merge_count = 0
    changed = True
    while changed:
        changed = False
        used = [False] * len(working)
        merged: list[_PixelSegment] = []
        for index, segment in enumerate(working):
            if used[index]:
                continue
            best_index: int | None = None
            best_candidate: _PixelSegment | None = None
            best_gap = float("inf")
            for other_index in range(index + 1, len(working)):
                if used[other_index]:
                    continue
                other = working[other_index]
                if _angle_difference_deg(_segment_angle_deg(segment), _segment_angle_deg(other)) > angle_tol:
                    continue
                if _symmetric_line_distance(segment, other) > lateral_px:
                    continue
                bridge, gap_px = _collinear_bridge_segment(segment, other)
                if bridge is None or gap_px > max_gap_px:
                    continue
                if _segment_projection_overlap_ratio(segment, other) > 0.15:
                    continue
                if gap_px > 1.0:
                    if _segment_support_ratio(bridge, binary, band_width_px=support_band_px) < min_support:
                        continue
                    if _segment_crosses_opening(bridge, opening_image, support_band_px, config_dict):
                        continue
                candidate = _merge_collinear_candidate_pair(segment, other)
                if candidate is None:
                    continue
                if (
                    _angle_difference_deg(_segment_angle_deg(candidate), _segment_angle_deg(segment)) > angle_tol
                    or _angle_difference_deg(_segment_angle_deg(candidate), _segment_angle_deg(other)) > angle_tol
                ):
                    continue
                if gap_px < best_gap:
                    best_gap = gap_px
                    best_index = other_index
                    best_candidate = candidate
            if best_index is None or best_candidate is None:
                merged.append(segment)
                used[index] = True
                continue
            merged.append(best_candidate)
            used[index] = True
            used[best_index] = True
            merge_count += 1
            changed = True
        working = merged
    return working, {"local_merge_count": merge_count}


def collapse_same_facade_to_single_line(
    segments: list[_PixelSegment],
    binary: np.ndarray,
    *,
    opening_image: np.ndarray | None,
    resolution_m_per_pixel: float,
    config_dict: dict[str, Any],
) -> tuple[list[_PixelSegment], list[_PixelSegment], dict[str, Any]]:
    groups = _group_same_facade_segments(
        segments,
        max_lateral_distance_px=_m_to_px(
            config_dict.get("same_facade_max_perp_distance_m", 0.04),
            resolution_m_per_pixel,
        ),
        max_angle_deg=float(config_dict.get("same_facade_max_angle_diff_deg", 4.0)),
        max_endpoint_gap_px=_m_to_px(
            config_dict.get("same_facade_refit_max_endpoint_gap_m", 0.08),
            resolution_m_per_pixel,
        ),
        min_overlap_ratio=float(config_dict.get("same_facade_min_overlap_ratio", 0.35)),
    )
    support_band_px = _candidate_support_band_px(resolution_m_per_pixel, config_dict)
    min_support = float(
        config_dict.get("same_facade_min_support_ratio", config_dict.get("candidate_min_support_ratio", 0.40))
    )
    output: list[_PixelSegment] = []
    duplicates: list[_PixelSegment] = []
    refit_count = 0
    max_angle_diff = float(config_dict.get("same_facade_max_angle_diff_deg", 4.0))
    for group in groups:
        if len(group) == 1:
            output.append(group[0])
            continue
        best = select_best_facade_representative(group, binary, support_band_px=support_band_px)
        fitted = refit_single_facade_line(
            group,
            binary,
            support_band_px=support_band_px,
            endpoint_gap_px=_m_to_px(
                config_dict.get("same_facade_refit_max_endpoint_gap_m", 0.08),
                resolution_m_per_pixel,
            ),
            use_orthogonal_regression=bool(
                config_dict.get("same_facade_refit_use_orthogonal_regression", True)
            ),
            reference_segment=best,
        )
        chosen = best
        if fitted is not None:
            angle_ok = _angle_difference_deg(_segment_angle_deg(fitted), _segment_angle_deg(best)) <= max_angle_diff
            support_ok = _segment_support_ratio(fitted, binary, band_width_px=support_band_px) >= min_support
            opening_ok = not _segment_crosses_opening(fitted, opening_image, support_band_px, config_dict)
            if angle_ok and support_ok and opening_ok:
                chosen = fitted
                refit_count += 1
        output.append(chosen)
        duplicates.extend(segment for segment in group if segment != best)
    return output, duplicates, {
        "same_facade_collapse_group_count": len(groups),
        "same_facade_collapse_duplicate_removed_count": len(duplicates),
        "same_facade_collapse_refit_count": refit_count,
    }


def _validate_candidate_segments(
    segments: list[_PixelSegment],
    binary: np.ndarray,
    *,
    resolution_m_per_pixel: float,
    config_dict: dict[str, Any],
) -> tuple[list[_PixelSegment], int]:
    support_band_px = _candidate_support_band_px(resolution_m_per_pixel, config_dict)
    min_support = float(config_dict.get("candidate_min_support_ratio", 0.40))
    max_distance_px = _m_to_px(config_dict.get("candidate_max_raster_distance_m", 0.06), resolution_m_per_pixel)
    kept: list[_PixelSegment] = []
    rejected = 0
    for segment in _deduplicate_pixel_segments(segments):
        if _segment_support_ratio(segment, binary, band_width_px=support_band_px) < min_support:
            rejected += 1
            continue
        if not validate_segments_against_raster_support(
            [segment],
            binary,
            max_mean_distance_px=max_distance_px,
            min_coverage_ratio=min_support,
        ):
            rejected += 1
            continue
        kept.append(segment)
    return kept, rejected


def validate_segments_against_raster_support(
    segments: list[_PixelSegment],
    raster: np.ndarray,
    *,
    max_mean_distance_px: float,
    min_coverage_ratio: float,
) -> bool:
    import cv2

    binary = raster > 0
    if not np.any(binary):
        return False
    dist = cv2.distanceTransform((~binary).astype(np.uint8), cv2.DIST_L2, 3)
    for segment in segments:
        points = _sample_segment_points(segment, step_px=1.0)
        if not points:
            return False
        distances: list[float] = []
        covered = 0
        height, width = raster.shape
        for px, py in points:
            ix = int(round(px))
            iy = int(round(py))
            if ix < 0 or iy < 0 or ix >= width or iy >= height:
                distances.append(max_mean_distance_px + 1.0)
                continue
            value = float(dist[iy, ix])
            distances.append(value)
            if value <= max_mean_distance_px:
                covered += 1
        if float(np.mean(distances)) > max_mean_distance_px:
            return False
        if covered / max(1, len(points)) < min_coverage_ratio:
            return False
    return True


def _pixel_segments_to_walls(
    segments: list[_PixelSegment],
    density_map_result: DensityMapResult,
    *,
    source_slice: str,
    min_wall_length_m: float,
) -> list[DetectedSegment]:
    dmap = density_map_result
    output: list[DetectedSegment] = []
    seen: set[tuple[int, int, int, int]] = set()
    for segment in segments:
        key = _canonical_segment_key(segment)
        if key in seen:
            continue
        seen.add(key)
        x1, y1 = pixel_to_metric(
            segment.x1, segment.y1, dmap.x_min, dmap.y_min, dmap.resolution, dmap.height
        )
        x2, y2 = pixel_to_metric(
            segment.x2, segment.y2, dmap.x_min, dmap.y_min, dmap.resolution, dmap.height
        )
        detected = DetectedSegment(x1=x1, y1=y1, x2=x2, y2=y2, source_slice=source_slice, confidence=0.0)
        if detected.length < min_wall_length_m:
            continue
        detected.confidence = min(1.0, detected.length / _CONFIDENCE_REF_LENGTH)
        output.append(detected)
    return output


def _segment_support_ratio(
    segment: _PixelSegment,
    binary: np.ndarray,
    *,
    band_width_px: int,
) -> float:
    points = _sample_segment_points(segment, step_px=1.0)
    if not points:
        return 0.0
    direction = _segment_direction(segment)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    hits = 0
    for px, py in points:
        if _point_has_band_support(np.array([px, py], dtype=np.float64), normal, binary, band_width_px):
            hits += 1
    return hits / len(points)


def _point_has_band_support(
    point: np.ndarray,
    normal: np.ndarray,
    raster: np.ndarray,
    band_width_px: int,
) -> bool:
    height, width = raster.shape
    for offset in range(-band_width_px, band_width_px + 1):
        sample = point + normal * float(offset)
        ix = int(round(sample[0]))
        iy = int(round(sample[1]))
        if 0 <= ix < width and 0 <= iy < height and raster[iy, ix] > 0:
            return True
    return False


def _sample_segment_points(segment: _PixelSegment, *, step_px: float) -> list[tuple[float, float]]:
    length = _segment_length_px(segment)
    if length <= 0:
        return []
    count = max(2, int(math.ceil(length / max(step_px, 0.1))) + 1)
    xs = np.linspace(segment.x1, segment.x2, count)
    ys = np.linspace(segment.y1, segment.y2, count)
    return list(zip(xs.tolist(), ys.tolist()))


def _candidate_support_band_px(
    resolution_m_per_pixel: float,
    config_dict: dict[str, Any],
) -> int:
    return max(
        1,
        int(round(_m_to_px(config_dict.get("candidate_max_raster_distance_m", 0.06), resolution_m_per_pixel))),
    )


def select_best_facade_representative(
    group: list[_PixelSegment],
    binary: np.ndarray,
    *,
    support_band_px: int,
) -> _PixelSegment:
    return max(
        group,
        key=lambda segment: (
            _segment_support_ratio(segment, binary, band_width_px=support_band_px),
            _segment_length_px(segment),
        ),
    )


def refit_single_facade_line(
    group: list[_PixelSegment],
    binary: np.ndarray,
    *,
    support_band_px: int,
    endpoint_gap_px: float,
    use_orthogonal_regression: bool,
    reference_segment: _PixelSegment,
) -> _PixelSegment | None:
    points = _collect_facade_support_pixels(
        group,
        binary,
        support_band_px=support_band_px,
        endpoint_gap_px=endpoint_gap_px,
    )
    if len(points) < 2:
        return None
    reference_direction = _segment_direction(reference_segment)
    direction = reference_direction
    if use_orthogonal_regression and len(points) >= 3:
        centroid = np.mean(points, axis=0)
        centered = points - centroid
        covariance = centered.T @ centered
        _, eigenvectors = np.linalg.eigh(covariance)
        direction = eigenvectors[:, -1].astype(np.float64)
        if np.dot(direction, reference_direction) < 0:
            direction *= -1.0
        norm = float(np.linalg.norm(direction))
        if norm <= 0:
            direction = reference_direction
        else:
            direction /= norm
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    projections = points @ direction
    offsets = points @ normal
    start_projection = float(np.min(projections))
    end_projection = float(np.max(projections))
    if end_projection - start_projection < 1.0:
        return None
    return _segment_from_projection_interval(
        direction,
        normal,
        float(np.median(offsets)),
        start_projection,
        end_projection,
    )


def _collect_facade_support_pixels(
    group: list[_PixelSegment],
    binary: np.ndarray,
    *,
    support_band_px: int,
    endpoint_gap_px: float,
) -> np.ndarray:
    if not group:
        return np.empty((0, 2), dtype=np.float64)
    margin = int(max(2, math.ceil(support_band_px + endpoint_gap_px)))
    min_x = max(0, int(math.floor(min(min(segment.x1, segment.x2) for segment in group))) - margin)
    max_x = min(binary.shape[1] - 1, int(math.ceil(max(max(segment.x1, segment.x2) for segment in group))) + margin)
    min_y = max(0, int(math.floor(min(min(segment.y1, segment.y2) for segment in group))) - margin)
    max_y = min(binary.shape[0] - 1, int(math.ceil(max(max(segment.y1, segment.y2) for segment in group))) + margin)
    patch = binary[min_y : max_y + 1, min_x : max_x + 1] > 0
    ys, xs = np.nonzero(patch)
    if xs.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    points = np.column_stack((xs + min_x, ys + min_y)).astype(np.float64)
    keep = np.zeros(points.shape[0], dtype=bool)
    for segment in group:
        start = np.array([segment.x1, segment.y1], dtype=np.float64)
        direction = _segment_direction(segment)
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        relative = points - start
        projection = relative @ direction
        distance = np.abs(relative @ normal)
        keep |= (
            (distance <= support_band_px)
            & (projection >= -endpoint_gap_px)
            & (projection <= _segment_length_px(segment) + endpoint_gap_px)
        )
    return points[keep]


def _group_same_facade_segments(
    segments: list[_PixelSegment],
    *,
    max_lateral_distance_px: float,
    max_angle_deg: float,
    max_endpoint_gap_px: float,
    min_overlap_ratio: float,
) -> list[list[_PixelSegment]]:
    parent = list(range(len(segments)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(index_a: int, index_b: int) -> None:
        root_a = find(index_a)
        root_b = find(index_b)
        if root_a != root_b:
            parent[root_b] = root_a

    for index, segment in enumerate(segments):
        for other_index in range(index + 1, len(segments)):
            if _segments_are_same_facade_duplicates(
                segment,
                segments[other_index],
                max_lateral_distance_px=max_lateral_distance_px,
                max_angle_deg=max_angle_deg,
                max_endpoint_gap_px=max_endpoint_gap_px,
                min_overlap_ratio=min_overlap_ratio,
            ):
                union(index, other_index)

    grouped: dict[int, list[_PixelSegment]] = {}
    for index, segment in enumerate(segments):
        grouped.setdefault(find(index), []).append(segment)
    return list(grouped.values())


def _segments_are_same_facade_duplicates(
    segment_a: _PixelSegment,
    segment_b: _PixelSegment,
    *,
    max_lateral_distance_px: float,
    max_angle_deg: float,
    max_endpoint_gap_px: float,
    min_overlap_ratio: float,
) -> bool:
    if _angle_difference_deg(_segment_angle_deg(segment_a), _segment_angle_deg(segment_b)) > max_angle_deg:
        return False
    if _symmetric_line_distance(segment_a, segment_b) > max_lateral_distance_px:
        return False
    overlap = _segment_projection_overlap_ratio(segment_a, segment_b)
    gap = _segment_projection_gap_px(segment_a, segment_b)
    return overlap >= min_overlap_ratio or gap <= max_endpoint_gap_px


def _same_facade_representative(
    group: list[_PixelSegment],
    reference: _PixelSegment,
) -> _PixelSegment | None:
    direction = _segment_direction(reference)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    points = np.array(
        [[segment.x1, segment.y1] for segment in group]
        + [[segment.x2, segment.y2] for segment in group],
        dtype=np.float64,
    )
    projections = points @ direction
    offsets = points @ normal
    return _segment_from_projection_interval(
        direction,
        normal,
        float(np.median(offsets)),
        float(np.min(projections)),
        float(np.max(projections)),
    )


def _segment_from_projection_interval(
    direction: np.ndarray,
    normal: np.ndarray,
    offset: float,
    start_projection: float,
    end_projection: float,
) -> _PixelSegment:
    start = direction * start_projection + normal * offset
    end = direction * end_projection + normal * offset
    return _PixelSegment(float(start[0]), float(start[1]), float(end[0]), float(end[1]))


def _candidate_endpoint_degrees(
    segments: list[_PixelSegment],
    connection_tolerance_px: float,
) -> dict[int, tuple[int, int]]:
    degrees: dict[int, list[int]] = {index: [0, 0] for index in range(len(segments))}
    for index, segment in enumerate(segments):
        endpoints = (
            np.array([segment.x1, segment.y1], dtype=np.float64),
            np.array([segment.x2, segment.y2], dtype=np.float64),
        )
        for endpoint_index, endpoint in enumerate(endpoints):
            degree = 0
            for other_index, other in enumerate(segments):
                if other_index == index:
                    continue
                nearest = _nearest_point_on_segment(endpoint, other)
                if float(np.linalg.norm(nearest - endpoint)) <= connection_tolerance_px:
                    degree += 1
            degrees[index][endpoint_index] = degree
    return {index: (values[0], values[1]) for index, values in degrees.items()}


def _candidate_is_short_attached_noise(
    index: int,
    segments: list[_PixelSegment],
    *,
    max_length_px: float,
    min_anchor_length_px: float,
    attach_tolerance_px: float,
    min_angle_deg: float,
    protect_orthogonal: bool,
    orthogonal_tolerance_deg: float,
) -> bool:
    segment = segments[index]
    if _segment_length_px(segment) > max_length_px:
        return False
    endpoints = (
        np.array([segment.x1, segment.y1], dtype=np.float64),
        np.array([segment.x2, segment.y2], dtype=np.float64),
    )
    segment_angle = _segment_angle_deg(segment)
    for other_index, other in enumerate(segments):
        if other_index == index or _segment_length_px(other) < min_anchor_length_px:
            continue
        angle_diff = _angle_difference_deg(segment_angle, _segment_angle_deg(other))
        if angle_diff < min_angle_deg:
            continue
        if protect_orthogonal and abs(angle_diff - 90.0) <= orthogonal_tolerance_deg:
            continue
        for endpoint in endpoints:
            if float(np.linalg.norm(_nearest_point_on_segment(endpoint, other) - endpoint)) <= attach_tolerance_px:
                return True
    return False


def _candidate_has_collinear_continuation(
    index: int,
    segments: list[_PixelSegment],
    *,
    max_gap_px: float,
    angle_tolerance_deg: float,
) -> bool:
    segment = segments[index]
    for other_index, other in enumerate(segments):
        if other_index == index:
            continue
        if _angle_difference_deg(_segment_angle_deg(segment), _segment_angle_deg(other)) > angle_tolerance_deg:
            continue
        if _symmetric_line_distance(segment, other) > max(2.0, max_gap_px * 0.5):
            continue
        if _segment_projection_gap_px(segment, other) <= max_gap_px:
            return True
    return False


def _merge_collinear_candidate_pair(
    segment_a: _PixelSegment,
    segment_b: _PixelSegment,
) -> _PixelSegment | None:
    direction = _segment_direction(segment_a)
    points = np.array(
        [
            [segment_a.x1, segment_a.y1],
            [segment_a.x2, segment_a.y2],
            [segment_b.x1, segment_b.y1],
            [segment_b.x2, segment_b.y2],
        ],
        dtype=np.float64,
    )
    projections = points @ direction
    start = points[int(np.argmin(projections))]
    end = points[int(np.argmax(projections))]
    if float(np.linalg.norm(end - start)) < 1.0:
        return None
    return _PixelSegment(float(start[0]), float(start[1]), float(end[0]), float(end[1]))


def _collinear_bridge_segment(
    segment_a: _PixelSegment,
    segment_b: _PixelSegment,
) -> tuple[_PixelSegment | None, float]:
    direction = _segment_direction(segment_a)
    points_a = np.array([[segment_a.x1, segment_a.y1], [segment_a.x2, segment_a.y2]], dtype=np.float64)
    points_b = np.array([[segment_b.x1, segment_b.y1], [segment_b.x2, segment_b.y2]], dtype=np.float64)
    interval_a = np.sort(points_a @ direction)
    interval_b = np.sort(points_b @ direction)
    if interval_a[1] < interval_b[0]:
        start_projection, end_projection = float(interval_a[1]), float(interval_b[0])
    elif interval_b[1] < interval_a[0]:
        start_projection, end_projection = float(interval_b[1]), float(interval_a[0])
    else:
        return None, 0.0
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    offset = float(np.mean(np.concatenate((points_a @ normal, points_b @ normal))))
    return (
        _segment_from_projection_interval(direction, normal, offset, start_projection, end_projection),
        end_projection - start_projection,
    )


def _segment_crosses_opening(
    segment: _PixelSegment,
    opening_image: np.ndarray | None,
    support_band_px: int,
    config_dict: dict[str, Any],
) -> bool:
    if opening_image is None:
        return False
    ratio = _segment_support_ratio(segment, opening_image, band_width_px=support_band_px)
    return ratio > float(config_dict.get("opening_protection_max_opening_support_ratio", 0.10))


def _nearest_point_on_segment(point: np.ndarray, segment: _PixelSegment) -> np.ndarray:
    start = np.array([segment.x1, segment.y1], dtype=np.float64)
    end = np.array([segment.x2, segment.y2], dtype=np.float64)
    vector = end - start
    denom = float(vector @ vector)
    if denom <= 0:
        return start
    t = float(((point - start) @ vector) / denom)
    t = max(0.0, min(1.0, t))
    return start + vector * t


def _symmetric_line_distance(segment_a: _PixelSegment, segment_b: _PixelSegment) -> float:
    return max(_line_distance(segment_a, segment_b), _line_distance(segment_b, segment_a))


def _line_distance(reference: _PixelSegment, other: _PixelSegment) -> float:
    start = np.array([reference.x1, reference.y1], dtype=np.float64)
    direction = _segment_direction(reference)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    points = np.array([[other.x1, other.y1], [other.x2, other.y2]], dtype=np.float64)
    return float(np.mean(np.abs((points - start) @ normal)))


def _segment_projection_overlap_ratio(segment_a: _PixelSegment, segment_b: _PixelSegment) -> float:
    direction = _segment_direction(segment_a)
    interval_a = np.sort(np.array([[segment_a.x1, segment_a.y1], [segment_a.x2, segment_a.y2]]) @ direction)
    interval_b = np.sort(np.array([[segment_b.x1, segment_b.y1], [segment_b.x2, segment_b.y2]]) @ direction)
    overlap = max(0.0, min(float(interval_a[1]), float(interval_b[1])) - max(float(interval_a[0]), float(interval_b[0])))
    denom = max(1e-9, min(float(interval_a[1] - interval_a[0]), float(interval_b[1] - interval_b[0])))
    return overlap / denom


def _segment_projection_gap_px(segment_a: _PixelSegment, segment_b: _PixelSegment) -> float:
    direction = _segment_direction(segment_a)
    interval_a = np.sort(np.array([[segment_a.x1, segment_a.y1], [segment_a.x2, segment_a.y2]]) @ direction)
    interval_b = np.sort(np.array([[segment_b.x1, segment_b.y1], [segment_b.x2, segment_b.y2]]) @ direction)
    if interval_a[1] < interval_b[0]:
        return float(interval_b[0] - interval_a[1])
    if interval_b[1] < interval_a[0]:
        return float(interval_a[0] - interval_b[1])
    return 0.0


def _segment_length_px(segment: _PixelSegment) -> float:
    return float(math.hypot(segment.x2 - segment.x1, segment.y2 - segment.y1))


def _segment_angle_deg(segment: _PixelSegment) -> float:
    return float(math.degrees(math.atan2(segment.y2 - segment.y1, segment.x2 - segment.x1)) % 180.0)


def _segment_direction(segment: _PixelSegment) -> np.ndarray:
    length = _segment_length_px(segment)
    if length <= 0:
        return np.array([1.0, 0.0], dtype=np.float64)
    return np.array([(segment.x2 - segment.x1) / length, (segment.y2 - segment.y1) / length], dtype=np.float64)


def _angle_difference_deg(angle_a: float, angle_b: float) -> float:
    diff = abs((angle_a - angle_b) % 180.0)
    return min(diff, 180.0 - diff)


def _canonical_segment_key(segment: _PixelSegment) -> tuple[int, int, int, int]:
    p1 = (int(round(segment.x1)), int(round(segment.y1)))
    p2 = (int(round(segment.x2)), int(round(segment.y2)))
    start, end = sorted((p1, p2))
    return (start[0], start[1], end[0], end[1])


def _deduplicate_pixel_segments(segments: list[_PixelSegment]) -> list[_PixelSegment]:
    output: list[_PixelSegment] = []
    seen: set[tuple[int, int, int, int]] = set()
    for segment in segments:
        key = _canonical_segment_key(segment)
        if key in seen:
            continue
        seen.add(key)
        output.append(segment)
    return output


def _m_to_px(value_m: Any, resolution_m_per_pixel: float) -> float:
    return float(value_m) / float(resolution_m_per_pixel)
