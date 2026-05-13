"""Extension des segments Hough par RANSAC 2D sur les points bruts de slice.

Pour chaque segment détecté par Hough, on cherche dans un couloir autour du
segment les points bruts de la slice HIGH. On ajuste une droite par RANSAC sur
ces inliers et on étend les extrémités du segment jusqu'aux points les plus
éloignés. Cela comble les coupures laissées par Hough dues aux occultations
ou aux gaps dans la density map.
"""

from __future__ import annotations

import logging

import numpy as np

from scan2plan.detection.line_detection import DetectedSegment

logger = logging.getLogger(__name__)


def extend_segments_ransac(
    segments: list[DetectedSegment],
    points_xy: np.ndarray,
    corridor_width: float = 0.15,
    min_inliers: int = 10,
    ransac_iterations: int = 50,
    inlier_threshold: float = 0.03,
    min_extension: float = 0.05,
) -> list[DetectedSegment]:
    """Étend les segments Hough en cherchant les inliers RANSAC les plus éloignés.

    Pour chaque segment :
    1. Extraire les points dans un couloir de ±corridor_width autour du segment.
    2. Ajuster une droite par RANSAC sur ces points.
    3. Projeter tous les inliers sur la droite.
    4. Étendre les extrémités du segment jusqu'aux projections extrêmes.

    Args:
        segments: Segments après micro-fusion.
        points_xy: Points 2D (N, 2) de la slice HIGH (coordonnées métriques).
        corridor_width: Demi-largeur du couloir autour du segment (mètres).
        min_inliers: Nombre minimum d'inliers pour valider l'extension.
        ransac_iterations: Nombre d'itérations RANSAC.
        inlier_threshold: Distance max perpendiculaire pour être inlier (mètres).
        min_extension: Extension minimale pour accepter un allongement (mètres).

    Returns:
        Liste de segments potentiellement étendus.
    """
    if len(points_xy) == 0 or len(segments) == 0:
        return segments

    pts = points_xy[:, :2].astype(np.float64)
    result: list[DetectedSegment] = []
    n_extended = 0

    for seg in segments:
        extended = _extend_one_segment(
            seg, pts, corridor_width, min_inliers,
            ransac_iterations, inlier_threshold, min_extension,
        )
        if extended is not seg:
            n_extended += 1
        result.append(extended)

    logger.info(
        "RANSAC extension : %d/%d segments étendus",
        n_extended, len(segments),
    )
    print(f"  Segments étendus : {n_extended}/{len(segments)}")
    return result


def _extend_one_segment(
    seg: DetectedSegment,
    pts: np.ndarray,
    corridor_width: float,
    min_inliers: int,
    ransac_iterations: int,
    inlier_threshold: float,
    min_extension: float,
) -> DetectedSegment:
    """Tente d'étendre un segment par RANSAC. Retourne le segment original si échec."""
    origin = np.array([seg.x1, seg.y1], dtype=np.float64)
    dx = seg.x2 - seg.x1
    dy = seg.y2 - seg.y1
    seg_len = float(np.hypot(dx, dy))
    if seg_len < 1e-9:
        return seg

    direction = np.array([dx / seg_len, dy / seg_len])
    normal = np.array([-dy / seg_len, dx / seg_len])

    # Points dans le couloir élargi
    delta = pts - origin
    t = delta @ direction
    d = np.abs(delta @ normal)
    # On élargit le couloir longitudinalement de corridor_width pour attraper
    # les points juste au-delà des extrémités
    mask = (d < corridor_width) & (t >= -corridor_width) & (t <= seg_len + corridor_width)
    pts_in = pts[mask]

    if len(pts_in) < min_inliers:
        return seg

    # RANSAC sur les points du couloir
    best_inliers_mask = None
    best_count = 0
    rng = np.random.default_rng(0)

    for _ in range(ransac_iterations):
        # Échantillon de 2 points pour définir une droite
        idx = rng.choice(len(pts_in), size=2, replace=False)
        p1, p2 = pts_in[idx[0]], pts_in[idx[1]]
        dp = p2 - p1
        dp_len = float(np.hypot(dp[0], dp[1]))
        if dp_len < 1e-9:
            continue
        dp_unit = dp / dp_len
        dp_normal = np.array([-dp_unit[1], dp_unit[0]])

        # Distance perpendiculaire de tous les points à cette droite
        dists = np.abs((pts_in - p1) @ dp_normal)
        inliers_mask = dists < inlier_threshold
        count = int(np.sum(inliers_mask))

        if count > best_count:
            best_count = count
            best_inliers_mask = inliers_mask

    if best_inliers_mask is None or best_count < min_inliers:
        return seg

    inlier_pts = pts_in[best_inliers_mask]

    # Projeter les inliers sur la direction du segment original
    t_inliers = (inlier_pts - origin) @ direction
    t_min = float(t_inliers.min())
    t_max = float(t_inliers.max())

    # Nouvelles extrémités
    new_x1 = origin[0] + min(t_min, 0.0) * direction[0]
    new_y1 = origin[1] + min(t_min, 0.0) * direction[1]
    new_x2 = origin[0] + max(t_max, seg_len) * direction[0]
    new_y2 = origin[1] + max(t_max, seg_len) * direction[1]

    new_len = float(np.hypot(new_x2 - new_x1, new_y2 - new_y1))
    extension = new_len - seg_len

    if extension < min_extension:
        return seg

    return DetectedSegment(
        x1=new_x1, y1=new_y1,
        x2=new_x2, y2=new_y2,
        source_slice=seg.source_slice,
        confidence=seg.confidence,
    )
