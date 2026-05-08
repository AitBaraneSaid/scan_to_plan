"""Fusion de segments colinéaires fragmentés issus de la détection Hough."""

from __future__ import annotations

import logging

import numpy as np

from scan2plan.detection.line_detection import DetectedSegment
from scan2plan.utils.geometry import (
    angle_between_segments,
    perpendicular_distance_segment_to_segment,
    segments_overlap_or_gap,
)

logger = logging.getLogger(__name__)

_MAX_ITERATIONS = 10
_EPSILON = 1e-9


def fuse_collinear_segments(
    segments: list[DetectedSegment],
    angle_tolerance_deg: float = 3.0,
    perpendicular_dist: float = 0.015,
    max_gap: float = 0.20,
    verbose: bool = False,
) -> list[DetectedSegment]:
    """Fusionne les segments quasi-colinéaires en segments continus.

    Deux segments sont fusionnés si :
    1. Leur angle est < ``angle_tolerance_deg``.
    2. La distance perpendiculaire entre leurs droites est < ``perpendicular_dist``.
    3. Le gap ou chevauchement le long de la direction commune est < ``max_gap``.

    L'algorithme itère jusqu'à convergence (aucune fusion) ou jusqu'à
    ``_MAX_ITERATIONS`` passes.

    Args:
        segments: Liste de ``DetectedSegment`` en coordonnées métriques.
        angle_tolerance_deg: Tolérance angulaire pour la colinéarité (degrés).
        perpendicular_dist: Distance perpendiculaire maximale (mètres).
            Défaut 1.5 cm — plus strict que 3 cm pour éviter de fusionner
            les deux faces d'un même mur (distantes de 15-20 cm).
        max_gap: Gap maximal entre segments à fusionner (mètres).
        verbose: Si True, logue chaque fusion avec ses métriques (angle,
            distance perp, gap) et un résumé overlap vs gap en fin.

    Returns:
        Liste de ``DetectedSegment`` fusionnés (longueur ≤ entrée).

    Example:
        >>> result = fuse_collinear_segments(segs, angle_tolerance_deg=3.0)
        >>> len(result) <= len(segs)
        True
    """
    if not segments:
        return []

    angle_tol_rad = float(np.deg2rad(angle_tolerance_deg))
    result = list(segments)
    n_initial = len(result)
    total_overlap = 0
    total_gap = 0

    for iteration in range(_MAX_ITERATIONS):
        result, n_fused, n_overlap, n_gap = _fusion_pass(
            result, angle_tol_rad, perpendicular_dist, max_gap, verbose=verbose
        )
        total_overlap += n_overlap
        total_gap += n_gap
        logger.debug("Fusion passe %d : %d fusions.", iteration + 1, n_fused)
        if n_fused == 0:
            break

    logger.info(
        "Fusion segments : %d -> %d segments en %d passes (overlap=%d, gap=%d).",
        n_initial,
        len(result),
        iteration + 1,
        total_overlap,
        total_gap,
    )
    if verbose:
        logger.info(
            "Micro-fusion: %d par overlap, %d par gap, total %d",
            total_overlap, total_gap, total_overlap + total_gap,
        )
    return result


def _fusion_pass(
    segments: list[DetectedSegment],
    angle_tol_rad: float,
    perp_dist: float,
    max_gap: float,
    verbose: bool = False,
) -> tuple[list[DetectedSegment], int, int, int]:
    """Effectue une passe de fusion sur la liste de segments.

    Args:
        segments: Liste de ``DetectedSegment``.
        angle_tol_rad: Tolérance angulaire en RADIANS.
        perp_dist: Distance perpendiculaire max (mètres).
        max_gap: Gap max (mètres).
        verbose: Si True, logue chaque fusion individuelle.

    Returns:
        (liste fusionnée, n_fused_total, n_overlap, n_gap).
    """
    used = [False] * len(segments)
    fused: list[DetectedSegment] = []
    n_fused = 0
    n_overlap = 0
    n_gap = 0

    for i, seg_i in enumerate(segments):
        if used[i]:
            continue
        current = seg_i
        for j in range(i + 1, len(segments)):
            if used[j]:
                continue
            fusible, gap_val = _are_fusible_detail(
                current, segments[j], angle_tol_rad, perp_dist, max_gap
            )
            if fusible:
                if verbose:
                    angle = angle_between_segments(current.as_tuple(), segments[j].as_tuple())
                    d = perpendicular_distance_segment_to_segment(
                        current.as_tuple(), segments[j].as_tuple()
                    )
                    logger.info(
                        "FUSE #%d+#%d: angle=%.1f° perp=%.1fcm gap=%.1fcm "
                        "len_a=%.0fcm len_b=%.0fcm",
                        i, j,
                        float(np.degrees(angle)), d * 100, gap_val * 100,
                        current.length * 100, segments[j].length * 100,
                    )
                if gap_val < 0:
                    n_overlap += 1
                else:
                    n_gap += 1
                current = _merge_two(current, segments[j])
                used[j] = True
                n_fused += 1
        fused.append(current)
        used[i] = True

    return fused, n_fused, n_overlap, n_gap


def _are_fusible_detail(
    s1: DetectedSegment,
    s2: DetectedSegment,
    angle_tol_rad: float,
    perp_dist: float,
    max_gap: float,
) -> tuple[bool, float]:
    """Vérifie si deux segments satisfont les 3 critères de fusion.

    Args:
        s1: Premier segment.
        s2: Second segment.
        angle_tol_rad: Tolérance angulaire en radians.
        perp_dist: Distance perpendiculaire max (mètres).
        max_gap: Gap max (mètres).

    Returns:
        ``(fusible, gap_value)`` — gap négatif = overlap, positif = gap réel.
    """
    angle = angle_between_segments(s1.as_tuple(), s2.as_tuple())
    if angle > angle_tol_rad:
        return False, 0.0

    d = perpendicular_distance_segment_to_segment(s1.as_tuple(), s2.as_tuple())
    if d > perp_dist:
        return False, 0.0

    gap = segments_overlap_or_gap(s1.as_tuple(), s2.as_tuple())
    return gap <= max_gap, gap


def fuse_with_intersection_guard(
    segments: list[DetectedSegment],
    angle_tolerance_deg: float = 3.0,
    perpendicular_dist: float = 0.02,
    max_gap: float = 0.25,
) -> list[DetectedSegment]:
    """Macro-fusion post-régularisation avec garde d'intersection.

    Identique à ``fuse_collinear_segments`` mais ajoute un critère :
    deux segments colinéaires ne sont PAS fusionnés si un segment
    perpendiculaire (± 80°) traverse l'espace entre eux — signe qu'une
    intersection réelle sépare les deux tronçons.

    Conçue pour être appelée APRÈS la régularisation angulaire, quand
    tous les segments sont alignés sur les directions dominantes.

    Args:
        segments: Liste de ``DetectedSegment`` après régularisation.
        angle_tolerance_deg: Tolérance angulaire colinéarité (degrés).
        perpendicular_dist: Distance perpendiculaire max (mètres).
        max_gap: Gap maximal entre deux fragments à fusionner (mètres).

    Returns:
        Liste de ``DetectedSegment`` fusionnés.
    """
    if not segments:
        return []

    angle_tol_rad = float(np.deg2rad(angle_tolerance_deg))
    result = list(segments)
    n_initial = len(result)

    for iteration in range(_MAX_ITERATIONS):
        result, n_fused, _, _ = _fusion_pass_guarded(
            result, angle_tol_rad, perpendicular_dist, max_gap
        )
        logger.debug("Macro-fusion passe %d : %d fusions.", iteration + 1, n_fused)
        if n_fused == 0:
            break

    logger.info(
        "Macro-fusion : %d -> %d segments en %d passes.",
        n_initial, len(result), iteration + 1,
    )
    return result


def _fusion_pass_guarded(
    segments: list[DetectedSegment],
    angle_tol_rad: float,
    perp_dist: float,
    max_gap: float,
) -> tuple[list[DetectedSegment], int, int, int]:
    """Passe de fusion avec garde d'intersection perpendiculaire.

    Args:
        segments: Liste de ``DetectedSegment``.
        angle_tol_rad: Tolérance angulaire en radians.
        perp_dist: Distance perpendiculaire max (mètres).
        max_gap: Gap max (mètres).

    Returns:
        (liste fusionnée, n_fused_total, 0, 0).
    """
    used = [False] * len(segments)
    fused: list[DetectedSegment] = []
    n_fused = 0

    for i, seg_i in enumerate(segments):
        if used[i]:
            continue
        current = seg_i
        for j in range(i + 1, len(segments)):
            if used[j]:
                continue
            fusible, _ = _are_fusible_detail(
                current, segments[j], angle_tol_rad, perp_dist, max_gap
            )
            if not fusible:
                continue
            if _intersection_blocks(current, segments[j], segments, i, j):
                continue
            current = _merge_two(current, segments[j])
            used[j] = True
            n_fused += 1
        fused.append(current)
        used[i] = True

    return fused, n_fused, 0, 0


def _intersection_blocks(
    s1: DetectedSegment,
    s2: DetectedSegment,
    all_segs: list[DetectedSegment],
    idx1: int,
    idx2: int,
) -> bool:
    """Vérifie si un segment perpendiculaire bloque la fusion de s1 et s2.

    Cherche dans ``all_segs`` un segment tiers (ni s1 ni s2) qui soit :
    1. Quasi-perpendiculaire à s1 (angle > 60°).
    2. Dont une extrémité se trouve dans la zone de gap entre s1 et s2.

    Args:
        s1: Premier segment candidat à la fusion.
        s2: Second segment candidat à la fusion.
        all_segs: Tous les segments courants.
        idx1: Index de s1 dans all_segs.
        idx2: Index de s2 dans all_segs.

    Returns:
        True si un segment perpendiculaire bloque, False sinon.
    """
    # Direction de s1
    dx = s1.x2 - s1.x1
    dy = s1.y2 - s1.y1
    length = float(np.hypot(dx, dy))
    if length < _EPSILON:
        return False
    ux, uy = dx / length, dy / length

    # Projections des extrémités sur l'axe de s1
    def proj(x: float, y: float) -> float:
        return x * ux + y * uy

    p1_min = min(proj(s1.x1, s1.y1), proj(s1.x2, s1.y2))
    p1_max = max(proj(s1.x1, s1.y1), proj(s1.x2, s1.y2))
    p2_min = min(proj(s2.x1, s2.y1), proj(s2.x2, s2.y2))
    p2_max = max(proj(s2.x1, s2.y1), proj(s2.x2, s2.y2))

    # Projections internes des deux segments (les bouts qui se font face)
    # p1_inner = extrémité de s1 côté gap, p2_inner = extrémité de s2 côté gap
    p1_inner = min(p1_max, p2_max) if p1_max < p2_max else max(p1_min, p2_min)
    p2_inner = max(p1_min, p2_min) if p1_max > p2_max else min(p1_max, p2_max)
    # Zone de gap stricte : entre les deux extrémités internes, avec marge réduite
    # On retire la marge côté s1 et s2 pour ne pas attraper les extrémités T légitimes
    inner_min = min(p1_max, p2_min)
    inner_max = max(p1_min, p2_max)
    if inner_min >= inner_max:
        # Overlap : les segments se chevauchent, pas de gap réel
        inner_min, inner_max = min(p1_max, p2_max), max(p1_min, p2_min)
    # Marge interne : 2cm (pas 3cm) pour ne pas englober les extrémités des segments
    gap_start = inner_min + 0.02
    gap_end   = inner_max - 0.02
    if gap_start >= gap_end:
        # Gap trop petit pour être bloqué (< 4cm) → laisser fusionner
        return False

    # Tolérance perpendiculaire : l'obstacle doit traverser le gap
    # (pas simplement toucher l'extrémité d'un des segments — intersection T)
    perp_tol = 0.08  # 8 cm

    for k, s3 in enumerate(all_segs):
        if k == idx1 or k == idx2:
            continue
        # s3 doit être perpendiculaire à s1
        ang = float(np.degrees(
            np.arccos(min(1.0, abs(
                (s3.x2 - s3.x1) * ux + (s3.y2 - s3.y1) * uy
            ) / max(_EPSILON, float(np.hypot(s3.x2 - s3.x1, s3.y2 - s3.y1)))))
        ))
        # ang est l'angle entre s3 et s1 ; on veut proches de 90° -> > 60°
        if ang < 60.0:
            continue

        # Une extrémité de s3 doit être strictement dans le gap (pas aux bords)
        # ET proche de la droite de s1 (perp_tol)
        for ex, ey in [(s3.x1, s3.y1), (s3.x2, s3.y2)]:
            p_ep = proj(ex, ey)
            if gap_start <= p_ep <= gap_end:
                dist_perp = abs((ey - s1.y1) * ux - (ex - s1.x1) * uy)
                if dist_perp < perp_tol:
                    return True

    return False


def _merge_two(s1: DetectedSegment, s2: DetectedSegment) -> DetectedSegment:
    """Fusionne deux segments colinéaires en un seul.

    Calcule la droite de régression sur les 4 extrémités par SVD, puis
    projette les extrémités sur cette droite et conserve les projections
    extrêmes.

    Args:
        s1: Premier segment.
        s2: Second segment.

    Returns:
        Segment fusionné avec la confiance max des deux.
    """
    pts = np.array(
        [
            [s1.x1, s1.y1],
            [s1.x2, s1.y2],
            [s2.x1, s2.y1],
            [s2.x2, s2.y2],
        ],
        dtype=np.float64,
    )

    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center)
    direction = vt[0]

    projections = (pts - center) @ direction
    i_min, i_max = int(projections.argmin()), int(projections.argmax())
    p_start = center + projections[i_min] * direction
    p_end = center + projections[i_max] * direction

    return DetectedSegment(
        x1=float(p_start[0]),
        y1=float(p_start[1]),
        x2=float(p_end[0]),
        y2=float(p_end[1]),
        source_slice=s1.source_slice,
        confidence=max(s1.confidence, s2.confidence),
    )
