"""Détection des ouvertures (portes et fenêtres) le long des murs.

Deux approches disponibles :

1. ``detect_openings_density`` (recommandée) : utilise les points 2D bruts de
   chaque slice. Plus robuste car indépendant de la qualité des segments Hough.
   - PORTE : densité faible en MID et LOW, présente en HIGH.
   - FENÊTRE : densité faible en MID, présente en HIGH et LOW.

2. ``detect_openings_along_wall`` / ``detect_all_openings`` (legacy) : utilise
   les DensityMapResult pixelisées. Conservée pour la compatibilité des tests.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from scan2plan.detection.line_detection import DetectedSegment
from scan2plan.slicing.density_map import DensityMapResult
from scan2plan.utils.coordinate import metric_to_pixel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclass Opening — API unifiée
# ---------------------------------------------------------------------------

_BAND_HALF_WIDTH = 0.10
_DENSITY_THRESHOLD_RATIO = 0.15
_MIN_GAP_PIXELS = 3


@dataclass
class Opening:
    """Ouverture (porte ou fenêtre) détectée le long d'un mur.

    Deux modes de construction :
    - Nouvelle API : fournir ``type``, ``x1/y1/x2/y2``, ``width`` directement.
    - API legacy : fournir ``type``, ``wall_segment``, ``position_start``,
      ``position_end``, ``width`` — les coordonnées absolues sont calculées
      automatiquement dans ``__post_init__``.

    Attributes:
        type: ``"door"`` ou ``"window"``.
        x1: Coordonnée X du début de l'ouverture (mètres).
        y1: Coordonnée Y du début de l'ouverture (mètres).
        x2: Coordonnée X de la fin de l'ouverture (mètres).
        y2: Coordonnée Y de la fin de l'ouverture (mètres).
        width: Largeur de l'ouverture (mètres).
        wall_segment_idx: Indice du mur porteur dans la liste des segments.
        confidence: Score de confiance 0–1.
        wall_segment: Segment de mur source (API legacy, optionnel).
        position_start: Position le long du mur depuis p1 (API legacy).
        position_end: Position le long du mur jusqu'à la fin (API legacy).
    """

    type: str
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    width: float = 0.0
    wall_segment_idx: int = -1
    confidence: float = 1.0
    # Champs legacy pour la compatibilité avec les tests et writers existants
    wall_segment: DetectedSegment | None = field(default=None, repr=False)
    position_start: float = 0.0
    position_end: float = 0.0

    def __post_init__(self) -> None:
        """Dérive x1/y1/x2/y2 depuis wall_segment + position si non fournis."""
        if self.x1 == 0.0 and self.y1 == 0.0 and self.x2 == 0.0 and self.y2 == 0.0:
            seg = self.wall_segment
            if seg is not None and seg.length > 1e-9:
                length = seg.length
                t_s = self.position_start / length
                t_e = self.position_end / length
                self.x1 = seg.x1 + t_s * (seg.x2 - seg.x1)
                self.y1 = seg.y1 + t_s * (seg.y2 - seg.y1)
                self.x2 = seg.x1 + t_e * (seg.x2 - seg.x1)
                self.y2 = seg.y1 + t_e * (seg.y2 - seg.y1)
        if self.width == 0.0 and self.position_end > self.position_start:
            self.width = self.position_end - self.position_start

    def start_xy(self) -> tuple[float, float]:
        """Coordonnées métriques du début de l'ouverture."""
        return self.x1, self.y1

    def end_xy(self) -> tuple[float, float]:
        """Coordonnées métriques de la fin de l'ouverture."""
        return self.x2, self.y2

    def normal(self) -> tuple[float, float]:
        """Vecteur normal unitaire au mur (perpendiculaire, rotation +90°)."""
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        length = max(1e-9, np.hypot(dx, dy))
        return -dy / length, dx / length


# ---------------------------------------------------------------------------
# Nouvelle API — détection par profil de densité sur points 2D bruts
# ---------------------------------------------------------------------------


def detect_openings_density(
    wall_segments: list[DetectedSegment],
    points_high: np.ndarray,
    points_mid: np.ndarray,
    points_low: np.ndarray,
    corridor_width: float = 0.25,
    bin_length: float = 0.10,
    density_threshold_ratio: float = 0.15,
    min_opening_width: float = 0.50,
    max_opening_width: float = 2.50,
    min_gap_bins: int = 4,
) -> list[Opening]:
    """Détecte les ouvertures par profil de densité sur les points 2D bruts.

    Pour chaque segment de mur (slice HIGH après fusion) :
    1. Construire un couloir de largeur ``corridor_width`` le long du mur.
    2. Découper en bins de longueur ``bin_length``.
    3. Compter les points dans chaque bin pour HIGH, MID, LOW.
    4. Identifier les zones de faible densité en MID.
    5. Classifier porte (LOW vide) ou fenêtre (LOW plein).

    Args:
        wall_segments: Segments de mur après fusion (coordonnées métriques).
        points_high: Points 2D (N, 2+) de la slice HIGH.
        points_mid: Points 2D (M, 2+) de la slice MID.
        points_low: Points 2D (K, 2+) de la slice LOW.
        corridor_width: Demi-largeur du couloir autour du mur (mètres).
        bin_length: Longueur de chaque bin (mètres).
        density_threshold_ratio: Ratio par rapport à la densité moyenne HIGH
            en-dessous duquel un bin est considéré vide.
        min_opening_width: Largeur minimale d'une ouverture (mètres).
        max_opening_width: Largeur maximale d'une ouverture (mètres).
        min_gap_bins: Nombre minimal de bins consécutifs vides.

    Returns:
        Liste d'``Opening`` détectées, triées par mur puis par position.
    """
    pts_h = _ensure_2d(points_high)
    pts_m = _ensure_2d(points_mid)
    pts_l = _ensure_2d(points_low)

    openings: list[Opening] = []

    for seg_idx, seg in enumerate(wall_segments):
        if seg.length < min_opening_width:
            continue

        origin, direction, normal_vec = _seg_local_frame(seg)
        n_bins = max(1, int(round(seg.length / bin_length)))
        actual_bin = seg.length / n_bins

        prof_h = _compute_density_profile(pts_h, origin, direction, normal_vec, seg.length, n_bins, corridor_width)
        prof_m = _compute_density_profile(pts_m, origin, direction, normal_vec, seg.length, n_bins, corridor_width)
        prof_l = _compute_density_profile(pts_l, origin, direction, normal_vec, seg.length, n_bins, corridor_width)

        mean_high = float(np.mean(prof_h)) if prof_h.max() > 0 else 1.0
        if mean_high < 1e-6:
            continue
        threshold = mean_high * density_threshold_ratio

        is_empty_mid = prof_m < threshold
        gaps = _find_consecutive_gaps(is_empty_mid, min_gap_bins)

        for gap_start, gap_end in gaps:
            gap_width = (gap_end - gap_start) * actual_bin
            if gap_width < min_opening_width or gap_width > max_opening_width:
                continue

            low_in_gap = prof_l[gap_start:gap_end]
            ratio_empty_low = float(np.mean(low_in_gap < threshold)) if len(low_in_gap) else 0.0

            opening_type = "door" if ratio_empty_low > 0.50 else "window"

            pt_start = origin + direction * (gap_start * actual_bin)
            pt_end = origin + direction * (gap_end * actual_bin)

            # Confiance : porte = ratio LOW vide, fenêtre = ratio LOW plein
            conf = ratio_empty_low if opening_type == "door" else 1.0 - ratio_empty_low

            openings.append(Opening(
                type=opening_type,
                x1=float(pt_start[0]),
                y1=float(pt_start[1]),
                x2=float(pt_end[0]),
                y2=float(pt_end[1]),
                width=gap_width,
                wall_segment_idx=seg_idx,
                confidence=float(np.clip(conf, 0.0, 1.0)),
                wall_segment=seg,
                position_start=gap_start * actual_bin,
                position_end=gap_end * actual_bin,
            ))

            logger.debug(
                "%s w=%.2fm sur mur#%d (low_empty=%.0f%%)",
                opening_type.upper(), gap_width, seg_idx, ratio_empty_low * 100,
            )

    n_doors = sum(1 for o in openings if o.type == "door")
    n_windows = sum(1 for o in openings if o.type == "window")
    logger.info(
        "detect_openings_density : %d murs -> %d ouvertures (%dP %dF)",
        len(wall_segments), len(openings), n_doors, n_windows,
    )
    return openings


# ---------------------------------------------------------------------------
# Helpers de la nouvelle approche
# ---------------------------------------------------------------------------


def _ensure_2d(points: np.ndarray) -> np.ndarray:
    """Retourne les colonnes X,Y d'un tableau (N, 2+) ou vide si vide."""
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return points[:, :2].astype(np.float64)


def _seg_local_frame(
    seg: DetectedSegment,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retourne (origin, direction, normal) d'un segment comme tableaux NumPy."""
    origin = np.array([seg.x1, seg.y1], dtype=np.float64)
    dx = seg.x2 - seg.x1
    dy = seg.y2 - seg.y1
    length = max(1e-9, np.hypot(dx, dy))
    direction = np.array([dx / length, dy / length], dtype=np.float64)
    normal_vec = np.array([-dy / length, dx / length], dtype=np.float64)
    return origin, direction, normal_vec


def _compute_density_profile(
    points_2d: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    normal_vec: np.ndarray,
    wall_length: float,
    n_bins: int,
    corridor_width: float,
) -> np.ndarray:
    """Calcule le profil de densité de points le long d'un mur.

    Args:
        points_2d: Points (N, 2) de la slice.
        origin: Point de départ du mur.
        direction: Vecteur direction unitaire du mur.
        normal_vec: Vecteur normal unitaire.
        wall_length: Longueur du mur (mètres).
        n_bins: Nombre de bins.
        corridor_width: Demi-largeur du couloir (mètres).

    Returns:
        Array float64 (n_bins,) — nombre de points par bin.
    """
    if len(points_2d) == 0:
        return np.zeros(n_bins, dtype=np.float64)

    delta = points_2d - origin
    t = delta @ direction
    d = np.abs(delta @ normal_vec)

    mask = (d < corridor_width) & (t >= -0.05) & (t <= wall_length + 0.05)
    t_filtered = t[mask]

    if len(t_filtered) == 0:
        return np.zeros(n_bins, dtype=np.float64)

    edges = np.linspace(0.0, wall_length, n_bins + 1)
    profile, _ = np.histogram(t_filtered, bins=edges)
    return profile.astype(np.float64)


def _find_consecutive_gaps(
    is_empty: np.ndarray,
    min_length: int,
) -> list[tuple[int, int]]:
    """Trouve les séquences consécutives de True d'au moins min_length bins.

    Args:
        is_empty: Masque booléen 1D (True = bin vide).
        min_length: Longueur minimale pour retenir une séquence.

    Returns:
        Liste de ``(start_idx, end_idx)`` exclusif (comme range).
    """
    gaps: list[tuple[int, int]] = []
    n = len(is_empty)
    i = 0
    while i < n:
        if is_empty[i]:
            j = i + 1
            while j < n and is_empty[j]:
                j += 1
            if j - i >= min_length:
                gaps.append((i, j))
            i = j
        else:
            i += 1
    return gaps


# ---------------------------------------------------------------------------
# API legacy — détection via DensityMapResult pixelisées
# ---------------------------------------------------------------------------


def detect_openings_along_wall(
    wall_segment: DetectedSegment,
    density_maps: dict[str, DensityMapResult],
    binary_images: dict[str, np.ndarray],
    min_door_width: float = 0.60,
    max_door_width: float = 1.40,
    min_window_width: float = 0.30,
    max_window_width: float = 2.50,
) -> list[Opening]:
    """Détecte les ouvertures le long d'un segment de mur (approche legacy DensityMap).

    Args:
        wall_segment: Segment de mur de référence.
        density_maps: Density maps par label de slice.
        binary_images: Images binaires par label (non utilisées directement).
        min_door_width: Largeur minimale d'une porte (mètres).
        max_door_width: Largeur maximale d'une porte (mètres).
        min_window_width: Largeur minimale d'une fenêtre (mètres).
        max_window_width: Largeur maximale d'une fenêtre (mètres).

    Returns:
        Liste d'``Opening`` triées par position de début.
    """
    if "high" not in density_maps:
        return []

    profiles: dict[str, np.ndarray] = {}
    for label, dmap in density_maps.items():
        profiles[label] = _extract_wall_profile(wall_segment, dmap)

    high_profile = profiles.get("high", np.array([]))
    if len(high_profile) == 0:
        return []

    mid_profile = profiles.get("mid", np.array([]))
    low_profile = profiles.get("low", np.array([]))

    high_norm = _normalize_profile(high_profile)
    n = len(high_norm)
    mid_norm = (
        _resize_profile(_normalize_profile(mid_profile), n) if len(mid_profile) else np.zeros(n)
    )
    low_norm = (
        _resize_profile(_normalize_profile(low_profile), n) if len(low_profile) else np.zeros(n)
    )

    high_present = high_norm > _DENSITY_THRESHOLD_RATIO
    mid_absent = mid_norm <= _DENSITY_THRESHOLD_RATIO
    low_absent = low_norm <= _DENSITY_THRESHOLD_RATIO

    resolution = _get_profile_resolution(wall_segment, density_maps)
    openings: list[Opening] = []

    door_gaps = _find_gaps(high_present & mid_absent & low_absent)
    for start_px, end_px in door_gaps:
        opening = _make_opening_legacy(
            "door", wall_segment, start_px, end_px, n, resolution, high_norm,
            min_door_width, max_door_width,
        )
        if opening is not None:
            openings.append(opening)

    window_gaps = _find_gaps(high_present & mid_absent & ~low_absent)
    for start_px, end_px in window_gaps:
        opening = _make_opening_legacy(
            "window", wall_segment, start_px, end_px, n, resolution, high_norm,
            min_window_width, max_window_width,
        )
        if opening is not None:
            openings.append(opening)

    openings.sort(key=lambda o: o.position_start)

    logger.debug(
        "Mur (%.2f, %.2f)->(%.2f, %.2f) : %d ouvertures.",
        wall_segment.x1, wall_segment.y1, wall_segment.x2, wall_segment.y2,
        len(openings),
    )
    return openings


def detect_all_openings(
    wall_segments: list[DetectedSegment],
    density_maps: dict[str, DensityMapResult],
    binary_images: dict[str, np.ndarray],
    config: dict,
) -> list[Opening]:
    """Détecte les ouvertures sur tous les segments de murs (approche legacy).

    Args:
        wall_segments: Liste des segments de murs confirmés.
        density_maps: Density maps par label de slice.
        binary_images: Images binaires par label.
        config: Clés optionnelles ``min_door_width``, ``max_door_width``,
            ``min_window_width``, ``max_window_width``.

    Returns:
        Liste de toutes les ``Opening`` détectées.
    """
    min_door = float(config.get("min_door_width", 0.60))
    max_door = float(config.get("max_door_width", 1.40))
    min_win = float(config.get("min_window_width", 0.30))
    max_win = float(config.get("max_window_width", 2.50))

    all_openings: list[Opening] = []
    for seg in wall_segments:
        found = detect_openings_along_wall(
            seg, density_maps, binary_images,
            min_door_width=min_door, max_door_width=max_door,
            min_window_width=min_win, max_window_width=max_win,
        )
        all_openings.extend(found)

    logger.info(
        "detect_all_openings : %d murs -> %d ouvertures (%d portes, %d fenetres).",
        len(wall_segments), len(all_openings),
        sum(1 for o in all_openings if o.type == "door"),
        sum(1 for o in all_openings if o.type == "window"),
    )
    return all_openings


# ---------------------------------------------------------------------------
# Helpers privés de l'API legacy
# ---------------------------------------------------------------------------


def _extract_wall_profile(
    wall_segment: DetectedSegment,
    dmap: DensityMapResult,
) -> np.ndarray:
    """Extrait le profil de densité intégrée le long d'un segment de mur."""
    length = wall_segment.length
    if length < dmap.resolution:
        return np.array([])

    n_samples = max(1, int(round(length / dmap.resolution)))
    dx = wall_segment.x2 - wall_segment.x1
    dy = wall_segment.y2 - wall_segment.y1
    ux, uy = dx / length, dy / length
    px, py = -uy, ux

    band_px = max(1, int(round(_BAND_HALF_WIDTH / dmap.resolution)))
    profile = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        t = i / max(1, n_samples - 1)
        mx = wall_segment.x1 + t * dx
        my = wall_segment.y1 + t * dy
        total = 0.0
        for k in range(-band_px, band_px + 1):
            bx = mx + k * dmap.resolution * px
            by = my + k * dmap.resolution * py
            col, row = metric_to_pixel(bx, by, dmap.x_min, dmap.y_min, dmap.resolution, dmap.height)
            if 0 <= row < dmap.height and 0 <= col < dmap.width:
                total += float(dmap.image[row, col])
        profile[i] = total

    return profile


def _normalize_profile(profile: np.ndarray) -> np.ndarray:
    """Normalise un profil dans [0, 1] par rapport à son maximum."""
    if len(profile) == 0:
        return np.array([], dtype=np.float64)
    max_val = float(profile.max())
    if max_val < 1e-9:
        return np.zeros_like(profile, dtype=np.float64)
    return profile.astype(np.float64) / max_val


def _resize_profile(profile: np.ndarray, target_len: int) -> np.ndarray:
    """Redimensionne un profil 1D par interpolation linéaire."""
    if len(profile) == 0:
        return np.zeros(target_len, dtype=np.float64)
    if len(profile) == target_len:
        return profile.astype(np.float64)
    src_x = np.linspace(0.0, 1.0, len(profile))
    dst_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(dst_x, src_x, profile.astype(np.float64))


def _get_profile_resolution(
    wall_segment: DetectedSegment,
    density_maps: dict[str, DensityMapResult],
) -> float:
    """Retourne la résolution métrique du profil (mètres/échantillon)."""
    dmap = next(iter(density_maps.values()), None)
    if dmap is None:
        return 0.005
    length = wall_segment.length
    n_samples = max(1, int(round(length / dmap.resolution)))
    return length / n_samples


def _find_gaps(mask: np.ndarray) -> list[tuple[int, int]]:
    """Identifie les plages de True consécutifs dans un masque booléen.

    Returns:
        Liste de ``(start_idx, end_idx)`` (inclus/inclus) pour chaque plage
        d'au moins ``_MIN_GAP_PIXELS`` pixels consécutifs.
    """
    gaps: list[tuple[int, int]] = []
    in_gap = False
    start = 0

    for i, val in enumerate(mask):
        if val and not in_gap:
            in_gap = True
            start = i
        elif not val and in_gap:
            in_gap = False
            if i - start >= _MIN_GAP_PIXELS:
                gaps.append((start, i - 1))

    if in_gap and len(mask) - start >= _MIN_GAP_PIXELS:
        gaps.append((start, len(mask) - 1))

    return gaps


def _make_opening_legacy(
    opening_type: str,
    wall_segment: DetectedSegment,
    start_px: int,
    end_px: int,
    profile_len: int,
    resolution: float,
    high_norm: np.ndarray,
    min_width: float,
    max_width: float,
) -> Opening | None:
    """Construit un Opening depuis des indices de profil (API legacy)."""
    pos_start = start_px * resolution
    pos_end = (end_px + 1) * resolution
    width = pos_end - pos_start

    if width < min_width or width > max_width:
        return None

    left_idx = max(0, start_px - 1)
    right_idx = min(profile_len - 1, end_px + 1)
    left_val = float(high_norm[left_idx]) if left_idx < len(high_norm) else 0.0
    gap_left_val = float(high_norm[start_px]) if start_px < len(high_norm) else 0.0
    right_val = float(high_norm[right_idx]) if right_idx < len(high_norm) else 0.0
    gap_right_val = float(high_norm[end_px]) if end_px < len(high_norm) else 0.0
    left_drop = left_val - gap_left_val
    right_drop = right_val - gap_right_val
    confidence = float(np.clip((left_drop + right_drop) / 2.0, 0.0, 1.0))

    # Coordonnées absolues
    seg = wall_segment
    length = seg.length
    t_start = pos_start / max(1e-9, length)
    t_end = pos_end / max(1e-9, length)
    x1 = seg.x1 + t_start * (seg.x2 - seg.x1)
    y1 = seg.y1 + t_start * (seg.y2 - seg.y1)
    x2 = seg.x1 + t_end * (seg.x2 - seg.x1)
    y2 = seg.y1 + t_end * (seg.y2 - seg.y1)

    return Opening(
        type=opening_type,
        x1=x1, y1=y1, x2=x2, y2=y2,
        width=width,
        wall_segment_idx=-1,
        confidence=confidence,
        wall_segment=wall_segment,
        position_start=pos_start,
        position_end=pos_end,
    )


# ---------------------------------------------------------------------------
# Découpe des murs aux ouvertures
# ---------------------------------------------------------------------------


def cut_walls_at_openings(
    segments: list,
    openings: list[Opening],
    face_pairs: list,
    min_piece_length: float = 0.05,
) -> list:
    """Coupe les segments de mur aux emplacements des ouvertures.

    Pour chaque ouverture, identifie le segment porteur (via ``wall_segment_idx``)
    et sa face pairée (via ``face_pairs``), puis découpe chaque face en morceaux
    séparés par le gap de l'ouverture.

    Args:
        segments: Tous les segments après topologie (DetectedSegment ou Segment).
        openings: Ouvertures détectées avec ``wall_segment_idx`` renseigné.
        face_pairs: Paires de faces (FacePair) pour identifier la 2e face.
        min_piece_length: Longueur minimale d'un morceau conservé (mètres).

    Returns:
        Nouvelle liste de segments avec les murs coupés aux ouvertures.
    """
    from collections import defaultdict

    # Index seg_id → index dans segments, construit une seule fois
    sid_to_idx: dict[int, int] = {}
    for j, s in enumerate(segments):
        sid = getattr(s, "seg_id", -1)
        if sid >= 0:
            sid_to_idx[sid] = j

    cuts_by_seg: dict[int, list[Opening]] = defaultdict(list)

    for opening in openings:
        idx = opening.wall_segment_idx
        if idx < 0 or idx >= len(segments):
            continue
        cuts_by_seg[idx].append(opening)

        paired_idx = _find_paired_index(idx, segments, face_pairs, sid_to_idx=sid_to_idx)
        if paired_idx is not None:
            cuts_by_seg[paired_idx].append(opening)

    cut_indices = set(cuts_by_seg.keys())
    result: list = []
    for i, seg in enumerate(segments):
        if i not in cut_indices:
            result.append(seg)
        else:
            result.extend(_split_segment_at_openings(seg, cuts_by_seg[i], min_piece_length))

    return result


def _find_paired_index(
    seg_idx: int,
    segments: list,
    face_pairs: list,
    coord_tol: float = 0.10,
    sid_to_idx: dict[int, int] | None = None,
) -> int | None:
    """Cherche l'index de la face pairée d'un segment dans la liste segments.

    Stratégie en deux passes :
    1. Par seg_id (stable à travers snap/corners) — O(N) fiable.
    2. Fallback par coordonnées (tolérance coord_tol) si les seg_id manquent.

    Args:
        seg_idx: Index du segment source dans ``segments``.
        segments: Liste de tous les segments.
        face_pairs: Liste de FacePair (avec .face_a, .face_b).
        coord_tol: Tolérance de distance pour le fallback coordonnées (m).
        sid_to_idx: Index pré-construit seg_id → index (évite de le reconstruire).

    Returns:
        Index de la face pairée, ou None si non trouvé.
    """
    seg = segments[seg_idx]
    seg_sid = getattr(seg, "seg_id", -1)

    # Passe 1 : recherche par seg_id — robuste après snap/corners
    if seg_sid >= 0:
        # Utiliser l'index pré-construit ou le construire si non fourni
        if sid_to_idx is None:
            sid_to_idx = {}
            for j, s in enumerate(segments):
                sid = getattr(s, "seg_id", -1)
                if sid >= 0:
                    sid_to_idx[sid] = j

        for pair in face_pairs:
            fa_sid = getattr(pair.face_a, "seg_id", -1)
            fb_sid = getattr(pair.face_b, "seg_id", -1)
            if fa_sid == seg_sid and fb_sid >= 0:
                j = sid_to_idx.get(fb_sid)
                if j is not None and j != seg_idx:
                    return j
            elif fb_sid == seg_sid and fa_sid >= 0:
                j = sid_to_idx.get(fa_sid)
                if j is not None and j != seg_idx:
                    return j

    # Passe 2 : fallback coordonnées (seg_id absents ou non trouvés)
    def _dist(s1, s2) -> float:
        d_fwd = abs(s1.x1 - s2.x1) + abs(s1.y1 - s2.y1) + abs(s1.x2 - s2.x2) + abs(s1.y2 - s2.y2)
        d_rev = abs(s1.x1 - s2.x2) + abs(s1.y1 - s2.y2) + abs(s1.x2 - s2.x1) + abs(s1.y2 - s2.y1)
        return min(d_fwd, d_rev)

    for pair in face_pairs:
        fa, fb = pair.face_a, pair.face_b
        if _dist(seg, fa) < coord_tol:
            for j, s in enumerate(segments):
                if j != seg_idx and _dist(s, fb) < coord_tol:
                    return j
        elif _dist(seg, fb) < coord_tol:
            for j, s in enumerate(segments):
                if j != seg_idx and _dist(s, fa) < coord_tol:
                    return j
    return None


def _split_segment_at_openings(
    seg,
    openings: list[Opening],
    min_piece_length: float,
) -> list:
    """Découpe un segment en retirant les zones d'ouverture.

    Projette chaque ouverture sur l'axe du segment, trie et fusionne les zones
    de coupe, puis retourne les morceaux restants.

    Args:
        seg: Segment à découper (DetectedSegment ou Segment).
        openings: Ouvertures à retirer de ce segment.
        min_piece_length: Morceaux plus courts que ce seuil sont ignorés.

    Returns:
        Liste de segments du même type que ``seg``.
    """
    dx = seg.x2 - seg.x1
    dy = seg.y2 - seg.y1
    seg_len = float(np.hypot(dx, dy))
    if seg_len < 1e-9:
        return [seg]

    ux, uy = dx / seg_len, dy / seg_len
    origin = np.array([seg.x1, seg.y1])

    # Projeter chaque ouverture → intervalles [t_start, t_end] sur l'axe du segment
    cut_zones: list[tuple[float, float]] = []
    for op in openings:
        t1 = float((op.x1 - seg.x1) * ux + (op.y1 - seg.y1) * uy)
        t2 = float((op.x2 - seg.x1) * ux + (op.y2 - seg.y1) * uy)
        t_s = max(0.0, min(t1, t2))
        t_e = min(seg_len, max(t1, t2))
        if t_e > t_s + 0.01:
            cut_zones.append((t_s, t_e))

    if not cut_zones:
        return [seg]

    cut_zones.sort(key=lambda c: c[0])

    # Fusionner les zones qui se chevauchent
    merged: list[tuple[float, float]] = [cut_zones[0]]
    for t_s, t_e in cut_zones[1:]:
        if t_s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], t_e))
        else:
            merged.append((t_s, t_e))

    # Construire les morceaux conservés (entre les coupures)
    pieces = []
    cursor = 0.0
    for t_s, t_e in merged:
        if t_s - cursor >= min_piece_length:
            p1 = origin + np.array([ux, uy]) * cursor
            p2 = origin + np.array([ux, uy]) * t_s
            pieces.append(_make_seg(seg, float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])))
        cursor = t_e

    if seg_len - cursor >= min_piece_length:
        p1 = origin + np.array([ux, uy]) * cursor
        p2 = origin + np.array([ux, uy]) * seg_len
        pieces.append(_make_seg(seg, float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])))

    return pieces if pieces else [seg]


def _make_seg(template, x1: float, y1: float, x2: float, y2: float):
    """Crée un nouveau segment du même type que ``template`` avec de nouvelles coordonnées."""
    cls = type(template)
    try:
        # Segment (wall_pairing) : a label, confidence, source_slice
        return cls(
            x1=x1, y1=y1, x2=x2, y2=y2,
            label=getattr(template, "label", "wall"),
            confidence=template.confidence,
            source_slice=template.source_slice,
        )
    except TypeError:
        # DetectedSegment : pas de label
        return cls(
            x1=x1, y1=y1, x2=x2, y2=y2,
            source_slice=template.source_slice,
            confidence=template.confidence,
        )


# ---------------------------------------------------------------------------
# Jambages — relie les deux faces d'un mur aux bords des ouvertures
# ---------------------------------------------------------------------------


def _seg_matches(seg, face, coord_tol: float = 0.03) -> bool:
    """Vérifie si ``seg`` correspond à ``face`` par proximité de coordonnées."""
    d_fwd = abs(seg.x1 - face.x1) + abs(seg.y1 - face.y1)
    d_rev = abs(seg.x1 - face.x2) + abs(seg.y1 - face.y2)
    return min(d_fwd, d_rev) < coord_tol


def create_jamb_segments(
    openings: list[Opening],
    segments: list,
    face_pairs: list,
) -> list:
    """Crée les segments de jambage pour chaque ouverture pairée.

    Pour chaque ouverture sur un mur pairé :
    1. Trouve le mur porteur par ``wall_segment_id`` (stable), puis par idx.
    2. Trouve la face pairée via ``face_pairs`` en cherchant par seg_id.
    3. Crée un segment reliant les deux faces à chaque bord de l'ouverture.

    Chaque ouverture pairée produit 2 jambages (un par bord). Les ouvertures
    sur des murs non pairés sont ignorées.

    Args:
        openings: Ouvertures détectées avec ``wall_segment_id`` renseigné.
        segments: Liste de tous les segments originaux (AVANT découpe).
        face_pairs: Paires de faces (FacePair) pour identifier la 2e face.

    Returns:
        Liste de segments représentant les jambages (même type que ``segments``),
        avec ``label="jamb"``.
    """
    jambs: list = []

    # Index par seg_id pour la recherche O(1)
    seg_by_id: dict[int, object] = {}
    for seg in segments:
        sid = getattr(seg, "seg_id", -1)
        if sid >= 0:
            seg_by_id[sid] = seg

    # Index FacePair par seg_id des deux faces
    pair_by_id: dict[int, object] = {}
    for pair in face_pairs:
        fa_id = getattr(pair.face_a, "seg_id", -1)
        fb_id = getattr(pair.face_b, "seg_id", -1)
        if fa_id >= 0:
            pair_by_id[fa_id] = pair
        if fb_id >= 0:
            pair_by_id[fb_id] = pair

    for opening in openings:
        # Résoudre le mur porteur par ID puis par index
        seg_id = getattr(opening, "wall_segment_id", -1)
        wall_seg = seg_by_id.get(seg_id) if seg_id >= 0 else None
        if wall_seg is None:
            idx = opening.wall_segment_idx
            if 0 <= idx < len(segments):
                wall_seg = segments[idx]
        if wall_seg is None:
            continue

        # Trouver la paire par ID du mur
        wall_id = getattr(wall_seg, "seg_id", -1)
        pair = pair_by_id.get(wall_id)
        if pair is None:
            # Fallback : recherche par coordonnées
            for p in face_pairs:
                if _seg_matches(wall_seg, p.face_a) or _seg_matches(wall_seg, p.face_b):
                    pair = p
                    break
        if pair is None:
            continue

        # Face opposée
        wall_is_a = _seg_matches(wall_seg, pair.face_a)
        paired_face = pair.face_b if wall_is_a else pair.face_a

        # Offset = normale unitaire au mur × épaisseur (perpendiculaire garanti)
        dx = wall_seg.x2 - wall_seg.x1
        dy = wall_seg.y2 - wall_seg.y1
        seg_length = max(float(np.hypot(dx, dy)), 1e-9)
        normal = np.array([-dy, dx]) / seg_length
        offset = normal * pair.thickness
        # Corriger le signe : l'offset doit pointer vers la face opposée
        mid_a = np.array([(wall_seg.x1 + wall_seg.x2) / 2.0,
                          (wall_seg.y1 + wall_seg.y2) / 2.0])
        mid_b = np.array([(paired_face.x1 + paired_face.x2) / 2.0,
                          (paired_face.y1 + paired_face.y2) / 2.0])
        if np.dot(offset, mid_b - mid_a) < 0:
            offset = -offset

        # Projeter les bords de l'ouverture sur la droite du mur
        p1 = np.array([wall_seg.x1, wall_seg.y1])
        direction = np.array([dx, dy]) / seg_length
        for pt_raw in (np.array([opening.x1, opening.y1]),
                       np.array([opening.x2, opening.y2])):
            t = float(np.dot(pt_raw - p1, direction))
            pt_a = p1 + t * direction   # projeté sur le mur
            pt_b = pt_a + offset        # face opposée
            jamb = _make_seg(wall_seg,
                             float(pt_a[0]), float(pt_a[1]),
                             float(pt_b[0]), float(pt_b[1]))
            try:
                jamb.label = "jamb"
            except AttributeError:
                pass
            jambs.append(jamb)

    logger.debug("create_jamb_segments : %d ouvertures -> %d jambages", len(openings), len(jambs))
    return jambs
