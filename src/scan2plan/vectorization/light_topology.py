"""Topologie légère : snap d'extrémités + fermeture de coins.

Remplace _resolve_intersections(distance=0.50) qui détruisait des segments
en étendant trop agressivement. Philosophie : toucher le moins possible.

Deux opérations seulement :
1. Snap des extrémités proches (< 3 cm) → corrige le bruit de quantification Hough.
2. Fermeture de coins (< 15 cm, angle > 60°) → referme les coins de pièces ouverts.

Aucune de ces deux opérations ne peut franchir une embrasure de porte (> 50 cm).
"""

from __future__ import annotations

import logging

import numpy as np

from scan2plan.detection.line_detection import DetectedSegment

logger = logging.getLogger(__name__)

Segment = DetectedSegment

# Longueur minimale d'un segment après snap — en dessous, c'est un artefact
_MIN_SEGMENT_LENGTH = 0.01  # 1 cm


def snap_endpoints(
    segments: list[Segment],
    tolerance: float = 0.03,
) -> list[Segment]:
    """Moyenne les extrémités de segments qui sont à moins de ``tolerance``.

    Algorithme :
    1. Collecter toutes les extrémités (2 par segment → 2N points).
    2. Grouper par proximité : union-find sur les paires à distance < tolerance.
    3. Pour chaque groupe, calculer le centroïde.
    4. Remplacer chaque extrémité par le centroïde de son groupe.
    5. Reconstruire les segments ; supprimer ceux raccourcis à < 1 cm.

    Le seuil de 3 cm est l'imprécision typique de Hough à 5 mm/pixel.
    Aucune embrasure de porte ne fait 3 cm — ce seuil est architecturalement
    inoffensif.

    Args:
        segments: Segments issus du pipeline (après snap angulaire et pairing).
        tolerance: Distance maximale entre deux extrémités pour les fusionner (m).

    Returns:
        Segments avec les extrémités proches fusionnées sur leur centroïde.
        Les artefacts de moins de 1 cm sont supprimés.

    Example:
        >>> s1 = DetectedSegment(0, 0, 1, 0, "high", 0.9)
        >>> s2 = DetectedSegment(1.02, 0, 1.02, 1, "high", 0.9)
        >>> result = snap_endpoints([s1, s2], tolerance=0.03)
        >>> abs(result[0].x2 - result[1].x1) < 0.001
        True
    """
    if not segments:
        return []

    n = len(segments)
    # Extraire les 2N extrémités : indice i→ (i//2 = segment, i%2 = endpoint)
    endpoints = np.zeros((2 * n, 2), dtype=float)
    for i, seg in enumerate(segments):
        endpoints[2 * i] = [seg.x1, seg.y1]
        endpoints[2 * i + 1] = [seg.x2, seg.y2]

    # Union-Find pour grouper les extrémités proches
    parent = list(range(2 * n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    # O(N²) — acceptable pour N < 500 segments
    for i in range(2 * n):
        for j in range(i + 1, 2 * n):
            if np.hypot(endpoints[i, 0] - endpoints[j, 0],
                        endpoints[i, 1] - endpoints[j, 1]) < tolerance:
                union(i, j)

    # Calculer le centroïde de chaque groupe
    groups: dict[int, list[int]] = {}
    for i in range(2 * n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    new_endpoints = endpoints.copy()
    for members in groups.values():
        centroid = endpoints[members].mean(axis=0)
        for m in members:
            new_endpoints[m] = centroid

    # Reconstruire les segments
    result: list[Segment] = []
    n_removed = 0
    for i, seg in enumerate(segments):
        x1, y1 = new_endpoints[2 * i]
        x2, y2 = new_endpoints[2 * i + 1]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < _MIN_SEGMENT_LENGTH:
            n_removed += 1
            continue
        result.append(DetectedSegment(
            x1=float(x1), y1=float(y1),
            x2=float(x2), y2=float(y2),
            source_slice=seg.source_slice,
            confidence=seg.confidence,
        ))

    logger.info(
        "snap_endpoints (tol=%.3fm) : %d → %d segments (%d supprimés).",
        tolerance, n, len(result), n_removed,
    )
    return result


def close_corners(
    segments: list[Segment],
    max_extension: float = 0.15,
    min_angle_deg: float = 60.0,
) -> list[Segment]:
    """Étend les segments quasi-perpendiculaires proches jusqu'à leur intersection.

    Pour chaque paire (Si, Sj) :
    1. Angle entre Si et Sj > min_angle_deg (quasi-perpendiculaires).
    2. Il existe une extrémité de Si et une extrémité de Sj distantes de < max_extension.
    3. Calculer le point d'intersection P des droites porteuses.
    4. Vérifier que P prolonge les deux segments (pas de l'autre côté).
    5. Vérifier que la distance extrémité→P < max_extension pour les deux.
    6. Étendre Si et Sj jusqu'à P.

    Le seuil de 15 cm est suffisant pour fermer les coins restants après macro-fusion,
    tout en restant très en dessous de la largeur minimale d'une embrasure (50 cm).

    Args:
        segments: Segments après snap_endpoints.
        max_extension: Extension maximale autorisée par extrémité (m).
        min_angle_deg: Angle minimal entre deux segments pour les considérer
            quasi-perpendiculaires et candidats à la fermeture (degrés).

    Returns:
        Segments avec les coins fermés.

    Example:
        >>> s1 = DetectedSegment(0, 0, 1, 0, "high", 0.9)    # horizontal
        >>> s2 = DetectedSegment(1.05, 0.05, 1.05, 1, "high", 0.9)  # vertical, gap 5cm
        >>> result = close_corners([s1, s2], max_extension=0.15)
        >>> abs(result[0].x2 - result[1].x1) < 0.001
        True
    """
    if not segments:
        return []

    min_angle_rad = float(np.deg2rad(min_angle_deg))
    # Travailler sur une liste mutable de tuples (x1, y1, x2, y2, source, conf)
    pts: list[list[float]] = [
        [seg.x1, seg.y1, seg.x2, seg.y2] for seg in segments
    ]
    n = len(segments)

    for i in range(n):
        for j in range(i + 1, n):
            angle = _angle_between(pts[i], pts[j])
            if angle < min_angle_rad:
                continue  # trop parallèles → pas un coin

            # Chercher la paire d'extrémités la plus proche
            ei, ej, dist = _closest_endpoint_pair(pts[i], pts[j])
            if dist > max_extension:
                continue  # trop loin → pas un coin à fermer

            # Calculer le point d'intersection des droites porteuses
            p = _line_intersection(pts[i], pts[j])
            if p is None:
                continue

            # Vérifier que P prolonge (et ne dépasse pas de max_extension) les deux
            ext_i = _extension_distance(pts[i], ei, p)
            ext_j = _extension_distance(pts[j], ej, p)
            if ext_i > max_extension or ext_j > max_extension:
                continue
            if not _is_prolongation(pts[i], ei, p):
                continue
            if not _is_prolongation(pts[j], ej, p):
                continue

            # Rejeter les cas en T : P doit être proche d'une extrémité des deux segments.
            # Si P est loin des deux extrémités de Sj (i.e. tombe à l'intérieur de Sj),
            # c'est une jonction T — géré par snap_t_junctions, pas close_corners.
            dist_j_p1 = float(np.hypot(p[0] - pts[j][0], p[1] - pts[j][1]))
            dist_j_p2 = float(np.hypot(p[0] - pts[j][2], p[1] - pts[j][3]))
            dist_i_p1 = float(np.hypot(p[0] - pts[i][0], p[1] - pts[i][1]))
            dist_i_p2 = float(np.hypot(p[0] - pts[i][2], p[1] - pts[i][3]))
            if min(dist_j_p1, dist_j_p2) > max_extension:
                continue  # P est à l'intérieur de Sj → T-junction, pas L-corner
            if min(dist_i_p1, dist_i_p2) > max_extension:
                continue  # P est à l'intérieur de Si → T-junction, pas L-corner

            # Étendre les extrémités vers P
            if ei == 0:
                pts[i][0], pts[i][1] = p[0], p[1]
            else:
                pts[i][2], pts[i][3] = p[0], p[1]

            if ej == 0:
                pts[j][0], pts[j][1] = p[0], p[1]
            else:
                pts[j][2], pts[j][3] = p[0], p[1]

    # Reconstruire les segments
    result: list[Segment] = []
    n_extended = 0
    for i, seg in enumerate(segments):
        x1, y1, x2, y2 = pts[i]
        changed = (
            abs(x1 - seg.x1) > 1e-9 or abs(y1 - seg.y1) > 1e-9 or
            abs(x2 - seg.x2) > 1e-9 or abs(y2 - seg.y2) > 1e-9
        )
        if changed:
            n_extended += 1
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < _MIN_SEGMENT_LENGTH:
            continue
        result.append(DetectedSegment(
            x1=float(x1), y1=float(y1),
            x2=float(x2), y2=float(y2),
            source_slice=seg.source_slice,
            confidence=seg.confidence,
        ))

    logger.info(
        "close_corners (max=%.3fm, min_angle=%.0f°) : %d segments, %d coins fermés.",
        max_extension, min_angle_deg, len(result), n_extended,
    )
    return result


def snap_t_junctions(
    segments: list[Segment],
    max_extension: float = 0.15,
    min_angle_deg: float = 60.0,
    face_pairs: list[tuple[int, int]] | None = None,
) -> list[Segment]:
    """Prolonge les extrémités libres vers la droite porteuse d'un segment perpendiculaire.

    Gère les intersections en T : quand l'extrémité de Si est proche de
    l'intérieur de Sj (pas de son extrémité), Si est prolongé jusqu'à la
    droite porteuse de Sj. Sj n'est pas modifié.

    Gestion des doubles faces : si ``face_pairs`` est fourni, quand la face A1
    est prolongée d'un delta longitudinal, sa jumelle A2 reçoit le même delta.
    Cela évite que les deux faces d'un même mur arrivent à des positions
    différentes sur le mur cible, produisant des artefacts en croix.

    Complémentaire de ``close_corners`` qui ne gère que les coins en L.

    Args:
        segments: Segments après ``close_corners``.
        max_extension: Distance maximale de prolongation (m).
        min_angle_deg: Angle minimal entre Si et Sj pour être considérés
            quasi-perpendiculaires (degrés).
        face_pairs: Liste de paires ``(idx_a, idx_b)`` — indices dans
            ``segments`` des faces jumelles d'un même mur physique.

    Returns:
        Segments avec les intersections T résolues.
    """
    if not segments:
        return []

    min_angle_rad = float(np.deg2rad(min_angle_deg))
    pts: list[list[float]] = [[s.x1, s.y1, s.x2, s.y2] for s in segments]
    n = len(segments)
    twin = _build_twin_table(n, face_pairs)
    n_snapped = 0

    for i in range(n):
        for ei in range(2):
            foot = _find_t_foot(pts, i, ei, twin, min_angle_rad, max_extension, n)
            if foot is None:
                continue
            foot_x, foot_y, delta_long, iux, iuy = foot
            _apply_endpoint(pts, i, ei, foot_x, foot_y)
            n_snapped += 1
            _propagate_to_twin(pts, twin, i, ei, delta_long, iux, iuy, max_extension)

    result: list[Segment] = []
    for i, seg in enumerate(segments):
        x1, y1, x2, y2 = pts[i]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < _MIN_SEGMENT_LENGTH:
            continue
        result.append(DetectedSegment(
            x1=float(x1), y1=float(y1),
            x2=float(x2), y2=float(y2),
            source_slice=seg.source_slice,
            confidence=seg.confidence,
        ))

    logger.info(
        "snap_t_junctions (max=%.3fm) : %d extrémités raccordées en T.",
        max_extension, n_snapped,
    )
    return result


def _build_twin_table(n: int, face_pairs: list[tuple[int, int]] | None) -> list[int]:
    """Construit la table de jumelles : twin[i] = index du jumeau de i, ou -1."""
    twin = [-1] * n
    if face_pairs:
        for ia, ib in face_pairs:
            if 0 <= ia < n and 0 <= ib < n:
                twin[ia] = ib
                twin[ib] = ia
    return twin


def _find_t_foot(
    pts: list[list[float]],
    i: int,
    ei: int,
    twin: list[int],
    min_angle_rad: float,
    max_extension: float,
    n: int,
) -> tuple[float, float, float, float, float] | None:
    """Cherche le pied de perpendiculaire T valide pour l'extrémité ei de i.

    Returns:
        ``(foot_x, foot_y, delta_long, iux, iuy)`` ou ``None`` si pas de cible.
    """
    ex = pts[i][0] if ei == 0 else pts[i][2]
    ey = pts[i][1] if ei == 0 else pts[i][3]

    ix = pts[i][2] - pts[i][0]
    iy = pts[i][3] - pts[i][1]
    i_len = float(np.hypot(ix, iy))
    iux, iuy = (ix / i_len, iy / i_len) if i_len > 1e-9 else (1.0, 0.0)

    for j in range(n):
        if j == i or twin[i] == j:
            continue
        if _angle_between(pts[i], pts[j]) < min_angle_rad:
            continue
        result = _foot_on_segment(pts[j], ex, ey, max_extension)
        if result is None:
            continue
        foot_x, foot_y = result
        if not _is_prolongation(pts[i], ei, (foot_x, foot_y)):
            continue
        delta_long = (foot_x - ex) * iux + (foot_y - ey) * iuy
        return foot_x, foot_y, delta_long, iux, iuy

    return None


def _foot_on_segment(
    seg: list[float],
    ex: float,
    ey: float,
    max_extension: float,
) -> tuple[float, float] | None:
    """Calcule le pied de perpendiculaire de (ex, ey) sur seg, s'il est valide.

    Returns:
        ``(foot_x, foot_y)`` ou ``None`` si hors bornes ou hors portée.
    """
    dx, dy = seg[2] - seg[0], seg[3] - seg[1]
    seg_len = float(np.hypot(dx, dy))
    if seg_len < _MIN_SEGMENT_LENGTH:
        return None
    ux, uy = dx / seg_len, dy / seg_len
    t = (ex - seg[0]) * ux + (ey - seg[1]) * uy
    if not (-0.02 <= t <= seg_len + 0.02):
        return None
    foot_x = seg[0] + t * ux
    foot_y = seg[1] + t * uy
    dist = float(np.hypot(foot_x - ex, foot_y - ey))
    if dist < 1e-4 or dist > max_extension:
        return None
    return foot_x, foot_y


def _apply_endpoint(pts: list[list[float]], i: int, ei: int, x: float, y: float) -> None:
    """Déplace l'extrémité ei du segment i vers (x, y)."""
    if ei == 0:
        pts[i][0], pts[i][1] = x, y
    else:
        pts[i][2], pts[i][3] = x, y


def _propagate_to_twin(
    pts: list[list[float]],
    twin: list[int],
    i: int,
    ei: int,
    delta_long: float,
    iux: float,
    iuy: float,
    max_extension: float,
) -> None:
    """Propage le delta longitudinal de i à sa face jumelle."""
    k = twin[i]
    if k < 0 or abs(delta_long) < 1e-4:
        return
    kex = pts[k][0] if ei == 0 else pts[k][2]
    key = pts[k][1] if ei == 0 else pts[k][3]
    kx, ky = pts[k][2] - pts[k][0], pts[k][3] - pts[k][1]
    k_len = float(np.hypot(kx, ky))
    if k_len < 1e-9:
        return
    kux, kuy = kx / k_len, ky / k_len
    sign = 1.0 if (iux * kux + iuy * kuy) >= 0 else -1.0
    new_kex = kex + sign * delta_long * kux
    new_key = key + sign * delta_long * kuy
    if float(np.hypot(new_kex - kex, new_key - key)) <= max_extension:
        _apply_endpoint(pts, k, ei, new_kex, new_key)


def trim_overshoots(
    segments: list[Segment],
    min_angle_deg: float = 60.0,
    max_overshoot: float = 0.30,
) -> list[Segment]:
    """Coupe les extrémités qui dépassent au-delà d'un mur perpendiculaire.

    Pour chaque segment Si et chaque segment perpendiculaire Sj qui le croise :
    si une extrémité de Si dépasse la droite porteuse de Sj (i.e. elle est
    de l'autre côté), on la recule jusqu'au point d'intersection.

    Cela corrige les murs qui traversent les murs porteurs au lieu de
    s'arrêter proprement sur leur face.

    Args:
        segments: Segments après snap_t_junctions.
        min_angle_deg: Angle minimal pour considérer deux segments perpendiculaires.
        max_overshoot: Dépassement maximal à corriger (m). Au-delà, on ne touche pas.

    Returns:
        Segments avec les dépassements corrigés.
    """
    if not segments:
        return []

    min_angle_rad = float(np.deg2rad(min_angle_deg))
    pts: list[list[float]] = [[s.x1, s.y1, s.x2, s.y2] for s in segments]
    n = len(segments)
    n_trimmed = 0

    for i in range(n):
        for ei in range(2):
            ex = pts[i][0] if ei == 0 else pts[i][2]
            ey = pts[i][1] if ei == 0 else pts[i][3]
            # Autre extrémité (intérieure)
            ix = pts[i][2] if ei == 0 else pts[i][0]
            iy = pts[i][3] if ei == 0 else pts[i][1]

            for j in range(n):
                if j == i:
                    continue
                if _angle_between(pts[i], pts[j]) < min_angle_rad:
                    continue

                # Vecteur normal de Sj
                djx = pts[j][2] - pts[j][0]
                djy = pts[j][3] - pts[j][1]
                jlen = float(np.hypot(djx, djy))
                if jlen < 1e-9:
                    continue
                jux, juy = djx / jlen, djy / jlen
                jnx, jny = -juy, jux  # normale de Sj

                # Signe de chaque extrémité de Si par rapport à la droite Sj
                def side(px: float, py: float) -> float:
                    return (px - pts[j][0]) * jnx + (py - pts[j][1]) * jny

                side_e = side(ex, ey)   # extrémité libre
                side_i = side(ix, iy)   # extrémité intérieure

                # Si les deux extrémités sont du même côté → pas de croisement
                if side_e * side_i >= 0:
                    continue

                # L'extrémité libre dépasse → calculer le point d'intersection
                p = _line_intersection(pts[i], pts[j])
                if p is None:
                    continue

                # Vérifier que P est bien sur Sj (pas à l'extérieur)
                t_on_j = (p[0] - pts[j][0]) * jux + (p[1] - pts[j][1]) * juy
                if not (-0.02 <= t_on_j <= jlen + 0.02):
                    continue

                # Vérifier que le dépassement est raisonnable
                overshoot = float(np.hypot(p[0] - ex, p[1] - ey))
                if overshoot > max_overshoot:
                    continue

                # Reculer l'extrémité jusqu'à P
                _apply_endpoint(pts, i, ei, p[0], p[1])
                n_trimmed += 1
                break  # une seule correction par extrémité

    result: list[Segment] = []
    for i, seg in enumerate(segments):
        x1, y1, x2, y2 = pts[i]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < _MIN_SEGMENT_LENGTH:
            continue
        result.append(DetectedSegment(
            x1=float(x1), y1=float(y1),
            x2=float(x2), y2=float(y2),
            source_slice=seg.source_slice,
            confidence=seg.confidence,
        ))

    logger.info("trim_overshoots : %d extrémités recoupées.", n_trimmed)
    return result


def apply_light_topology(
    segments: list[Segment],
    snap_tolerance: float = 0.03,
    corner_max_extension: float = 0.15,
    corner_min_angle_deg: float = 60.0,
) -> list[Segment]:
    """Applique snap, fermeture de coins, raccordement T et trim des dépassements.

    Ordre : snap_endpoints → close_corners (L) → snap_t_junctions (T)
            → trim_overshoots (coupe les dépassements).

    Args:
        segments: Segments après snap angulaire + pairing.
        snap_tolerance: Seuil de fusion des extrémités proches (m).
        corner_max_extension: Extension maximale par coin/T (m).
        corner_min_angle_deg: Angle minimal pour fermer un coin (degrés).

    Returns:
        Segments avec la topologie légère appliquée.
    """
    snapped = snap_endpoints(segments, snap_tolerance)
    closed = close_corners(snapped, corner_max_extension, corner_min_angle_deg)
    t_joined = snap_t_junctions(closed, corner_max_extension, corner_min_angle_deg)
    trimmed = trim_overshoots(t_joined, corner_min_angle_deg)
    logger.info(
        "apply_light_topology : %d → %d segments (snap=%.3fm, coin=%.3fm).",
        len(segments), len(trimmed), snap_tolerance, corner_max_extension,
    )
    return trimmed


# ---------------------------------------------------------------------------
# Helpers géométriques privés
# ---------------------------------------------------------------------------


def _angle_between(p: list[float], q: list[float]) -> float:
    """Différence angulaire entre deux segments, dans [0, π/2].

    Args:
        p: ``[x1, y1, x2, y2]`` du premier segment.
        q: ``[x1, y1, x2, y2]`` du second segment.

    Returns:
        Différence angulaire en radians dans ``[0, π/2]``.
    """
    ap = float(np.arctan2(p[3] - p[1], p[2] - p[0]) % np.pi)
    aq = float(np.arctan2(q[3] - q[1], q[2] - q[0]) % np.pi)
    diff = abs(ap - aq) % np.pi
    return float(min(diff, np.pi - diff))


def _closest_endpoint_pair(
    p: list[float],
    q: list[float],
) -> tuple[int, int, float]:
    """Trouve la paire d'extrémités (ep, eq) la plus proche entre deux segments.

    Args:
        p: ``[x1, y1, x2, y2]`` du premier segment.
        q: ``[x1, y1, x2, y2]`` du second segment.

    Returns:
        ``(idx_p, idx_q, distance)`` où ``idx`` vaut 0 (p1) ou 1 (p2),
        et ``distance`` est la distance euclidienne minimale.
    """
    endpoints_p = [(p[0], p[1]), (p[2], p[3])]
    endpoints_q = [(q[0], q[1]), (q[2], q[3])]

    best_dist = float("inf")
    best_ei, best_ej = 0, 0
    for ei, ep in enumerate(endpoints_p):
        for ej, eq in enumerate(endpoints_q):
            d = float(np.hypot(ep[0] - eq[0], ep[1] - eq[1]))
            if d < best_dist:
                best_dist = d
                best_ei, best_ej = ei, ej

    return best_ei, best_ej, best_dist


def _line_intersection(
    p: list[float],
    q: list[float],
) -> tuple[float, float] | None:
    """Calcule le point d'intersection des droites porteuses de deux segments.

    Args:
        p: ``[x1, y1, x2, y2]`` du premier segment.
        q: ``[x1, y1, x2, y2]`` du second segment.

    Returns:
        ``(x, y)`` du point d'intersection, ou ``None`` si parallèles.
    """
    dx1, dy1 = p[2] - p[0], p[3] - p[1]
    dx2, dy2 = q[2] - q[0], q[3] - q[1]
    denom = dx1 * dy2 - dy1 * dx2
    if abs(denom) < 1e-9:
        return None  # parallèles
    t = ((q[0] - p[0]) * dy2 - (q[1] - p[1]) * dx2) / denom
    x = p[0] + t * dx1
    y = p[1] + t * dy1
    return float(x), float(y)


def _extension_distance(
    seg: list[float],
    endpoint_idx: int,
    target: tuple[float, float],
) -> float:
    """Distance entre l'extrémité ``endpoint_idx`` du segment et ``target``.

    Args:
        seg: ``[x1, y1, x2, y2]``.
        endpoint_idx: 0 → (x1, y1), 1 → (x2, y2).
        target: Point cible ``(x, y)``.

    Returns:
        Distance euclidienne en mètres.
    """
    if endpoint_idx == 0:
        return float(np.hypot(target[0] - seg[0], target[1] - seg[1]))
    return float(np.hypot(target[0] - seg[2], target[1] - seg[3]))


def _is_prolongation(
    seg: list[float],
    endpoint_idx: int,
    target: tuple[float, float],
) -> bool:
    """Vérifie que ``target`` prolonge le segment depuis ``endpoint_idx``.

    "Prolonge" signifie que le vecteur (extrémité → target) pointe dans le
    même sens que (extrémité → autre extrémité), i.e. produit scalaire ≥ 0.
    Cela garantit qu'on n'étend pas un segment de l'autre côté.

    Args:
        seg: ``[x1, y1, x2, y2]``.
        endpoint_idx: 0 (p1) ou 1 (p2).
        target: Point cible ``(x, y)``.

    Returns:
        ``True`` si ``target`` est dans le sens de prolongation.
    """
    if endpoint_idx == 0:
        # On étend depuis p1 → la direction naturelle est p1→p2
        # Le vecteur p1→target doit pointer dans la direction opposée : p1←p2
        # (on va vers l'extérieur du segment, pas vers l'intérieur)
        along_x = seg[0] - seg[2]   # vecteur p2→p1 (direction "extérieure" depuis p1)
        along_y = seg[1] - seg[3]
        to_x = target[0] - seg[0]
        to_y = target[1] - seg[1]
    else:
        # On étend depuis p2 → la direction "extérieure" est p1→p2
        along_x = seg[2] - seg[0]
        along_y = seg[3] - seg[1]
        to_x = target[0] - seg[2]
        to_y = target[1] - seg[3]

    dot = along_x * to_x + along_y * to_y
    return dot >= 0.0
