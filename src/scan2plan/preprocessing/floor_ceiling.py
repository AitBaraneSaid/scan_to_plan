"""Détection du sol et du plafond par RANSAC avec contrainte d'horizontalité."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_MAX_RANSAC_ATTEMPTS = 5

# Hauteur minimale plausible sous plafond (m)
_MIN_CEILING_HEIGHT_M = 2.0
# Hauteur maximale plausible sous plafond (m)
_MAX_CEILING_HEIGHT_M = 6.0


class NoFloorDetectedError(Exception):
    """Levée quand aucun plan horizontal ne peut être détecté comme sol."""


class NoCeilingDetectedError(Exception):
    """Levée quand aucun plan horizontal ne peut être détecté comme plafond."""


def detect_floor_rdc(
    points: np.ndarray,
    bin_size: float = 0.10,
    min_floor_height_m: float = _MIN_CEILING_HEIGHT_M,
    max_floor_height_m: float = _MAX_CEILING_HEIGHT_M,
) -> tuple[float, float]:
    """Détecte automatiquement le sol RDC et le plafond via histogramme Z.

    Analyse la distribution des points par tranche Z de ``bin_size`` mètres.
    Les pics de densité correspondent aux surfaces horizontales (dalles, sols,
    plafonds). Le sol RDC est le pic le plus bas, le plafond est le prochain
    pic situé entre ``min_floor_height_m`` et ``max_floor_height_m`` au-dessus.

    Utile quand le nuage contient plusieurs étages ou un repère Z absolu
    (altitude NGF) : évite de passer manuellement ``--floor-z`` / ``--ceiling-z``.

    Args:
        points: Array (N, 3) float64.
        bin_size: Largeur de chaque tranche Z pour l'histogramme (mètres).
        min_floor_height_m: Hauteur minimale plausible entre sol et plafond (m).
        max_floor_height_m: Hauteur maximale plausible entre sol et plafond (m).

    Returns:
        ``(z_floor, z_ceiling)`` — altitudes absolues du sol RDC et du plafond
        le plus probable (mètres).

    Raises:
        NoFloorDetectedError: Si aucun pic de sol ne peut être identifié.
        NoCeilingDetectedError: Si aucun plafond plausible n'est trouvé au-dessus
            du sol détecté.
    """
    from scipy.signal import find_peaks

    z = points[:, 2].astype(np.float32)
    z_min = float(np.floor(z.min() / bin_size) * bin_size)
    z_max = float(np.ceil(z.max() / bin_size) * bin_size)
    bins = np.arange(z_min, z_max + bin_size, bin_size)
    counts, edges = np.histogram(z, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0

    if counts.max() == 0:
        raise NoFloorDetectedError("Histogramme Z vide — nuage de points vide.")

    # Détecter les pics (planchers / plafonds) avec une proéminence suffisante
    peaks, _ = find_peaks(counts, prominence=counts.max() * 0.04, distance=int(0.5 / bin_size))

    if len(peaks) == 0:
        raise NoFloorDetectedError(
            "Aucun pic de densité Z détecté. Le nuage est peut-être trop bruité."
        )

    # Sol RDC = pic le plus bas
    floor_peak_idx = peaks[0]
    z_floor = float(centers[floor_peak_idx])
    logger.info(
        "Sol RDC détecté par histogramme Z : %.3f m (%d pics trouvés).",
        z_floor,
        len(peaks),
    )

    # Plafond = prochain pic entre min_height et max_height au-dessus du sol
    for p in peaks[1:]:
        z_candidate = float(centers[p])
        delta = z_candidate - z_floor
        if min_floor_height_m <= delta <= max_floor_height_m:
            logger.info(
                "Plafond RDC détecté par histogramme Z : %.3f m (delta=%.2f m).",
                z_candidate,
                delta,
            )
            return z_floor, z_candidate

    raise NoCeilingDetectedError(
        f"Aucun plafond trouvé entre {min_floor_height_m} m et {max_floor_height_m} m "
        f"au-dessus du sol détecté à {z_floor:.3f} m. "
        "Utilisez --floor-z et --ceiling-z pour spécifier manuellement."
    )


def detect_floor(
    points: np.ndarray,
    distance_threshold: float = 0.02,
    ransac_n: int = 3,
    num_iterations: int = 1000,
    normal_tolerance_deg: float = 10.0,
) -> tuple[float, np.ndarray]:
    """Détecte le plan du sol par RANSAC avec contrainte d'horizontalité.

    Cherche le plan horizontal (normale ≈ [0, 0, 1]) avec le plus d'inliers.
    Si le premier plan RANSAC n'est pas horizontal, ses inliers sont retirés
    et la recherche recommence (jusqu'à ``_MAX_RANSAC_ATTEMPTS`` tentatives).

    Args:
        points: Array (N, 3) float64 — nuage de points complet.
        distance_threshold: Distance seuil pour les inliers RANSAC (mètres).
        ransac_n: Nombre de points minimal pour ajuster le modèle.
        num_iterations: Nombre d'itérations RANSAC.
        normal_tolerance_deg: Tolérance angulaire pour qualifier un plan
            d'horizontal (degrés entre la normale et [0, 0, 1]).

    Returns:
        Tuple (z_floor, inlier_mask) :

        - ``z_floor`` : altitude Z moyenne du sol en mètres.
        - ``inlier_mask`` : masque booléen (N,) — True pour les points du sol.

    Raises:
        NoFloorDetectedError: Si aucun plan horizontal n'est trouvé après
            ``_MAX_RANSAC_ATTEMPTS`` tentatives.

    Example:
        >>> z_floor, mask = detect_floor(points)
        >>> abs(z_floor) < 0.05
        True
    """
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    remaining_indices = np.arange(len(points))

    for attempt in range(_MAX_RANSAC_ATTEMPTS):
        if len(remaining_indices) < ransac_n:
            break

        sub_pcd = pcd.select_by_index(remaining_indices.tolist())
        plane_model, local_inliers = sub_pcd.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations,
        )
        a, b, c, _ = plane_model
        normal = np.array([a, b, c], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        angle_deg = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))))

        global_inliers = remaining_indices[local_inliers]

        if angle_deg <= normal_tolerance_deg:
            z_floor = float(points[global_inliers, 2].mean())
            inlier_mask = np.zeros(len(points), dtype=bool)
            inlier_mask[global_inliers] = True
            logger.info(
                "Sol détecté (tentative %d) : Z=%.3f m, angle=%.1f°, %d inliers.",
                attempt + 1,
                z_floor,
                angle_deg,
                len(global_inliers),
            )
            return z_floor, inlier_mask

        logger.debug(
            "Tentative %d : plan rejeté (angle=%.1f° > %.1f°), %d inliers retirés.",
            attempt + 1,
            angle_deg,
            normal_tolerance_deg,
            len(local_inliers),
        )
        remaining_indices = np.setdiff1d(remaining_indices, global_inliers)

    raise NoFloorDetectedError(
        f"Aucun plan horizontal détecté après {_MAX_RANSAC_ATTEMPTS} tentatives. "
        "Vérifiez la qualité du scan ou augmentez normal_tolerance_deg."
    )


def detect_ceiling(
    points: np.ndarray,
    floor_z: float,
    min_height: float = 2.0,
    distance_threshold: float = 0.02,
    ransac_n: int = 3,
    num_iterations: int = 1000,
    normal_tolerance_deg: float = 10.0,
) -> tuple[float, np.ndarray]:
    """Détecte le plan du plafond par RANSAC au-dessus d'une hauteur minimale.

    Filtre les points avec Z > floor_z + min_height avant de lancer RANSAC,
    puis applique la même logique d'horizontalité que ``detect_floor``.

    Args:
        points: Array (N, 3) float64 — nuage de points complet.
        floor_z: Altitude du sol détecté (mètres).
        min_height: Hauteur minimale du plafond au-dessus du sol (mètres).
        distance_threshold: Distance seuil pour les inliers RANSAC (mètres).
        ransac_n: Nombre de points minimal pour ajuster le modèle.
        num_iterations: Nombre d'itérations RANSAC.
        normal_tolerance_deg: Tolérance angulaire pour qualifier un plan
            d'horizontal (degrés entre la normale et [0, 0, 1]).

    Returns:
        Tuple (z_ceiling, inlier_mask) :

        - ``z_ceiling`` : altitude Z moyenne du plafond en mètres.
        - ``inlier_mask`` : masque booléen (N,) sur le nuage **original**.

    Raises:
        NoCeilingDetectedError: Si aucun plan horizontal n'est trouvé dans la
            zone haute après ``_MAX_RANSAC_ATTEMPTS`` tentatives.

    Example:
        >>> z_ceil, mask = detect_ceiling(points, floor_z=0.05)
        >>> abs(z_ceil - 2.5) < 0.05
        True
    """
    import open3d as o3d

    z_min_ceiling = floor_z + min_height
    high_mask = points[:, 2] > z_min_ceiling
    high_indices = np.nonzero(high_mask)[0]

    if len(high_indices) < ransac_n:
        raise NoCeilingDetectedError(
            f"Pas assez de points au-dessus de {z_min_ceiling:.2f} m "
            f"({len(high_indices)} points, minimum requis : {ransac_n})."
        )

    high_points = points[high_indices]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(high_points.astype(np.float64))
    remaining_indices = np.arange(len(high_points))

    for attempt in range(_MAX_RANSAC_ATTEMPTS):
        if len(remaining_indices) < ransac_n:
            break

        sub_pcd = pcd.select_by_index(remaining_indices.tolist())
        plane_model, local_inliers = sub_pcd.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations,
        )
        a, b, c, _ = plane_model
        normal = np.array([a, b, c], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        angle_deg = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))))

        local_global = remaining_indices[local_inliers]
        original_inliers = high_indices[local_global]

        if angle_deg <= normal_tolerance_deg:
            z_ceiling = float(points[original_inliers, 2].mean())
            inlier_mask = np.zeros(len(points), dtype=bool)
            inlier_mask[original_inliers] = True
            logger.info(
                "Plafond détecté (tentative %d) : Z=%.3f m, angle=%.1f°, %d inliers.",
                attempt + 1,
                z_ceiling,
                angle_deg,
                len(original_inliers),
            )
            return z_ceiling, inlier_mask

        logger.debug(
            "Tentative %d plafond : plan rejeté (angle=%.1f° > %.1f°).",
            attempt + 1,
            angle_deg,
            normal_tolerance_deg,
        )
        remaining_indices = np.setdiff1d(remaining_indices, local_global)

    raise NoCeilingDetectedError(
        f"Aucun plan horizontal détecté comme plafond après {_MAX_RANSAC_ATTEMPTS} tentatives."
    )


def detect_floor_ceiling_robust(
    points: np.ndarray,
    bin_size_z: float = 0.02,
    min_height: float = 2.20,
    max_height: float = 4.00,
) -> tuple[float, float, dict]:
    """Détecte le sol et le plafond de manière robuste pour un scan RTC360.

    Le Z=0 du RTC360 est au centre du scanner (~1.55 m au-dessus du sol),
    pas au sol. Le sol est donc à un Z négatif et le plafond à un Z positif.

    L'algorithme sélectionne la paire (sol, plafond) dont l'empreinte
    horizontale combinée est maximale — ce qui distingue le sol réel (toute la
    surface de l'appartement) des faux-planchers comme les tables ou paliers
    (empreinte réduite).

    Algorithme :
        1. Histogramme Z avec bins de ``bin_size_z`` mètres, lissé par un
           filtre gaussien (σ=2 bins = 4 cm).
        2. Détection de tous les pics significatifs (> 10 % du pic max,
           distance minimale 20 cm entre deux pics).
        3. Pour chaque pic, calcul de l'empreinte XY des points dans ±5 cm.
        4. Sélection de la paire (z_sol, z_plafond) maximisant
           ``empreinte_sol × empreinte_plafond`` sous contrainte de hauteur
           dans [``min_height``, ``max_height``].
        5. Fallback vers ``detect_floor_rdc`` si aucune paire valide n'est
           trouvée.

    Args:
        points: Array (N, 3) de coordonnées XYZ en mètres.
        bin_size_z: Taille des bins de l'histogramme Z (mètres).
        min_height: Hauteur sous plafond minimale plausible (mètres).
        max_height: Hauteur sous plafond maximale plausible (mètres).

    Returns:
        ``(z_floor, z_ceiling, info)`` où ``info`` est un dict contenant :

        - ``all_peaks`` : liste de ``(z, footprint_m2)`` pour chaque pic.
        - ``floor_footprint`` : empreinte du sol retenu (m²).
        - ``ceiling_footprint`` : empreinte du plafond retenu (m²).
        - ``height`` : hauteur sous plafond (m).
        - ``scanner_height`` : hauteur estimée du scanner au-dessus du sol (m).

    Raises:
        NoFloorDetectedError: Si l'histogramme ne contient aucun pic.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    z_vals = points[:, 2].astype(np.float64)
    z_min = float(np.floor(z_vals.min() / bin_size_z) * bin_size_z)
    z_max = float(np.ceil(z_vals.max() / bin_size_z) * bin_size_z)
    bins = np.arange(z_min, z_max + bin_size_z, bin_size_z)
    hist, edges = np.histogram(z_vals, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0

    if hist.max() == 0:
        raise NoFloorDetectedError("Histogramme Z vide — nuage de points vide.")

    # sigma=2 bins = 4 cm : lissage léger pour relier les points proches
    # sans écraser les pics fins (sols plats, plafonds)
    hist_smooth = gaussian_filter1d(hist.astype(float), sigma=2)
    min_dist_bins = max(1, int(0.20 / bin_size_z))
    peaks, _ = find_peaks(
        hist_smooth,
        height=hist_smooth.max() * 0.10,
        distance=min_dist_bins,
    )

    if len(peaks) == 0:
        raise NoFloorDetectedError(
            "Aucun pic de densité Z détecté. Le nuage est peut-être trop bruité."
        )

    peak_zs = centers[peaks]
    footprints = _compute_footprints(points, peak_zs, half_band=0.05)

    all_peaks = list(zip(peak_zs.tolist(), footprints))
    logger.debug("Pics Z détectés : %s", [(f"{z:.3f}m", f"{fp:.1f}m²") for z, fp in all_peaks])

    best_pair = _best_floor_ceiling_pair(peak_zs, footprints, min_height, max_height)

    if best_pair is None:
        logger.warning(
            "Aucune paire sol/plafond valide trouvée avec l'algorithme empreinte. "
            "Fallback vers detect_floor_rdc."
        )
        z_floor, z_ceiling = detect_floor_rdc(points, bin_size=bin_size_z)
        info: dict = {
            "all_peaks": all_peaks,
            "floor_footprint": 0.0,
            "ceiling_footprint": 0.0,
            "height": z_ceiling - z_floor,
            "scanner_height": abs(0.0 - z_floor),
        }
        return z_floor, z_ceiling, info

    i_floor, i_ceil = best_pair
    z_floor = float(peak_zs[i_floor])
    z_ceiling = float(peak_zs[i_ceil])
    scanner_height = abs(0.0 - z_floor)

    if not (1.0 <= scanner_height <= 2.0):
        logger.warning(
            "Hauteur scanner inhabituelle : %.2f m (attendu 1.0-2.0 m). "
            "Vérifier la détection sol/plafond.",
            scanner_height,
        )

    info = {
        "all_peaks": all_peaks,
        "floor_footprint": footprints[i_floor],
        "ceiling_footprint": footprints[i_ceil],
        "height": z_ceiling - z_floor,
        "scanner_height": scanner_height,
    }
    logger.info(
        "Sol Z=%.3f m (empreinte %.1f m²), Plafond Z=%.3f m (empreinte %.1f m²), "
        "H=%.2f m, scanner à %.2f m au-dessus du sol.",
        z_floor, info["floor_footprint"],
        z_ceiling, info["ceiling_footprint"],
        info["height"], scanner_height,
    )
    return z_floor, z_ceiling, info


def _compute_footprints(
    points: np.ndarray,
    peak_zs: np.ndarray,
    half_band: float = 0.05,
) -> list[float]:
    """Calcule l'empreinte XY (dx × dy) des points autour de chaque pic Z.

    Args:
        points: Array (N, 3).
        peak_zs: Altitudes Z des pics à évaluer.
        half_band: Demi-largeur de la bande Z à considérer (mètres).

    Returns:
        Liste de surfaces d'empreinte en m² (0.0 si < 100 points).
    """
    z_vals = points[:, 2]
    footprints = []
    for z_peak in peak_zs:
        mask = np.abs(z_vals - z_peak) < half_band
        if mask.sum() < 100:
            footprints.append(0.0)
            continue
        pts_xy = points[mask, :2]
        dx = float(pts_xy[:, 0].max() - pts_xy[:, 0].min())
        dy = float(pts_xy[:, 1].max() - pts_xy[:, 1].min())
        footprints.append(dx * dy)
    return footprints


def _best_floor_ceiling_pair(
    peak_zs: np.ndarray,
    footprints: list[float],
    min_height: float,
    max_height: float,
) -> tuple[int, int] | None:
    """Trouve la paire (i_sol, i_plafond) maximisant empreinte_sol × empreinte_plafond.

    Args:
        peak_zs: Altitudes Z triées des pics.
        footprints: Empreintes correspondantes (m²).
        min_height: Hauteur minimale valide (m).
        max_height: Hauteur maximale valide (m).

    Returns:
        Indices ``(i_floor, i_ceiling)`` dans ``peak_zs``, ou ``None`` si aucune
        paire valide n'existe.
    """
    best: tuple[int, int] | None = None
    best_score = 0.0
    n = len(peak_zs)
    for i in range(n):
        for j in range(i + 1, n):
            height = float(peak_zs[j] - peak_zs[i])
            if height < min_height or height > max_height:
                continue
            score = footprints[i] * footprints[j]
            if score > best_score:
                best_score = score
                best = (i, j)
    return best


def filter_vertical_range(
    points: np.ndarray,
    z_min: float,
    z_max: float,
    margin: float = 0.05,
) -> np.ndarray:
    """Conserve uniquement les points dans la tranche verticale [z_min - margin, z_max + margin].

    Args:
        points: Array (N, 3) float64.
        z_min: Borne basse (altitude du sol, mètres).
        z_max: Borne haute (altitude du plafond, mètres).
        margin: Marge ajoutée de chaque côté pour ne pas tronquer les plans
            sol/plafond eux-mêmes (mètres). Défaut : 0.05 m.

    Returns:
        Array (M, 3) float64 — points dans la tranche.

    Example:
        >>> filtered = filter_vertical_range(points, z_min=0.0, z_max=2.5)
    """
    z_low = z_min - margin
    z_high = z_max + margin
    mask = (points[:, 2] >= z_low) & (points[:, 2] <= z_high)
    filtered = points[mask]
    logger.info(
        "Filtrage vertical [%.3f m, %.3f m] (marge=±%.3f m) : %d → %d points.",
        z_min,
        z_max,
        margin,
        len(points),
        len(filtered),
    )
    return filtered
