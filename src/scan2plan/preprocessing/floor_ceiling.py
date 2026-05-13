"""Détection robuste du sol et du plafond pour scans RTC360 multi-étage.

Stratégie : le sol et le plafond sont les pics Z avec le plus de points.
Les surfaces horizontales etendues (dalles, sols, plafonds) produisent les
pics les plus denses dans l'histogramme Z. On ne se fie PAS au hull_area
qui est trompeur pour les plafonds vus de biais par le scanner.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

logger = logging.getLogger(__name__)

_MAX_RANSAC_ATTEMPTS = 5
_MIN_CEILING_HEIGHT_M = 2.0
_MAX_CEILING_HEIGHT_M = 6.0


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class NoFloorDetectedError(Exception):
    """Levée quand aucun plan horizontal ne peut être détecté comme sol."""


class NoCeilingDetectedError(Exception):
    """Levée quand aucun plan horizontal ne peut être détecté comme plafond."""


# ---------------------------------------------------------------------------
# Structures de données
# ---------------------------------------------------------------------------

@dataclass
class HorizontalLevel:
    """Un niveau horizontal détecté dans le nuage."""

    z: float
    point_count: int
    histogram_height: float
    role: str = "unknown"


@dataclass
class FloorCeiling:
    """Un etage = une paire (sol, plafond)."""

    floor_z: float
    ceiling_z: float
    height: float
    floor_level: HorizontalLevel
    ceiling_level: HorizontalLevel
    score: float = 0.0


@dataclass
class BuildingStructure:
    """Structure complete du batiment."""

    levels: list[HorizontalLevel]
    floors: list[FloorCeiling]
    num_floors: int

    def select(self, index: int = 0) -> FloorCeiling:
        """Retourne l'etage demande (0=RDC, 1=R+1, -1=dernier).

        Args:
            index: Indice de l'etage (0-based, negatifs supportes).

        Returns:
            L'etage selectionne. Tombe sur l'etage 0 si hors bornes.
        """
        if index < 0:
            index = self.num_floors + index
        if index < 0 or index >= self.num_floors:
            logger.warning(
                "Etage %d demande, %d disponible(s). Fallback sur etage 0.",
                index,
                self.num_floors,
            )
            index = 0
        return self.floors[index]


# ---------------------------------------------------------------------------
# Nouvelle logique : point_count comme critere
# ---------------------------------------------------------------------------

def detect_all_levels(
    points: np.ndarray,
    bin_size: float = 0.02,
    sigma_bins: int = 5,
    min_prominence_ratio: float = 0.02,
    min_peak_distance_m: float = 0.40,
    slice_half_thickness: float = 0.05,
    min_point_ratio: float = 0.001,
) -> list[HorizontalLevel]:
    """Detecte tous les niveaux horizontaux significatifs.

    Le critere principal est le NOMBRE DE POINTS dans chaque pic Z.
    Les surfaces horizontales etendues (sols, plafonds) produisent les pics
    les plus denses dans l'histogramme Z.

    Args:
        points: (N, 3) coordonnees XYZ.
        bin_size: Largeur des bins de l'histogramme (metres).
        sigma_bins: Ecart-type du lissage gaussien (en nombre de bins).
        min_prominence_ratio: Prominence minimale du pic (ratio du max).
        min_peak_distance_m: Distance minimale entre deux pics (metres).
        slice_half_thickness: Demi-epaisseur de la tranche pour compter
            les points (metres).
        min_point_ratio: Ratio minimum de points pour garder un pic
            (0.005 = 0.5% du total).

    Returns:
        Liste de HorizontalLevel tries par Z croissant.
    """
    z = points[:, 2]
    n_total = len(z)

    bins = np.arange(z.min() - bin_size, z.max() + 2 * bin_size, bin_size)
    hist, edges = np.histogram(z, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0

    # Padding de zeros pour que find_peaks detecte les pics aux extremites.
    # Le sol est souvent le pic le PLUS BAS de la distribution — sans padding,
    # find_peaks ne le trouve pas (il n'y a rien a gauche pour definir la prominence).
    pad = int(min_peak_distance_m / bin_size) + 1
    padded = np.concatenate([np.zeros(pad), hist.astype(float), np.zeros(pad)])
    padded_smooth = gaussian_filter1d(padded, sigma=sigma_bins)

    min_distance_bins = max(1, int(min_peak_distance_m / bin_size))
    peaks_padded, _ = find_peaks(
        padded_smooth,
        height=padded_smooth.max() * min_prominence_ratio,
        prominence=padded_smooth.max() * min_prominence_ratio,
        distance=min_distance_bins,
    )
    # Retranslater les indices en enlevant le padding
    peaks_idx = peaks_padded - pad
    # Garder uniquement les indices valides (dans [0, len(hist)-1])
    peaks_idx = peaks_idx[(peaks_idx >= 0) & (peaks_idx < len(hist))]
    hist_smooth = padded_smooth[pad:pad + len(hist)]

    levels: list[HorizontalLevel] = []
    for idx in peaks_idx:
        z_peak = float(centers[idx])
        hist_height = float(hist_smooth[idx])

        mask = np.abs(z - z_peak) < slice_half_thickness
        n_pts = int(mask.sum())

        if n_pts < n_total * min_point_ratio:
            continue

        levels.append(HorizontalLevel(
            z=z_peak,
            point_count=n_pts,
            histogram_height=hist_height,
        ))

    levels.sort(key=lambda lv: lv.z)

    logger.info("Niveaux detectes : %d", len(levels))
    for lv in levels:
        pct = 100.0 * lv.point_count / n_total
        logger.info("  Z=%+.3fm  %d pts (%.1f%%)", lv.z, lv.point_count, pct)

    return levels


def identify_floors(
    levels: list[HorizontalLevel],
    min_height: float = 2.20,
    max_height: float = 3.80,
) -> list[FloorCeiling]:
    """Identifie les etages valides parmi les niveaux detectes.

    Score = point_count du sol + point_count du plafond.
    Les vraies dalles (sol/plafond) ont le plus de points.
    Selection gloutonne par score decroissant.

    Args:
        levels: Niveaux detectes, tries par Z.
        min_height: Hauteur minimale d'un etage valide (metres).
        max_height: Hauteur maximale — 3.80 m pour batiments anciens
            nord-africains ou europeens avec hauts plafonds.

    Returns:
        Liste de FloorCeiling tries du plus bas au plus haut.
    """
    if len(levels) < 2:
        logger.warning("Moins de 2 niveaux — impossible d'identifier un etage.")
        return []

    # Construire toutes les paires valides
    candidates: list[tuple[int, int, float, int]] = []
    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            h = levels[j].z - levels[i].z
            if min_height <= h <= max_height:
                score = levels[i].point_count + levels[j].point_count
                candidates.append((i, j, h, score))

    if not candidates:
        logger.warning(
            "Aucune paire avec hauteur dans [%.2f, %.2f] m. "
            "Fallback : premier et dernier niveau.",
            min_height, max_height,
        )
        h = levels[-1].z - levels[0].z
        levels[0].role = "floor"
        levels[-1].role = "ceiling"
        return [FloorCeiling(
            floor_z=levels[0].z,
            ceiling_z=levels[-1].z,
            height=h,
            floor_level=levels[0],
            ceiling_level=levels[-1],
            score=0,
        )]

    # Filtrer les paires a score trop faible (artefacts, sous-sols, dalles fines).
    # Une paire avec score < 25% du meilleur score est probablement un artefact.
    best_score = max(c[3] for c in candidates)
    min_score = best_score * 0.25
    candidates = [c for c in candidates if c[3] >= min_score]

    # Appariement par plafond, avec niveaux partages.
    #
    # Dans un batiment multi-etage, la dalle entre RDC et R+1 est a la fois
    # le plafond du RDC ET le sol du R+1. On autorise donc un niveau a etre
    # utilise comme PLAFOND d'un etage ET comme SOL d'un autre.
    #
    # Contrainte unique : un niveau ne peut etre SOL que d'un seul etage,
    # et ne peut etre PLAFOND que d'un seul etage.
    #
    # Pour chaque plafond (du plus dense au moins dense), on choisit le meilleur
    # sol disponible (le plus de points parmi les non-utilises comme sol).
    used_as_floor: set[int] = set()
    used_as_ceiling: set[int] = set()
    floors: list[FloorCeiling] = []

    # Pour chaque plafond, liste des sols candidats
    by_ceiling: dict[int, list[tuple[int, int, float, int]]] = {}
    for i, j, h, score in candidates:
        by_ceiling.setdefault(j, []).append((i, j, h, score))

    # Traiter les plafonds du plus dense au moins dense
    plafonds_tries = sorted(by_ceiling.keys(), key=lambda j: levels[j].point_count, reverse=True)
    for j in plafonds_tries:
        if j in used_as_ceiling:
            continue
        # Parmi les sols, choisir le plus dense (score max = sol_pts + plafond_pts,
        # le plafond_pts est identique pour tous, donc trier par score = trier par sol_pts)
        paires = sorted(by_ceiling[j], key=lambda c: c[3], reverse=True)
        for ci, cj, ch, cs in paires:
            if ci in used_as_floor:
                continue
            used_as_floor.add(ci)
            used_as_ceiling.add(cj)
            levels[ci].role = "floor"
            levels[cj].role = "ceiling"
            floors.append(FloorCeiling(
                floor_z=levels[ci].z,
                ceiling_z=levels[cj].z,
                height=ch,
                floor_level=levels[ci],
                ceiling_level=levels[cj],
                score=cs,
            ))
            break

    floors.sort(key=lambda f: f.floor_z)

    for lv in levels:
        if lv.role == "unknown":
            lv.role = "intermediate"

    logger.info("Etages identifies : %d", len(floors))
    for idx, fl in enumerate(floors):
        logger.info(
            "  Etage %d: Z=[%+.2f, %+.2f]  h=%.2f m  score=%d pts",
            idx, fl.floor_z, fl.ceiling_z, fl.height, fl.score,
        )

    return floors


def detect_building_structure(
    points: np.ndarray,
    min_height: float = 2.20,
    max_height: float = 3.80,
) -> BuildingStructure:
    """Point d'entree : detecte la structure complete du batiment.

    Args:
        points: (N, 3) coordonnees XYZ.
        min_height: Hauteur minimale d'etage plausible (metres).
        max_height: Hauteur maximale (3.80 m pour batiments anciens).

    Returns:
        BuildingStructure avec les etages tries du bas vers le haut.
    """
    levels = detect_all_levels(points)
    floors = identify_floors(levels, min_height=min_height, max_height=max_height)

    structure = BuildingStructure(
        levels=levels,
        floors=floors,
        num_floors=len(floors),
    )

    if structure.num_floors == 0:
        logger.error("AUCUN ETAGE DETECTE")
    elif structure.num_floors > 1:
        logger.info("Batiment MULTI-ETAGE : %d etages", structure.num_floors)

    return structure


def filter_points_by_floor(
    points: np.ndarray,
    floor_z: float,
    ceiling_z: float,
    margin: float = 0.10,
) -> np.ndarray:
    """Ne garde que les points d'un seul etage.

    Args:
        points: (N, 3) coordonnees XYZ.
        floor_z: Altitude du sol (metres).
        ceiling_z: Altitude du plafond (metres).
        margin: Marge ajoutee de chaque cote (metres).

    Returns:
        (M, 3) points dans la tranche [floor_z - margin, ceiling_z + margin].
    """
    z = points[:, 2]
    mask = (z >= floor_z - margin) & (z <= ceiling_z + margin)
    filtered = points[mask]
    logger.info(
        "Filtrage etage Z=[%+.2f, %+.2f] : %d -> %d pts (%.0f%%)",
        floor_z, ceiling_z,
        len(points), len(filtered),
        100.0 * len(filtered) / max(1, len(points)),
    )
    return filtered


def compute_slice_heights(
    floor: FloorCeiling,
    config_heights: list[float] | None = None,
) -> dict[str, float]:
    """Calcule les hauteurs de slice en Z absolu pour un etage donne.

    Si ``config_heights`` est fourni (3 valeurs relatives au sol en metres),
    ces valeurs sont utilisees directement. Sinon, les hauteurs sont calculees
    en pourcentage de la hauteur sous plafond (comportement historique).

    Args:
        floor: L'etage pour lequel calculer les hauteurs.
        config_heights: Hauteurs relatives au sol [high, mid, low] en metres
            issues de ``slicing.heights`` dans la config YAML. Si None, calcul
            automatique.

    Returns:
        Dictionnaire ``{"high": z_abs, "mid": z_abs, "low": z_abs}``.
    """
    labels = ["high", "mid", "low"]
    if config_heights is not None and len(config_heights) >= 3:
        return {
            label: floor.floor_z + float(h)
            for label, h in zip(labels, config_heights)
        }
    return {
        "high": floor.floor_z + floor.height * 0.80,
        "mid":  floor.floor_z + floor.height * 0.40,
        "low":  floor.floor_z + 0.20,
    }


# ---------------------------------------------------------------------------
# Fonctions legacy RANSAC (conservees pour les tests et le pipeline principal)
# ---------------------------------------------------------------------------

def detect_floor(
    points: np.ndarray,
    distance_threshold: float = 0.02,
    ransac_n: int = 3,
    num_iterations: int = 1000,
    normal_tolerance_deg: float = 10.0,
) -> tuple[float, np.ndarray]:
    """Detecte le plan du sol par RANSAC avec contrainte d'horizontalite.

    Args:
        points: Array (N, 3) float64.
        distance_threshold: Distance seuil pour les inliers RANSAC (metres).
        ransac_n: Nombre de points minimal pour ajuster le modele.
        num_iterations: Nombre d'iterations RANSAC.
        normal_tolerance_deg: Tolerance angulaire pour qualifier un plan
            d'horizontal (degres entre la normale et [0, 0, 1]).

    Returns:
        ``(z_floor, inlier_mask)``

    Raises:
        NoFloorDetectedError: Si aucun plan horizontal n'est trouve.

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
                "Sol detecte (tentative %d) : Z=%.3f m, angle=%.1f deg, %d inliers.",
                attempt + 1, z_floor, angle_deg, len(global_inliers),
            )
            return z_floor, inlier_mask

        logger.debug(
            "Tentative %d : plan rejete (angle=%.1f deg > %.1f deg), %d inliers retires.",
            attempt + 1, angle_deg, normal_tolerance_deg, len(local_inliers),
        )
        remaining_indices = np.setdiff1d(remaining_indices, global_inliers)

    raise NoFloorDetectedError(
        f"Aucun plan horizontal detecte apres {_MAX_RANSAC_ATTEMPTS} tentatives."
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
    """Detecte le plan du plafond par RANSAC au-dessus d'une hauteur minimale.

    Args:
        points: Array (N, 3) float64.
        floor_z: Altitude du sol detecte (metres).
        min_height: Hauteur minimale du plafond au-dessus du sol (metres).
        distance_threshold: Distance seuil RANSAC (metres).
        ransac_n: Nombre de points minimal.
        num_iterations: Nombre d'iterations RANSAC.
        normal_tolerance_deg: Tolerance angulaire (degres).

    Returns:
        ``(z_ceiling, inlier_mask)``

    Raises:
        NoCeilingDetectedError: Si aucun plafond n'est trouve.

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
            f"({len(high_indices)} points)."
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
                "Plafond detecte (tentative %d) : Z=%.3f m, angle=%.1f deg, %d inliers.",
                attempt + 1, z_ceiling, angle_deg, len(original_inliers),
            )
            return z_ceiling, inlier_mask

        logger.debug(
            "Tentative %d plafond : plan rejete (angle=%.1f deg > %.1f deg).",
            attempt + 1, angle_deg, normal_tolerance_deg,
        )
        remaining_indices = np.setdiff1d(remaining_indices, local_global)

    raise NoCeilingDetectedError(
        f"Aucun plafond detecte apres {_MAX_RANSAC_ATTEMPTS} tentatives."
    )


def detect_floor_rdc(
    points: np.ndarray,
    bin_size: float = 0.10,
    min_floor_height_m: float = _MIN_CEILING_HEIGHT_M,
    max_floor_height_m: float = _MAX_CEILING_HEIGHT_M,
) -> tuple[float, float]:
    """Detecte automatiquement le sol RDC et le plafond via histogramme Z.

    Fallback simple : sol = premier pic, plafond = prochain pic dans
    [min_height, max_height] au-dessus.

    Args:
        points: Array (N, 3) float64.
        bin_size: Largeur de chaque tranche Z (metres).
        min_floor_height_m: Hauteur minimale plausible sol/plafond (m).
        max_floor_height_m: Hauteur maximale plausible sol/plafond (m).

    Returns:
        ``(z_floor, z_ceiling)``

    Raises:
        NoFloorDetectedError: Si aucun pic de sol ne peut etre identifie.
        NoCeilingDetectedError: Si aucun plafond plausible n'est trouve.
    """
    z = points[:, 2].astype(np.float32)
    z_min = float(np.floor(z.min() / bin_size) * bin_size)
    z_max = float(np.ceil(z.max() / bin_size) * bin_size)
    bins = np.arange(z_min, z_max + bin_size, bin_size)
    counts, edges = np.histogram(z, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0

    if counts.max() == 0:
        raise NoFloorDetectedError("Histogramme Z vide — nuage de points vide.")

    peaks, _ = find_peaks(
        counts,
        prominence=counts.max() * 0.04,
        distance=int(0.5 / bin_size),
    )

    if len(peaks) == 0:
        raise NoFloorDetectedError("Aucun pic de densite Z detecte.")

    z_floor = float(centers[peaks[0]])

    for p in peaks[1:]:
        z_candidate = float(centers[p])
        delta = z_candidate - z_floor
        if min_floor_height_m <= delta <= max_floor_height_m:
            return z_floor, z_candidate

    raise NoCeilingDetectedError(
        f"Aucun plafond trouve entre {min_floor_height_m} m et {max_floor_height_m} m "
        f"au-dessus du sol detecte a {z_floor:.3f} m."
    )


def detect_floor_ceiling_robust(
    points: np.ndarray,
    bin_size_z: float = 0.02,
    min_height: float = 2.20,
    max_height: float = 3.80,
) -> tuple[float, float, dict]:
    """Detecte le sol et le plafond de maniere robuste (API de compatibilite).

    Utilise detect_building_structure en interne et retourne le premier etage.
    Preferer detect_building_structure pour les cas multi-etage.

    Args:
        points: Array (N, 3) de coordonnees XYZ.
        bin_size_z: Taille des bins de l'histogramme Z (metres).
        min_height: Hauteur minimale plausible (metres).
        max_height: Hauteur maximale plausible (metres).

    Returns:
        ``(z_floor, z_ceiling, info)`` ou ``info`` contient :

        - ``all_peaks`` : liste de ``(z, point_count)`` pour chaque niveau.
        - ``floor_footprint`` : point_count du sol retenu.
        - ``ceiling_footprint`` : point_count du plafond retenu.
        - ``height`` : hauteur sous plafond (m).
        - ``scanner_height`` : abs(z_floor) comme approximation.

    Raises:
        NoFloorDetectedError: Si aucun etage ne peut etre detecte.
    """
    structure = detect_building_structure(
        points, min_height=min_height, max_height=max_height
    )

    if structure.num_floors == 0:
        raise NoFloorDetectedError(
            "Aucun etage detecte. Verifiez la qualite du nuage ou specifiez "
            "--floor-z et --ceiling-z manuellement."
        )

    selected = structure.select(0)
    all_peaks = [(lv.z, lv.point_count) for lv in structure.levels]

    info: dict = {
        "all_peaks": all_peaks,
        "floor_footprint": float(selected.floor_level.point_count),
        "ceiling_footprint": float(selected.ceiling_level.point_count),
        "height": selected.height,
        "scanner_height": abs(selected.floor_z),
    }
    return selected.floor_z, selected.ceiling_z, info


def filter_vertical_range(
    points: np.ndarray,
    z_min: float,
    z_max: float,
    margin: float = 0.05,
) -> np.ndarray:
    """Conserve uniquement les points dans [z_min - margin, z_max + margin].

    Args:
        points: Array (N, 3) float64.
        z_min: Borne basse (altitude du sol, metres).
        z_max: Borne haute (altitude du plafond, metres).
        margin: Marge ajoutee de chaque cote (metres).

    Returns:
        Array (M, 3) float64.

    Example:
        >>> filtered = filter_vertical_range(points, z_min=0.0, z_max=2.5)
    """
    mask = (points[:, 2] >= z_min - margin) & (points[:, 2] <= z_max + margin)
    filtered = points[mask]
    logger.info(
        "Filtrage vertical [%.3f m, %.3f m] (marge=+/-%.3f m) : %d -> %d points.",
        z_min, z_max, margin, len(points), len(filtered),
    )
    return filtered
