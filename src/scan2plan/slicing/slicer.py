"""Extraction de tranches horizontales du nuage de points."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class InsufficientPointsError(RuntimeError):
    """Levée quand une slice contient trop peu de points pour être traitée."""


_MIN_POINTS_PER_SLICE = 100


def extract_slice(
    points: np.ndarray,
    height: float,
    thickness: float = 0.10,
    floor_z: float = 0.0,
) -> np.ndarray:
    """Extrait une tranche horizontale du nuage à une hauteur relative au sol.

    Args:
        points: Array (N, 3) float64 — nuage complet.
        height: Hauteur relative au sol de la tranche (mètres).
        thickness: Épaisseur de la tranche (mètres). Défaut : 0.10 m.
        floor_z: Altitude du sol en mètres. Défaut : 0.0.

    Returns:
        Array (M, 2) float64 — coordonnées XY des points dans la tranche.
        Un avertissement est loggé si M < ``_MIN_POINTS_PER_SLICE``.

    Example:
        >>> slice_xy = extract_slice(points, height=1.10, thickness=0.10, floor_z=0.05)
        >>> slice_xy.shape  # (M, 2)
    """
    z_low = floor_z + height - thickness / 2.0
    z_high = floor_z + height + thickness / 2.0
    mask = (points[:, 2] >= z_low) & (points[:, 2] <= z_high)
    result_xy = points[mask, :2]

    logger.debug(
        "Slice h=%.2f m ±%.2f m → Z=[%.3f, %.3f] : %d points.",
        height,
        thickness / 2.0,
        z_low,
        z_high,
        len(result_xy),
    )

    if len(result_xy) < _MIN_POINTS_PER_SLICE:
        logger.warning(
            "Slice à h=%.2f m : seulement %d points (minimum recommandé : %d). "
            "La tranche est peut-être vide ou le scan manque de densité à cette hauteur.",
            height,
            len(result_xy),
            _MIN_POINTS_PER_SLICE,
        )
    return result_xy


_SLICE_LABELS = ("high", "mid", "low")


def extract_multi_slices(
    points: np.ndarray,
    heights: list[float],
    thickness: float = 0.10,
    floor_z: float = 0.0,
) -> dict[str, np.ndarray]:
    """Extrait trois tranches horizontales et les labellise "high", "mid", "low".

    Les hauteurs sont triées par ordre décroissant avant attribution des labels.
    La liste doit contenir au moins 1 hauteur ; si elle en contient moins de 3,
    les labels manquants sont absents du dictionnaire retourné.

    Args:
        points: Array (N, 3) float64 — nuage complet.
        heights: Liste des hauteurs relatives au sol (mètres).
            Typiquement ``[2.10, 1.10, 0.20]`` depuis ``default_params.yaml``.
        thickness: Épaisseur commune des tranches (mètres). Défaut : 0.10 m.
        floor_z: Altitude du sol en mètres. Défaut : 0.0.

    Returns:
        Dictionnaire ``{"high": array_2d, "mid": array_2d, "low": array_2d}``
        (subset si ``len(heights) < 3``). Chaque valeur est un array (M, 2).

    Example:
        >>> slices = extract_multi_slices(points, heights=[2.10, 1.10, 0.20])
        >>> slices["high"].shape  # (M, 2)
    """
    sorted_heights = sorted(heights, reverse=True)
    result: dict[str, np.ndarray] = {}
    for label, h in zip(_SLICE_LABELS, sorted_heights):
        result[label] = extract_slice(points, h, thickness, floor_z)
    logger.info(
        "Multi-slice extraites : %s (floor_z=%.3f m, épaisseur=%.2f m).",
        {lbl: f"h={h:.2f}m n={len(result[lbl])}" for lbl, h in zip(_SLICE_LABELS, sorted_heights)},
        floor_z,
        thickness,
    )
    return result


def extract_slice_absolute(
    points: np.ndarray,
    z_center: float,
    thickness: float = 0.10,
) -> np.ndarray:
    """Extrait une tranche horizontale en coordonnees Z absolues.

    Contrairement a ``extract_slice``, cette fonction prend un Z absolu
    (pas relatif au sol), ce qui est necessaire quand les hauteurs de slice
    sont calculees par ``compute_slice_heights``.

    Args:
        points: Array (N, 3) float64 — nuage complet.
        z_center: Altitude Z absolue du centre de la tranche (metres).
        thickness: Epaisseur de la tranche (metres). Defaut : 0.10 m.

    Returns:
        Array (M, 2) float64 — coordonnees XY des points dans la tranche.

    Example:
        >>> pts_2d = extract_slice_absolute(points, z_center=1.74, thickness=0.10)
        >>> pts_2d.shape[1] == 2
        True
    """
    half = thickness / 2.0
    z_low = z_center - half
    z_high = z_center + half
    mask = (points[:, 2] >= z_low) & (points[:, 2] <= z_high)
    result_xy = points[mask, :2]

    logger.debug(
        "Slice absolue Z=%.3f m +/-%.2f m : %d points.",
        z_center, half, len(result_xy),
    )

    if len(result_xy) < _MIN_POINTS_PER_SLICE:
        logger.warning(
            "Slice absolue Z=%.3f m : seulement %d points (minimum : %d).",
            z_center, len(result_xy), _MIN_POINTS_PER_SLICE,
        )
    return result_xy


def extract_multi_slices_absolute(
    points: np.ndarray,
    slice_heights: dict[str, float],
    thickness: float = 0.10,
) -> dict[str, np.ndarray]:
    """Extrait plusieurs tranches a partir d'un dict de Z absolus.

    Args:
        points: Array (N, 3) float64 — nuage complet.
        slice_heights: Dict ``{"high": z_abs, "mid": z_abs, "low": z_abs}``
            retourne par ``compute_slice_heights``.
        thickness: Epaisseur commune des tranches (metres).

    Returns:
        Dict ``{"high": array_2d, "mid": array_2d, "low": array_2d}``.
    """
    result: dict[str, np.ndarray] = {}
    for label, z_center in slice_heights.items():
        result[label] = extract_slice_absolute(points, z_center, thickness)
    logger.info(
        "Multi-slice absolues extraites : %s",
        {lbl: f"Z={z:.2f}m n={len(result[lbl])}" for lbl, z in slice_heights.items()},
    )
    return result


def extract_all_slices(
    points: np.ndarray,
    heights: list[float],
    thickness: float = 0.10,
    floor_z: float = 0.0,
) -> dict[float, np.ndarray]:
    """Extrait toutes les tranches définies dans la configuration.

    Args:
        points: Array (N, 3) float64 — nuage complet.
        heights: Liste des hauteurs relatives au sol (mètres).
        thickness: Épaisseur commune des tranches (mètres). Défaut : 0.10 m.
        floor_z: Altitude du sol en mètres. Défaut : 0.0.

    Returns:
        Dictionnaire {hauteur: array (M, 2)} — une entrée par slice.
        Les slices avec moins de ``_MIN_POINTS_PER_SLICE`` points sont
        incluses mais génèrent un warning.
    """
    slices: dict[float, np.ndarray] = {}
    for h in heights:
        slices[h] = extract_slice(points, h, thickness, floor_z)
    logger.info(
        "%d slices extraites (floor_z=%.3f m, épaisseur=%.2f m).",
        len(slices),
        floor_z,
        thickness,
    )
    return slices
