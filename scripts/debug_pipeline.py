"""Script de diagnostic visuel du pipeline Scan2Plan.

Exécute le pipeline étape par étape et génère une image PNG après chaque étape.
Permet de valider visuellement que chaque étape fait ce qu'elle doit faire.

Usage:
    python scripts/debug_pipeline.py <fichier.e57|.las> [output_dir]

Sorties (dans output_dir/) :
    00_nuage_stats.png         Histogramme Z + sol/plafond
    01_density_maps.png        3 density maps côte à côte
    01_binary_maps.png         3 images binaires côte à côte
    02_hough_brut.png          Segments Hough bruts (vert)
    03_multi_slice.png         Murs confirmés (jaune), mobilier (rouge)
    04_micro_fusion.png        Après micro-fusion (cyan)
    05_cleanup.png             Gardés (blanc) / supprimés (rouge pointillé)
    06_regularization.png      Segments régularisés + directions dominantes
    06_angle_histogram.png     Histogramme angulaire avec pics
    06b_macrofusion.png        Après macro-fusion post-régularisation (orange)
    07_pairing.png             Paires par couleur, non pairés en gris
    07_pairing_thickness.png   Paires colorées par épaisseur
    08_snap.png                Après snap, cercles jaunes aux points de snap
    09_corners.png             Après fermeture coins, croix rouges
    10_final.png               Résultat final par calque DXF
    10_final_vs_hough.png      Comparaison Hough brut vs final
    11_recap.png               Grille 2x5 toutes étapes
    recap.txt                  Rapport texte complet
    plan.dxf                   Fichier DXF final
"""

from __future__ import annotations

import datetime
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Pas d'affichage — sauvegarde uniquement

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Import des modules pipeline
# ---------------------------------------------------------------------------

# Ajouter le dossier src au path pour l'import autonome
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from scan2plan.config import ScanConfig
from scan2plan.detection.line_detection import DetectedSegment, detect_lines_hough
from scan2plan.detection.morphology import binarize_density_map, morphological_cleanup
from scan2plan.detection.openings import Opening, detect_openings_density, _compute_density_profile
from scan2plan.detection.multi_slice_filter import (
    classify_segments,
    get_door_candidates,
    match_segments_across_slices,
)
from scan2plan.detection.segment_fusion import fuse_collinear_segments, fuse_with_intersection_guard
from scan2plan.io.dxf_face_export import export_dxf_faces
from scan2plan.io.readers import read_point_cloud
from scan2plan.preprocessing.downsampling import voxel_downsample
from scan2plan.preprocessing.floor_ceiling import (
    BuildingStructure,
    FloorCeiling,
    HorizontalLevel,
    compute_slice_heights,
    detect_building_structure,
    filter_points_by_floor,
    filter_vertical_range,
)
from scan2plan.preprocessing.outlier_removal import remove_statistical_outliers
from scan2plan.slicing.density_map import DensityMapResult, create_density_map
from scan2plan.slicing.slicer import (
    extract_multi_slices_absolute,
)
from scan2plan.utils.coordinate import metric_to_pixel
from scan2plan.vectorization.angular_regularization import (
    detect_dominant_orientations,
    snap_angles,
)
from scan2plan.vectorization.light_topology import (
    apply_light_topology,
    close_corners,
    snap_endpoints,
    snap_t_junctions,
)
from scan2plan.vectorization.wall_pairing import (
    FacePair,
    PairingConfig,
    Segment,
    pair_wall_faces,
)

# ---------------------------------------------------------------------------
# Constantes visuelles
# ---------------------------------------------------------------------------

_DPI = 150
_LINEWIDTH = 2.0
_MARKER_SIZE = 4
_FACECOLOR = "black"
_PAIR_COLORS = [
    "#FF4444", "#44FF44", "#4488FF", "#FFFF44",
    "#FF44FF", "#44FFFF", "#FF8800", "#AA44FF",
]
_GRAY_UNPAIRED = "#666666"


# ---------------------------------------------------------------------------
# Bounding box utile (zoom sur l'appartement, exclut les points extérieurs)
# ---------------------------------------------------------------------------

def compute_useful_bbox(
    segments: list,
    margin: float = 2.0,
    outlier_percentile: float = 5.0,
) -> tuple[float, float, float, float] | None:
    """Calcule la bounding box utile en excluant les segments aberrants.

    Utilise le percentile ``outlier_percentile``–``(100 - outlier_percentile)``
    sur les X et Y de toutes les extrémités pour exclure les segments de
    clôtures / murs extérieurs très éloignés.

    Args:
        segments: Liste de segments (``DetectedSegment`` ou ``Segment``).
        margin: Marge ajoutée autour de la zone utile (mètres).
        outlier_percentile: Percentile bas pour le clip (ex. 5 → 5-95%).

    Returns:
        ``(x_min, y_min, x_max, y_max)`` en mètres, ou ``None`` si la liste
        est vide.
    """
    if not segments:
        return None
    xs = [c for s in segments for c in (s.x1, s.x2)]
    ys = [c for s in segments for c in (s.y1, s.y2)]
    x_lo = float(np.percentile(xs, outlier_percentile))
    x_hi = float(np.percentile(xs, 100 - outlier_percentile))
    y_lo = float(np.percentile(ys, outlier_percentile))
    y_hi = float(np.percentile(ys, 100 - outlier_percentile))
    return x_lo - margin, y_lo - margin, x_hi + margin, y_hi + margin


def _apply_bbox_zoom(
    ax: plt.Axes,
    dmap: DensityMapResult,
    bbox: tuple[float, float, float, float] | None,
) -> None:
    """Applique un zoom en pixels sur l'axe selon la bbox métrique."""
    if bbox is None:
        return
    x_min_m, y_min_m, x_max_m, y_max_m = bbox
    c_lo, r_hi = metric_to_pixel(
        x_min_m, y_min_m, dmap.x_min, dmap.y_min, dmap.resolution, dmap.height
    )
    c_hi, r_lo = metric_to_pixel(
        x_max_m, y_max_m, dmap.x_min, dmap.y_min, dmap.resolution, dmap.height
    )
    ax.set_xlim(c_lo, c_hi)
    ax.set_ylim(r_hi, r_lo)


# ---------------------------------------------------------------------------
# Conversion métrique → pixel pour un segment
# ---------------------------------------------------------------------------

def _seg_to_px(
    seg: DetectedSegment | Segment,
    dmap: DensityMapResult,
) -> tuple[int, int, int, int]:
    """Retourne (col1, row1, col2, row2) en pixels."""
    c1, r1 = metric_to_pixel(
        seg.x1, seg.y1,
        dmap.x_min, dmap.y_min, dmap.resolution, dmap.height,
    )
    c2, r2 = metric_to_pixel(
        seg.x2, seg.y2,
        dmap.x_min, dmap.y_min, dmap.resolution, dmap.height,
    )
    return c1, r1, c2, r2


# ---------------------------------------------------------------------------
# Dessin de base
# ---------------------------------------------------------------------------

def _ax_background(ax: plt.Axes, dmap: DensityMapResult) -> None:
    """Affiche la density map (colormap hot, log-scale) sur un axe."""
    img = np.log1p(dmap.image.astype(float))
    if img.max() > 0:
        img = img / img.max()
    ax.imshow(img, cmap="hot", origin="upper", vmin=0, vmax=1,
              extent=(0, dmap.width, dmap.height, 0))
    ax.set_facecolor(_FACECOLOR)
    ax.set_xlim(0, dmap.width)
    ax.set_ylim(dmap.height, 0)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_segs(
    ax: plt.Axes,
    segs: list,
    dmap: DensityMapResult,
    color: str | list[str] = "white",
    linewidth: float = _LINEWIDTH,
    linestyle: str = "-",
    alpha: float = 1.0,
) -> None:
    """Trace des segments sur un axe matplotlib (coordonnées pixel)."""
    for i, seg in enumerate(segs):
        c1, r1, c2, r2 = _seg_to_px(seg, dmap)
        col = color[i] if isinstance(color, list) else color
        ax.plot([c1, c2], [r1, r2], color=col,
                linewidth=linewidth, linestyle=linestyle, alpha=alpha)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    """Sauvegarde la figure et la ferme."""
    fig.savefig(str(path), dpi=_DPI, bbox_inches="tight", facecolor=_FACECOLOR)
    plt.close(fig)
    print(f"    -> {path.name}")


# ---------------------------------------------------------------------------
# plot_segments_on_density  (fonction centrale)
# ---------------------------------------------------------------------------

def plot_segments_on_density(
    dmap: DensityMapResult,
    segments: list,
    title: str,
    output_path: Path,
    colors: list[str] | str = "white",
    highlight_segments: list | None = None,
    highlight_color: str = "red",
    markers: list[tuple[float, float]] | None = None,
    marker_style: str = "o",
    marker_color: str = "yellow",
    figsize: tuple[int, int] = (12, 12),
    bbox: tuple[float, float, float, float] | None = None,
) -> None:
    """Dessine des segments sur la density map et sauvegarde en PNG.

    Args:
        dmap: Density map de référence (fond + conversion métrique/pixel).
        segments: Segments principaux à afficher.
        title: Titre de l'image (inclure le compteur de segments).
        output_path: Chemin de sortie PNG.
        colors: Couleur(s) des segments.
        highlight_segments: Segments secondaires (dessinés en pointillé).
        highlight_color: Couleur des segments secondaires.
        markers: Points à marquer (coordonnées métriques).
        marker_style: Style de marqueur ("o", "x", "+").
        marker_color: Couleur des marqueurs.
        figsize: Taille de la figure en pouces.
        bbox: Bounding box métrique (x_min, y_min, x_max, y_max) pour zoomer.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor=_FACECOLOR)
    _ax_background(ax, dmap)
    _draw_segs(ax, segments, dmap, color=colors)

    if highlight_segments:
        _draw_segs(ax, highlight_segments, dmap,
                   color=highlight_color, linestyle="--", alpha=0.7)

    if markers:
        for mx, my in markers:
            c, r = metric_to_pixel(mx, my, dmap.x_min, dmap.y_min,
                                   dmap.resolution, dmap.height)
            ax.plot(c, r, marker_style, color=marker_color,
                    markersize=_MARKER_SIZE, markeredgewidth=1.0)

    _apply_bbox_zoom(ax, dmap, bbox)
    ax.set_title(title, color="white", fontsize=13, pad=6)
    _save_fig(fig, output_path)


def plot_comparison(
    dmap: DensityMapResult,
    segs_before: list,
    segs_after: list,
    title_before: str,
    title_after: str,
    output_path: Path,
    color_before: str = "#00FF00",
    color_after: str = "white",
    bbox: tuple[float, float, float, float] | None = None,
) -> None:
    """Figure 1×2 : avant (gauche) / après (droite) sur la même density map.

    Args:
        dmap: Density map de fond.
        segs_before: Segments de la colonne gauche.
        segs_after: Segments de la colonne droite.
        title_before: Titre colonne gauche.
        title_after: Titre colonne droite.
        output_path: Chemin de sortie.
        color_before: Couleur colonne gauche.
        color_after: Couleur colonne droite.
        bbox: Bounding box métrique pour zoomer les deux panneaux.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(30, 15), facecolor=_FACECOLOR)
    for ax, segs, title, color in (
        (ax1, segs_before, title_before, color_before),
        (ax2, segs_after, title_after, color_after),
    ):
        _ax_background(ax, dmap)
        _draw_segs(ax, segs, dmap, color=color)
        _apply_bbox_zoom(ax, dmap, bbox)
        ax.set_title(title, color="white", fontsize=13, pad=6)
    plt.tight_layout()
    _save_fig(fig, output_path)


def plot_recap_grid(
    image_paths: list[Path],
    titles: list[str],
    output_path: Path,
) -> None:
    """Grille 2×5 avec les miniatures de toutes les étapes.

    Args:
        image_paths: Chemins des PNG (jusqu'à 10 images).
        titles: Titres des sous-figures.
        output_path: Chemin de sortie.
    """
    n = min(len(image_paths), 10)
    fig, axes = plt.subplots(2, 5, figsize=(30, 12), facecolor=_FACECOLOR)
    for i, ax in enumerate(axes.flat):
        ax.set_facecolor(_FACECOLOR)
        if i < n and image_paths[i].exists():
            try:
                img = plt.imread(str(image_paths[i]))
                ax.imshow(img)
            except Exception:
                pass
        title = titles[i] if i < len(titles) else ""
        ax.set_title(title, color="white", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    _save_fig(fig, output_path)


# ---------------------------------------------------------------------------
# Couleurs pour le pairing
# ---------------------------------------------------------------------------

def generate_pair_colors(
    segments: list,
    face_pairs: list[FacePair],
) -> list[str]:
    """Une couleur par paire (alternée), gris pour les non pairés.

    Args:
        segments: Tous les segments (même ordre que la liste à colorier).
        face_pairs: Paires de faces.

    Returns:
        Liste de couleurs hex, une par segment.
    """
    pair_map: dict[int, int] = {}  # id(seg) → index paire
    for pi, fp in enumerate(face_pairs):
        pair_map[id(fp.face_a)] = pi
        pair_map[id(fp.face_b)] = pi

    colors = []
    for seg in segments:
        pi = pair_map.get(id(seg))
        if pi is not None:
            colors.append(_PAIR_COLORS[pi % len(_PAIR_COLORS)])
        else:
            colors.append(_GRAY_UNPAIRED)
    return colors


def generate_thickness_colors(
    segments: list,
    face_pairs: list[FacePair],
) -> list[str]:
    """Couleur par épaisseur (bleu=5cm → vert=15cm → rouge=25cm), gris=non pairé.

    Args:
        segments: Tous les segments.
        face_pairs: Paires de faces avec épaisseur.

    Returns:
        Liste de couleurs hex.
    """
    thick_map: dict[int, float] = {}
    for fp in face_pairs:
        thick_map[id(fp.face_a)] = fp.thickness
        thick_map[id(fp.face_b)] = fp.thickness

    cmap = cm.get_cmap("RdYlGn_r")
    colors = []
    for seg in segments:
        t = thick_map.get(id(seg))
        if t is not None:
            # Normaliser 5cm→25cm sur [0,1]
            norm_t = float(np.clip((t - 0.05) / 0.20, 0.0, 1.0))
            rgba = cmap(norm_t)
            colors.append(mcolors.to_hex(rgba))
        else:
            colors.append(_GRAY_UNPAIRED)
    return colors


# ---------------------------------------------------------------------------
# Étape 0 — Prétraitement
# ---------------------------------------------------------------------------

def step0_preprocessing(
    input_path: Path,
    cfg: ScanConfig,
    output_dir: Path,
    floor_index: int = 0,
    floor_z_override: float | None = None,
    ceiling_z_override: float | None = None,
    max_raw_points: int | None = 8_000_000,
) -> tuple[np.ndarray, FloorCeiling, BuildingStructure]:
    """Lit, downsample, SOR, detecte la structure du batiment, filtre l'etage.

    Args:
        input_path: Fichier nuage de points.
        cfg: Configuration du pipeline.
        output_dir: Repertoire de sortie PNG.
        floor_index: Etage a traiter (0=RDC, 1=R+1, -1=dernier).
        floor_z_override: Si fourni, Z du sol en override manuel.
        ceiling_z_override: Si fourni, Z du plafond en override manuel.

    Returns:
        ``(points_etage, selected_floor, structure)``
    """
    print("\n[Etape 0] Chargement et pretraitement...")
    t0 = time.monotonic()

    # Bypass open3d si .npy déjà prétraité avec floor/ceiling explicites
    is_npy = input_path.suffix.lower() == ".npy"
    has_overrides = floor_z_override is not None and ceiling_z_override is not None
    if is_npy and has_overrides:
        points = np.load(input_path)
        print(f"  Points NPY (cache)    : {len(points):>12,}  (downsampling/SOR sautés)")
    else:
        # Lecture
        points_raw = read_point_cloud(input_path, max_points=max_raw_points)
        print(f"  Points bruts          : {len(points_raw):>12,}")
        if max_raw_points is not None:
            print(f"  Limite debug lecture  : {max_raw_points:>12,} points max")

        # Downsampling
        cfg_pre = cfg.preprocessing
        points = voxel_downsample(points_raw, cfg_pre.voxel_size)
        print(f"  Apres downsampling    : {len(points):>12,}  (voxel={cfg_pre.voxel_size*1000:.0f}mm)")

        # SOR
        points = remove_statistical_outliers(points, cfg_pre.sor_k_neighbors, cfg_pre.sor_std_ratio)
        print(f"  Apres SOR             : {len(points):>12,}")

    # --- Detection structure batiment + selection ---
    if floor_z_override is not None and ceiling_z_override is not None:
        h = ceiling_z_override - floor_z_override
        selected = FloorCeiling(
            floor_z=floor_z_override,
            ceiling_z=ceiling_z_override,
            height=h,
            floor_level=HorizontalLevel(z=floor_z_override, point_count=0, histogram_height=0),
            ceiling_level=HorizontalLevel(z=ceiling_z_override, point_count=0, histogram_height=0),
        )
        structure = BuildingStructure(floors=[selected], levels=[selected.floor_level, selected.ceiling_level], num_floors=1)
        print(f"\n  Override manuel : sol={floor_z_override:+.3f}m  plafond={ceiling_z_override:+.3f}m")
    else:
        structure = detect_building_structure(points, min_height=2.20, max_height=3.80)
        selected = structure.select(floor_index)

    z_floor = selected.floor_z
    z_ceiling = selected.ceiling_z

    # --- Affichage structure ---
    print(f"\n  Structure du batiment ({structure.num_floors} etage(s)) :")
    n_total = len(points)
    for lv in structure.levels:
        marker = {"floor": "v SOL ", "ceiling": "^ PLAF", "intermediate": "--    "}.get(lv.role, "?     ")
        pct = 100.0 * lv.point_count / max(1, n_total)
        sel = " <--" if (abs(lv.z - z_floor) < 0.05 or abs(lv.z - z_ceiling) < 0.05) else ""
        print(f"    [{marker}]  Z={lv.z:+.3f}m  {lv.point_count:>12,} pts ({pct:.1f}%){sel}")

    for i, fl in enumerate(structure.floors):
        tag = " <-- SELECTIONNE" if fl is selected else ""
        print(f"    Etage {i}: Z={fl.floor_z:+.2f} -> {fl.ceiling_z:+.2f}  h={fl.height:.2f}m  ({fl.score:,} pts){tag}")

    print(f"\n  Etage selectionne #{floor_index} :")
    print(f"    Sol     : Z={z_floor:+.3f} m")
    print(f"    Plafond : Z={z_ceiling:+.3f} m")
    print(f"    Hauteur : {selected.height:.2f} m")

    # --- Filtrage par etage ---
    points_floor = filter_points_by_floor(points, z_floor, z_ceiling)
    print(f"    Points  : {len(points_floor):,} / {len(points):,}")

    # --- Hauteurs de slice ---
    slice_heights = compute_slice_heights(selected, cfg.slicing.heights)
    print(f"    Slices :")
    for name, z_abs in slice_heights.items():
        z_rel = z_abs - z_floor
        print(f"      {name}: Z={z_abs:+.2f}m  ({z_rel:.2f}m au-dessus du sol)")

    # Image histogramme Z
    _plot_z_histogram_structure(points, structure, selected, output_dir / "00_nuage_stats.png")
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return points_floor, selected, structure


def _plot_z_histogram_structure(
    points: np.ndarray,
    structure: BuildingStructure,
    selected: FloorCeiling,
    output_path: Path,
) -> None:
    """Histogramme Z annote avec la structure du batiment detectee.

    Args:
        points: Nuage brut (avant downsampling).
        structure: Structure detectee (niveaux + etages).
        selected: Etage selectionne pour le traitement.
        output_path: Chemin de sortie PNG.
    """
    fig, ax = plt.subplots(figsize=(14, 6), facecolor=_FACECOLOR)
    ax.set_facecolor(_FACECOLOR)
    z = points[:, 2]

    # Zoom sur 99% des points pour ignorer les outliers lointains
    z_p05, z_p995 = float(np.percentile(z, 0.5)), float(np.percentile(z, 99.5))
    mask_zoom = (z >= z_p05) & (z <= z_p995)
    ax.hist(z[mask_zoom], bins=400, color="#4488FF", alpha=0.7)

    # Tous les niveaux
    for lv in structure.levels:
        if lv.role == "floor" and abs(lv.z - selected.floor_z) < 0.05:
            color, lw, label = "#FF4444", 2, f"Sol  Z={lv.z:+.3f}m  {lv.point_count:,} pts"
        elif lv.role == "ceiling" and abs(lv.z - selected.ceiling_z) < 0.05:
            color, lw, label = "#44FF44", 2, f"Plafond  Z={lv.z:+.3f}m  {lv.point_count:,} pts"
        elif lv.role == "floor":
            color, lw, label = "#FF8888", 1, f"Sol autre  Z={lv.z:+.3f}m"
        elif lv.role == "ceiling":
            color, lw, label = "#88FF88", 1, f"Plafond autre  Z={lv.z:+.3f}m"
        else:
            color, lw, label = "#888888", 1, None

        if z_p05 <= lv.z <= z_p995:
            ax.axvline(lv.z, color=color, linewidth=lw,
                       linestyle="-" if lw == 2 else "--",
                       label=label if label else "_")
            y_max = ax.get_ylim()[1]
            ax.text(
                lv.z, y_max * 0.85 if lw == 2 else y_max * 0.60,
                f"{lv.point_count/1e6:.1f}M",
                color=color, fontsize=8, ha="center", va="top",
            )

    ax.set_xlabel("Z (m)", color="white")
    ax.set_ylabel("Nb points", color="white")
    ax.set_title(
        f"Distribution Z  ({len(points):,} pts bruts)  |  "
        f"{structure.num_floors} etage(s)  |  "
        f"Selectionne : h={selected.height:.2f}m",
        color="white", fontsize=12,
    )
    ax.tick_params(colors="white")
    ax.legend(facecolor="#222222", labelcolor="white", fontsize=9,
              loc="upper right", ncol=2)
    ax.spines[:].set_color("#555555")
    ax.set_xlim(z_p05, z_p995)
    _save_fig(fig, output_path)


# ---------------------------------------------------------------------------
# Étape 1 — Slices et density maps
# ---------------------------------------------------------------------------

def step1_slicing(
    points: np.ndarray,
    selected_floor: FloorCeiling,
    cfg: ScanConfig,
    output_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, DensityMapResult], dict[str, np.ndarray]]:
    """Extrait slices, density maps et images binaires.

    Args:
        points: Points de l'etage filtre.
        selected_floor: Etage selectionne (contient sol et hauteur).
        cfg: Configuration du pipeline.
        output_dir: Repertoire de sortie.

    Returns:
        ``(slices_xy, density_maps, binary_maps)``
    """
    print("\n[Etape 1] Slices et density maps...")
    t0 = time.monotonic()

    slice_heights = compute_slice_heights(selected_floor, cfg.slicing.heights)
    slices_xy = extract_multi_slices_absolute(
        points, slice_heights, thickness=cfg.slicing.thickness
    )
    density_maps: dict[str, DensityMapResult] = {}
    binary_maps: dict[str, np.ndarray] = {}
    cfg_morph = cfg.morphology

    for label, pts in slices_xy.items():
        z_abs = slice_heights[label]
        z_rel = z_abs - selected_floor.floor_z
        print(f"  Slice {label:4s} (Z={z_abs:+.2f}m, {z_rel:.2f}m/sol) : {len(pts):>8,} pts")
        if len(pts) == 0:
            continue
        dmap = create_density_map(pts, cfg.density_map.resolution)
        density_maps[label] = dmap
        binary_raw = binarize_density_map(dmap.image)
        binary = morphological_cleanup(binary_raw, cfg_morph.kernel_size,
                                       cfg_morph.close_iterations, cfg_morph.open_iterations)
        binary_maps[label] = binary

    for label, dmap in density_maps.items():
        _plot_density_single(dmap, label, output_dir / f"01_density_{label}.png")
        print(f"    -> 01_density_{label}.png")
    for label, bmap in binary_maps.items():
        _plot_binary_single(bmap, label, output_dir / f"01_binary_{label}.png")
        print(f"    -> 01_binary_{label}.png")
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return slices_xy, density_maps, binary_maps


def _plot_density_grid(
    dmaps: dict[str, DensityMapResult],
    output_path: Path,
    title: str,
) -> None:
    labels = list(dmaps.keys())
    n = len(labels)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 8), facecolor=_FACECOLOR)
    if n == 1:
        axes = [axes]
    for ax, label in zip(axes, labels):
        dmap = dmaps[label]
        img = np.log1p(dmap.image.astype(float))
        img = (img / img.max() * 255).astype(np.uint8) if img.max() > 0 else img
        ax.imshow(img, cmap="hot", origin="upper")
        ax.set_title(f"Slice {label}  {dmap.height}×{dmap.width}px",
                     color="white", fontsize=11)
        ax.axis("off")
        ax.set_facecolor(_FACECOLOR)
    fig.suptitle(title, color="white", fontsize=14)
    plt.tight_layout()
    _save_fig(fig, output_path)


def _plot_binary_grid(
    binary_maps: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    labels = list(binary_maps.keys())
    n = len(labels)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 8), facecolor=_FACECOLOR)
    if n == 1:
        axes = [axes]
    for ax, label in zip(axes, labels):
        ax.imshow(binary_maps[label], cmap="gray", origin="upper")
        ax.set_title(f"Binaire {label}", color="white", fontsize=11)
        ax.axis("off")
        ax.set_facecolor(_FACECOLOR)
    fig.suptitle(title, color="white", fontsize=14)
    plt.tight_layout()
    _save_fig(fig, output_path)


def _plot_density_single(
    dmap: DensityMapResult,
    label: str,
    output_path: Path,
) -> None:
    """Sauvegarde la density map d'une slice dans une image séparée."""
    fig, ax = plt.subplots(figsize=(14, 14), facecolor=_FACECOLOR)
    ax.set_facecolor(_FACECOLOR)
    img = np.log1p(dmap.image.astype(float))
    img = (img / img.max() * 255).astype(np.uint8) if img.max() > 0 else img
    ax.imshow(img, cmap="hot", origin="upper")
    ax.set_title(f"Density map — Slice {label}  ({dmap.height}×{dmap.width}px)",
                 color="white", fontsize=13)
    ax.axis("off")
    plt.tight_layout()
    _save_fig(fig, output_path)


def _plot_binary_single(
    bmap: np.ndarray,
    label: str,
    output_path: Path,
) -> None:
    """Sauvegarde l'image binaire d'une slice dans une image séparée."""
    fig, ax = plt.subplots(figsize=(14, 14), facecolor=_FACECOLOR)
    ax.set_facecolor(_FACECOLOR)
    ax.imshow(bmap, cmap="gray", origin="upper")
    ax.set_title(f"Binaire — Slice {label}", color="white", fontsize=13)
    ax.axis("off")
    plt.tight_layout()
    _save_fig(fig, output_path)


# ---------------------------------------------------------------------------
# Étape 2 — Hough brut
# ---------------------------------------------------------------------------

def step2_hough(
    density_maps: dict[str, DensityMapResult],
    binary_maps: dict[str, np.ndarray],
    cfg: ScanConfig,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[dict[str, list[DetectedSegment]], list[DetectedSegment]]:
    """Détection Hough sur chaque slice.

    Returns:
        ``(segments_by_slice, all_segments)``
    """
    print("\n[Étape 2] Hough brut...")
    t0 = time.monotonic()
    cfg_h = cfg.hough
    segs_by_slice: dict[str, list[DetectedSegment]] = {}
    all_segs: list[DetectedSegment] = []

    for label in density_maps:
        binary = binary_maps.get(label)
        dmap = density_maps[label]
        if binary is None:
            segs_by_slice[label] = []
            continue
        segs = detect_lines_hough(binary, dmap,
                                  rho=cfg_h.rho, theta_deg=cfg_h.theta_deg,
                                  threshold=cfg_h.threshold,
                                  min_line_length=cfg_h.min_line_length,
                                  max_line_gap=cfg_h.max_line_gap,
                                  source_slice=label)
        segs_by_slice[label] = segs
        all_segs.extend(segs)
        print(f"  Slice {label:4s} : {len(segs):>5} segments")

    print(f"  TOTAL Hough brut : {len(all_segs)}")

    # Image sur slice high (ou mid si high absent)
    ref_label = "high" if "high" in density_maps else next(iter(density_maps))
    dmap_ref = density_maps[ref_label]
    segs_ref = segs_by_slice.get(ref_label, [])
    plot_segments_on_density(
        dmap_ref, segs_ref,
        f"02 — Hough brut  [{ref_label}]  |  {len(segs_ref)} segments",
        output_dir / "02_hough_brut.png",
        colors="#00FF00",
        bbox=bbox,
    )
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return segs_by_slice, all_segs


# ---------------------------------------------------------------------------
# Étape 3 — Multi-slice filter
# ---------------------------------------------------------------------------

def step3_multifilter(
    segs_by_slice: dict[str, list[DetectedSegment]],
    density_maps: dict[str, DensityMapResult],
    cfg: ScanConfig,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[DetectedSegment]:
    """Filtre multi-slice : garde les murs, élimine le mobilier.

    Returns:
        Segments de murs confirmés.
    """
    print("\n[Étape 3] Multi-slice filter...")
    t0 = time.monotonic()
    cfg_msf = cfg._data.get("multi_slice_filter", {})
    angle_tol = float(cfg_msf.get("angle_tolerance_deg", 5.0))
    dist_tol = float(cfg_msf.get("distance_tolerance", 0.10))

    all_before = sum(len(v) for v in segs_by_slice.values())
    matches = match_segments_across_slices(segs_by_slice,
                                          angle_tolerance_deg=angle_tol,
                                          distance_tolerance=dist_tol)
    wall_segs = classify_segments(matches)

    # Mobilier = segments high non confirmés
    high_segs = segs_by_slice.get("high", [])
    wall_set = {id(s) for s in wall_segs}
    furniture_segs = [s for s in high_segs if id(s) not in wall_set]

    print(f"  Segments avant       : {all_before}")
    print(f"  Murs confirmés       : {len(wall_segs)}")
    print(f"  Mobilier supprimé    : {len(furniture_segs)}")

    dmap_ref = density_maps.get("mid") or density_maps.get("high") or next(iter(density_maps.values()))
    fig, ax = plt.subplots(figsize=(12, 12), facecolor=_FACECOLOR)
    _ax_background(ax, dmap_ref)
    _draw_segs(ax, wall_segs, dmap_ref, color="#FFFF00")
    _draw_segs(ax, furniture_segs, dmap_ref, color="#FF0000", linestyle="--", alpha=0.6)
    _apply_bbox_zoom(ax, dmap_ref, bbox)

    yellow_patch = mpatches.Patch(color="#FFFF00", label=f"Murs ({len(wall_segs)})")
    red_patch = mpatches.Patch(color="#FF0000", label=f"Mobilier ({len(furniture_segs)})")
    ax.legend(handles=[yellow_patch, red_patch], loc="upper right",
              facecolor="#222222", labelcolor="white", fontsize=10)
    ax.set_title(f"03 — Multi-slice filter  |  {len(wall_segs)} murs  {len(furniture_segs)} mobilier",
                 color="white", fontsize=13, pad=6)
    _save_fig(fig, output_dir / "03_multi_slice.png")
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return wall_segs


# ---------------------------------------------------------------------------
# Étape 4 — Micro-fusion
# ---------------------------------------------------------------------------

def step4_microfusion(
    wall_segs: list[DetectedSegment],
    dmap_ref: DensityMapResult,
    cfg: ScanConfig,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[DetectedSegment]:
    """Fusion avec gap <= 5 cm.

    Returns:
        Segments apres micro-fusion.
    """
    print("\n[Etape 4] Micro-fusion (gap <= 5 cm)...")
    t0 = time.monotonic()
    cfg_sf = cfg.segment_fusion
    fused = fuse_collinear_segments(wall_segs, cfg_sf.angle_tolerance_deg,
                                    cfg_sf.perpendicular_dist, max_gap=0.05,
                                    verbose=True)
    n_fused = len(wall_segs) - len(fused)
    print(f"  Avant  : {len(wall_segs)}")
    print(f"  Après  : {len(fused)}  (-{n_fused} fusions)")

    plot_segments_on_density(
        dmap_ref, fused,
        f"04 — Micro-fusion  |  {len(wall_segs)} -> {len(fused)} segments",
        output_dir / "04_micro_fusion.png",
        colors="#00FFFF",
        bbox=bbox,
    )
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return fused


# ---------------------------------------------------------------------------
# Étape 4b — Extension RANSAC
# ---------------------------------------------------------------------------

def step4b_ransac_extension(
    segs: list[DetectedSegment],
    points_high_xy: np.ndarray,
    dmap_ref: DensityMapResult,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[DetectedSegment]:
    """Étend les segments par RANSAC sur les points bruts de la slice HIGH."""
    from scan2plan.detection.ransac_extension import extend_segments_ransac

    print("\n[Etape 4b] Extension RANSAC...")
    t0 = time.monotonic()

    extended = extend_segments_ransac(
        segs,
        points_high_xy,
        corridor_width=0.15,
        min_inliers=10,
        ransac_iterations=50,
        inlier_threshold=0.03,
        min_extension=0.05,
    )

    plot_segments_on_density(
        dmap_ref, extended,
        f"04b — Extension RANSAC  |  {len(segs)} -> {len(extended)} segments",
        output_dir / "04b_ransac.png",
        colors="#FFAA00",
        bbox=bbox,
    )
    print("    -> 04b_ransac.png")
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return extended


# ---------------------------------------------------------------------------
# Étape 5 — Nettoyage parasites
# ---------------------------------------------------------------------------

def step5_cleanup(
    segs: list[DetectedSegment],
    dmap_ref: DensityMapResult,
    cfg: ScanConfig,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[DetectedSegment]:
    """Supprime les segments courts (< min_segment_length).

    Returns:
        Segments nettoyés.
    """
    print("\n[Étape 5] Nettoyage parasites...")
    t0 = time.monotonic()
    min_len = float(cfg._data.get("topology", {}).get("min_segment_length", 0.10))
    kept = [s for s in segs if s.length >= min_len]
    removed = [s for s in segs if s.length < min_len]

    avg_len_removed = (
        float(np.mean([s.length for s in removed])) if removed else 0.0
    )
    print(f"  Avant  : {len(segs)}")
    print(f"  Après  : {len(kept)}  (-{len(removed)} parasites, "
          f"longueur moy. supprimés : {avg_len_removed*100:.1f} cm)")

    fig, ax = plt.subplots(figsize=(12, 12), facecolor=_FACECOLOR)
    _ax_background(ax, dmap_ref)
    _draw_segs(ax, kept, dmap_ref, color="white")
    _draw_segs(ax, removed, dmap_ref, color="red", linestyle="--", alpha=0.7)
    _apply_bbox_zoom(ax, dmap_ref, bbox)

    w_patch = mpatches.Patch(color="white", label=f"Gardés ({len(kept)})")
    r_patch = mpatches.Patch(color="red", label=f"Supprimés ({len(removed)})")
    ax.legend(handles=[w_patch, r_patch], loc="upper right",
              facecolor="#222222", labelcolor="white", fontsize=10)
    ax.set_title(f"05 — Cleanup  |  {len(segs)} -> {len(kept)} segments",
                 color="white", fontsize=13, pad=6)
    _save_fig(fig, output_dir / "05_cleanup.png")
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return kept


# ---------------------------------------------------------------------------
# Étape 6 — Régularisation angulaire
# ---------------------------------------------------------------------------

def step6_regularization(
    segs: list[DetectedSegment],
    dmap_ref: DensityMapResult,
    cfg: ScanConfig,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[list[DetectedSegment], list[float]]:
    """Snap angulaire sur les directions dominantes.

    Returns:
        ``(regularized_segs, dominant_angles_rad)``
    """
    print("\n[Étape 6] Régularisation angulaire...")
    t0 = time.monotonic()
    snap_tol = float(cfg._data.get("regularization", {}).get("snap_tolerance_deg", 5.0))
    dominant_angles = detect_dominant_orientations(segs)
    regularized = snap_angles(segs, dominant_angles, tolerance_deg=snap_tol)

    angles_deg = [float(np.degrees(a)) % 180 for a in dominant_angles]
    print(f"  Orientations dominantes : {[f'{a:.1f}°' for a in angles_deg]}")
    snapped_count = sum(
        1 for s, r in zip(segs, regularized)
        if abs(s.x1 - r.x1) > 1e-4 or abs(s.y1 - r.y1) > 1e-4
    )
    print(f"  Segments snappés : {snapped_count} / {len(segs)}")

    # Image segments régularisés + directions dominantes
    fig, ax = plt.subplots(figsize=(12, 12), facecolor=_FACECOLOR)
    _ax_background(ax, dmap_ref)
    _draw_segs(ax, regularized, dmap_ref, color="#00FF00")

    # Tracer les directions dominantes comme lignes pointillées
    cx = dmap_ref.width / 2.0
    cy = dmap_ref.height / 2.0
    diag = float(np.hypot(dmap_ref.width, dmap_ref.height))
    for angle_rad in dominant_angles:
        ux = float(np.cos(angle_rad)) * diag / 2
        uy = -float(np.sin(angle_rad)) * diag / 2  # inversion Y image
        ax.plot([cx - ux, cx + ux], [cy - uy, cy + uy],
                color="#FF8800", linewidth=1, linestyle="--", alpha=0.6)

    _apply_bbox_zoom(ax, dmap_ref, bbox)
    ax.set_title(
        f"06 — Régularisation  |  {len(regularized)} seg  |  "
        f"directions : {[f'{a:.1f}°' for a in angles_deg]}",
        color="white", fontsize=11, pad=6,
    )
    _save_fig(fig, output_dir / "06_regularization.png")

    # Histogramme angulaire
    _plot_angle_histogram(segs, dominant_angles, output_dir / "06_angle_histogram.png")
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return regularized, dominant_angles


def _plot_angle_histogram(
    segs: list[DetectedSegment],
    dominant_angles: list[float],
    output_path: Path,
) -> None:
    angles = [float(np.arctan2(s.y2 - s.y1, s.x2 - s.x1) % np.pi) for s in segs]
    weights = [s.length for s in segs]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=_FACECOLOR)
    ax.set_facecolor(_FACECOLOR)
    bins = np.linspace(0, np.pi, 181)
    ax.hist(np.degrees(angles), bins=np.degrees(bins),
            weights=weights, color="#4488FF", alpha=0.8)
    for a in dominant_angles:
        a_deg = float(np.degrees(a)) % 180
        ax.axvline(a_deg, color="#FF4444", linewidth=2, label=f"{a_deg:.1f}°")
    ax.set_xlabel("Angle (°)", color="white")
    ax.set_ylabel("Longueur pondérée (m)", color="white")
    ax.set_title("Histogramme angulaire (pondéré par longueur)", color="white", fontsize=13)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#222222", labelcolor="white", fontsize=10)
    ax.spines[:].set_color("#555555")
    _save_fig(fig, output_path)


# ---------------------------------------------------------------------------
# Étape 6b — Macro-fusion post-régularisation
# ---------------------------------------------------------------------------

def _debug_blocker(
    s1: DetectedSegment,
    s2: DetectedSegment,
    all_segs: list[DetectedSegment],
    idx1: int,
    idx2: int,
) -> None:
    """Affiche quel segment perpendiculaire bloque la fusion de s1 et s2."""
    _EPSILON = 1e-9
    dx = s1.x2 - s1.x1
    dy = s1.y2 - s1.y1
    length = float(np.hypot(dx, dy))
    if length < _EPSILON:
        return
    ux, uy = dx / length, dy / length

    def proj(x: float, y: float) -> float:
        return x * ux + y * uy

    p1_min = min(proj(s1.x1, s1.y1), proj(s1.x2, s1.y2))
    p1_max = max(proj(s1.x1, s1.y1), proj(s1.x2, s1.y2))
    p2_min = min(proj(s2.x1, s2.y1), proj(s2.x2, s2.y2))
    p2_max = max(proj(s2.x1, s2.y1), proj(s2.x2, s2.y2))

    gap_start = min(p1_max, p2_min) - 0.03
    gap_end = max(p1_min, p2_max) + 0.03
    if gap_start >= gap_end:
        gap_start, gap_end = min(p1_max, p2_max) - 0.03, max(p1_min, p2_min) + 0.03

    perp_tol = 0.08
    for k, s3 in enumerate(all_segs):
        if k == idx1 or k == idx2:
            continue
        s3_len = float(np.hypot(s3.x2 - s3.x1, s3.y2 - s3.y1))
        if s3_len < _EPSILON:
            continue
        dot = abs((s3.x2 - s3.x1) * ux + (s3.y2 - s3.y1) * uy) / s3_len
        ang = float(np.degrees(np.arccos(min(1.0, dot))))
        if ang < 60.0:
            continue
        for ep_label, ex, ey in [("p1", s3.x1, s3.y1), ("p2", s3.x2, s3.y2)]:
            p_ep = proj(ex, ey)
            if gap_start <= p_ep <= gap_end:
                dist_perp = abs((ey - s1.y1) * ux - (ex - s1.x1) * uy)
                if dist_perp < perp_tol:
                    print(f"      BLOCKER #{k} {ep_label}=({ex:.2f},{ey:.2f}) "
                          f"ang={ang:.0f}deg dist_perp={dist_perp*100:.1f}cm "
                          f"s3=({s3.x1:.2f},{s3.y1:.2f})-({s3.x2:.2f},{s3.y2:.2f}) L={s3.length:.2f}m")


def _diagnose_unfused_pairs(
    segs: list[DetectedSegment],
    angle_tol_deg: float,
    perp_dist: float,
    max_gap: float,
) -> None:
    """Affiche les paires quasi-colinéaires non fusionnées avec les métriques de blocage."""
    from scan2plan.utils.geometry import (
        angle_between_segments,
        perpendicular_distance_segment_to_segment,
        segments_overlap_or_gap,
    )
    from scan2plan.detection.segment_fusion import _intersection_blocks

    angle_tol_rad = float(np.deg2rad(angle_tol_deg))
    blocked_by_guard = []
    fail_perp = []
    fail_gap = []

    for i, s1 in enumerate(segs):
        for j in range(i + 1, len(segs)):
            s2 = segs[j]
            angle = angle_between_segments(s1.as_tuple(), s2.as_tuple())
            d = perpendicular_distance_segment_to_segment(s1.as_tuple(), s2.as_tuple())
            gap = segments_overlap_or_gap(s1.as_tuple(), s2.as_tuple())

            if angle > angle_tol_rad:
                continue  # pas colinéaires — normal
            if d > perp_dist:
                if d < 0.05 and gap < max_gap:  # proche mais trop écarté perpendiculairement
                    fail_perp.append((i, j, angle, d, gap))
                continue
            if gap > max_gap:
                if gap < 1.0:  # gap raisonnable mais trop grand
                    fail_gap.append((i, j, angle, d, gap))
                continue
            # Tous critères OK → vérifier le garde
            if _intersection_blocks(s1, s2, segs, i, j):
                blocked_by_guard.append((i, j, angle, d, gap))

    if blocked_by_guard:
        print(f"\n  [DIAGNOSTIC] {len(blocked_by_guard)} paires bloquees par intersection_guard :")
        for i, j, ang, d, gap in blocked_by_guard[:10]:
            s1, s2 = segs[i], segs[j]
            print(f"    #{i}+#{j} ang={np.degrees(ang):.1f}deg perp={d*100:.1f}cm gap={gap*100:.1f}cm")
            print(f"      s1=({s1.x1:.2f},{s1.y1:.2f})-({s1.x2:.2f},{s1.y2:.2f}) L={s1.length:.2f}m")
            print(f"      s2=({s2.x1:.2f},{s2.y1:.2f})-({s2.x2:.2f},{s2.y2:.2f}) L={s2.length:.2f}m")
            _debug_blocker(s1, s2, segs, i, j)
    if fail_perp:
        print(f"\n  [DIAGNOSTIC] {len(fail_perp)} paires colineaires bloquees par dist perp (> {perp_dist*100:.0f}cm) :")
        for i, j, ang, d, gap in fail_perp[:10]:
            s1, s2 = segs[i], segs[j]
            print(f"    #{i}+#{j} ang={np.degrees(ang):.1f}deg perp={d*100:.1f}cm gap={gap*100:.1f}cm")
            print(f"      s1=({s1.x1:.2f},{s1.y1:.2f})-({s1.x2:.2f},{s1.y2:.2f}) L={s1.length:.2f}m")
            print(f"      s2=({s2.x1:.2f},{s2.y1:.2f})-({s2.x2:.2f},{s2.y2:.2f}) L={s2.length:.2f}m")
    if fail_gap:
        print(f"\n  [DIAGNOSTIC] {len(fail_gap)} paires colineaires bloquees par gap (> {max_gap*100:.0f}cm) :")
        for i, j, ang, d, gap in fail_gap[:10]:
            s1, s2 = segs[i], segs[j]
            print(f"    #{i}+#{j} ang={np.degrees(ang):.1f}deg perp={d*100:.1f}cm gap={gap*100:.1f}cm")
            print(f"      s1=({s1.x1:.2f},{s1.y1:.2f})-({s1.x2:.2f},{s1.y2:.2f}) L={s1.length:.2f}m")
            print(f"      s2=({s2.x1:.2f},{s2.y1:.2f})-({s2.x2:.2f},{s2.y2:.2f}) L={s2.length:.2f}m")
    if not blocked_by_guard and not fail_perp and not fail_gap:
        print("  [DIAGNOSTIC] Aucune paire quasi-colineaire non fusionnee detectee.")


def step6b_macrofusion(
    segs: list[DetectedSegment],
    dmap_ref: DensityMapResult,
    cfg: ScanConfig,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[DetectedSegment]:
    """Macro-fusion avec garde d'intersection, après régularisation angulaire.

    Fusionne les fragments colinéaires séparés par un gap de 5-25 cm
    en respectant les intersections perpendiculaires (T, L, croix).

    Returns:
        Segments après macro-fusion.
    """
    cfg_mf = cfg._data.get("macro_fusion", {})
    if not cfg_mf.get("enabled", True):
        return segs

    print("\n[Etape 6b] Macro-fusion post-regularisation...")
    t0 = time.monotonic()

    angle_tol = float(cfg_mf.get("angle_tolerance_deg", 3.0))
    perp_dist  = float(cfg_mf.get("perpendicular_dist", 0.020))
    max_gap    = float(cfg_mf.get("max_gap", 0.25))

    fused = fuse_with_intersection_guard(segs, angle_tol, perp_dist, max_gap)
    n_fused = len(segs) - len(fused)
    print(f"  Avant  : {len(segs)}")
    print(f"  Apres  : {len(fused)}  (-{n_fused} fusions)")
    print(f"  Params : angle={angle_tol}deg  perp={perp_dist*100:.1f}cm  gap={max_gap*100:.0f}cm")

    # Diagnostic : afficher les paires quasi-colinéaires non fusionnées
    _diagnose_unfused_pairs(segs, angle_tol, perp_dist, max_gap)

    plot_segments_on_density(
        dmap_ref, fused,
        f"06b — Macro-fusion  |  {len(segs)} -> {len(fused)} segments",
        output_dir / "06b_macrofusion.png",
        colors="#FFAA00",
        bbox=bbox,
    )
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return fused


# ---------------------------------------------------------------------------
# Étape 7 — Face pairing
# ---------------------------------------------------------------------------

def step7_pairing(
    segs: list[DetectedSegment],
    dmap_ref: DensityMapResult,
    cfg: ScanConfig,
    output_dir: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[list[Segment], list[FacePair], list[Segment]]:
    """Apparie les faces de murs sans calculer de médiane.

    Returns:
        ``(all_wp_segs, face_pairs, unpaired_segs, pair_indices)``
    """
    print("\n[Étape 7] Face pairing...")
    t0 = time.monotonic()

    pairing_segs = [
        Segment(x1=s.x1, y1=s.y1, x2=s.x2, y2=s.y2,
                label="wall", confidence=s.confidence, source_slice=s.source_slice)
        for s in segs
    ]
    cfg_wp = cfg.wall_pairing
    pairing_config = PairingConfig(
        angle_tolerance_deg=cfg_wp.angle_tolerance_deg,
        min_distance=cfg_wp.min_distance,
        max_distance=cfg_wp.max_distance,
        min_overlap_abs=cfg_wp.min_overlap_abs,
        min_overlap_ratio=cfg_wp.min_overlap_ratio,
        corridor_margin=cfg_wp.corridor_margin,
        typical_wall_thickness=cfg_wp.typical_wall_thickness,
        min_segment_length=cfg_wp.min_segment_length,
        corridor_intersection_threshold=cfg_wp.corridor_intersection_threshold,
    )
    print(f"  [CONFIG] angle={pairing_config.angle_tolerance_deg}deg "
          f"dist={pairing_config.min_distance*100:.0f}-{pairing_config.max_distance*100:.0f}cm "
          f"overlap_abs={pairing_config.min_overlap_abs*100:.0f}cm "
          f"overlap_ratio={pairing_config.min_overlap_ratio:.2f} "
          f"min_len={pairing_config.min_segment_length*100:.0f}cm")
    face_result = pair_wall_faces(pairing_segs, pairing_config)
    face_pairs = face_result.paired_faces
    unpaired = face_result.unpaired_segments

    thicknesses = [fp.thickness for fp in face_pairs]
    if thicknesses:
        print(f"  Paires détectées   : {len(face_pairs)}")
        print(f"  Épaisseur min/max  : {min(thicknesses)*100:.0f} / {max(thicknesses)*100:.0f} cm")
        print(f"  Épaisseur moyenne  : {np.mean(thicknesses)*100:.0f} cm")
    print(f"  Non pairés         : {len(unpaired)}")

    # Ordre : face_a[0], face_b[0], face_a[1], face_b[1], ..., unpaired
    # Cet ordre garantit que les indices de paires sont exacts sans approximation.
    all_wp_segs = []
    pair_indices: list[tuple[int, int]] = []
    for fp in face_pairs:
        ia = len(all_wp_segs)
        all_wp_segs.append(fp.face_a)
        ib = len(all_wp_segs)
        all_wp_segs.append(fp.face_b)
        pair_indices.append((ia, ib))
    all_wp_segs += unpaired

    colors_pair = generate_pair_colors(all_wp_segs, face_pairs)
    plot_segments_on_density(
        dmap_ref, all_wp_segs,
        f"07 — Pairing  |  {len(face_pairs)} paires  {len(unpaired)} simples",
        output_dir / "07_pairing.png",
        colors=colors_pair,
        bbox=bbox,
    )

    colors_thick = generate_thickness_colors(all_wp_segs, face_pairs)
    plot_segments_on_density(
        dmap_ref, all_wp_segs,
        f"07 — Pairing par épaisseur  |  {len(face_pairs)} paires",
        output_dir / "07_pairing_thickness.png",
        colors=colors_thick,
        bbox=bbox,
    )
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return all_wp_segs, face_pairs, unpaired, pair_indices


# ---------------------------------------------------------------------------
# Étapes 8 & 9 — Snap + Close corners (avec marqueurs)
# ---------------------------------------------------------------------------


def _filter_segments_by_main_cluster(
    segments: list[DetectedSegment],
) -> list[DetectedSegment]:
    """Supprime les segments isolés hors du bâtiment principal.

    Calcule le centroïde de chaque segment, puis identifie le cluster dense
    (bâtiment principal) par percentile 10-90% sur X et Y. Les segments dont
    les deux extrémités sont hors de cette zone élargie sont supprimés.

    Args:
        segments: Segments après coins fermés.
        min_cluster_ratio: Marge d'extension au-delà du percentile (ratio).

    Returns:
        Segments filtrés.
    """
    if len(segments) < 4:
        return segments

    xs = np.array([s.x1 for s in segments] + [s.x2 for s in segments])
    ys = np.array([s.y1 for s in segments] + [s.y2 for s in segments])

    x_lo = float(np.percentile(xs, 10))
    x_hi = float(np.percentile(xs, 90))
    y_lo = float(np.percentile(ys, 10))
    y_hi = float(np.percentile(ys, 90))

    # Marge = 20% de l'étendue pour inclure les murs périphériques
    dx = (x_hi - x_lo) * 0.20
    dy = (y_hi - y_lo) * 0.20
    x_lo -= dx; x_hi += dx
    y_lo -= dy; y_hi += dy

    def _inside(x: float, y: float) -> bool:
        return x_lo <= x <= x_hi and y_lo <= y <= y_hi

    filtered = [
        s for s in segments
        if _inside(s.x1, s.y1) or _inside(s.x2, s.y2)
    ]
    n_removed = len(segments) - len(filtered)
    if n_removed:
        print(f"  Filtre spatial : {n_removed} segment(s) hors bâtiment supprimé(s)")
    return filtered


def step8_snap(
    segs: list[DetectedSegment],
    dmap_ref: DensityMapResult,
    output_dir: Path,
    snap_tolerance: float = 0.03,
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[list[DetectedSegment], list[tuple[float, float]]]:
    """Snap des extrémités proches.

    Returns:
        ``(snapped_segs, snap_points_metric)``
    """
    print("\n[Étape 8] Snap extrémités (tol=3 cm)...")
    t0 = time.monotonic()

    # Capturer les centroïdes créés par le snap
    from scan2plan.vectorization.light_topology import snap_endpoints

    before_coords = {(round(s.x1, 4), round(s.y1, 4)): None for s in segs}
    before_coords.update({(round(s.x2, 4), round(s.y2, 4)): None for s in segs})

    snapped = snap_endpoints(segs, tolerance=snap_tolerance)

    # Points qui ont bougé → marqueurs
    snap_pts: list[tuple[float, float]] = []
    for s_after in snapped:
        for pt in ((s_after.x1, s_after.y1), (s_after.x2, s_after.y2)):
            key = (round(pt[0], 4), round(pt[1], 4))
            if key not in before_coords:
                snap_pts.append(pt)

    # Dédupliquer les marqueurs proches
    snap_pts_dedup: list[tuple[float, float]] = []
    for pt in snap_pts:
        if not any(abs(pt[0] - p[0]) < 0.005 and abs(pt[1] - p[1]) < 0.005
                   for p in snap_pts_dedup):
            snap_pts_dedup.append(pt)

    print(f"  Segments avant/après : {len(segs)} / {len(snapped)}")
    print(f"  Points de snap       : {len(snap_pts_dedup)}")

    plot_segments_on_density(
        dmap_ref, snapped,
        f"08 — Snap ({snap_tolerance*100:.0f} cm)  |  {len(snap_pts_dedup)} points snappés",
        output_dir / "08_snap.png",
        colors="white",
        markers=snap_pts_dedup,
        marker_style="o",
        marker_color="yellow",
        bbox=bbox,
    )
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return snapped, snap_pts_dedup


def step9_corners(
    segs: list[DetectedSegment],
    dmap_ref: DensityMapResult,
    output_dir: Path,
    max_extension: float = 0.15,
    bbox: tuple[float, float, float, float] | None = None,
    face_pair_indices: list[tuple[int, int]] | None = None,
) -> tuple[list[DetectedSegment], list[tuple[float, float]]]:
    """Fermeture de coins.

    Returns:
        ``(closed_segs, corner_points_metric)``
    """
    print(f"\n[Étape 9] Fermeture de coins (max={int(max_extension*100)} cm)...")
    t0 = time.monotonic()

    before_set = {
        (round(s.x1, 4), round(s.y1, 4), round(s.x2, 4), round(s.y2, 4))
        for s in segs
    }
    closed = close_corners(segs, max_extension=max_extension)
    closed = snap_t_junctions(closed, max_extension=max_extension, face_pairs=face_pair_indices)

    # Nouveaux points d'extrémité → coins fermés
    corner_pts: list[tuple[float, float]] = []
    for s in closed:
        key = (round(s.x1, 4), round(s.y1, 4), round(s.x2, 4), round(s.y2, 4))
        if key not in before_set:
            for pt in ((s.x1, s.y1), (s.x2, s.y2)):
                corner_pts.append(pt)

    corner_pts_dedup: list[tuple[float, float]] = []
    for pt in corner_pts:
        if not any(abs(pt[0] - p[0]) < 0.01 and abs(pt[1] - p[1]) < 0.01
                   for p in corner_pts_dedup):
            corner_pts_dedup.append(pt)

    print(f"  Segments avant/après : {len(segs)} / {len(closed)}")
    print(f"  Coins fermés (L+T)   : {len(corner_pts_dedup)}")

    plot_segments_on_density(
        dmap_ref, closed,
        f"09 — Coins fermés  |  {len(corner_pts_dedup)} intersections créées",
        output_dir / "09_corners.png",
        colors="white",
        markers=corner_pts_dedup,
        marker_style="x",
        marker_color="red",
        bbox=bbox,
    )
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return closed, corner_pts_dedup


# ---------------------------------------------------------------------------
# Étape 9b — Détection des ouvertures
# ---------------------------------------------------------------------------

def step9b_openings(
    wall_segs: list[DetectedSegment],
    density_maps: dict[str, DensityMapResult],
    dmap_ref: DensityMapResult,
    output_dir: Path,
    cfg: ScanConfig,
    slices_xy: dict[str, np.ndarray] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[Opening]:
    """Détecte les ouvertures par profil de densité sur les points 2D bruts.

    Si ``slices_xy`` est fourni, utilise ``detect_openings_density`` (approche
    robuste sur points bruts). Sinon, fallback sur ``detect_all_openings``
    (approche legacy via DensityMapResult pixelisées).

    Args:
        wall_segs: Murs confirmés après topologie (étape 9).
        density_maps: Density maps des 3 slices (high, mid, low).
        dmap_ref: Density map de référence pour la visualisation.
        output_dir: Répertoire de sortie.
        cfg: Configuration du pipeline.
        slices_xy: Points 3D (N, 3+) par label de slice. Colonnes 0,1 = X,Y.
        bbox: Bounding box de zoom.

    Returns:
        Liste des ouvertures détectées.
    """
    print("\n[Etape 9b] Detection des ouvertures...")
    t0 = time.monotonic()

    cfg_op = cfg._data.get("openings", {})

    if slices_xy is not None and "high" in slices_xy:
        pts_h = slices_xy.get("high", np.empty((0, 2)))
        pts_m = slices_xy.get("mid", np.empty((0, 2)))
        pts_l = slices_xy.get("low", np.empty((0, 2)))
        openings = detect_openings_density(
            wall_segs,
            pts_h, pts_m, pts_l,
            corridor_width=float(cfg_op.get("corridor_width", 0.25)),
            bin_length=float(cfg_op.get("bin_length", 0.10)),
            density_threshold_ratio=float(cfg_op.get("density_threshold_ratio", 0.15)),
            min_opening_width=float(cfg_op.get("min_opening_width", 0.50)),
            max_opening_width=float(cfg_op.get("max_opening_width", 2.50)),
            min_gap_bins=int(cfg_op.get("min_gap_bins", 4)),
        )
        print("  (mode: points 2D bruts)")
    else:
        from scan2plan.detection.openings import detect_all_openings
        openings = detect_all_openings(wall_segs, density_maps, {}, cfg_op)
        print("  (mode: density map legacy)")
        slices_xy = {}

    n_doors = sum(1 for o in openings if o.type == "door")
    n_windows = sum(1 for o in openings if o.type == "window")
    print(f"  Portes detectees     : {n_doors}")
    print(f"  Fenetres detectees   : {n_windows}")
    print(f"  Total ouvertures     : {len(openings)}")

    for o in openings:
        print(f"    {o.type:8s}  largeur={o.width:.2f}m  "
              f"({o.x1:.2f},{o.y1:.2f}) -> ({o.x2:.2f},{o.y2:.2f})  conf={o.confidence:.2f}")

    _plot_openings_with_profiles(
        wall_segs, openings, dmap_ref, slices_xy,
        output_dir / "09b_openings.png", bbox,
    )
    print(f"  Temps : {time.monotonic()-t0:.1f} s")
    return openings


def _plot_openings_with_profiles(
    wall_segs: list[DetectedSegment],
    openings: list[Opening],
    dmap_ref: DensityMapResult,
    slices_xy: dict[str, np.ndarray],
    output_path: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> None:
    """Plan d'ouvertures (gauche) + profils de densité pour les murs avec ouvertures (droite)."""
    from scan2plan.detection.openings import _ensure_2d, _seg_local_frame

    has_profiles = bool(slices_xy)
    fig_w = 20 if has_profiles else 12
    fig = plt.figure(figsize=(fig_w, 12), facecolor=_FACECOLOR)

    # Axe plan (toujours présent)
    ax_plan_rect = [0.02, 0.02, 0.54, 0.96] if has_profiles else [0.02, 0.02, 0.96, 0.96]
    ax = fig.add_axes(ax_plan_rect)
    ax.set_facecolor(_FACECOLOR)
    _ax_background(ax, dmap_ref)
    _draw_segs(ax, wall_segs, dmap_ref, color="white", linewidth=1.5)

    n_doors = sum(1 for o in openings if o.type == "door")
    n_windows = sum(1 for o in openings if o.type == "window")
    door_patch = mpatches.Patch(color="red", label=f"Portes ({n_doors})")
    win_patch = mpatches.Patch(color="deepskyblue", label=f"Fenetres ({n_windows})")

    for op in openings:
        color = "red" if op.type == "door" else "deepskyblue"
        c1, r1 = metric_to_pixel(op.x1, op.y1, dmap_ref.x_min, dmap_ref.y_min,
                                  dmap_ref.resolution, dmap_ref.height)
        c2, r2 = metric_to_pixel(op.x2, op.y2, dmap_ref.x_min, dmap_ref.y_min,
                                  dmap_ref.resolution, dmap_ref.height)
        ax.plot([c1, c2], [r1, r2], color=color, linewidth=5, alpha=0.90, solid_capstyle="round")
        mx, my = (c1 + c2) / 2, (r1 + r2) / 2
        ax.annotate(
            f"{op.width * 100:.0f}cm",
            xy=(mx, my), fontsize=8, color=color,
            ha="center", va="bottom", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "black", "alpha": 0.7},
        )

    _apply_bbox_zoom(ax, dmap_ref, bbox)
    ax.legend(handles=[door_patch, win_patch], loc="upper right",
              facecolor="#222222", labelcolor="white", fontsize=10)
    ax.set_title(
        f"09b — Ouvertures  |  {n_doors} portes  {n_windows} fenetres",
        color="white", fontsize=13, pad=6,
    )

    # Profils de densité pour les murs avec ouvertures
    if has_profiles:
        pts_h = _ensure_2d(slices_xy.get("high", np.empty((0, 2))))
        pts_m = _ensure_2d(slices_xy.get("mid", np.empty((0, 2))))
        pts_l = _ensure_2d(slices_xy.get("low", np.empty((0, 2))))

        # Sélectionner les murs avec ouvertures (max 3)
        wall_idxs_with_openings: list[int] = []
        seen: set[int] = set()
        for op in openings:
            idx = op.wall_segment_idx
            if idx >= 0 and idx not in seen:
                seen.add(idx)
                wall_idxs_with_openings.append(idx)

        n_profiles = min(3, len(wall_idxs_with_openings))
        for k, seg_idx in enumerate(wall_idxs_with_openings[:n_profiles]):
            seg = wall_segs[seg_idx]
            origin, direction, normal_vec = _seg_local_frame(seg)
            n_bins = max(4, int(round(seg.length / 0.05)))

            ph = _compute_density_profile(pts_h, origin, direction, normal_vec, seg.length, n_bins, 0.25)
            pm = _compute_density_profile(pts_m, origin, direction, normal_vec, seg.length, n_bins, 0.25)
            pl = _compute_density_profile(pts_l, origin, direction, normal_vec, seg.length, n_bins, 0.25)

            x_axis = np.linspace(0.0, seg.length, n_bins)
            top = 0.96 - k * 0.32
            ax_p = fig.add_axes([0.58, top - 0.28, 0.40, 0.26])
            ax_p.set_facecolor("#111111")
            ax_p.plot(x_axis, ph, color="lime", linewidth=1.5, label="HIGH")
            ax_p.plot(x_axis, pm, color="yellow", linewidth=1.5, label="MID")
            ax_p.plot(x_axis, pl, color="orange", linewidth=1.5, label="LOW")

            # Seuil de densité
            mean_h = float(np.mean(ph)) if ph.max() > 0 else 1.0
            threshold = mean_h * 0.15
            ax_p.axhline(threshold, color="white", linewidth=0.8, linestyle="--", alpha=0.5)

            # Zones d'ouvertures sur ce mur
            for op in openings:
                if op.wall_segment_idx != seg_idx:
                    continue
                color = "red" if op.type == "door" else "deepskyblue"
                t_s = op.position_start
                t_e = op.position_end
                ax_p.axvspan(t_s, t_e, alpha=0.25, color=color)
                mid_t = (t_s + t_e) / 2
                y_top = ax_p.get_ylim()[1] if ax_p.get_ylim()[1] > 0 else max(ph.max(), pm.max(), pl.max(), 1)
                ax_p.text(mid_t, y_top * 0.85, f"{op.type}\n{op.width * 100:.0f}cm",
                          ha="center", fontsize=7, color=color)

            ax_p.set_title(f"Mur #{seg_idx}  ({seg.length:.1f}m)", fontsize=9, color="white", pad=2)
            ax_p.tick_params(colors="gray", labelsize=7)
            ax_p.spines[:].set_color("gray")
            ax_p.legend(fontsize=7, loc="upper right", facecolor="#222222",
                        labelcolor="white", framealpha=0.7)
            for label in ax_p.get_xticklabels() + ax_p.get_yticklabels():
                label.set_color("gray")

    _save_fig(fig, output_path)


def _plot_final_with_openings(
    final_segs: list[DetectedSegment],
    face_pairs: list[FacePair],
    openings: list[Opening],
    colors: list[str],
    dmap_ref: DensityMapResult,
    output_path: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> None:
    """Image finale : murs coupés par calque + annotation texte dans les gaps."""
    fig, ax = plt.subplots(figsize=(12, 12), facecolor=_FACECOLOR)
    _ax_background(ax, dmap_ref)
    # final_segs contient déjà les segments coupés — les gaps sont visibles
    _draw_segs(ax, final_segs, dmap_ref, color=colors, linewidth=_LINEWIDTH)

    # Annoter les ouvertures : texte dans le gap (pas de rectangle)
    for op in openings:
        color = "red" if op.type == "door" else "deepskyblue"
        # Centre du gap en coordonnées pixel
        cx_m = (op.x1 + op.x2) / 2
        cy_m = (op.y1 + op.y2) / 2
        cx_px, cy_px = metric_to_pixel(cx_m, cy_m, dmap_ref.x_min, dmap_ref.y_min,
                                       dmap_ref.resolution, dmap_ref.height)
        ax.annotate(
            f"{op.width * 100:.0f}cm",
            xy=(cx_px, cy_px),
            fontsize=7, color=color, ha="center", va="center", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "black", "alpha": 0.75},
        )

    _apply_bbox_zoom(ax, dmap_ref, bbox)

    n_doors = sum(1 for o in openings if o.type == "door")
    n_windows = sum(1 for o in openings if o.type == "window")
    n_porteurs = sum(1 for c in colors if c == "white")
    n_cloisons = sum(1 for c in colors if c == "#00FF88")
    n_simple = sum(1 for c in colors if c == "#00FFFF")
    legend_handles = [
        mpatches.Patch(color="white", label=f"MURS_PORTEURS ({n_porteurs})"),
        mpatches.Patch(color="#00FF88", label=f"CLOISONS ({n_cloisons})"),
        mpatches.Patch(color="#00FFFF", label=f"MURS_SIMPLE ({n_simple})"),
        mpatches.Patch(color="red", label=f"PORTES ({n_doors})"),
        mpatches.Patch(color="deepskyblue", label=f"FENETRES ({n_windows})"),
    ]
    ax.legend(handles=legend_handles, loc="upper right",
              facecolor="#222222", labelcolor="white", fontsize=9)
    ax.set_title(
        f"10 — Final  |  {len(final_segs)} seg (coupes)  {len(face_pairs)} paires  "
        f"{n_doors}P {n_windows}F",
        color="white", fontsize=13, pad=6,
    )
    _save_fig(fig, output_path)


# ---------------------------------------------------------------------------
# Étape 10 — Résultat final
# ---------------------------------------------------------------------------

def step10_final(
    segs_for_export: list[DetectedSegment],
    face_pairs: list[FacePair],
    hough_segs: list[DetectedSegment],
    openings: list[Opening],
    dmap_ref: DensityMapResult,
    output_dir: Path,
    output_dxf: Path,
    bbox: tuple[float, float, float, float] | None = None,
) -> None:
    """Export DXF et images finales.

    Args:
        segs_for_export: Segments coupés aux ouvertures (pour le DXF et les PNG).
        face_pairs: Paires de faces (pour les calques DXF).
        hough_segs: Segments Hough bruts (pour la comparaison).
        openings: Ouvertures détectées (portes et fenêtres).
        dmap_ref: Density map de référence.
        output_dir: Repertoire de sortie.
        output_dxf: Chemin du DXF de sortie.
    """
    print("\n[Etape 10] Export final...")
    t0 = time.monotonic()

    # Export DXF : segments coupés + annotations ouvertures
    # face_pairs est utilisé pour les calques MURS_PORTEURS/CLOISONS
    export_dxf_faces(segs_for_export, face_pairs, output_dxf, openings=openings)

    # Couleurs par calque DXF : matching par coordonnées (tolérance 10cm)
    # Les segments coupés ont des extrémités intermédiaires : on teste le midpoint
    # du segment coupé par rapport à la ligne de chaque face originale.
    _PARTITION_THRESHOLD = 0.12
    _PERP_TOL = 0.08   # distance perp max au support de la face (m)
    _LONG_TOL = 0.10   # dépassement longitudinal max au-delà des extrémités (m)

    def _point_to_line_dist(px: float, py: float,
                            ax: float, ay: float,
                            bx: float, by: float) -> tuple[float, float]:
        """(distance_perp, position_longitudinale_normalisée) du point P sur AB."""
        dx, dy = bx - ax, by - ay
        seg_len = float(np.hypot(dx, dy))
        if seg_len < 1e-9:
            return float(np.hypot(px - ax, py - ay)), 0.0
        ux, uy = dx / seg_len, dy / seg_len
        t = (px - ax) * ux + (py - ay) * uy
        foot_x = ax + t * ux
        foot_y = ay + t * uy
        perp = float(np.hypot(px - foot_x, py - foot_y))
        return perp, t / seg_len

    def _find_thickness(seg) -> float | None:
        """Cherche l'épaisseur de la paire dont ce segment est un morceau.

        Teste si le midpoint du segment coupé se trouve sur la ligne d'une face
        originale (distance perpendiculaire < _PERP_TOL et position longitudinale
        dans [-_LONG_TOL, 1+_LONG_TOL]).
        """
        mx = (seg.x1 + seg.x2) / 2
        my = (seg.y1 + seg.y2) / 2
        for fp in face_pairs:
            for face in (fp.face_a, fp.face_b):
                fl = float(np.hypot(face.x2 - face.x1, face.y2 - face.y1))
                if fl < 1e-9:
                    continue
                tol_long = _LONG_TOL / fl
                perp, t_norm = _point_to_line_dist(
                    mx, my, face.x1, face.y1, face.x2, face.y2
                )
                if perp < _PERP_TOL and -tol_long <= t_norm <= 1.0 + tol_long:
                    return fp.thickness
        return None

    colors_final = []
    # Seuils de longueur pour la classification des non-pairés
    _LONG_SEG_THRESHOLD = 1.0   # > 1m → mur porteur probable (1 seule face visible)
    _MEDIUM_SEG_THRESHOLD = 0.3 # 0.3-1m → cloison probable

    for seg in segs_for_export:
        t = _find_thickness(seg)
        if t is not None:
            # Segment pairé : blanc (porteur) ou vert (cloison) selon épaisseur
            if t > _PARTITION_THRESHOLD:
                colors_final.append("white")
            else:
                colors_final.append("#00FF88")
        else:
            # Segment non pairé : classé par longueur
            seg_len = float(np.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1))
            if seg_len >= _LONG_SEG_THRESHOLD:
                colors_final.append("white")       # grand mur → porteur présumé
            elif seg_len >= _MEDIUM_SEG_THRESHOLD:
                colors_final.append("#00FF88")     # segment moyen → cloison
            else:
                colors_final.append("#00FFFF")     # court → incertain

    # Image finale : murs coupés + texte dans les gaps
    _plot_final_with_openings(
        segs_for_export, face_pairs, openings, colors_final, dmap_ref,
        output_dir / "10_final.png", bbox,
    )

    plot_comparison(
        dmap_ref,
        hough_segs[:len([s for s in hough_segs if s.source_slice == "high"])
                   or len(hough_segs)],
        segs_for_export,
        f"Hough brut  ({len(hough_segs)} seg)",
        f"Final coupe  ({len(segs_for_export)} seg)",
        output_dir / "10_final_vs_hough.png",
        color_before="#00FF00",
        color_after="white",
        bbox=bbox,
    )
    n_doors = sum(1 for o in openings if o.type == "door")
    n_windows = sum(1 for o in openings if o.type == "window")
    print(f"  DXF exporte : {output_dxf.name}")
    print(f"  Ouvertures  : {n_doors} portes  {n_windows} fenetres")
    print(f"  Temps : {time.monotonic()-t0:.1f} s")


# ---------------------------------------------------------------------------
# Étape 11 — Récapitulatif
# ---------------------------------------------------------------------------

def step11_recap(
    output_dir: Path,
    stats: dict,
    all_images: list[Path],
    titles: list[str],
) -> None:
    """Génère 11_recap.png et recap.txt.

    Args:
        output_dir: Répertoire de sortie.
        stats: Dictionnaire des statistiques collectées.
        all_images: Chemins des images des étapes 0-10.
        titles: Titres courts pour la grille.
    """
    print("\n[Étape 11] Récapitulatif...")
    plot_recap_grid(all_images, titles, output_dir / "11_recap.png")
    _write_recap_txt(output_dir / "recap.txt", stats)


def _write_recap_txt(output_path: Path, stats: dict) -> None:
    """Écrit le fichier recap.txt."""
    sep = "=" * 62
    thin = "─" * 62
    lines = [
        sep,
        "SCAN2PLAN — Rapport de traitement",
        f"Fichier  : {stats.get('input_name', '?')}",
        f"Date     : {datetime.date.today().isoformat()}",
        sep,
        "",
        "PRÉTRAITEMENT",
        f"  Points bruts            : {stats.get('n_raw', 0):>12,}",
        f"  Après downsampling      : {stats.get('n_downsampled', 0):>12,}",
        f"  Après SOR               : {stats.get('n_sor', 0):>12,}",
        f"  Altitude sol            : {stats.get('z_floor', 0):>+10.3f} m",
        f"  Altitude plafond        : {stats.get('z_ceiling', 0):>+10.3f} m",
        f"  Hauteur sous plafond    : {stats.get('z_ceiling', 0) - stats.get('z_floor', 0):>10.2f} m",
        "",
        "SLICING",
    ]
    for label, n in stats.get("slice_counts", {}).items():
        h = stats.get("slice_heights", {}).get(label, 0.0)
        lines.append(f"  Slice {label:4s} ({h:.2f}m)         : {n:>12,} points")
    lines += [
        "",
        "PIPELINE SEGMENTS",
        f"  {'Étape':<28} {'Segments':>8}    {'Variation':>10}",
        f"  {thin}",
    ]

    seg_steps = stats.get("seg_steps", [])
    prev = None
    for name, n in seg_steps:
        if prev is None:
            variation = "—"
        else:
            diff = n - prev
            variation = f"{diff:+d}" if diff != 0 else "±0"
        lines.append(f"  {name:<28} {n:>8}    {variation:>10}")
        prev = n

    lines += [
        f"  {thin}",
        f"  {'FINAL':<28} {seg_steps[-1][1] if seg_steps else '?':>8}",
        "",
        "PAIRING",
        f"  Paires de faces         : {stats.get('n_pairs', 0):>6}",
    ]
    thicknesses = stats.get("thicknesses", [])
    if thicknesses:
        lines += [
            f"  Épaisseur min           : {min(thicknesses):>5.2f} m ({min(thicknesses)*100:.0f} cm)",
            f"  Épaisseur max           : {max(thicknesses):>5.2f} m ({max(thicknesses)*100:.0f} cm)",
            f"  Épaisseur moyenne       : {np.mean(thicknesses):>5.2f} m ({np.mean(thicknesses)*100:.0f} cm)",
        ]
    lines += [
        f"  Segments non pairés     : {stats.get('n_unpaired', 0):>6}",
        "",
        "OUVERTURES",
        f"  Portes détectées        : {stats.get('n_doors', 0):>6}",
        f"  Fenêtres détectées      : {stats.get('n_windows', 0):>6}",
        "",
        "CALQUES DXF",
        f"  MURS_PORTEURS           : {stats.get('n_porteurs', 0):>6} segments",
        f"  CLOISONS                : {stats.get('n_cloisons', 0):>6} segments",
        f"  MURS_SIMPLE             : {stats.get('n_simple', stats.get('n_unpaired', 0)):>6} segments",
        f"  PORTES                  : {stats.get('n_doors', 0):>6} ouvertures",
        f"  FENETRES                : {stats.get('n_windows', 0):>6} ouvertures",
        "",
        sep,
        f"Temps total : {stats.get('elapsed', 0):.1f} secondes",
        f"DXF exporté : {stats.get('dxf_name', '?')}",
        sep,
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"    -> {output_path.name}")


# ---------------------------------------------------------------------------
# Orchestrateur principal
# ---------------------------------------------------------------------------

def run_debug_pipeline(
    input_path: Path,
    output_dir: Path,
    floor_index: int = 0,
    floor_z_override: float | None = None,
    ceiling_z_override: float | None = None,
    max_raw_points: int | None = 8_000_000,
) -> None:
    """Execute le pipeline complet avec visualisation de chaque etape.

    Args:
        input_path: Chemin du fichier nuage de points (E57, LAS, LAZ, NPY).
        output_dir: Repertoire de sortie pour les PNG, le DXF et le recap.
        floor_index: Etage a traiter (0=RDC, 1=R+1, -1=dernier).
        floor_z_override: Override manuel du Z sol.
        ceiling_z_override: Override manuel du Z plafond.
    """
    t_total = time.monotonic()
    print("=" * 62)
    print("SCAN2PLAN — Pipeline de debug visuel")
    print(f"Fichier  : {input_path.name}")
    print(f"Sortie   : {output_dir}")
    print("=" * 62)

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = ScanConfig()
    stats: dict = {
        "input_name": input_path.name,
        "dxf_name": "plan.dxf",
        "seg_steps": [],
        "slice_counts": {},
        "slice_heights": {},
    }

    # ------------------------------------------------------------------
    # Etape 0 — Pretraitement
    # ------------------------------------------------------------------
    try:
        points, selected_floor, structure = step0_preprocessing(
            input_path, cfg, output_dir,
            floor_index=floor_index,
            floor_z_override=floor_z_override,
            ceiling_z_override=ceiling_z_override,
            max_raw_points=max_raw_points,
        )
        z_floor = selected_floor.floor_z
        z_ceiling = selected_floor.ceiling_z
        stats.update({
            "z_floor": z_floor,
            "z_ceiling": z_ceiling,
            "n_sor": len(points),
        })
        slice_heights = compute_slice_heights(selected_floor, cfg.slicing.heights)
        for label, z_abs in slice_heights.items():
            stats["slice_heights"][label] = z_abs
    except Exception as exc:
        print(f"  [ERREUR etape 0] {exc}")
        return

    # ------------------------------------------------------------------
    # Etape 1 — Slicing
    # ------------------------------------------------------------------
    try:
        slices_xy, density_maps, binary_maps = step1_slicing(
            points, selected_floor, cfg, output_dir
        )
        for label, pts in slices_xy.items():
            stats["slice_counts"][label] = len(pts)
        dmap_ref = (density_maps.get("mid") or density_maps.get("high")
                    or next(iter(density_maps.values())))
    except Exception as exc:
        print(f"  [ERREUR étape 1] {exc}")
        return

    # ------------------------------------------------------------------
    # Étape 2 — Hough brut
    # ------------------------------------------------------------------
    try:
        segs_by_slice, hough_all = step2_hough(density_maps, binary_maps, cfg, output_dir)
        stats["seg_steps"].append(("Hough brut", len(hough_all)))
        high_segs = segs_by_slice.get("high", hough_all)
    except Exception as exc:
        print(f"  [ERREUR étape 2] {exc}")
        return

    # Calculer la bbox utile depuis les segments Hough bruts et regénérer l'image zoomée
    bbox = compute_useful_bbox(hough_all)
    ref_label = "high" if "high" in density_maps else next(iter(density_maps))
    dmap_ref_hough = density_maps[ref_label]
    segs_ref_hough = segs_by_slice.get(ref_label, [])
    plot_segments_on_density(
        dmap_ref_hough, segs_ref_hough,
        f"02 — Hough brut  [{ref_label}]  |  {len(segs_ref_hough)} segments",
        output_dir / "02_hough_brut.png",
        colors="#00FF00",
        bbox=bbox,
    )

    # ------------------------------------------------------------------
    # Étape 3 — Multi-slice filter
    # ------------------------------------------------------------------
    try:
        wall_segs = step3_multifilter(segs_by_slice, density_maps, cfg, output_dir, bbox=bbox)
        stats["seg_steps"].append(("Multi-slice filter", len(wall_segs)))
    except Exception as exc:
        print(f"  [ERREUR étape 3] {exc}")
        wall_segs = hough_all

    # ------------------------------------------------------------------
    # Étape 4 — Micro-fusion
    # ------------------------------------------------------------------
    try:
        micro_fused = step4_microfusion(wall_segs, dmap_ref, cfg, output_dir, bbox=bbox)
        stats["seg_steps"].append(("Micro-fusion (5cm)", len(micro_fused)))
    except Exception as exc:
        print(f"  [ERREUR étape 4] {exc}")
        micro_fused = wall_segs

    # ------------------------------------------------------------------
    # Étape 5 — Cleanup
    # ------------------------------------------------------------------
    try:
        cleaned = step5_cleanup(micro_fused, dmap_ref, cfg, output_dir, bbox=bbox)
        stats["seg_steps"].append(("Nettoyage parasites", len(cleaned)))
    except Exception as exc:
        print(f"  [ERREUR étape 5] {exc}")
        cleaned = micro_fused

    # ------------------------------------------------------------------
    # Étape 6 — Régularisation
    # ------------------------------------------------------------------
    try:
        regularized, dominant_angles = step6_regularization(
            cleaned, dmap_ref, cfg, output_dir, bbox=bbox
        )
        stats["seg_steps"].append(("Régularisation", len(regularized)))
    except Exception as exc:
        print(f"  [ERREUR étape 6] {exc}")
        regularized = cleaned
        dominant_angles = []

    # ------------------------------------------------------------------
    # Étape 6b — Macro-fusion post-régularisation
    # ------------------------------------------------------------------
    try:
        macro_fused = step6b_macrofusion(regularized, dmap_ref, cfg, output_dir, bbox=bbox)
        stats["seg_steps"].append(("Macro-fusion", len(macro_fused)))
    except Exception as exc:
        print(f"  [ERREUR etape 6b] {exc}")
        import traceback; traceback.print_exc()
        macro_fused = regularized

    # ------------------------------------------------------------------
    # Étape 7 — Face pairing
    # ------------------------------------------------------------------
    try:
        pairing_segs, face_pairs, unpaired_segs, pair_indices = step7_pairing(
            macro_fused, dmap_ref, cfg, output_dir, bbox=bbox
        )
        stats["seg_steps"].append(("Face pairing", len(pairing_segs)))
        thicknesses = [fp.thickness for fp in face_pairs]
        stats.update({
            "n_pairs": len(face_pairs),
            "thicknesses": thicknesses,
            "n_unpaired": len(unpaired_segs),
            "n_porteurs": sum(1 for t in thicknesses if t > 0.12) * 2,
            "n_cloisons": sum(1 for t in thicknesses if t <= 0.12) * 2,
        })
    except Exception as exc:
        print(f"  [ERREUR étape 7] {exc}")
        face_pairs = []
        pair_indices = []
        pairing_segs = [
            Segment(x1=s.x1, y1=s.y1, x2=s.x2, y2=s.y2,
                    label="wall", confidence=s.confidence, source_slice=s.source_slice)
            for s in regularized
        ]
        unpaired_segs = pairing_segs

    # ------------------------------------------------------------------
    # Étapes 8 & 9 — Snap + Corners (sur les segments pairés)
    # ------------------------------------------------------------------
    try:
        # pair_indices est exact : construit dans step7_pairing sur all_wp_segs
        snapped, snap_pts = step8_snap(pairing_segs, dmap_ref, output_dir, bbox=bbox)
        stats["seg_steps"].append((f"Snap ({len(snap_pts)} pts)", len(snapped)))
        closed, corner_pts = step9_corners(
            snapped, dmap_ref, output_dir, bbox=bbox, face_pair_indices=pair_indices,
        )
        stats["seg_steps"].append((f"Corners ({len(corner_pts)} coins)", len(closed)))
        final_segs = closed
    except Exception as exc:
        print(f"  [ERREUR étapes 8-9] {exc}")
        final_segs = macro_fused

    # ------------------------------------------------------------------
    # Filtre spatial : supprimer les segments hors bâtiment principal
    # ------------------------------------------------------------------
    final_segs = _filter_segments_by_main_cluster(final_segs)

    # ------------------------------------------------------------------
    # Étape 9b — Détection des ouvertures
    # ------------------------------------------------------------------
    # Pour la détection d'ouvertures :
    #   - Segments pairés : analyse standard (portes + fenêtres)
    #   - Segments non-pairés longs (≥ 2m) : analyse aussi mais avec critères plus
    #     stricts (fenêtres seulement, min_opening_width plus grande) car un seul côté
    #     visible = les gaps peuvent être des artefacts Hough entre fragments
    _OP_TOL = 0.15
    _UNPAIRED_MIN_LEN = 2.0   # longueur min pour analyser un segment non-pairé
    if face_pairs:
        pair_centres = np.array([
            [(fp.face_a.x1 + fp.face_a.x2) / 2, (fp.face_a.y1 + fp.face_a.y2) / 2]
            for fp in face_pairs
        ] + [
            [(fp.face_b.x1 + fp.face_b.x2) / 2, (fp.face_b.y1 + fp.face_b.y2) / 2]
            for fp in face_pairs
        ], dtype=np.float64)
        seg_centres = np.array([
            [(s.x1 + s.x2) / 2, (s.y1 + s.y2) / 2] for s in final_segs
        ], dtype=np.float64)
        # Pour chaque segment : distance min à tous les centroïdes de faces pairées
        dists = np.min(
            np.hypot(
                seg_centres[:, 0:1] - pair_centres[:, 0],
                seg_centres[:, 1:2] - pair_centres[:, 1],
            ),
            axis=1,
        )
        paired_segs = [s for s, d in zip(final_segs, dists) if d < _OP_TOL]
        # Ajouter les non-pairés longs (murs extérieurs avec fenêtres potentielles)
        unpaired_long = [
            s for s, d in zip(final_segs, dists)
            if d >= _OP_TOL and float(np.hypot(s.x2 - s.x1, s.y2 - s.y1)) >= _UNPAIRED_MIN_LEN
        ]
        segs_for_openings = paired_segs + unpaired_long
        if not segs_for_openings:
            segs_for_openings = final_segs  # fallback si pairing vide
        print(f"\n  Segments pour ouvertures : {len(segs_for_openings)}/{len(final_segs)}"
              f" ({len(paired_segs)} pairés + {len(unpaired_long)} non-pairés longs)")
    else:
        segs_for_openings = final_segs

    openings: list[Opening] = []
    try:
        openings = step9b_openings(
            segs_for_openings, density_maps, dmap_ref, output_dir, cfg,
            slices_xy=slices_xy, bbox=bbox,
        )
        n_doors = sum(1 for o in openings if o.type == "door")
        n_windows = sum(1 for o in openings if o.type == "window")
        stats.update({"n_doors": n_doors, "n_windows": n_windows})
    except Exception as exc:
        print(f"  [ERREUR etape 9b] {exc}")

    # ------------------------------------------------------------------
    # Étape 9c — Découpe des murs aux ouvertures
    # ------------------------------------------------------------------
    # Les wall_segment_idx dans openings pointent dans segs_for_openings.
    # On coupe segs_for_openings, puis on réintègre les segments non pairés.
    segs_for_export = final_segs
    try:
        from scan2plan.detection.openings import cut_walls_at_openings, create_jamb_segments
        if openings:
            print("\n[Etape 9c] Decoupe des murs aux ouvertures...")
            cut_paired = cut_walls_at_openings(
                segs_for_openings, openings, face_pairs, min_piece_length=0.05
            )
            # Segments non pairés (hors segs_for_openings) : on les garde intacts
            paired_ids = {id(s) for s in segs_for_openings}
            unpaired_in_final = [s for s in final_segs if id(s) not in paired_ids]
            segs_for_export = cut_paired + unpaired_in_final
            n_cut = len(segs_for_export) - len(final_segs)
            print(f"  Segments avant : {len(final_segs)}")
            print(f"  Segments apres : {len(segs_for_export)}  (+{n_cut} morceaux)")

            jamb_segs = create_jamb_segments(openings, segs_for_openings, face_pairs)
            print(f"  Jambages crees : {len(jamb_segs)}")
            segs_for_export = segs_for_export + jamb_segs
    except Exception as exc:
        print(f"  [ERREUR etape 9c] {exc}")
        import traceback; traceback.print_exc()

    # ------------------------------------------------------------------
    # Étape 10 — Export final
    # ------------------------------------------------------------------
    output_dxf = output_dir / "plan.dxf"
    try:
        step10_final(segs_for_export, face_pairs, high_segs, openings, dmap_ref,
                     output_dir, output_dxf, bbox=bbox)
    except Exception as exc:
        print(f"  [ERREUR étape 10] {exc}")

    # ------------------------------------------------------------------
    # Étape 11 — Récapitulatif
    # ------------------------------------------------------------------
    # Recalculer les stats DXF avec la classification réelle (longueur pour non-pairés)
    import math as _math
    _LONG_T = 1.0
    _MED_T = 0.3
    _THICK_T = 0.12
    _n_porteurs = 0
    _n_cloisons = 0
    _n_simple = 0
    # Fonctions identiques à _find_thickness mais sans closure
    _pair_lines = [(fp.face_a, fp.face_b, fp.thickness) for fp in face_pairs]
    for _seg in segs_for_export:
        _mx = (_seg.x1 + _seg.x2) / 2
        _my = (_seg.y1 + _seg.y2) / 2
        _t_found = None
        for _fa, _fb, _ft in _pair_lines:
            for _face in (_fa, _fb):
                _fl = _math.hypot(_face.x2 - _face.x1, _face.y2 - _face.y1)
                if _fl < 1e-9:
                    continue
                _dx, _dy = _face.x2 - _face.x1, _face.y2 - _face.y1
                _ux, _uy = _dx / _fl, _dy / _fl
                _tt = (_mx - _face.x1) * _ux + (_my - _face.y1) * _uy
                _fx = _face.x1 + _tt * _ux
                _fy = _face.y1 + _tt * _uy
                _perp = _math.hypot(_mx - _fx, _my - _fy)
                if _perp < 0.08 and -0.1 / _fl <= _tt / _fl <= 1.0 + 0.1 / _fl:
                    _t_found = _ft
                    break
            if _t_found is not None:
                break
        if _t_found is not None:
            if _t_found > _THICK_T:
                _n_porteurs += 1
            else:
                _n_cloisons += 1
        else:
            _sl = _math.hypot(_seg.x2 - _seg.x1, _seg.y2 - _seg.y1)
            if _sl >= _LONG_T:
                _n_porteurs += 1
            elif _sl >= _MED_T:
                _n_cloisons += 1
            else:
                _n_simple += 1
    stats.update({"n_porteurs": _n_porteurs, "n_cloisons": _n_cloisons,
                  "n_simple": _n_simple, "n_unpaired": _n_simple})

    stats["elapsed"] = time.monotonic() - t_total

    _recap_images = [
        output_dir / "00_nuage_stats.png",
        output_dir / "02_hough_brut.png",
        output_dir / "03_multi_slice.png",
        output_dir / "04_micro_fusion.png",
        output_dir / "05_cleanup.png",
        output_dir / "06_regularization.png",
        output_dir / "06b_macrofusion.png",
        output_dir / "07_pairing.png",
        output_dir / "08_snap.png",
        output_dir / "09b_openings.png",
        output_dir / "10_final.png",
    ]
    _recap_titles = [
        "00 Nuage Z",
        "02 Hough brut",
        "03 Multi-slice",
        "04 Micro-fusion",
        "05 Cleanup",
        "06 Régularisation",
        "07 Pairing",
        "08 Snap",
        "09b Ouvertures",
        "10 Final",
    ]
    step11_recap(output_dir, stats, _recap_images, _recap_titles)

    # ------------------------------------------------------------------
    # Bilan console
    # ------------------------------------------------------------------
    print("\n" + "=" * 62)
    print("TERMINÉ")
    print(f"  Résultats dans   : {output_dir}")
    print(f"  DXF              : {output_dxf.name}")
    print(f"  Segments final   : {len(final_segs)} -> {len(segs_for_export)} (apres decoupe)")
    print(f"  Paires de faces  : {len(face_pairs)}")
    if stats.get("seg_steps"):
        n_hough = stats["seg_steps"][0][1]
        retention = len(final_segs) / n_hough * 100 if n_hough else 0
        print(f"  Retention        : {len(final_segs)}/{n_hough}  ({retention:.0f}%)")
    print(f"  Temps total      : {stats['elapsed']:.1f} s")
    print("=" * 62)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="SCAN2PLAN — Pipeline de debug visuel etape par etape."
    )
    parser.add_argument("input", type=Path, help="Fichier nuage de points (E57, LAS, LAZ, NPY)")
    parser.add_argument("output_dir", nargs="?", type=Path, default=None,
                        help="Repertoire de sortie (defaut : <input_dir>/debug_<stem>)")
    parser.add_argument("--floor", type=int, default=0,
                        help="Etage a traiter (0=RDC, 1=R+1, -1=dernier). Defaut: 0")
    parser.add_argument("--floor-z", type=float, default=None,
                        help="Override Z du sol (metres)")
    parser.add_argument("--ceiling-z", type=float, default=None,
                        help="Override Z du plafond (metres)")
    parser.add_argument("--max-raw-points", type=int, default=8_000_000,
                        help="Limite de points lus pour le debug (0 = lire tout). Defaut: 8000000")
    args = parser.parse_args()

    input_file = args.input
    if not input_file.exists():
        print(f"Erreur : fichier introuvable : {input_file}")
        sys.exit(1)

    if args.output_dir is not None:
        out_dir = args.output_dir
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("data") / f"debug_{ts}"

    run_debug_pipeline(
        input_file, out_dir,
        floor_index=args.floor,
        floor_z_override=args.floor_z,
        ceiling_z_override=args.ceiling_z,
        max_raw_points=None if args.max_raw_points == 0 else args.max_raw_points,
    )
