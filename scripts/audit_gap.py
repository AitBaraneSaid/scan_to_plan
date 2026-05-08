"""Audit précis de la discontinuité du mur horizontal dans la zone entourée.

Charge le .npy prétraité, rejoue la micro-fusion, et pour les segments
de la zone d'intérêt imprime les distances perpendiculaires et les gaps
pour comprendre POURQUOI ils ne se fusionnent pas.

Usage:
    python scripts/audit_gap.py
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from scan2plan.config import ScanConfig
from scan2plan.detection.line_detection import DetectedSegment, detect_lines_hough
from scan2plan.detection.morphology import binarize_density_map, morphological_cleanup
from scan2plan.detection.multi_slice_filter import (
    classify_segments,
    match_segments_across_slices,
)
from scan2plan.detection.segment_fusion import fuse_collinear_segments
from scan2plan.preprocessing.floor_ceiling import (
    compute_slice_heights,
    filter_vertical_range,
)
from scan2plan.slicing.density_map import create_density_map
from scan2plan.slicing.slicer import extract_multi_slices_absolute
from scan2plan.utils.geometry import (
    angle_between_segments,
    perpendicular_distance_segment_to_segment,
    segments_overlap_or_gap,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FLOOR_Z = -0.745
CEILING_Z = 2.355
NPY_PATH = _REPO_ROOT / "data" / "T92123_31_points_preprocessed.npy"
OUT_DIR = _REPO_ROOT / "data" / "debug_e57"

# Zone d'intérêt : le mur horizontal encerclé en vert (coord métriques approx)
# D'après l'image, c'est dans la zone médiane gauche du plan
# On cible la région autour de Y - 8.5-9.5, X - 9-12 (à affiner après premier run)
ROI_X = (8.5, 13.5)
ROI_Y = (7.5, 10.5)

cfg = ScanConfig(_REPO_ROOT / "config" / "default_params.yaml")

# ---------------------------------------------------------------------------
# Étape 0 — Charger et slicer
# ---------------------------------------------------------------------------
print("Chargement NPY...")
points = np.load(NPY_PATH)
print(f"  {len(points):,} points")

points_filtered = filter_vertical_range(points, FLOOR_Z, CEILING_Z)

selected_floor = type("F", (), {
    "floor_z": FLOOR_Z,
    "ceiling_z": CEILING_Z,
    "height": CEILING_Z - FLOOR_Z,
})()
slice_heights = compute_slice_heights(selected_floor)
print(f"  Slice heights: {slice_heights}")

slices = extract_multi_slices_absolute(
    points_filtered,
    slice_heights,
    thickness=cfg.slicing.thickness,
)
print(f"  Slices: { {k: len(v) for k,v in slices.items()} }")

# ---------------------------------------------------------------------------
# Étape 1 — Density maps + binarisation
# ---------------------------------------------------------------------------
cfg_dm = cfg.density_map
resolution = cfg_dm.resolution

density_maps = {}
binary_maps = {}
for label, pts in slices.items():
    if len(pts) < 10:
        continue
    dmap = create_density_map(pts, resolution=resolution)
    density_maps[label] = dmap
    binarized = binarize_density_map(dmap.image)
    binary_maps[label] = morphological_cleanup(
        binarized,
        kernel_size=cfg.morphology.kernel_size,
        close_iterations=cfg.morphology.close_iterations,
        open_iterations=cfg.morphology.open_iterations,
    )

# ---------------------------------------------------------------------------
# Étape 2 — Hough
# ---------------------------------------------------------------------------
cfg_h = cfg.hough
segs_by_slice: dict[str, list[DetectedSegment]] = {}
for label, binary in binary_maps.items():
    dmap = density_maps[label]
    segs = detect_lines_hough(
        binary, dmap,
        rho=cfg_h.rho, theta_deg=cfg_h.theta_deg,
        threshold=cfg_h.threshold,
        min_line_length=cfg_h.min_line_length,
        max_line_gap=cfg_h.max_line_gap,
        source_slice=label,
    )
    segs_by_slice[label] = segs
    print(f"  Hough {label}: {len(segs)} segments")

# ---------------------------------------------------------------------------
# Étape 3 — Multi-slice
# ---------------------------------------------------------------------------
matches = match_segments_across_slices(segs_by_slice)
wall_segs = classify_segments(matches)
print(f"\nMurs confirmés: {len(wall_segs)}")

# ---------------------------------------------------------------------------
# Étape 4 — Identifier les segments dans la ROI AVANT micro-fusion
# ---------------------------------------------------------------------------
def in_roi(s: DetectedSegment) -> bool:
    cx = (s.x1 + s.x2) / 2
    cy = (s.y1 + s.y2) / 2
    return ROI_X[0] <= cx <= ROI_X[1] and ROI_Y[0] <= cy <= ROI_Y[1]

roi_segs = [s for s in wall_segs if in_roi(s)]
print(f"\n=== Segments dans la ROI avant micro-fusion ({len(roi_segs)}) ===")
for i, s in enumerate(roi_segs):
    angle_deg = float(np.degrees(np.arctan2(s.y2 - s.y1, s.x2 - s.x1)))
    print(f"  [{i}] ({s.x1:.3f},{s.y1:.3f})->({s.x2:.3f},{s.y2:.3f})  len={s.length*100:.1f}cm  angle={angle_deg:.1f}°  slice={s.source_slice}")

# ---------------------------------------------------------------------------
# Étape 5 — Matrice distance perp + gap pour tous les pairs ROI
# ---------------------------------------------------------------------------
print(f"\n=== Matrice fusibilité (ROI) ===")
print(f"  Paramètres config: perp_dist={cfg.segment_fusion.perpendicular_dist*100:.1f}cm  "
      f"angle_tol={cfg.segment_fusion.angle_tolerance_deg}°  max_gap=5cm (micro-fusion)")

# Segments quasi-horizontaux dans une bande Y plus large pour trouver le mur principal
def is_horizontal(s: DetectedSegment, tol_deg: float = 10.0) -> bool:
    angle = float(np.degrees(np.arctan2(abs(s.y2 - s.y1), abs(s.x2 - s.x1))))
    return angle < tol_deg  # angle par rapport à horizontal

# Chercher le grand segment horizontal de référence dans la zone
horiz_roi = [s for s in wall_segs if in_roi(s) and is_horizontal(s, tol_deg=15.0)]
# Élargir la ROI Y pour inclure le mur principal s'il est légèrement hors ROI
extended_roi_segs = [s for s in wall_segs
                     if ROI_X[0] <= (s.x1+s.x2)/2 <= ROI_X[1]
                     and ROI_Y[0]-1.0 <= (s.y1+s.y2)/2 <= ROI_Y[1]+1.0
                     and is_horizontal(s, tol_deg=15.0)]

print(f"\n=== Tous les segments quasi-horizontaux dans la zone élargie ({len(extended_roi_segs)}) ===")
for i, s in enumerate(extended_roi_segs):
    angle_deg = float(np.degrees(np.arctan2(s.y2 - s.y1, s.x2 - s.x1)))
    print(f"  [{i}] ({s.x1:.3f},{s.y1:.3f})->({s.x2:.3f},{s.y2:.3f})  "
          f"len={s.length*100:.1f}cm  angle={angle_deg:.2f}°  slice={s.source_slice}")

print(f"\n=== Distances entre ces segments ===")
for i in range(len(extended_roi_segs)):
    for j in range(i+1, len(extended_roi_segs)):
        s1 = extended_roi_segs[i]
        s2 = extended_roi_segs[j]
        ang = float(np.degrees(angle_between_segments(s1.as_tuple(), s2.as_tuple())))
        perp = perpendicular_distance_segment_to_segment(s1.as_tuple(), s2.as_tuple())
        gap = segments_overlap_or_gap(s1.as_tuple(), s2.as_tuple())
        fusible_micro = ang < 3.0 and perp < 0.015 and gap <= 0.05
        fusible_lax   = ang < 3.0 and perp < 0.03  and gap <= 0.30
        status = ""
        if fusible_micro:
            status = "OK FUSIBLE (micro)"
        elif fusible_lax:
            status = "- FUSIBLE (post-reg)"
        else:
            reasons = []
            if ang >= 3.0:
                reasons.append(f"angle {ang:.2f}°≥3°")
            if perp >= 0.015:
                reasons.append(f"perp {perp*100:.1f}cm≥1.5cm")
            if gap > 0.05:
                reasons.append(f"gap {gap*100:.1f}cm>5cm")
            status = "X NON FUSIBLE — " + ", ".join(reasons)

        print(f"  [{i}]↔[{j}]: angle={ang:.2f}°  perp={perp*100:.1f}cm  gap={gap*100:.1f}cm  -> {status}")

# ---------------------------------------------------------------------------
# Étape 6 — Micro-fusion et résultat
# ---------------------------------------------------------------------------
micro_fused = fuse_collinear_segments(
    wall_segs,
    cfg.segment_fusion.angle_tolerance_deg,
    cfg.segment_fusion.perpendicular_dist,
    max_gap=0.05,
)
print(f"\nAprès micro-fusion: {len(wall_segs)} -> {len(micro_fused)} segments")

roi_after = [s for s in micro_fused if in_roi(s)]
print(f"Segments dans ROI après micro-fusion: {len(roi_after)}")
for i, s in enumerate(roi_after):
    angle_deg = float(np.degrees(np.arctan2(s.y2 - s.y1, s.x2 - s.x1)))
    print(f"  [{i}] ({s.x1:.3f},{s.y1:.3f})->({s.x2:.3f},{s.y2:.3f})  len={s.length*100:.1f}cm  angle={angle_deg:.2f}°")

# ---------------------------------------------------------------------------
# Étape 7 — Test post-régularisation fusion
# ---------------------------------------------------------------------------
from scan2plan.vectorization.angular_regularization import detect_dominant_orientations, snap_angles

dominant = detect_dominant_orientations(micro_fused)
snapped = snap_angles(micro_fused, dominant, cfg.regularization.snap_tolerance_deg)

post_reg_fused = fuse_collinear_segments(
    snapped,
    angle_tolerance_deg=2.0,
    perpendicular_dist=0.025,
    max_gap=0.30,
)
print(f"\nAprès fusion post-régularisation (perp=2.5cm, gap=30cm): "
      f"{len(snapped)} -> {len(post_reg_fused)} segments")

roi_post = [s for s in post_reg_fused if in_roi(s)]
print(f"Segments dans ROI après post-fusion: {len(roi_post)}")
for i, s in enumerate(roi_post):
    angle_deg = float(np.degrees(np.arctan2(s.y2 - s.y1, s.x2 - s.x1)))
    print(f"  [{i}] ({s.x1:.3f},{s.y1:.3f})->({s.x2:.3f},{s.y2:.3f})  len={s.length*100:.1f}cm  angle={angle_deg:.2f}°")

# ---------------------------------------------------------------------------
# Étape 8 — Image de comparaison avant/après sur la ROI
# ---------------------------------------------------------------------------
dmap_ref = density_maps.get("high", list(density_maps.values())[0])

fig, axes = plt.subplots(1, 3, figsize=(22, 8))
fig.suptitle("Audit continuité mur — Zone ROI", fontsize=14)

titles = ["Avant micro-fusion\n(wall_segs)",
          "Après micro-fusion\n(max_gap=5cm)",
          "Après post-reg fusion\n(perp=2.5cm, gap=30cm)"]
seg_lists = [wall_segs, micro_fused, post_reg_fused]
colors_main = ["yellow", "cyan", "lime"]

# Extent métrique pour le zoom
pad = 1.5
x0, x1 = ROI_X[0] - pad, ROI_X[1] + pad
y0, y1 = ROI_Y[0] - pad, ROI_Y[1] + pad

for ax, title, segs, col in zip(axes, titles, seg_lists, colors_main):
    # Background density
    img = np.log1p(dmap_ref.image.astype(float))
    if img.max() > 0:
        img = img / img.max()

    # Afficher en mètres directement
    extent = (dmap_ref.x_min, dmap_ref.x_min + dmap_ref.width * dmap_ref.resolution,
              dmap_ref.y_min + dmap_ref.height * dmap_ref.resolution, dmap_ref.y_min)
    ax.imshow(img, cmap="hot", origin="upper", extent=extent, aspect="equal")
    ax.set_facecolor("black")

    # Dessiner tous les segments de la ROI élargie
    for s in segs:
        cx = (s.x1 + s.x2) / 2
        cy = (s.y1 + s.y2) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            is_horiz = is_horizontal(s, tol_deg=15.0)
            c = col if is_horiz else "white"
            lw = 2.5 if is_horiz else 1.0
            ax.plot([s.x1, s.x2], [s.y1, s.y2], color=c, linewidth=lw)
            ax.plot([s.x1, s.x2], [s.y1, s.y2], "o", color=c, markersize=3)

    # ROI box
    from matplotlib.patches import Rectangle
    rect = Rectangle((ROI_X[0], ROI_Y[0]),
                      ROI_X[1]-ROI_X[0], ROI_Y[1]-ROI_Y[0],
                      linewidth=1.5, edgecolor="lime", facecolor="none", linestyle="--")
    ax.add_patch(rect)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)  # Y inversé (image origin upper)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    # Compte segments dans ROI
    n = sum(1 for s in segs if ROI_X[0] <= (s.x1+s.x2)/2 <= ROI_X[1]
            and ROI_Y[0] <= (s.y1+s.y2)/2 <= ROI_Y[1])
    ax.set_title(f"{title}\n({n} segs dans ROI)", fontsize=9)

plt.tight_layout()
out_path = OUT_DIR / "audit_gap.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nImage sauvegardée : {out_path}")
plt.close()
