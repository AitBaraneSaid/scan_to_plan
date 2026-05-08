"""Audit profond de la continuité des murs — analyse tous les gaps du plan final.

Compare Hough brut vs final pour chaque segment discontinu et identifie
la cause exacte (micro-fusion raté, topologie manquante, gap trop large, etc.)

Usage:
    .venv\\Scripts\\python.exe scripts/audit_continuity.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from scan2plan.config import ScanConfig
from scan2plan.detection.line_detection import DetectedSegment, detect_lines_hough
from scan2plan.detection.morphology import binarize_density_map, morphological_cleanup
from scan2plan.detection.multi_slice_filter import classify_segments, match_segments_across_slices
from scan2plan.detection.segment_fusion import fuse_collinear_segments
from scan2plan.preprocessing.floor_ceiling import compute_slice_heights, filter_vertical_range
from scan2plan.slicing.density_map import create_density_map
from scan2plan.slicing.slicer import extract_multi_slices_absolute
from scan2plan.utils.geometry import (
    angle_between_segments,
    perpendicular_distance_segment_to_segment,
    segments_overlap_or_gap,
)
from scan2plan.vectorization.angular_regularization import detect_dominant_orientations, snap_angles

FLOOR_Z  = -0.745
CEILING_Z = 2.355
NPY_PATH = _REPO_ROOT / "data" / "T92123_31_points_preprocessed.npy"
OUT_DIR  = _REPO_ROOT / "data" / "debug_e57"
cfg = ScanConfig(_REPO_ROOT / "config" / "default_params.yaml")

# ---------------------------------------------------------------------------
# Build pipeline up to post-snap
# ---------------------------------------------------------------------------
print("Chargement...")
pts_all = np.load(NPY_PATH)
pts = filter_vertical_range(pts_all, FLOOR_Z, CEILING_Z)

floor_obj = type("F", (), {"floor_z": FLOOR_Z, "ceiling_z": CEILING_Z, "height": CEILING_Z - FLOOR_Z})()
heights = compute_slice_heights(floor_obj)

slices = extract_multi_slices_absolute(pts, heights, thickness=cfg.slicing.thickness)

dmaps, binaries = {}, {}
for lbl, sp in slices.items():
    dm = create_density_map(sp, resolution=cfg.density_map.resolution)
    dmaps[lbl] = dm
    b = binarize_density_map(dm.image)
    binaries[lbl] = morphological_cleanup(b, cfg.morphology.kernel_size,
                                          cfg.morphology.close_iterations,
                                          cfg.morphology.open_iterations)

segs_by_slice = {}
for lbl in binaries:
    h = cfg.hough
    segs_by_slice[lbl] = detect_lines_hough(
        binaries[lbl], dmaps[lbl],
        rho=h.rho, theta_deg=h.theta_deg, threshold=h.threshold,
        min_line_length=h.min_line_length, max_line_gap=h.max_line_gap,
        source_slice=lbl,
    )

hough_all = [s for segs in segs_by_slice.values() for s in segs]
wall_segs = classify_segments(match_segments_across_slices(segs_by_slice))

sf = cfg.segment_fusion
micro_fused = fuse_collinear_segments(wall_segs, sf.angle_tolerance_deg, sf.perpendicular_dist, max_gap=0.05)
final_segs = micro_fused   # post snap/corners non rejoué ici — on travaille sur micro_fused

print(f"Hough brut : {len(hough_all)}  Wall segs : {len(wall_segs)}  Micro-fused : {len(micro_fused)}")

dmap_ref = dmaps["high"]

# ---------------------------------------------------------------------------
# Identifier les ENDPOINTS non connectes dans micro_fused
# Pour chaque extremite d'un segment, chercher si un autre segment
# est proche (< tol). Si non -> endpoint libre = gap potentiel.
# ---------------------------------------------------------------------------
SNAP_TOL = 0.08   # 8 cm — au-dela c'est un vrai gap

def endpoints(s):
    return [(s.x1, s.y1), (s.x2, s.y2)]

def dist2(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2)**0.5

# Collecte tous les endpoints
all_eps = []
for i, s in enumerate(micro_fused):
    for ep in endpoints(s):
        all_eps.append((ep, i))

# Pour chaque endpoint, chercher le voisin le plus proche sur un autre segment
gaps = []   # (dist, seg_idx, ep_xy, nearest_seg_idx, nearest_ep_xy)
for (ep, i) in all_eps:
    best_d = 1e9
    best_j = -1
    best_ep2 = None
    for (ep2, j) in all_eps:
        if j == i:
            continue
        d = dist2(ep, ep2)
        if d < best_d:
            best_d = d
            best_j = j
            best_ep2 = ep2
    if best_d > SNAP_TOL:
        gaps.append((best_d, i, ep, best_j, best_ep2))

# Deduplique (chaque gap compte une fois)
seen = set()
unique_gaps = []
for (d, i, ep, j, ep2) in sorted(gaps):
    key = (min(i,j), max(i,j))
    if key not in seen:
        seen.add(key)
        unique_gaps.append((d, i, ep, j, ep2))

print(f"\n=== {len(unique_gaps)} endpoints non connectes (gap > {SNAP_TOL*100:.0f}cm) ===")

# Classifier chaque gap
categories = {"hough_gap": [], "fusion_fail": [], "topology_gap": [], "true_opening": []}

for (d, i, ep, j, ep2) in unique_gaps:
    s = micro_fused[i]
    # Verifier si dans Hough brut il y a un segment proche qui prolonge s
    # -> chercher segment Hough colineaire avec s qui touche ep
    found_in_hough = False
    for h in hough_all:
        ang = float(np.degrees(angle_between_segments(s.as_tuple(), h.as_tuple())))
        if ang > 5.0:
            continue
        perp = perpendicular_distance_segment_to_segment(s.as_tuple(), h.as_tuple())
        if perp > 0.05:
            continue
        # Est-ce que h est du cote de ep et non encore couvert par s ?
        # Checker si h deborde au-dela de ep
        dx = s.x2 - s.x1; dy = s.y2 - s.y1
        ln = (dx**2+dy**2)**0.5
        if ln < 1e-9:
            continue
        ux, uy = dx/ln, dy/ln
        proj_ep = ep[0]*ux + ep[1]*uy
        proj_h1 = h.x1*ux + h.y1*uy
        proj_h2 = h.x2*ux + h.y2*uy
        seg_min = min(s.x1*ux+s.y1*uy, s.x2*ux+s.y2*uy)
        seg_max = max(s.x1*ux+s.y1*uy, s.x2*ux+s.y2*uy)
        h_min = min(proj_h1, proj_h2)
        h_max = max(proj_h1, proj_h2)
        # Si h depasse l'endpoint de s -> Hough avait l'info mais fusion a rate
        if h_max > proj_ep + 0.05 or h_min < proj_ep - 0.05:
            if abs(h_min - seg_max) < 0.30 or abs(h_max - seg_min) < 0.30:
                found_in_hough = True
                break

    label = "fusion_fail" if found_in_hough else "topology_gap"
    categories[label].append((d, i, ep, j, ep2))

print(f"\n  fusion_fail  (Hough avait l'info, fusion a rate)  : {len(categories['fusion_fail'])}")
print(f"  topology_gap (info absente de Hough, gap reel)     : {len(categories['topology_gap'])}")

# Afficher les details
print("\n--- FUSION FAILS (a corriger avec meilleure fusion) ---")
for (d, i, ep, j, ep2) in sorted(categories["fusion_fail"], key=lambda x: -x[0])[:15]:
    s = micro_fused[i]
    print(f"  seg[{i}] len={s.length*100:.0f}cm  ep=({ep[0]:.2f},{ep[1]:.2f})  gap={d*100:.1f}cm")

print("\n--- TOPOLOGY GAPS (pas dans Hough -> occlusion ou parametre) ---")
for (d, i, ep, j, ep2) in sorted(categories["topology_gap"], key=lambda x: -x[0])[:15]:
    s = micro_fused[i]
    print(f"  seg[{i}] len={s.length*100:.0f}cm  ep=({ep[0]:.2f},{ep[1]:.2f})  gap={d*100:.1f}cm  nearest_seg[{j}]")

# ---------------------------------------------------------------------------
# Tester l'effet de plusieurs configurations de fusion
# ---------------------------------------------------------------------------
print("\n\n=== TEST CONFIGURATIONS DE FUSION ===")

configs = [
    ("Config actuelle",        sf.angle_tolerance_deg, sf.perpendicular_dist, 0.05),
    ("gap=20cm",               sf.angle_tolerance_deg, sf.perpendicular_dist, 0.20),
    ("gap=40cm",               sf.angle_tolerance_deg, sf.perpendicular_dist, 0.40),
    ("perp=3cm gap=20cm",      sf.angle_tolerance_deg, 0.030, 0.20),
    ("perp=3cm gap=40cm",      sf.angle_tolerance_deg, 0.030, 0.40),
    ("angle=5 perp=3cm gap=40cm", 5.0, 0.030, 0.40),
]

for name, ang, perp, gap in configs:
    fused = fuse_collinear_segments(wall_segs, ang, perp, max_gap=gap)
    # Compter les endpoints non connectes
    all_ep2 = []
    for i, s in enumerate(fused):
        for ep in endpoints(s):
            all_ep2.append((ep, i))
    n_gaps = 0
    seen2 = set()
    for (ep, i) in all_ep2:
        best_d = min((dist2(ep, ep2) for (ep2, j) in all_ep2 if j != i), default=999)
        if best_d > SNAP_TOL and i not in seen2:
            seen2.add(i)
            n_gaps += 1
    print(f"  {name:35s}: {len(wall_segs):3d} -> {len(fused):3d} segs  endpoints_libres={n_gaps}")

# ---------------------------------------------------------------------------
# Test multi-slices supplementaires (5 hauteurs)
# ---------------------------------------------------------------------------
print("\n\n=== TEST MULTI-SLICES (5 hauteurs vs 3) ===")

# 5 heights: ajouter 1.5m et 0.8m
heights_5 = {
    "h240": FLOOR_Z + 2.40,  # tres haut, au-dessus mobilier
    "h175": FLOOR_Z + 1.75,  # haute actuelle
    "h130": FLOOR_Z + 1.30,  # nouvelle
    "h050": FLOOR_Z + 0.50,  # mid actuelle
    "h020": FLOOR_Z + 0.20,  # basse actuelle
}

slices_5 = extract_multi_slices_absolute(pts, heights_5, thickness=cfg.slicing.thickness)
dmaps_5, binaries_5 = {}, {}
for lbl, sp in slices_5.items():
    if len(sp) < 10:
        continue
    dm = create_density_map(sp, resolution=cfg.density_map.resolution)
    dmaps_5[lbl] = dm
    b = binarize_density_map(dm.image)
    binaries_5[lbl] = morphological_cleanup(b, cfg.morphology.kernel_size,
                                             cfg.morphology.close_iterations,
                                             cfg.morphology.open_iterations)

segs_5 = {}
for lbl in binaries_5:
    h = cfg.hough
    segs_5[lbl] = detect_lines_hough(
        binaries_5[lbl], dmaps_5[lbl],
        rho=h.rho, theta_deg=h.theta_deg, threshold=h.threshold,
        min_line_length=h.min_line_length, max_line_gap=h.max_line_gap,
        source_slice=lbl,
    )
    print(f"  Hough {lbl}: {len(segs_5[lbl])} segments")

# Pour evaluer la continuite multi-slice:
# Prendre l'union des segments de toutes les slices hautes (>1.0m)
# = ce que verrait un Hough sur une slice tres epaisse
high_segs_5 = []
for lbl in ["h240", "h175", "h130"]:
    if lbl in segs_5:
        high_segs_5.extend(segs_5[lbl])

print(f"\n  Segments hautes slices (union h240+h175+h130): {len(high_segs_5)}")
fused_5 = fuse_collinear_segments(high_segs_5, sf.angle_tolerance_deg, sf.perpendicular_dist, max_gap=0.05)
print(f"  Apres micro-fusion: {len(fused_5)}")

# Endpoints libres
all_ep5 = [(ep, i) for i, s in enumerate(fused_5) for ep in endpoints(s)]
n_free_5 = sum(
    1 for (ep, i) in all_ep5
    if min((dist2(ep, ep2) for (ep2, j) in all_ep5 if j != i), default=999) > SNAP_TOL
)
print(f"  Endpoints libres (gaps > {SNAP_TOL*100:.0f}cm): {n_free_5}")

# Comparer avec config actuelle
all_ep3 = [(ep, i) for i, s in enumerate(micro_fused) for ep in endpoints(s)]
n_free_3 = sum(
    1 for (ep, i) in all_ep3
    if min((dist2(ep, ep2) for (ep2, j) in all_ep3 if j != i), default=999) > SNAP_TOL
)
print(f"  Config actuelle (3 slices) endpoints libres:    {n_free_3}")

# ---------------------------------------------------------------------------
# Visualisation comparative : final actuel vs zones de gap
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(22, 12))
fig.suptitle("Audit continuité — Gaps identifiés dans micro_fused", fontsize=13)

# Background
img = np.log1p(dmap_ref.image.astype(float))
if img.max() > 0:
    img = img / img.max()
extent = (dmap_ref.x_min,
          dmap_ref.x_min + dmap_ref.width  * dmap_ref.resolution,
          dmap_ref.y_min + dmap_ref.height * dmap_ref.resolution,
          dmap_ref.y_min)

for ax in axes:
    ax.imshow(img, cmap="hot", origin="upper", extent=extent, aspect="equal")
    ax.set_facecolor("black")

# Axe 1 : segments micro_fused + gaps marques
ax = axes[0]
ax.set_title(f"micro_fused ({len(micro_fused)} segs)\nRouge=fusion_fail  Orange=topology_gap", fontsize=9)
for s in micro_fused:
    ax.plot([s.x1, s.x2], [s.y1, s.y2], color="white", lw=1.2, alpha=0.7)

for (d, i, ep, j, ep2) in categories["fusion_fail"]:
    ax.plot(*ep, "o", color="red", markersize=6, zorder=5)
    if ep2:
        ax.annotate("", xy=ep2, xytext=ep,
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.5))

for (d, i, ep, j, ep2) in categories["topology_gap"]:
    ax.plot(*ep, "o", color="orange", markersize=5, zorder=5)
    if ep2:
        ax.annotate("", xy=ep2, xytext=ep,
                    arrowprops=dict(arrowstyle="->", color="orange", lw=1.0, linestyle="dashed"))

ax.set_xlim(7, 16); ax.set_ylim(15, 4)

# Axe 2 : Hough brut haute slice + zones de gap
ax = axes[1]
ax.set_title(f"Hough brut high ({len(segs_by_slice.get('high',[]))} segs)\nBleu=segs Hough  Pointilles=gaps finaux", fontsize=9)
for s in segs_by_slice.get("high", []):
    ax.plot([s.x1, s.x2], [s.y1, s.y2], color="cyan", lw=1.0, alpha=0.6)

# Marquer les gaps (lignes entre ep et nearest)
for (d, i, ep, j, ep2) in unique_gaps:
    if ep2:
        color = "red" if (d, i, ep, j, ep2) in [(x[0],x[1],x[2],x[3],x[4]) for x in categories["fusion_fail"]] else "orange"
        ax.plot([ep[0], ep2[0]], [ep[1], ep2[1]], "--", color=color, lw=1.5, alpha=0.8)
        ax.plot(*ep, "s", color=color, markersize=4)

ax.set_xlim(7, 16); ax.set_ylim(15, 4)

plt.tight_layout()
out = OUT_DIR / "audit_continuity.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nImage: {out}")
plt.close()

# ---------------------------------------------------------------------------
# Visualisation 5-slices vs 3-slices
# ---------------------------------------------------------------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(22, 12))
fig2.suptitle("3 slices vs 5 slices — comparaison continuite", fontsize=13)

for ax, segs, title, col in [
    (axes2[0], micro_fused, f"3 slices — micro_fused ({len(micro_fused)} segs)", "cyan"),
    (axes2[1], fused_5,     f"5 slices — union hautes fused ({len(fused_5)} segs)", "lime"),
]:
    ax.imshow(img, cmap="hot", origin="upper", extent=extent, aspect="equal")
    ax.set_facecolor("black")
    for s in segs:
        ax.plot([s.x1, s.x2], [s.y1, s.y2], color=col, lw=1.5)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(7, 16); ax.set_ylim(15, 4)

plt.tight_layout()
out2 = OUT_DIR / "audit_5slices.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
print(f"Image: {out2}")
plt.close()

print("\nDone.")
