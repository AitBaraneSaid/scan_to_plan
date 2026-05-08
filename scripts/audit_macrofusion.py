"""Diagnostic ciblé de la macro-fusion sur les zones fragmentées.

Ce script charge le résultat de régularisation depuis le cache .npy,
identifie les segments des zones problématiques (mur gauche isolé,
mur haut fragmenté), et teste la macro-fusion avec verbose=True pour
comprendre pourquoi ils ne fusionnent pas.

Usage:
    python scripts/audit_macrofusion.py data/debug_e57_2
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

from scan2plan.detection.line_detection import DetectedSegment
from scan2plan.detection.segment_fusion import (
    fuse_with_intersection_guard,
    fuse_collinear_segments,
    _are_fusible_detail,
    _intersection_blocks,
)
import numpy as np


def load_npy_segments(npy_path: Path) -> list[DetectedSegment]:
    """Charge des segments depuis un fichier .npy (format (N,5))."""
    arr = np.load(npy_path)
    segs = []
    for row in arr:
        segs.append(DetectedSegment(
            x1=float(row[0]), y1=float(row[1]),
            x2=float(row[2]), y2=float(row[3]),
            source_slice="high",
            confidence=float(row[4]) if len(row) > 4 else 1.0,
        ))
    return segs


def find_segments_in_zone(
    segments: list[DetectedSegment],
    x_min: float, x_max: float,
    y_min: float, y_max: float,
) -> list[tuple[int, DetectedSegment]]:
    """Retourne les (index, segment) dont au moins une extrémité est dans la zone."""
    result = []
    for i, s in enumerate(segments):
        if (x_min <= s.x1 <= x_max and y_min <= s.y1 <= y_max) or \
           (x_min <= s.x2 <= x_max and y_min <= s.y2 <= y_max):
            result.append((i, s))
    return result


def diagnose_pair(
    s1: DetectedSegment,
    s2: DetectedSegment,
    idx1: int,
    idx2: int,
    all_segs: list[DetectedSegment],
    angle_tol_deg: float = 3.0,
    perp_dist: float = 0.02,
    max_gap: float = 0.25,
) -> None:
    """Affiche pourquoi deux segments ne fusionnent pas."""
    import numpy as np
    from scan2plan.utils.geometry import (
        angle_between_segments,
        perpendicular_distance_segment_to_segment,
        segments_overlap_or_gap,
    )

    angle_tol_rad = float(np.deg2rad(angle_tol_deg))
    angle = angle_between_segments(s1.as_tuple(), s2.as_tuple())
    d = perpendicular_distance_segment_to_segment(s1.as_tuple(), s2.as_tuple())
    gap = segments_overlap_or_gap(s1.as_tuple(), s2.as_tuple())

    angle_ok = angle <= angle_tol_rad
    dist_ok = d <= perp_dist
    gap_ok = gap <= max_gap

    print(f"\n  Seg#{idx1} ({s1.x1:.2f},{s1.y1:.2f})-({s1.x2:.2f},{s1.y2:.2f}) L={s1.length:.2f}m")
    print(f"  Seg#{idx2} ({s2.x1:.2f},{s2.y1:.2f})-({s2.x2:.2f},{s2.y2:.2f}) L={s2.length:.2f}m")
    print(f"  angle={np.degrees(angle):.2f}° ({'OK' if angle_ok else 'FAIL > ' + str(angle_tol_deg) + '°'})")
    print(f"  perp_dist={d*100:.1f}cm ({'OK' if dist_ok else 'FAIL > ' + str(perp_dist*100) + 'cm'})")
    print(f"  gap={gap*100:.1f}cm ({'OK' if gap_ok else 'FAIL > ' + str(max_gap*100) + 'cm'})")

    if angle_ok and dist_ok and gap_ok:
        blocked = _intersection_blocks(s1, s2, all_segs, idx1, idx2)
        print(f"  intersection_blocks={blocked} {'<-- BLOQUÉ PAR GARDE' if blocked else ''}")
        if blocked:
            # Trouver quel segment bloque
            _debug_intersection_blocks(s1, s2, all_segs, idx1, idx2)
    else:
        print(f"  --> Non fusible (critères non satisfaits)")


def _debug_intersection_blocks(
    s1: DetectedSegment,
    s2: DetectedSegment,
    all_segs: list[DetectedSegment],
    idx1: int,
    idx2: int,
) -> None:
    """Affiche quel segment perpendiculaire bloque la fusion."""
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

    print(f"  gap_zone proj=[{gap_start:.2f}, {gap_end:.2f}]")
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
                    print(f"  BLOCKER Seg#{k} {ep_label}=({ex:.2f},{ey:.2f}) "
                          f"ang={ang:.0f}° proj={p_ep:.2f} dist_perp={dist_perp*100:.1f}cm")


def main() -> None:
    output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/debug_e57_2")

    # Chercher le cache de segments régularisés
    npy_candidates = list(output_dir.glob("regularized_segs*.npy"))
    if not npy_candidates:
        print(f"Pas de fichier .npy dans {output_dir}. Lance d'abord debug_pipeline.py avec --save-npy.")
        print("Lecture du fichier recap pour info...")
        recap = output_dir / "recap.txt"
        if recap.exists():
            print(recap.read_text())
        return

    npy_path = npy_candidates[0]
    print(f"Chargement: {npy_path}")
    segs = load_npy_segments(npy_path)
    print(f"Total segments après régularisation: {len(segs)}")

    # Afficher tous les segments avec leurs coordonnées pour identifier les zones
    print("\n=== TOUS LES SEGMENTS (après régularisation) ===")
    for i, s in enumerate(segs):
        print(f"  #{i:3d} ({s.x1:7.2f},{s.y1:7.2f})-({s.x2:7.2f},{s.y2:7.2f}) L={s.length:.2f}m")

    # Tester la macro-fusion sur tous
    print(f"\n=== MACRO-FUSION (angle=3°, perp=2cm, gap=25cm) ===")
    fused = fuse_with_intersection_guard(segs, angle_tolerance_deg=3.0, perpendicular_dist=0.02, max_gap=0.25)
    print(f"Résultat: {len(segs)} -> {len(fused)} segments")

    # Aussi tester sans garde d'intersection
    print(f"\n=== FUSION SANS GARDE (angle=3°, perp=2cm, gap=25cm) ===")
    fused_no_guard = fuse_collinear_segments(segs, angle_tolerance_deg=3.0, perpendicular_dist=0.02, max_gap=0.25, verbose=True)
    print(f"Résultat sans garde: {len(segs)} -> {len(fused_no_guard)} segments")

    # Tester avec gap plus large
    print(f"\n=== FUSION SANS GARDE (angle=5°, perp=3cm, gap=50cm) ===")
    fused_large = fuse_collinear_segments(segs, angle_tolerance_deg=5.0, perpendicular_dist=0.03, max_gap=0.50, verbose=True)
    print(f"Résultat large: {len(segs)} -> {len(fused_large)} segments")


if __name__ == "__main__":
    main()
