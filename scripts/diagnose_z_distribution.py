#!/usr/bin/env python3
"""Diagnostic complet de la distribution Z d'un nuage de points RTC360.

Affiche TOUS les pics horizontaux, leurs empreintes, et propose une
interprétation de la structure du bâtiment.

Usage :
    python scripts/diagnose_z_distribution.py data/T92123_31.e57
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from scan2plan.io.readers import read_point_cloud


def diagnose_z(input_path: Path, output_dir: Path) -> None:
    """Diagnostic complet de la distribution Z d'un nuage de points.

    Args:
        input_path: Chemin vers le fichier nuage de points.
        output_dir: Répertoire de sortie pour les PNG et le rapport.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Chargement de {input_path.name}...")
    points = read_point_cloud(input_path)
    print(f"  Points charges : {len(points):,}")
    print(f"  Bounding box X : {points[:,0].min():.2f} -> {points[:,0].max():.2f}")
    print(f"  Bounding box Y : {points[:,1].min():.2f} -> {points[:,1].max():.2f}")
    print(f"  Bounding box Z : {points[:,2].min():.2f} -> {points[:,2].max():.2f}")

    z = points[:, 2]

    # --- Histogramme a differentes resolutions ---
    bin_size = 0.02
    bins = np.arange(z.min(), z.max() + bin_size, bin_size)
    hist, edges = np.histogram(z, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    # Lisser avec sigma=5 bins (= 10 cm)
    hist_smooth = gaussian_filter1d(hist.astype(float), sigma=5)

    # --- Tous les pics SANS FILTRAGE AGRESSIF ---
    peaks_all, _ = find_peaks(
        hist_smooth,
        prominence=hist_smooth.max() * 0.02,   # 2% du max — tres permissif
        distance=int(0.20 / bin_size),          # min 20 cm entre pics
    )
    peak_z_values = centers[peaks_all]
    peak_heights = hist_smooth[peaks_all]

    # --- Empreinte de chaque pic ---
    peak_info: list[dict] = []
    for z_pic, height in zip(peak_z_values, peak_heights):
        mask = np.abs(z - z_pic) < 0.05
        n_pts = int(mask.sum())
        if n_pts < 50:
            footprint = 0.0
            convex_area = 0.0
        else:
            pts_xy = points[mask, :2]
            dx = float(pts_xy[:, 0].max() - pts_xy[:, 0].min())
            dy = float(pts_xy[:, 1].max() - pts_xy[:, 1].min())
            footprint = dx * dy
            try:
                from scipy.spatial import ConvexHull
                sample_idx = np.random.choice(n_pts, min(n_pts, 5000), replace=False)
                hull = ConvexHull(pts_xy[sample_idx])
                convex_area = float(hull.volume)  # en 2D, volume = aire
            except Exception:
                convex_area = footprint

        peak_info.append({
            "z": float(z_pic),
            "height_hist": float(height),
            "n_points": n_pts,
            "bbox_area": footprint,
            "convex_area": convex_area,
        })

    peak_info.sort(key=lambda p: p["z"])

    # --- Console : tableau des pics ---
    print(f"\n{len(peak_info)} pics detectes (prominence >= 2%) :")
    print(f"\n{'Z (m)':>10} {'Pts':>12} {'BBox m2':>10} {'Hull m2':>10} {'Hist':>10}")
    print("-" * 57)
    for p in peak_info:
        sig = " <--" if p["convex_area"] > 30 else ""
        print(
            f"{p['z']:+10.3f} {p['n_points']:>12,} "
            f"{p['bbox_area']:>10.0f} {p['convex_area']:>10.0f} "
            f"{p['height_hist']:>10.0f}{sig}"
        )

    # --- Hypotheses ---
    print("\n=== HYPOTHESES D'INTERPRETATION ===")
    significant = [p for p in peak_info if p["convex_area"] > 30.0]

    if not significant:
        print("AVERTISSEMENT : aucun pic avec empreinte > 30 m2")
    else:
        print(f"\n{len(significant)} pics significatifs (empreinte > 30 m2) :")
        for p in significant:
            print(f"  Z={p['z']:+.3f}m  empreinte={p['convex_area']:.0f}m2")

        if len(significant) >= 2:
            sol_h1 = significant[0]
            plafond_h1 = significant[-1]
            h_h1 = plafond_h1["z"] - sol_h1["z"]
            valid = "OK" if 2.2 <= h_h1 <= 3.5 else "INVRAISEMBLABLE"
            print(f"\n  HYPOTHESE MONO-ETAGE :")
            print(f"    Sol     : Z={sol_h1['z']:.3f}m  ({sol_h1['convex_area']:.0f}m2)")
            print(f"    Plafond : Z={plafond_h1['z']:.3f}m  ({plafond_h1['convex_area']:.0f}m2)")
            print(f"    Hauteur : {h_h1:.2f}m  [{valid}]")

        if len(significant) >= 3:
            print(f"\n  HYPOTHESE MULTI-ETAGE (paires consecutives) :")
            for i in range(len(significant) - 1):
                z_lo = significant[i]["z"]
                z_hi = significant[i + 1]["z"]
                h = z_hi - z_lo
                ok = "OK" if 2.2 <= h <= 3.5 else "--"
                print(f"    [{ok}] Paire {i}: {z_lo:+.2f} -> {z_hi:+.2f}  (h={h:.2f}m)")

        print(f"\n  HYPOTHESE RTC360 (scanner sur trepied ~ 1.55 m) :")
        print(f"    Si Z=0 = centre scanner :")
        print(f"    - Sol attendu    : Z ~ -1.55 m (+/- 0.20 m)")
        print(f"    - Plafond attendu: Z ~ +1.10 m a +1.40 m (h=2.65 a 2.95 m)")
        if peak_info:
            sol_attendu = -1.55
            idx_proche = int(np.argmin([abs(p["z"] - sol_attendu) for p in peak_info]))
            p_cand = peak_info[idx_proche]
            verdict = "Candidat plausible" if p_cand["convex_area"] > 20 else "Empreinte trop faible"
            print(f"\n    Pic le plus proche du sol attendu :")
            print(f"      Z={p_cand['z']:.3f}m  empreinte={p_cand['convex_area']:.0f}m2  => {verdict}")

    # --- Densite par tranche 50 cm ---
    print("\n=== DENSITE PAR TRANCHE Z (50 cm) ===")
    print(f"\n{'Tranche Z (m)':>22} {'Pts':>14} {'%':>6}")
    print("-" * 45)
    z_step = 0.5
    for z_lo in np.arange(np.floor(z.min() * 2) / 2, z.max(), z_step):
        m = (z >= z_lo) & (z < z_lo + z_step)
        n = int(m.sum())
        pct = 100.0 * n / len(z)
        bar = "#" * int(pct / 2)
        print(f"  [{z_lo:+.2f} -> {z_lo + z_step:+.2f}]  {n:>12,}  {pct:>5.1f}%  {bar}")

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------

    # Figure 1 : histogramme complet avec tous les pics annotes
    fig1, ax1 = plt.subplots(figsize=(20, 8))
    ax1.bar(centers, hist, width=bin_size, color="royalblue", alpha=0.6,
            label="Histogramme brut")
    ax1.plot(centers, hist_smooth, color="cyan", linewidth=1.5,
             label="Lisse (sigma=5 bins = 10 cm)")

    for p in peak_info:
        sig = p["convex_area"] > 30
        color = "red" if sig else "gray"
        alpha = 1.0 if sig else 0.4
        ax1.axvline(p["z"], color=color, linewidth=1.5, alpha=alpha)
        ax1.annotate(
            f"Z={p['z']:+.2f}\n{p['convex_area']:.0f}m2",
            xy=(p["z"], p["height_hist"]),
            xytext=(0, 10), textcoords="offset points",
            fontsize=8, color=color, ha="center", alpha=alpha,
        )

    ax1.axvspan(-1.75, -1.35, alpha=0.10, color="green",
                label="Sol RDC attendu RTC360 trepied")
    ax1.axvspan(+1.00, +1.50, alpha=0.10, color="lime",
                label="Plafond RDC attendu")

    ax1.set_xlabel("Z (m)", fontsize=12)
    ax1.set_ylabel("Nombre de points", fontsize=12)
    ax1.set_title(
        f"Diagnostic distribution Z -- {input_path.name}\n"
        f"{len(peak_info)} pics detectes "
        f"({sum(1 for p in peak_info if p['convex_area'] > 30)} significatifs > 30 m2)",
        fontsize=14,
    )
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.2)
    out1 = output_dir / "diagnostic_z_full.png"
    fig1.savefig(str(out1), dpi=120, bbox_inches="tight")
    plt.close(fig1)
    print(f"\n-> {out1.name}")

    # Figure 2 : zoom sur 90% des points
    z_p5, z_p95 = float(np.percentile(z, 5)), float(np.percentile(z, 95))
    fig2, ax2 = plt.subplots(figsize=(20, 8))
    m_zoom = (centers >= z_p5) & (centers <= z_p95)
    ax2.bar(centers[m_zoom], hist[m_zoom], width=bin_size,
            color="royalblue", alpha=0.6)
    ax2.plot(centers[m_zoom], hist_smooth[m_zoom], color="cyan", linewidth=2)

    for p in peak_info:
        if z_p5 <= p["z"] <= z_p95:
            sig = p["convex_area"] > 30
            color = "red" if sig else "gray"
            alpha = 1.0 if sig else 0.4
            ax2.axvline(p["z"], color=color, linewidth=1.5, alpha=alpha)
            ax2.annotate(
                f"Z={p['z']:+.2f}\n{p['convex_area']:.0f}m2",
                xy=(p["z"], p["height_hist"]),
                xytext=(0, 10), textcoords="offset points",
                fontsize=9, color=color, ha="center", alpha=alpha,
            )

    ax2.set_xlabel("Z (m)")
    ax2.set_ylabel("Nombre de points")
    ax2.set_title(f"Zoom sur 90% des points : Z in [{z_p5:.2f}, {z_p95:.2f}]")
    ax2.grid(True, alpha=0.2)
    out2 = output_dir / "diagnostic_z_zoom.png"
    fig2.savefig(str(out2), dpi=120, bbox_inches="tight")
    plt.close(fig2)
    print(f"-> {out2.name}")

    # Figure 3 : coupe verticale X vs Z (la plus revelatrice)
    n_sample = min(500_000, len(points))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(points), n_sample, replace=False)
    pts_s = points[idx]

    fig3, ax3 = plt.subplots(figsize=(20, 12), facecolor="black")
    ax3.set_facecolor("black")
    ax3.scatter(pts_s[:, 0], pts_s[:, 2], s=0.05, c="cyan", alpha=0.2, linewidths=0)

    for p in peak_info:
        if p["convex_area"] > 30:
            ax3.axhline(p["z"], color="red", linewidth=1, alpha=0.8)
            ax3.text(
                float(pts_s[:, 0].max()), p["z"],
                f"  Z={p['z']:+.2f}m  ({p['convex_area']:.0f}m2)",
                color="red", fontsize=9, va="center",
            )

    ax3.set_xlabel("X (m)", color="white")
    ax3.set_ylabel("Z (m)", color="white")
    ax3.set_title(
        f"Coupe verticale du nuage (X vs Z) -- {n_sample:,} points",
        color="white", fontsize=13,
    )
    ax3.tick_params(colors="white")
    ax3.set_aspect("equal")
    ax3.grid(True, alpha=0.15, color="gray")
    out3 = output_dir / "diagnostic_z_coupe.png"
    fig3.savefig(str(out3), dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig3)
    print(f"-> {out3.name}")

    # Figure 4 : coupe Y vs Z (complementaire)
    fig4, ax4 = plt.subplots(figsize=(20, 12), facecolor="black")
    ax4.set_facecolor("black")
    ax4.scatter(pts_s[:, 1], pts_s[:, 2], s=0.05, c="orange", alpha=0.2, linewidths=0)

    for p in peak_info:
        if p["convex_area"] > 30:
            ax4.axhline(p["z"], color="red", linewidth=1, alpha=0.8)
            ax4.text(
                float(pts_s[:, 1].max()), p["z"],
                f"  Z={p['z']:+.2f}m  ({p['convex_area']:.0f}m2)",
                color="red", fontsize=9, va="center",
            )

    ax4.set_xlabel("Y (m)", color="white")
    ax4.set_ylabel("Z (m)", color="white")
    ax4.set_title(
        f"Coupe verticale du nuage (Y vs Z) -- {n_sample:,} points",
        color="white", fontsize=13,
    )
    ax4.tick_params(colors="white")
    ax4.set_aspect("equal")
    ax4.grid(True, alpha=0.15, color="gray")
    out4 = output_dir / "diagnostic_z_coupe_y.png"
    fig4.savefig(str(out4), dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig4)
    print(f"-> {out4.name}")

    # --- Rapport texte ---
    report_path = output_dir / "diagnostic_z_rapport.txt"
    lines = [
        f"DIAGNOSTIC Z -- {input_path.name}",
        "=" * 60,
        f"",
        f"Nombre de points : {len(points):,}",
        f"Bounding box Z   : [{z.min():.3f}, {z.max():.3f}] m",
        f"Pics detectes    : {len(peak_info)}",
        f"Pics significatifs (>30 m2) : {sum(1 for p in peak_info if p['convex_area'] > 30)}",
        f"",
        f"PICS DETAILLES :",
        f"{'Z (m)':>10} {'Pts':>12} {'BBox m2':>10} {'Hull m2':>10}",
        "-" * 47,
    ]
    for p in peak_info:
        sig = " <-- significatif" if p["convex_area"] > 30 else ""
        lines.append(
            f"{p['z']:+10.3f} {p['n_points']:>12,} "
            f"{p['bbox_area']:>10.0f} {p['convex_area']:>10.0f}{sig}"
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {report_path.name}")

    print("\n=== TERMINE ===")
    print(f"Resultats dans : {output_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python diagnose_z_distribution.py <fichier.e57|.las> [output_dir]")
        sys.exit(1)

    input_file = Path(sys.argv[1])
    if not input_file.exists():
        print(f"Erreur : fichier introuvable : {input_file}")
        sys.exit(1)

    out_dir = (
        Path(sys.argv[2]) if len(sys.argv) > 2
        else input_file.parent / f"diagnostic_{input_file.stem}"
    )
    diagnose_z(input_file, out_dir)
