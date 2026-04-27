"""Tests unitaires pour preprocessing/floor_ceiling.py."""

from __future__ import annotations

import numpy as np
import pytest

from scan2plan.preprocessing.floor_ceiling import (
    NoFloorDetectedError,
    NoCeilingDetectedError,
    detect_floor,
    detect_ceiling,
    detect_floor_ceiling_robust,
    detect_all_levels,
    identify_floors,
    detect_building_structure,
    compute_slice_heights,
    FloorCeiling,
    HorizontalLevel,
    filter_vertical_range,
)


class TestDetectFloor:
    def test_detect_floor_on_synthetic(self, simple_room_points: np.ndarray) -> None:
        """Le sol du nuage synthétique est à Z≈0 — tolérance 2 cm."""
        z_floor, _ = detect_floor(simple_room_points)
        assert abs(z_floor) < 0.02, f"Sol attendu ≈0.0 m, obtenu {z_floor:.4f} m"

    def test_returns_boolean_mask(self, simple_room_points: np.ndarray) -> None:
        """Le masque doit être un array booléen de longueur N."""
        _, mask = detect_floor(simple_room_points)
        assert mask.dtype == bool
        assert mask.shape == (len(simple_room_points),)

    def test_mask_selects_floor_points(self, simple_room_points: np.ndarray) -> None:
        """Les points sélectionnés par le masque doivent être proches du sol."""
        z_floor, mask = detect_floor(simple_room_points)  # les deux utilisés
        floor_pts_z = simple_room_points[mask, 2]
        # Tous les inliers doivent être dans ±distance_threshold du plan sol
        assert np.all(np.abs(floor_pts_z - z_floor) < 0.05)

    def test_no_floor_raises(self) -> None:
        """Un nuage sur un plan vertical ne doit pas lever de sol horizontal."""
        rng = np.random.default_rng(42)
        # Points sur le plan X=0 (normal = [1,0,0] — vertical, pas horizontal)
        # Peu d'inliers attendus dans un plan horizontal avec seuil très strict
        vertical_wall = rng.uniform(-1, 1, (300, 3))
        vertical_wall[:, 0] = rng.uniform(-0.001, 0.001, 300)  # X ≈ 0, pas de plan horizontal
        with pytest.raises(NoFloorDetectedError):
            detect_floor(
                vertical_wall,
                distance_threshold=0.001,
                num_iterations=200,
                normal_tolerance_deg=1.0,  # tolérance ultra-stricte : seul un plan quasi-parfait qualifie
            )

    def test_default_parameters_work(self, simple_room_points: np.ndarray) -> None:
        """Tous les paramètres ont des valeurs par défaut utilisables directement."""
        z_floor, _ = detect_floor(simple_room_points)
        assert isinstance(z_floor, float)


class TestDetectCeiling:
    # floor_z fixé à 0.0 (sol synthétique connu) pour isoler detect_ceiling
    # et éviter la propagation d'erreur si detect_floor détecte le plafond en premier.
    _FLOOR_Z = 0.0
    _MIN_HEIGHT = 2.0

    def test_detect_ceiling_on_synthetic(self, simple_room_points: np.ndarray) -> None:
        """Le plafond du nuage synthétique est à Z≈2.5 m — tolérance 2 cm."""
        z_ceiling, _ = detect_ceiling(
            simple_room_points, floor_z=self._FLOOR_Z, min_height=self._MIN_HEIGHT
        )
        assert abs(z_ceiling - 2.5) < 0.02, (
            f"Plafond attendu ≈2.5 m, obtenu {z_ceiling:.4f} m"
        )

    def test_returns_boolean_mask(self, simple_room_points: np.ndarray) -> None:
        """Le masque retourné doit correspondre au nuage original complet."""
        _, mask = detect_ceiling(
            simple_room_points, floor_z=self._FLOOR_Z, min_height=self._MIN_HEIGHT
        )
        assert mask.dtype == bool
        assert mask.shape == (len(simple_room_points),)

    def test_ceiling_above_floor(self, simple_room_points: np.ndarray) -> None:
        """Le plafond doit être plus haut que le sol."""
        z_ceiling, _ = detect_ceiling(
            simple_room_points, floor_z=self._FLOOR_Z, min_height=self._MIN_HEIGHT
        )
        assert z_ceiling > self._FLOOR_Z

    def test_no_ceiling_raises_when_no_high_points(self) -> None:
        """Si aucun point n'est au-dessus de floor_z + min_height, lever NoCeilingDetectedError."""
        pts = np.zeros((50, 3), dtype=np.float64)  # tous à Z=0
        with pytest.raises(NoCeilingDetectedError):
            detect_ceiling(pts, floor_z=0.0, min_height=2.0)


class TestDetectFloorCeilingRobust:
    """Tests pour detect_floor_ceiling_robust — algorithme empreinte XY pour RTC360."""

    @staticmethod
    def _make_apartment(
        z_floor: float = -1.55,
        z_ceiling: float = 1.15,
        floor_extent: float = 8.0,
        n_floor: int = 2000,
        n_ceiling: int = 2000,
        n_walls: int = 3000,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Nuage synthétique RTC360 : sol à z_floor, plafond à z_ceiling."""
        if rng is None:
            rng = np.random.default_rng(42)
        # Sol — grande empreinte (σ=2 cm : réaliste pour une dalle béton scannée)
        floor_pts = np.column_stack([
            rng.uniform(0, floor_extent, n_floor),
            rng.uniform(0, floor_extent * 0.75, n_floor),
            rng.normal(z_floor, 0.02, n_floor),
        ])
        # Plafond — grande empreinte
        ceil_pts = np.column_stack([
            rng.uniform(0, floor_extent, n_ceiling),
            rng.uniform(0, floor_extent * 0.75, n_ceiling),
            rng.normal(z_ceiling, 0.02, n_ceiling),
        ])
        # Murs — points intermédiaires
        wall_z = rng.uniform(z_floor, z_ceiling, n_walls)
        wall_pts = np.column_stack([
            rng.uniform(0, floor_extent, n_walls),
            rng.uniform(0, floor_extent * 0.75, n_walls),
            wall_z,
        ])
        return np.vstack([floor_pts, ceil_pts, wall_pts])

    def test_standard_apartment(self) -> None:
        """Sol à -1.55 m, plafond à +1.15 m → hauteur 2.70 m détectée."""
        pts = self._make_apartment(z_floor=-1.55, z_ceiling=1.15)
        z_floor, z_ceiling, info = detect_floor_ceiling_robust(pts)
        assert abs(z_floor - (-1.55)) < 0.05, f"Sol attendu -1.55, obtenu {z_floor:.3f}"
        assert abs(z_ceiling - 1.15) < 0.05, f"Plafond attendu +1.15, obtenu {z_ceiling:.3f}"
        assert abs(info["height"] - 2.70) < 0.10
        assert "all_peaks" in info
        assert info["floor_footprint"] > 0.0
        assert info["ceiling_footprint"] > 0.0

    def test_with_table(self) -> None:
        """Table à Z=-0.75 (empreinte 0.5 m²) ne doit pas être pris pour le sol."""
        rng = np.random.default_rng(0)
        pts = self._make_apartment(z_floor=-1.55, z_ceiling=1.15, rng=rng)
        # Table : 50 cm × 100 cm, 300 points, à 80 cm au-dessus du sol
        table_pts = np.column_stack([
            rng.uniform(2.0, 2.5, 300),
            rng.uniform(2.0, 3.0, 300),
            rng.normal(-0.75, 0.005, 300),
        ])
        pts = np.vstack([pts, table_pts])
        z_floor, _, _ = detect_floor_ceiling_robust(pts)
        assert abs(z_floor - (-1.55)) < 0.10, (
            f"Sol attendu -1.55, obtenu {z_floor:.3f} — table confondue avec le sol"
        )

    def test_with_staircase(self) -> None:
        """Palier à Z=-0.55 (empreinte 3 m²) ne doit pas être pris pour le sol."""
        rng = np.random.default_rng(1)
        pts = self._make_apartment(z_floor=-1.55, z_ceiling=1.15, rng=rng)
        # Palier : 1.5 m × 2.0 m, 600 points
        stair_pts = np.column_stack([
            rng.uniform(3.0, 4.5, 600),
            rng.uniform(1.0, 3.0, 600),
            rng.normal(-0.55, 0.005, 600),
        ])
        pts = np.vstack([pts, stair_pts])
        z_floor, _, _ = detect_floor_ceiling_robust(pts)
        assert abs(z_floor - (-1.55)) < 0.10, (
            f"Sol attendu -1.55, obtenu {z_floor:.3f} — palier confondu avec le sol"
        )

    def test_scanner_height(self) -> None:
        """La hauteur du scanner doit être ~1.55 m au-dessus du sol (trépied standard)."""
        pts = self._make_apartment(z_floor=-1.55, z_ceiling=1.15)
        _, _, info = detect_floor_ceiling_robust(pts)
        scanner_h = info["scanner_height"]
        assert 1.0 <= scanner_h <= 2.0, (
            f"Hauteur scanner hors plage attendue [1.0, 2.0] : {scanner_h:.2f} m"
        )
        assert abs(scanner_h - 1.55) < 0.15

    def test_multi_floor(self) -> None:
        """Deux niveaux (RDC + étage) : détecte le bon sol/plafond du RDC."""
        rng = np.random.default_rng(7)
        pts_rdc = self._make_apartment(z_floor=-1.55, z_ceiling=1.15, rng=rng)
        # Dalle d'étage à +1.35 (20 cm au-dessus du plafond RDC)
        etage_floor_pts = np.column_stack([
            rng.uniform(0, 8.0, 1000),
            rng.uniform(0, 6.0, 1000),
            rng.normal(1.35, 0.005, 1000),
        ])
        pts = np.vstack([pts_rdc, etage_floor_pts])
        z_floor, z_ceiling, _ = detect_floor_ceiling_robust(pts)
        # La paire RDC (sol=-1.55, plafond=+1.15, h=2.70m) a la meilleure empreinte combinée
        assert abs(z_floor - (-1.55)) < 0.10, f"Sol RDC attendu -1.55, obtenu {z_floor:.3f}"
        assert abs(z_ceiling - 1.15) < 0.10, f"Plafond RDC attendu +1.15, obtenu {z_ceiling:.3f}"


class TestFilterVerticalRange:
    def test_removes_points_outside_range(self) -> None:
        """Les points hors de [z_min - margin, z_max + margin] doivent être supprimés."""
        pts = np.array([
            [0.0, 0.0, -0.5],   # trop bas (hors margin=0.05)
            [0.0, 0.0,  1.0],   # dans la plage
            [0.0, 0.0,  3.0],   # trop haut (hors margin=0.05)
        ], dtype=np.float64)
        result = filter_vertical_range(pts, z_min=0.0, z_max=2.5, margin=0.05)
        assert len(result) == 1
        assert result[0, 2] == pytest.approx(1.0)

    def test_margin_includes_boundary_points(self) -> None:
        """Les points dans la marge doivent être conservés."""
        pts = np.array([
            [0.0, 0.0, -0.03],   # dans la marge basse (margin=0.05)
            [0.0, 0.0,  2.53],   # dans la marge haute
        ], dtype=np.float64)
        result = filter_vertical_range(pts, z_min=0.0, z_max=2.5, margin=0.05)
        assert len(result) == 2

    def test_all_points_in_full_range(self, simple_room_points: np.ndarray) -> None:
        """Avec des bornes englobant tout le nuage, aucun point ne doit être perdu."""
        z_min = simple_room_points[:, 2].min()
        z_max = simple_room_points[:, 2].max()
        result = filter_vertical_range(simple_room_points, z_min=z_min, z_max=z_max, margin=0.1)
        assert len(result) == len(simple_room_points)

    def test_shape_preserved(self, simple_room_points: np.ndarray) -> None:
        """Le résultat doit toujours avoir 3 colonnes."""
        result = filter_vertical_range(simple_room_points, z_min=0.0, z_max=2.5)
        assert result.ndim == 2
        assert result.shape[1] == 3


class TestBuildingStructureT92123:
    """Tests calques sur les donnees reelles de T92123_31.e57.

    On simule les 7 pics observes avec leurs point_counts reels.
    Les positions Z et les nombres de points sont ceux du scan reel.
    """

    @staticmethod
    def _make_t92123_points(rng: np.random.Generator | None = None) -> np.ndarray:
        """Simule le nuage T92123 avec les 7 pics observes.

        Pics reel (diagnostic) :
          Z=-1.158  3.5M pts   (sous-sol / marche basse)
          Z=-0.738 13.0M pts   SOL RDC (pic le plus dense en Z negatif)
          Z=+0.762  2.8M pts   dalle intermediaire
          Z=+1.522  3.0M pts   dalle intermediaire
          Z=+2.362 17.2M pts   PLAFOND RDC (pic le plus dense)
          Z=+3.642  3.3M pts   dalle superieure
          Z=+5.682 19.2M pts   plafond R+1
        """
        if rng is None:
            rng = np.random.default_rng(42)

        # Ratios reduits pour les tests (x1000 pts par 1M)
        peaks = [
            (-1.158, 3500),
            (-0.738, 13000),
            (+0.762, 2800),
            (+1.522, 3000),
            (+2.362, 17200),
            (+3.642, 3300),
            (+5.682, 19200),
        ]
        # Murs entre les niveaux (bruit de fond)
        wall_pts = rng.uniform(-2.0, 6.5, (5000, 3))
        wall_pts[:, 0] = rng.uniform(-20, 20, 5000)
        wall_pts[:, 1] = rng.uniform(-20, 20, 5000)

        clouds = [wall_pts]
        for z_center, n_pts in peaks:
            xy = rng.uniform(-15, 15, (n_pts, 2))
            z = rng.normal(z_center, 0.01, (n_pts, 1))
            clouds.append(np.hstack([xy, z]))

        return np.vstack(clouds).astype(np.float64)

    def test_t92123_sol_rdc_detecte(self) -> None:
        """Avec les pics du scan T92123, le sol RDC = Z~-0.738m (13M pts)."""
        pts = self._make_t92123_points()
        structure = detect_building_structure(pts, min_height=2.20, max_height=3.80)

        assert structure.num_floors >= 1
        rdc = structure.select(0)
        assert abs(rdc.floor_z - (-0.738)) < 0.15, (
            f"Sol RDC attendu ~-0.738m, obtenu {rdc.floor_z:.3f}m"
        )

    def test_t92123_plafond_rdc_detecte(self) -> None:
        """Plafond RDC = Z~+2.362m (17.2M pts — pic le plus dense)."""
        pts = self._make_t92123_points()
        structure = detect_building_structure(pts, min_height=2.20, max_height=3.80)

        rdc = structure.select(0)
        assert abs(rdc.ceiling_z - (+2.362)) < 0.20, (
            f"Plafond RDC attendu ~+2.362m, obtenu {rdc.ceiling_z:.3f}m"
        )

    def test_t92123_hauteur_rdc_correcte(self) -> None:
        """Hauteur RDC = +2.362 - (-0.738) = 3.10m — batiment ancien normal."""
        pts = self._make_t92123_points()
        structure = detect_building_structure(pts, min_height=2.20, max_height=3.80)

        rdc = structure.select(0)
        assert abs(rdc.height - 3.10) < 0.30, (
            f"Hauteur RDC attendue ~3.10m, obtenu {rdc.height:.2f}m"
        )

    def test_point_count_bat_hull_area(self) -> None:
        """Le score point_count selectionne le vrai plafond (17.2M pts)
        et non la dalle intermediaire (3.0M pts avec grand hull)."""
        rng = np.random.default_rng(7)
        # Plafond RDC : 17200 pts concentres (petit hull en pratique)
        ceil_rdc = np.hstack([
            rng.uniform(-5, 5, (17200, 2)),
            rng.normal(2.362, 0.01, (17200, 1)),
        ])
        # Dalle intermediaire : 3000 pts mais large repartition XY
        ceil_inter = np.hstack([
            rng.uniform(-20, 20, (3000, 2)),
            rng.normal(1.522, 0.01, (3000, 1)),
        ])
        # Sol RDC : 13000 pts
        floor_rdc = np.hstack([
            rng.uniform(-10, 10, (13000, 2)),
            rng.normal(-0.738, 0.01, (13000, 1)),
        ])
        # Murs
        walls = rng.uniform(-20, 20, (2000, 3))
        walls[:, 2] = rng.uniform(-1.5, 3.0, 2000)

        pts = np.vstack([ceil_rdc, ceil_inter, floor_rdc, walls]).astype(np.float64)
        structure = detect_building_structure(pts, min_height=2.20, max_height=3.80)

        assert structure.num_floors >= 1
        rdc = structure.select(0)
        # Le plafond selectionne doit etre Z~2.362, pas Z~1.522
        assert rdc.ceiling_z > 2.0, (
            f"Plafond attendu > 2.0m, obtenu {rdc.ceiling_z:.3f}m — "
            f"l'algorithme a choisi la dalle intermediaire au lieu du vrai plafond"
        )

    def test_max_height_3_80_accepte(self) -> None:
        """Une paire avec h=3.10m est valide (dans [2.20, 3.80])."""
        rng = np.random.default_rng(9)
        floor_pts = np.hstack([
            rng.uniform(-10, 10, (5000, 2)),
            rng.normal(-0.738, 0.01, (5000, 1)),
        ])
        ceil_pts = np.hstack([
            rng.uniform(-10, 10, (6000, 2)),
            rng.normal(2.362, 0.01, (6000, 1)),
        ])
        walls = rng.uniform(-15, 15, (3000, 3))
        walls[:, 2] = rng.uniform(-1.5, 3.0, 3000)
        pts = np.vstack([floor_pts, ceil_pts, walls]).astype(np.float64)

        structure = detect_building_structure(pts, min_height=2.20, max_height=3.80)
        assert structure.num_floors >= 1
        assert structure.select(0).height <= 3.80

    def test_slice_heights_au_dessus_portes(self) -> None:
        """La slice high doit etre a 80% de h = 2.48m pour h=3.10m."""
        fl = FloorCeiling(
            floor_z=-0.738,
            ceiling_z=2.362,
            height=3.10,
            floor_level=HorizontalLevel(z=-0.738, point_count=13000, histogram_height=100),
            ceiling_level=HorizontalLevel(z=2.362, point_count=17200, histogram_height=150),
        )
        slices = compute_slice_heights(fl)
        # high = -0.738 + 3.10 * 0.80 = -0.738 + 2.48 = 1.742
        assert abs(slices["high"] - (-0.738 + 3.10 * 0.80)) < 0.01
        # mid = -0.738 + 3.10 * 0.40 = -0.738 + 1.24 = 0.502
        assert abs(slices["mid"] - (-0.738 + 3.10 * 0.40)) < 0.01
        # low = -0.738 + 0.20 = -0.538
        assert abs(slices["low"] - (-0.738 + 0.20)) < 0.01
        # high est au-dessus de 2.10m relatif au sol
        z_rel_high = slices["high"] - fl.floor_z
        assert z_rel_high > 2.10, f"Slice high ({z_rel_high:.2f}m) doit etre > 2.10m"
