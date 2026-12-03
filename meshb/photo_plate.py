"""Extract a planar silhouette and supply the same boundary to model B and the FEM."""
from dataclasses import dataclass

import contourpy
import gmsh
import numpy as np
from matplotlib.path import Path as Polygon
from PIL import Image, ImageOps
from scipy import ndimage

from . import fem, mesher, sizing
from .geometry import W, H
from .raster import encode_channels


def area(ring):
    x, y = ring.T
    return .5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))


def segments(ring):
    return np.stack((ring, np.roll(ring, -1, axis=0)), axis=1)


def segment_distance(points, a, b):
    v = b - a
    t = np.clip(((points - a) @ v) / (v @ v), 0, 1)
    return np.linalg.norm(points - (a + t[:, None] * v), axis=1)


def distance(points, walls):
    d = np.full(len(points), np.inf)
    for a, b in walls:
        d = np.minimum(d, segment_distance(points, a, b))
    return d


def simplify(chain, tol):
    """Ramer–Douglas–Peucker on one open arc."""
    d = segment_distance(chain, chain[0], chain[-1])
    i = int(np.argmax(d))
    if d[i] <= tol:
        return chain[[0, -1]]
    return np.concatenate((simplify(chain[:i+1], tol)[:-1], simplify(chain[i:], tol)))


def photo_contours(image, case):
    with Image.open(image) as original:
        source = ImageOps.exif_transpose(original).convert("RGB")
        box = case.get("crop_xyxy", [0, 0, *source.size])
        if not (0 <= box[0] < box[2] <= source.width and 0 <= box[1] < box[3] <= source.height):
            raise ValueError("Crop must lie inside the photograph")
        rgb = np.asarray(source.crop(box))
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    if case["contrast"] == "red_excess":
        value = r - .5 * (g + b)
    elif case["contrast"] == "luminance":
        value = .299 * r + .587 * g + .114 * b
    else:
        raise ValueError("Choose red_excess or luminance")
    front = case["foreground"]
    if front not in {"above", "below"}:
        raise ValueError("Choose foreground above or below threshold")
    mask = value < case["threshold"] if front == "below" else value > case["threshold"]
    labels, n = ndimage.label(mask)
    if not n:
        raise ValueError("No material found at this threshold")
    sizes = np.bincount(labels.ravel())[1:]
    if np.sum(sizes >= max(12, .01 * max(sizes))) != 1:
        raise ValueError("Select a crop containing one connected part")
    mask = labels == 1 + np.argmax(sizes)
    if np.any(mask[[0, -1]]) or np.any(mask[:, [0, -1]]):
        raise ValueError("Crop clips material; include a background margin on all sides")
    # Only remove pinholes smaller than nine camera pixels.
    labels, _ = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    small = np.bincount(labels.ravel()) < 9
    small[0] = False
    mask |= small[labels]
    rings = []
    tol = float(case.get("simplify_px", 1))
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("simplify_px must be finite and positive")
    for line in contourpy.contour_generator(z=mask.astype(float)).lines(.5):
        if not np.allclose(line[0], line[-1]):
            raise ValueError("Unclosed contour")
        split = np.argmax(np.linalg.norm(line - line[0], axis=1))
        ring = np.concatenate((simplify(line[:split+1], tol)[:-1], simplify(line[split:], tol)[:-1]))
        if len(ring) < 3:
            raise ValueError("Contour too small at this simplification tolerance")
        rings.append(ring)
    rings.sort(key=lambda ring: abs(area(ring)), reverse=True)
    if len(rings) < 2:
        raise ValueError("The hole-stress demo requires a through-hole")
    return rgb, rings


@dataclass
class Plate:
    rings: list
    fixed: np.ndarray
    loaded: np.ndarray
    holes: np.ndarray
    traction: np.ndarray
    mm_per_unit: float

    @classmethod
    def from_pixels(cls, contours, case):
        rings = [ring * [1, -1] for ring in contours]
        lo = rings[0].min(axis=0)
        span = np.ptp(rings[0], axis=0)
        scale = max(span / [W, H])
        offset = .5 * (np.array([W, H]) - span / scale)
        rings = [(ring - lo)/scale + offset for ring in rings]
        for i, ring in enumerate(rings):
            if (area(ring) > 0) != (i == 0):
                rings[i] = ring[::-1]
        outer = segments(rings[0])
        centres = outer.mean(axis=1)
        frac = float(case["grip_fraction"])
        if not 0 < frac < .5:
            raise ValueError("grip_fraction must be between 0 and 0.5")
        def select(side):
            axis, high = {"left": (0, False), "right": (0, True),
                          "bottom": (1, False), "top": (1, True)}[side]
            values = rings[0][:, axis]
            delta = values.max() - centres[:, axis] if high else centres[:, axis] - values.min()
            return delta <= frac * np.ptp(values)
        fixed, loaded = select(case["fixed_side"]), select(case["load_side"])
        if not fixed.any() or not loaded.any() or (fixed & loaded).any():
            raise ValueError("Choose nonempty, disjoint clamp and traction boundaries")
        theta = np.deg2rad(case["traction_angle_deg"])
        unit = scale * float(case["mm_per_pixel"])
        if not np.isfinite(unit) or unit <= 0 or not np.isfinite(theta):
            raise ValueError("Positive length calibration and finite angle required")
        return cls(rings, outer[fixed], outer[loaded], np.concatenate([segments(r) for r in rings[1:]]),
                   np.array([np.cos(theta), np.sin(theta)]), unit)

    def encode(self):
        points = np.column_stack((sizing.GX.ravel(), sizing.GY.ravel()))
        mask = Polygon(self.rings[0]).contains_points(points)
        for hole in self.rings[1:]:
            mask &= ~Polygon(hole).contains_points(points)
        walls = np.concatenate([segments(r) for r in self.rings])
        sdf = np.clip(np.where(mask, 1., -1.) * distance(points, walls), -.3, .3) / .3
        fixed = mask & (distance(points, self.fixed) < 2*W/sizing.NX)
        loaded = mask & (distance(points, self.loaded) < 2*W/sizing.NX)
        if not fixed.any() or not loaded.any():
            raise ValueError("Boundary cannot be resolved on model B's raster")
        fields = [a.reshape(sizing.NY, sizing.NX) for a in (mask, sdf, fixed, loaded)]
        return encode_channels(*fields, self.traction)

    def mesh(self, field):
        mesher._init()
        gmsh.clear()
        gmsh.model.add("photo")
        geo = gmsh.model.geo
        loops = []
        for ring in self.rings:
            ids = [geo.addPoint(x, y, 0) for x, y in ring]
            lines = [geo.addLine(a, b) for a, b in zip(ids, ids[1:] + ids[:1])]
            loops.append(geo.addCurveLoop(lines))
        geo.addPlaneSurface(loops)
        geo.synchronize()
        return mesher.mesh_surface(field)

    def solve(self, rel, mask, budget):
        if not isinstance(budget, int) or budget < 1:
            raise ValueError("Element budget must be a positive integer")
        logh = rel + .5 * np.log(sizing.estimated_count(rel, mask)/budget)
        for _ in range(12):
            p, t = self.mesh(sizing.GridField(logh))
            ratio = len(t) / budget
            if abs(ratio - 1) <= .05:
                break
            logh = logh + .5 * np.log(ratio)
        else:
            raise ValueError(f"Could not fit {budget} triangles; last mesh had {len(t)}")
        vectors = p[t[:, 1:]] - p[t[:, :1]]
        signed = np.linalg.det(vectors) * .5
        if np.any(signed <= 0):
            raise ValueError("Inverted triangle")
        np.testing.assert_allclose(signed.sum(), sum(area(r) for r in self.rings), rtol=1e-8)
        edges = fem.boundary_edges(t)
        centres = p[edges].mean(axis=1)
        fixed = np.unique(edges[distance(centres, self.fixed) < 1e-8])
        loaded = edges[distance(centres, self.loaded) < 1e-8]
        region = distance(p, self.holes) < 1e-8
        length = np.linalg.norm(p[loaded[:, 0]] - p[loaded[:, 1]], axis=1)
        np.testing.assert_allclose(length.sum(), np.linalg.norm(self.loaded[:, 1]-self.loaded[:, 0], axis=1).sum())
        sol = fem.solve_boundaries(p, t, fixed, loaded, self.traction, region)
        u = sol.u[loaded].mean(axis=1) @ self.traction
        return sol, np.average(u, weights=length)
