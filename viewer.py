"""3D visualization for STEP analysis using PyVista."""

from __future__ import annotations

import numpy as np
import pyvista as pv
import cadquery as cq

from analyzer import AnalysisResult


def shape_to_pv_mesh(shape: cq.Shape, tolerance: float = 0.1) -> pv.PolyData:
    verts, tris = shape.tessellate(tolerance)
    if not verts or not tris:
        return pv.PolyData()
    points = np.array([(v.x, v.y, v.z) for v in verts], dtype=float)
    tri_arr = np.asarray(tris, dtype=np.int64)
    faces = np.empty((tri_arr.shape[0], 4), dtype=np.int64)
    faces[:, 0] = 3
    faces[:, 1:] = tri_arr
    return pv.PolyData(points, faces.ravel())


def visualize(result: AnalysisResult, shape: cq.Shape) -> None:
    mesh = shape_to_pv_mesh(shape)
    plotter = pv.Plotter(window_title="3D File Analyzer")
    plotter.add_mesh(
        mesh,
        color="lightsteelblue",
        opacity=0.85,
        show_edges=False,
        smooth_shading=True,
    )

    xmin, ymin, zmin, xmax, ymax, zmax = result.whole.bbox
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    sx = max(xmax - xmin, 1.0) * 1.2
    sy = max(ymax - ymin, 1.0) * 1.2
    cuts = np.linspace(zmin, zmax, result.num_sections + 1)
    for z in cuts:
        plane = pv.Plane(center=(cx, cy, z), direction=(0, 0, 1), i_size=sx, j_size=sy)
        plotter.add_mesh(plane, color="orange", opacity=0.20)

    cog = result.whole.cog
    diag = max(xmax - xmin, ymax - ymin, zmax - zmin, 1.0)
    plotter.add_mesh(pv.Sphere(radius=diag * 0.02, center=cog), color="red")
    plotter.add_point_labels(
        [list(cog)], ["COG"], point_size=0, font_size=14, text_color="red"
    )

    for slab in result.slabs:
        if slab.volume <= 0:
            continue
        plotter.add_mesh(
            pv.Sphere(radius=diag * 0.008, center=slab.cog),
            color="yellow",
        )

    plotter.add_axes()
    plotter.show_grid()
    plotter.show()
