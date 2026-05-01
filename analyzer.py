"""STEP file analysis.

Computes whole-body volume, mass, center of gravity, and mass moment of
inertia, and per-slab properties (volume, mass, COG) plus the 2D area
moment of inertia of the cross-section at each cut height.

The slicing is performed with horizontal planes (normal to +Z) so the
part is divided into a vertical stack of slabs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Section
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_HSequenceOfShape


@dataclass
class WholeBodyResult:
    volume: float
    mass: float
    cog: Tuple[float, float, float]
    inertia_at_cog: np.ndarray
    inertia_at_origin: np.ndarray
    bbox: Tuple[float, float, float, float, float, float]


@dataclass
class SectionResult:
    z: float
    area: float
    centroid: Tuple[float, float]
    Ix: float
    Iy: float
    Ixy: float
    J: float


@dataclass
class SlabResult:
    index: int
    z_low: float
    z_high: float
    volume: float
    mass: float
    cog: Tuple[float, float, float]
    cross_section_bottom: Optional[SectionResult]
    cross_section_top: Optional[SectionResult]


@dataclass
class AnalysisResult:
    file_path: str
    density: float
    num_sections: int
    whole: WholeBodyResult
    slabs: List[SlabResult] = field(default_factory=list)


def load_step(path: str) -> cq.Shape:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() not in (".stp", ".step"):
        raise ValueError(f"Expected .stp/.step file, got {p.suffix}")
    return cq.importers.importStep(str(p)).val()


def _topods(shape):
    return shape.wrapped if isinstance(shape, cq.Shape) else shape


def _volume_props(shape) -> GProp_GProps:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(_topods(shape), props)
    return props


def _surface_props(shape) -> GProp_GProps:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(_topods(shape), props)
    return props


def _mat_to_np(mat) -> np.ndarray:
    return np.array(
        [
            [mat.Value(1, 1), mat.Value(1, 2), mat.Value(1, 3)],
            [mat.Value(2, 1), mat.Value(2, 2), mat.Value(2, 3)],
            [mat.Value(3, 1), mat.Value(3, 2), mat.Value(3, 3)],
        ]
    )


def _bbox(shape) -> Tuple[float, float, float, float, float, float]:
    bb = Bnd_Box()
    BRepBndLib.Add_s(_topods(shape), bb)
    return bb.Get()


def whole_body_props(shape, density: float) -> WholeBodyResult:
    props = _volume_props(shape)
    volume = props.Mass()
    if volume <= 0:
        raise ValueError("Computed volume is non-positive — model may not be a closed solid.")
    com = props.CentreOfMass()
    cog = (com.X(), com.Y(), com.Z())
    inertia_origin = _mat_to_np(props.MatrixOfInertia()) * density
    mass = volume * density
    r = np.array(cog)
    shift = mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    inertia_cog = inertia_origin - shift
    return WholeBodyResult(
        volume=volume,
        mass=mass,
        cog=cog,
        inertia_at_cog=inertia_cog,
        inertia_at_origin=inertia_origin,
        bbox=_bbox(shape),
    )


def cross_section_at(shape, z: float, tol: float = 1e-6) -> Optional[SectionResult]:
    """2D area properties of the cross-section at height z."""
    plane = gp_Pln(gp_Pnt(0.0, 0.0, z), gp_Dir(0.0, 0.0, 1.0))
    section_op = BRepAlgoAPI_Section(_topods(shape), plane, True)
    section_op.Build()
    if not section_op.IsDone():
        return None
    section_shape = section_op.Shape()

    edges_seq = TopTools_HSequenceOfShape()
    explorer = TopExp_Explorer(section_shape, TopAbs_EDGE)
    while explorer.More():
        edges_seq.Append(explorer.Current())
        explorer.Next()
    if edges_seq.Length() == 0:
        return None

    wires_handle = TopTools_HSequenceOfShape()
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(edges_seq, tol, False, wires_handle)
    if wires_handle.Length() == 0:
        return None

    wires_with_area = []
    for i in range(1, wires_handle.Length() + 1):
        try:
            wire = TopoDS.Wire_s(wires_handle.Value(i))
            face = BRepBuilderAPI_MakeFace(plane, wire, True).Face()
        except Exception:
            continue
        sp = _surface_props(face)
        wires_with_area.append((sp.Mass(), wire))
    if not wires_with_area:
        return None
    wires_with_area.sort(key=lambda t: t[0], reverse=True)
    outer = wires_with_area[0][1]
    inners = [w for _, w in wires_with_area[1:]]

    builder = BRepBuilderAPI_MakeFace(plane, outer, True)
    for inner in inners:
        builder.Add(inner)
    face = builder.Face()

    props = _surface_props(face)
    area = props.Mass()
    com = props.CentreOfMass()
    cx, cy = com.X(), com.Y()
    mat = _mat_to_np(props.MatrixOfInertia())

    Ix_origin = mat[0, 0] - z * z * area
    Iy_origin = mat[1, 1] - z * z * area
    Ixy_origin = -mat[0, 1]
    Ix_c = Ix_origin - area * cy * cy
    Iy_c = Iy_origin - area * cx * cx
    Ixy_c = Ixy_origin - area * cx * cy
    return SectionResult(
        z=z,
        area=area,
        centroid=(cx, cy),
        Ix=Ix_c,
        Iy=Iy_c,
        Ixy=Ixy_c,
        J=Ix_c + Iy_c,
    )


def _slab_box(bbox, z_low: float, z_high: float):
    xmin, ymin, _, xmax, ymax, _ = bbox
    pad = max(xmax - xmin, ymax - ymin) * 0.05 + 1.0
    p_min = gp_Pnt(xmin - pad, ymin - pad, z_low)
    p_max = gp_Pnt(xmax + pad, ymax + pad, z_high)
    return BRepPrimAPI_MakeBox(p_min, p_max).Shape()


def slab_props(shape, bbox, z_low: float, z_high: float, density: float):
    box = _slab_box(bbox, z_low, z_high)
    common = BRepAlgoAPI_Common(_topods(shape), box)
    common.Build()
    fallback = (0.0, 0.0, (0.0, 0.0, 0.5 * (z_low + z_high)))
    if not common.IsDone():
        return fallback
    slab_shape = common.Shape()
    if slab_shape.IsNull():
        return fallback
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(slab_shape, props)
    vol = props.Mass()
    if vol <= 0:
        return fallback
    com = props.CentreOfMass()
    return vol, vol * density, (com.X(), com.Y(), com.Z())


def analyze(path: str, density: float, num_sections: int) -> AnalysisResult:
    if num_sections < 1:
        raise ValueError("num_sections must be >= 1")
    if density <= 0:
        raise ValueError("density must be > 0")
    shape = load_step(path)
    whole = whole_body_props(shape, density)
    _, _, zmin, _, _, zmax = whole.bbox
    eps = max((zmax - zmin) * 1e-4, 1e-6)
    cuts = np.linspace(zmin, zmax, num_sections + 1)
    slabs: List[SlabResult] = []
    for i in range(num_sections):
        z_low = float(cuts[i])
        z_high = float(cuts[i + 1])
        vol, mass, cog = slab_props(shape, whole.bbox, z_low, z_high, density)
        z_bot = z_low + eps if i == 0 else z_low
        cs_bot = cross_section_at(shape, z_bot)
        cs_top = cross_section_at(shape, z_high - eps) if i == num_sections - 1 else None
        slabs.append(
            SlabResult(
                index=i,
                z_low=z_low,
                z_high=z_high,
                volume=vol,
                mass=mass,
                cog=cog,
                cross_section_bottom=cs_bot,
                cross_section_top=cs_top,
            )
        )
    return AnalysisResult(
        file_path=path,
        density=density,
        num_sections=num_sections,
        whole=whole,
        slabs=slabs,
    )


def format_report(result: AnalysisResult) -> str:
    w = result.whole
    lines = [
        f"File:    {result.file_path}",
        f"Density: {result.density}",
        "",
        "=== Whole body ===",
        f"Volume: {w.volume:.6g}",
        f"Mass:   {w.mass:.6g}",
        f"Center of gravity (x, y, z): ({w.cog[0]:.6g}, {w.cog[1]:.6g}, {w.cog[2]:.6g})",
        "Mass moment of inertia tensor at COG:",
    ]
    for row in w.inertia_at_cog:
        lines.append(f"  [{row[0]:>14.6g} {row[1]:>14.6g} {row[2]:>14.6g}]")
    lines.append("Mass moment of inertia tensor at origin:")
    for row in w.inertia_at_origin:
        lines.append(f"  [{row[0]:>14.6g} {row[1]:>14.6g} {row[2]:>14.6g}]")
    lines.append("")
    lines.append(f"=== Vertical sections ({result.num_sections} slabs) ===")
    header = (
        f"{'#':>3} {'z_low':>10} {'z_high':>10} {'volume':>12} {'mass':>12} "
        f"{'cs_area':>12} {'Ix':>14} {'Iy':>14} {'J':>14}"
    )
    lines.append(header)
    for s in result.slabs:
        cs = s.cross_section_bottom
        if cs is None:
            cs_str = f"{'-':>12} {'-':>14} {'-':>14} {'-':>14}"
        else:
            cs_str = f"{cs.area:>12.4g} {cs.Ix:>14.4g} {cs.Iy:>14.4g} {cs.J:>14.4g}"
        lines.append(
            f"{s.index:>3} {s.z_low:>10.4g} {s.z_high:>10.4g} "
            f"{s.volume:>12.4g} {s.mass:>12.4g} {cs_str}"
        )
    return "\n".join(lines)


__all__ = [
    "AnalysisResult",
    "SectionResult",
    "SlabResult",
    "WholeBodyResult",
    "analyze",
    "cross_section_at",
    "format_report",
    "load_step",
    "whole_body_props",
]
