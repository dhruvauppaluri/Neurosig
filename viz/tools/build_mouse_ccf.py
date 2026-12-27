"""Build the compact mouse-brain CCF mesh asset used by the Three.js dashboard.

Input : meshes.glb from the International Brain Laboratory atlas folder (Allen CCFv3 region meshes),
        one glTF node per Allen structure named mesh_<structure id>, vertices in CCF micrometres (ap, dv, ml).
        Source: https://ibl-brain-wide-map-public.s3.amazonaws.com/atlas/meshes.glb
Tables: allen_structure_tree.csv (names, acronyms, colours, ontology paths) from data/simfactory/ibla/iblatlas.
Output: viz/web/public/models/mouse-ccf.glb   (plain glTF 2.0, no extensions, no textures, no Draco)
        viz/web/public/models/mouse-ccf.json  (metadata, transform, per-region statistics)

Reproduce (from the repository root, after the calib venv exists):

    data/calib-venv/bin/python viz/tools/build_mouse_ccf.py

Viewer frame (millimetres, Three.js-style):
    x = (ml - 5739) / 1000   right positive (midline ml = 5739 um)
    y = -(dv - 3800) / 1000  dorsal up (dv increases ventrally)
    z = (ap - 6600) / 1000   posterior positive (ap increases posteriorly)
The linear part of this map has determinant +1e-9 > 0 (a proper, non-mirroring map), so triangle winding is
preserved; the build still checks the signed volume of every region and flips any inward-facing mesh.

Processing per region: weld -> decimate (fast_simplification) -> Taubin smoothing -> viewer transform
-> winding repair -> outward check -> vertex normals.  Regions without a mesh of their own would be merged from
descendant meshes (none are needed for the current list; the code path reports any merge in the JSON).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
import trimesh.repair
import trimesh.smoothing

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_URL = "https://ibl-brain-wide-map-public.s3.amazonaws.com/atlas/meshes.glb"
LICENSE_NOTE = (
    "Allen Mouse Brain Common Coordinate Framework (CCFv3; Wang et al., Cell 2020). Allen Institute for Brain "
    "Science Terms of Use (https://alleninstitute.org/terms-of-use/) apply: non-commercial use with attribution. "
    "Mesh file distributed by the International Brain Laboratory. Modified: merged/decimated/smoothed, re-oriented "
    "to the viewer frame. See ATTRIBUTION-mouse-ccf.md."
)

# Allen CCF reference values (micrometres) and the viewer frame.
CCF_AP_ORIGIN_UM = 6600.0
CCF_DV_ORIGIN_UM = 3800.0
CCF_ML_MIDLINE_UM = 5739.0
UM_PER_MM = 1000.0

# Affine in homogeneous coordinates: input column vector (ap, dv, ml, 1) -> viewer (x, y, z, 1) in mm.
CCF_TO_VIEWER_AFFINE = np.array(
    [
        [0.0, 0.0, 1.0 / UM_PER_MM, -CCF_ML_MIDLINE_UM / UM_PER_MM],
        [0.0, -1.0 / UM_PER_MM, 0.0, CCF_DV_ORIGIN_UM / UM_PER_MM],
        [1.0 / UM_PER_MM, 0.0, 0.0, -CCF_AP_ORIGIN_UM / UM_PER_MM],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

ROOT_ID = 997
ROOT_TARGET_FACES = 12000
REGION_TARGET_MIN = 800
REGION_TARGET_MAX = 1500
REGION_KEEP_FRACTION = 0.35
SMOOTH_ITERATIONS = 8
ROOT_COLOR_HEX = "B8C4CC"  # the atlas colour of root is FFFFFF, invisible on a white page
ROOT_ALPHA = 0.18

# Requested regions, in output order (names from the task brief; acronyms as in allen_structure_tree.csv).
REGION_ACRONYMS: tuple[str, ...] = (
    # isocortex
    "VISp", "VISl", "VISa", "VISrl", "VISam", "VISpm", "SSp-bfd", "SSp-ul", "SSp-ll", "SSp-tr", "SSs",
    "MOs", "MOp", "ACAd", "ACAv", "PL", "ILA", "ORBm", "ORBl", "RSPd", "RSPv", "RSPagl", "AUDp", "AId",
    # hippocampal formation
    "CA1", "CA3", "DG", "SUB", "ProS",
    # thalamus
    "LP", "PO", "VPM", "VPL", "LGd", "MGv", "MGd", "MD", "LD", "RT", "VAL",
    # striatum / pallidum
    "CP", "ACB", "LSr", "GPe", "SNr",
    # midbrain
    "SCm", "SCs", "MRN", "APN", "IC", "PAG", "VTA", "RN",
    # hypothalamus
    "ZI", "LHA",
    # hindbrain / cerebellum
    "PRNr", "PRNc", "GRN", "IRN", "CUL4 5", "SIM", "ANcr1", "FN", "IP",
    # olfactory
    "PIR", "AON", "MOB",
)

# Allen major-division structures, keyed by id; the acronyms are checked against the CSV at run time.
DIVISION_ACRONYMS: dict[int, str] = {
    315: "Isocortex", 698: "OLF", 1089: "HPF", 477: "STR", 803: "PAL", 549: "TH",
    1097: "HY", 313: "MB", 1065: "HB", 512: "CB",
}

COMPONENT_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


@dataclass(frozen=True)
class Structure:
    sid: int
    acronym: str
    name: str
    color_hex: str
    path: tuple[int, ...]


@dataclass
class RegionMesh:
    acronym: str
    name: str
    allen_id: int
    color_hex: str
    parent_division: str | None
    vertices_mm: np.ndarray  # (N, 3) float64 viewer frame
    faces: np.ndarray  # (M, 3) uint32
    normals: np.ndarray  # (N, 3) float32
    merged_from: tuple[int, ...] = ()


def ccf_to_viewer(xyz_um: np.ndarray) -> np.ndarray:
    """Map CCF (ap, dv, ml) micrometres to viewer (x, y, z) millimetres.

    x = (ml - 5739) / 1000, y = -(dv - 3800) / 1000, z = (ap - 6600) / 1000.
    """
    arr = np.asarray(xyz_um, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"expected trailing dimension 3, got shape {arr.shape}")
    homog = np.concatenate([arr, np.ones(arr.shape[:-1] + (1,))], axis=-1)
    return (homog @ CCF_TO_VIEWER_AFFINE.T)[..., :3]


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Signed volume of a triangle mesh; positive when the normals point outward."""
    tri = vertices[faces]
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def read_glb_meshes(path: Path) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], str]:
    """Return {allen_id: (ccf_vertices float64 (N,3), faces int64 (M,3))} and the file's sha256."""
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC or version != 2 or length != len(raw):
        raise ValueError(f"{path} is not a valid glTF 2.0 binary")
    gltf: dict | None = None
    bin_chunk: bytes | None = None
    offset = 12
    while offset < length:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        body = raw[offset + 8: offset + 8 + chunk_len]
        if chunk_type == CHUNK_JSON:
            gltf = json.loads(body.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            bin_chunk = body
        offset += 8 + chunk_len
    if gltf is None or bin_chunk is None:
        raise ValueError(f"{path} lacks a JSON or BIN chunk")

    meshes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for node in gltf["nodes"]:
        name = node.get("name", "")
        if not name.startswith("mesh_"):
            continue
        if any(key in node for key in ("matrix", "translation", "rotation", "scale")):
            raise ValueError(f"node {name} carries a transform; this builder expects untransformed CCF meshes")
        verts_parts, face_parts, base = [], [], 0
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ValueError(f"{name}: only TRIANGLES primitives are supported")
            pos = _read_accessor(gltf, bin_chunk, prim["attributes"]["POSITION"]).astype(np.float64)
            idx = _read_accessor(gltf, bin_chunk, prim["indices"]).astype(np.int64).reshape(-1, 3)
            verts_parts.append(pos)
            face_parts.append(idx + base)
            base += len(pos)
        meshes[int(name.split("_", 1)[1])] = (np.vstack(verts_parts), np.vstack(face_parts))
    digest = hashlib.sha256(raw).hexdigest()
    return meshes, digest


def _read_accessor(gltf: dict, bin_chunk: bytes, index: int) -> np.ndarray:
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    if view.get("byteStride") not in (None, 0) and view["byteStride"] != _element_bytes(acc):
        raise ValueError("interleaved accessors are not supported")
    dtype = np.dtype(COMPONENT_DTYPES[acc["componentType"]]).newbyteorder("<")
    width = TYPE_WIDTH[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    values = np.frombuffer(bin_chunk, dtype=dtype, count=acc["count"] * width, offset=start)
    return values.reshape(acc["count"], width)


def _element_bytes(acc: dict) -> int:
    return np.dtype(COMPONENT_DTYPES[acc["componentType"]]).itemsize * TYPE_WIDTH[acc["type"]]


def read_structure_table(csv_path: Path) -> dict[int, Structure]:
    table: dict[int, Structure] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = tuple(int(part) for part in row["structure_id_path"].split("/") if part)
            table[int(row["id"])] = Structure(
                sid=int(row["id"]),
                acronym=row["acronym"],
                name=row["name"],
                color_hex=row["color_hex_triplet"].upper().zfill(6),  # the CSV drops leading zeros
                path=path,
            )
    return table


def _acronym_index(table: dict[int, Structure]) -> dict[str, Structure]:
    index: dict[str, Structure] = {}
    for struct in table.values():
        if struct.acronym in index:
            raise ValueError(f"duplicate acronym {struct.acronym!r} in structure table")
        index[struct.acronym] = struct
    return index


def target_faces_for(n_faces: int) -> int:
    """Triangle budget for one region: about 35 % of its faces, clamped to 800-1500."""
    return int(np.clip(round(REGION_KEEP_FRACTION * n_faces), REGION_TARGET_MIN, REGION_TARGET_MAX))


def weld(vertices: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    if len(mesh.faces) <= target_faces:
        return mesh
    points, tris = fast_simplification.simplify(
        mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32), target_count=int(target_faces)
    )
    return weld(np.asarray(points, dtype=np.float64), np.asarray(tris, dtype=np.int64))


def build_region_mesh(
    acronym: str,
    struct: Structure,
    ccf_meshes: dict[int, tuple[np.ndarray, np.ndarray]],
    table: dict[int, Structure],
    target_faces: int,
) -> RegionMesh:
    """Merge descendants if the structure has no mesh, then weld, decimate, smooth and re-orient."""
    merged_from: tuple[int, ...] = ()
    if struct.sid in ccf_meshes:
        verts, faces = ccf_meshes[struct.sid]
    else:
        descendants = sorted(sid for sid in ccf_meshes if struct.sid in table[sid].path and sid != struct.sid)
        if not descendants:
            raise LookupError(f"{acronym} (id {struct.sid}) has no mesh and no descendant meshes")
        parts = [ccf_meshes[sid] for sid in descendants]
        offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
        verts = np.vstack([v for v, _ in parts])
        faces = np.vstack([f + off for (_, f), off in zip(parts, offsets)])
        merged_from = tuple(descendants)

    mesh = weld(verts, faces)
    mesh = decimate(mesh, target_faces)
    mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=SMOOTH_ITERATIONS)

    viewer = ccf_to_viewer(mesh.vertices)
    out = trimesh.Trimesh(vertices=viewer, faces=mesh.faces.copy(), process=False)
    trimesh.repair.fix_winding(out)
    if signed_volume(out.vertices, out.faces) < 0.0:
        out.faces = out.faces[:, ::-1].copy()
    if signed_volume(out.vertices, out.faces) <= 0.0:
        raise ValueError(f"{acronym}: signed volume is not positive after orientation")
    if not np.all(out.area_faces > 1e-12):
        raise ValueError(f"{acronym}: degenerate triangles remain")

    return RegionMesh(
        acronym=acronym,
        name=struct.name,
        allen_id=struct.sid,
        color_hex=struct.color_hex,
        parent_division=_division_name(struct, table),
        vertices_mm=np.asarray(out.vertices, dtype=np.float64),
        faces=np.asarray(out.faces, dtype=np.uint32),
        normals=np.asarray(out.vertex_normals, dtype=np.float32),
        merged_from=merged_from,
    )


def _division_name(struct: Structure, table: dict[int, Structure]) -> str | None:
    for sid in reversed(struct.path[:-1]):
        if sid in DIVISION_ACRONYMS:
            return table[sid].name
    return None


def _pad(data: bytes, fill: bytes) -> bytes:
    return data + fill * ((4 - len(data) % 4) % 4)


def write_glb(path: Path, regions: list[RegionMesh], root: RegionMesh) -> None:
    """Write a plain glTF 2.0 binary: one node + mesh + material per region, root first."""
    buf = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def add_view(blob: bytes, target: int | None) -> int:
        while len(buf) % 4:
            buf.append(0)
        view = {"buffer": 0, "byteOffset": len(buf), "byteLength": len(blob)}
        if target is not None:
            view["target"] = target
        buffer_views.append(view)
        buf.extend(blob)
        return len(buffer_views) - 1

    def add_accessor(array: np.ndarray, comp: int, kind: str, target: int | None, with_bounds: bool) -> int:
        view = add_view(np.ascontiguousarray(array).tobytes(), target)
        acc = {"bufferView": view, "componentType": comp, "count": int(array.shape[0]), "type": kind}
        if with_bounds:
            acc["min"] = [float(v) for v in array.min(axis=0)]
            acc["max"] = [float(v) for v in array.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    materials, meshes, nodes = [], [], []
    for region in [root, *regions]:
        is_root = region is root
        positions = region.vertices_mm.astype("<f4")
        normals = region.normals.astype("<f4")
        if len(positions) <= 65535:
            index_arr, index_comp = region.faces.astype("<u2"), 5123
        else:
            index_arr, index_comp = region.faces.astype("<u4"), 5125
        pos_acc = add_accessor(positions, 5126, "VEC3", 34962, True)
        nrm_acc = add_accessor(normals, 5126, "VEC3", 34962, False)
        idx_acc = add_accessor(index_arr.reshape(-1, 1), index_comp, "SCALAR", 34963, False)
        rgb = [int(region.color_hex[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        material: dict = {
            "name": region.acronym,
            "pbrMetallicRoughness": {
                "baseColorFactor": rgb + [ROOT_ALPHA if is_root else 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85,
            },
            "doubleSided": is_root,
        }
        if is_root:
            material["alphaMode"] = "BLEND"
        materials.append(material)
        meshes.append({
            "name": region.acronym,
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "indices": idx_acc,
                "material": len(materials) - 1,
                "mode": 4,
            }],
        })
        nodes.append({"name": region.acronym, "mesh": len(meshes) - 1})

    gltf = {
        "asset": {"version": "2.0", "generator": "viz/tools/build_mouse_ccf.py",
                  "extras": {"units": "mm", "frame": "viewer (x right, y dorsal up, z posterior)"}},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }
    json_bytes = _pad(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad(bytes(buf), b"\x00")
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    with path.open("wb") as handle:
        handle.write(struct.pack("<III", GLB_MAGIC, 2, total))
        handle.write(struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes)
        handle.write(struct.pack("<II", len(bin_bytes), CHUNK_BIN) + bin_bytes)


def region_record(region: RegionMesh) -> dict:
    lo = region.vertices_mm.min(axis=0)
    hi = region.vertices_mm.max(axis=0)
    centre = (0.5 * (lo + hi))
    return {
        "acronym": region.acronym,
        "name": region.name,
        "allen_id": region.allen_id,
        "color_hex": "#" + region.color_hex,
        "center_mm": [round(float(v), 4) for v in centre],
        "n_triangles": int(len(region.faces)),
        "parent_division": region.parent_division,
    }


def build(src: Path, csv_path: Path, out_dir: Path) -> dict:
    ccf_meshes, source_sha = read_glb_meshes(src)
    table = read_structure_table(csv_path)
    by_acronym = _acronym_index(table)
    for sid, acronym in DIVISION_ACRONYMS.items():
        if table[sid].acronym != acronym:
            raise ValueError(f"division id {sid} is {table[sid].acronym!r}, expected {acronym!r}")

    root_struct = table[ROOT_ID]
    root = build_region_mesh("root", root_struct, ccf_meshes, table, ROOT_TARGET_FACES)
    root.name = "whole brain outline (Allen root, both hemispheres)"
    root.color_hex = ROOT_COLOR_HEX
    root.parent_division = None

    regions: list[RegionMesh] = []
    skipped: list[str] = []
    for acronym in REGION_ACRONYMS:
        if acronym not in by_acronym:
            skipped.append(acronym)
            print(f"skip {acronym}: not in structure table", file=sys.stderr)
            continue
        struct = by_acronym[acronym]
        n_faces = len(ccf_meshes.get(struct.sid, (None, np.empty((0, 3))))[1])
        if struct.sid in ccf_meshes:
            target = target_faces_for(n_faces)
        else:
            target = REGION_TARGET_MAX
        regions.append(build_region_mesh(acronym, struct, ccf_meshes, table, target))

    out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = out_dir / "mouse-ccf.glb"
    write_glb(glb_path, regions, root)

    merged = {r.acronym: list(r.merged_from) for r in [root, *regions] if r.merged_from}
    meta = {
        "source": SOURCE_URL,
        "source_sha256": source_sha,
        "license_note": LICENSE_NOTE,
        "transform": {
            "input": "Allen CCFv3 micrometres, vertex order (ap, dv, ml)",
            "output": "viewer millimetres, Three.js axes: x right, y dorsal up, z posterior",
            "formulas": {
                "x": "(ml - 5739) / 1000",
                "y": "-(dv - 3800) / 1000",
                "z": "(ap - 6600) / 1000",
            },
            "affine_row_major_4x4": CCF_TO_VIEWER_AFFINE.tolist(),
            "linear_determinant": float(np.linalg.det(CCF_TO_VIEWER_AFFINE[:3, :3])),
            "winding": "preserved (det > 0); each region is checked for positive signed volume",
            "ccf_ap_origin_um": CCF_AP_ORIGIN_UM,
            "ccf_dv_origin_um": CCF_DV_ORIGIN_UM,
            "ccf_ml_midline_um": CCF_ML_MIDLINE_UM,
        },
        "build": {
            "command": "data/calib-venv/bin/python viz/tools/build_mouse_ccf.py",
            "root_target_triangles": ROOT_TARGET_FACES,
            "region_target_triangles": [REGION_TARGET_MIN, REGION_TARGET_MAX],
            "smoothing": f"Taubin, lambda 0.5, nu 0.53, {SMOOTH_ITERATIONS} iterations",
            "merged_descendants": merged,
            "skipped": skipped,
            "glb_bytes": glb_path.stat().st_size,
            "root_color_note": f"atlas colour of root is FFFFFF; render colour #{ROOT_COLOR_HEX}, alpha {ROOT_ALPHA}",
        },
        "regions": [region_record(root), *[region_record(r) for r in regions]],
    }
    (out_dir / "mouse-ccf.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", type=Path, default=REPO_ROOT / "data/simfactory/raw/meshes.glb")
    parser.add_argument("--csv", type=Path,
                        default=REPO_ROOT / "data/simfactory/ibla/iblatlas/allen_structure_tree.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "viz/web/public/models")
    args = parser.parse_args(argv)
    meta = build(args.src, args.csv, args.out_dir)
    print(f"wrote {args.out_dir / 'mouse-ccf.glb'} ({meta['build']['glb_bytes']} bytes), "
          f"{len(meta['regions'])} nodes, skipped={meta['build']['skipped']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
