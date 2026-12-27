"""Checks for viz/web/public/models/mouse-ccf.glb and mouse-ccf.json.

The GLB is parsed by hand (struct + json, no trimesh) so this runs on the main .venv.
"""

from __future__ import annotations

import json
import math
import struct
import unittest
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "web" / "public" / "models"
GLB_PATH = MODELS / "mouse-ccf.glb"
JSON_PATH = MODELS / "mouse-ccf.json"
MAX_BYTES = 3.5 * 1024 * 1024
TARGET_BYTES = 2.5 * 1024 * 1024
GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
COMPONENT = {5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
WIDTH = {"SCALAR": 1, "VEC3": 3}


def read_glb(path: Path) -> tuple[dict, bytes, int]:
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    assert magic == GLB_MAGIC and version == 2, "not a glTF 2.0 binary"
    assert length == len(raw), "GLB header length does not match file size"
    gltf, binary, off = None, b"", 12
    while off < length:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, off)
        body = raw[off + 8: off + 8 + chunk_len]
        if chunk_type == CHUNK_JSON:
            gltf = json.loads(body.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            binary = body
        off += 8 + chunk_len
    assert gltf is not None, "GLB has no JSON chunk"
    return gltf, binary, len(raw)


def read_accessor(gltf: dict, binary: bytes, index: int) -> list[tuple]:
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    fmt, size = COMPONENT[acc["componentType"]]
    width = WIDTH[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    flat = struct.unpack_from("<" + fmt * acc["count"] * width, binary, start)
    return [tuple(flat[i:i + width]) for i in range(0, len(flat), width)]


def node_meshes(gltf: dict, binary: bytes) -> dict[str, tuple[list[tuple], list[tuple]]]:
    """Map node name -> (positions, triangles) in viewer millimetres."""
    out: dict[str, tuple[list[tuple], list[tuple]]] = {}
    for node in gltf["nodes"]:
        prim = gltf["meshes"][node["mesh"]]["primitives"][0]
        pos = read_accessor(gltf, binary, prim["attributes"]["POSITION"])
        flat_idx = [v[0] for v in read_accessor(gltf, binary, prim["indices"])]
        tris = [tuple(flat_idx[i:i + 3]) for i in range(0, len(flat_idx), 3)]
        out[node["name"]] = (pos, tris)
    return out


def signed_volume(pos: list[tuple], tris: list[tuple]) -> float:
    total = 0.0
    for a, b, c in tris:
        ax, ay, az = pos[a]
        bx, by, bz = pos[b]
        cx, cy, cz = pos[c]
        total += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return total / 6.0


def mean_xyz(pos: list[tuple]) -> tuple[float, float, float]:
    n = len(pos)
    return tuple(sum(p[i] for p in pos) / n for i in range(3))


class MouseCcfAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gltf, cls.binary, cls.size = read_glb(GLB_PATH)
        cls.meta = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        cls.meshes = node_meshes(cls.gltf, cls.binary)

    def test_size_within_hard_max(self) -> None:
        self.assertLess(self.size, MAX_BYTES)
        self.assertLessEqual(self.size, TARGET_BYTES, "above the 2.5 MB target")

    def test_plain_gltf_without_textures_or_extensions(self) -> None:
        self.assertLessEqual(set(self.gltf.get("extensionsUsed", [])), {"KHR_mesh_quantization"})
        self.assertNotIn("extensionsRequired", self.gltf)
        self.assertFalse(self.gltf.get("textures") or self.gltf.get("images"))

    def test_every_json_region_is_a_glb_node(self) -> None:
        node_names = {node["name"] for node in self.gltf["nodes"]}
        self.assertEqual(len(node_names), len(self.gltf["nodes"]), "duplicate node names")
        acronyms = [region["acronym"] for region in self.meta["regions"]]
        self.assertEqual(len(acronyms), len(set(acronyms)))
        self.assertIn("root", acronyms)
        missing = [a for a in acronyms if a not in node_names]
        self.assertEqual(missing, [])
        self.assertEqual(node_names, set(acronyms))

    def test_json_triangle_counts_match_glb(self) -> None:
        for region in self.meta["regions"]:
            _, tris = self.meshes[region["acronym"]]
            self.assertEqual(len(tris), region["n_triangles"], region["acronym"])
            self.assertTrue(all(0 <= i < len(self.meshes[region["acronym"]][0]) for t in tris for i in t))

    def test_transform_affine_matches_formula(self) -> None:
        affine = self.meta["transform"]["affine_row_major_4x4"]
        for ap, dv, ml in [(6600, 3800, 5739), (0, 0, 0), (13200, 8000, 11400), (2000, 1000, 9000)]:
            expected = ((ml - 5739) / 1000, -(dv - 3800) / 1000, (ap - 6600) / 1000)
            got = tuple(sum(affine[r][c] * v for c, v in enumerate((ap, dv, ml, 1))) for r in range(3))
            for e, g in zip(expected, got):
                self.assertTrue(math.isclose(e, g, abs_tol=1e-9), (expected, got))
        self.assertGreater(self.meta["transform"]["linear_determinant"], 0.0)
        self.assertTrue(math.isclose(self.meta["transform"]["linear_determinant"], 1e-9, rel_tol=1e-6))

    def test_outward_orientation_positive_volume(self) -> None:
        for name, (pos, tris) in self.meshes.items():
            self.assertGreater(signed_volume(pos, tris), 0.0, name)

    def test_bounds_are_plausible_for_a_mouse_brain(self) -> None:
        lo = [math.inf] * 3
        hi = [-math.inf] * 3
        for pos, _ in self.meshes.values():
            for p in pos:
                for i in range(3):
                    lo[i] = min(lo[i], p[i])
                    hi[i] = max(hi[i], p[i])
        width, height, length = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        self.assertLess(abs(width - 11.0), 1.0, f"width {width:.2f} mm")
        self.assertLess(abs(height - 7.5), 1.0, f"height {height:.2f} mm")
        self.assertLess(abs(length - 13.0), 1.0, f"length {length:.2f} mm")

    def test_anatomy_orientation_and_bilaterality(self) -> None:
        visp_pos, _ = self.meshes["VISp"]
        mos_pos, _ = self.meshes["MOs"]
        _, _, visp_z = mean_xyz(visp_pos)
        _, visp_y, _ = mean_xyz(visp_pos)
        _, _, mos_z = mean_xyz(mos_pos)
        self.assertGreater(visp_y, 0.0, "VISp should be dorsal")
        self.assertGreater(visp_z, 0.0, "VISp should be posterior")
        self.assertLess(mos_z, 0.0, "MOs should be anterior")
        self.assertLess(mos_z, visp_z)
        self.assertTrue(any(p[0] < 0 for p in visp_pos) and any(p[0] > 0 for p in visp_pos), "VISp not bilateral")

    def test_metadata_fields(self) -> None:
        self.assertEqual(self.meta["source"], "https://ibl-brain-wide-map-public.s3.amazonaws.com/atlas/meshes.glb")
        self.assertRegex(self.meta["source_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("alleninstitute.org/terms-of-use", self.meta["license_note"])
        for region in self.meta["regions"]:
            self.assertEqual(len(region["center_mm"]), 3)
            self.assertRegex(region["color_hex"], r"^#[0-9A-F]{6}$")


if __name__ == "__main__":
    unittest.main()
