"""Multicolor Split v1.11.1: sticks on a part of many blobs.

make_sticks finds the blob solid that holds each bond's atom with trimesh's inside test.  Up to
v1.11.0 every solid's mesh kept the Embree scene of that test alive, and each scene holds one of the
process's thread-local storage keys (512 a process on macOS, 1024 on Linux), so a part of about 470
blobs or more ended the process with a segmentation fault (the 252-bp figure-eight knot at molmap
3.7 A).  contains_once now frees each scene as soon as its test is done.  The parts are built here
from cubes, so this test needs no local fixtures; the many-blob run goes in a child process, so a
crash fails the test instead of ending the run.
"""

import os
import subprocess
import sys
import textwrap
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from curve_it_lib import multicolor_split  # noqa: E402

try:
    multicolor_split._import_mesh_libs()
    HAS_MESH_LIBS = True
except multicolor_split.SplitError:
    HAS_MESH_LIBS = False


def bonds(pairs):
    """make_sticks' bonds, all to blob part 1: (blob atom, last-part atom) coordinates."""
    return dict(part=[0] * len(pairs), blob_atom=[f"A:{i}@O" for i in range(len(pairs))],
                rest_atom=[f"A:{i}@C" for i in range(len(pairs))],
                blob_xyz=[list(b) for b, _ in pairs], rest_xyz=[list(r) for _, r in pairs], between_blobs=0)


def cube(lo, hi):
    size = tuple(float(h - l) for l, h in zip(lo, hi))
    return multicolor_split.mf.Manifold.cube(size).translate(tuple(float(x) for x in lo))


@unittest.skipUnless(HAS_MESH_LIBS, "needs trimesh, manifold3d and scipy")
class ContainsOnceTests(unittest.TestCase):
    def test_same_answers_as_trimesh_contains(self) -> None:
        trimesh = multicolor_split.trimesh
        rng = np.random.default_rng(7)
        meshes = [trimesh.creation.icosphere(subdivisions=3, radius=2.0),
                  trimesh.creation.torus(3.0, 1.0),
                  trimesh.util.concatenate([trimesh.creation.box((2, 2, 2)),
                                            trimesh.creation.box((2, 2, 2)).apply_translation((4, 0, 0))])]
        for mesh in meshes:
            lo, hi = mesh.bounds
            P = rng.uniform(lo - 0.5, hi + 0.5, size=(2000, 3))
            want = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).contains(P)
            got = multicolor_split.contains_once(mesh, P)
            self.assertTrue(0 < want.sum() < len(P))
            np.testing.assert_array_equal(got, want)

    def test_a_thousand_meshes_kept_alive(self) -> None:
        code = textwrap.dedent("""
            import sys
            sys.path.insert(0, sys.argv[1])
            from curve_it_lib import multicolor_split
            multicolor_split._import_mesh_libs()
            base = multicolor_split.trimesh.creation.icosphere(subdivisions=2)
            kept = []
            for n in range(1500):
                mesh = base.copy()
                assert multicolor_split.contains_once(mesh, [[0, 0, 0], [2, 0, 0]]).tolist() == [True, False]
                kept.append(mesh)
            print("tested", len(kept))
        """)
        run = subprocess.run([sys.executable, "-c", code, REPO], capture_output=True, text=True, timeout=600)
        self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-2000:])
        self.assertIn("tested 1500", run.stdout)


@unittest.skipUnless(HAS_MESH_LIBS, "needs trimesh, manifold3d and scipy")
class ManyBlobStickTests(unittest.TestCase):
    def test_every_blob_of_a_part_of_1089_gets_its_stick(self) -> None:
        # a slab with 33 x 33 separate 2 A cubes let into its top, one bond down from each: more blobs
        # in one part than a process has thread-local storage keys on macOS or Linux
        code = textwrap.dedent("""
            import sys
            sys.path.insert(0, sys.argv[1])
            from curve_it_lib import multicolor_split as ms
            ms._import_mesh_libs()
            mf, n = ms.mf, 33
            W = mf.Manifold.cube((3.0 * n + 1.0, 3.0 * n + 1.0, 6.0))
            xy = [(1.0 + 3.0 * i, 1.0 + 3.0 * j) for i in range(n) for j in range(n)]
            B = mf.Manifold.compose([mf.Manifold.cube((2.0, 2.0, 2.0)).translate((x, y, 4.0)) for x, y in xy])
            pairs = [((x + 1.0, y + 1.0, 4.8), (x + 1.0, y + 1.0, 2.0)) for x, y in xy]
            bonds = dict(part=[0] * len(pairs), blob_atom=[f"A:{i}@O" for i in range(len(pairs))],
                         rest_atom=[f"A:{i}@C" for i in range(len(pairs))],
                         blob_xyz=[list(b) for b, _ in pairs], rest_xyz=[list(r) for _, r in pairs],
                         between_blobs=0)
            new, infos, info = ms.make_sticks([B, W - B], W, bonds, 1, 0.5, 0.0, 0.6, 0.5)
            status = [r["status"] for r in info["records"]]
            print("blobs", len(B.decompose()), "sticks", status.count("stick"), "made", info["made"])
        """)
        run = subprocess.run([sys.executable, "-c", code, REPO], capture_output=True, text=True, timeout=900)
        self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-2000:])
        self.assertIn("blobs 1089 sticks 1089 made 1089", run.stdout)

    def test_an_atom_in_one_solids_box_but_another_solid_finds_that_solid(self) -> None:
        # an L of blob whose box also holds a separate cube in its corner; the cube's atom is in both
        # boxes, the L's own atom only in the L's, and an atom between them is in no blob
        W = cube((0, 0, 0), (8, 8, 6))
        L = cube((0, 0, 4), (6, 2, 6)) + cube((0, 0, 4), (2, 6, 6))
        B = L + cube((4, 4, 4), (6, 6, 6))
        self.assertEqual(len(B.decompose()), 2)
        pairs = [((5.0, 5.0, 4.8), (5.0, 5.0, 2.0)),      # in the corner cube
                 ((1.0, 4.0, 4.8), (1.0, 4.0, 2.0)),      # in the L
                 ((3.0, 3.0, 4.8), (3.0, 3.0, 2.0))]      # in the L's box, in no blob
        new, infos, info = multicolor_split.make_sticks([B, W - B], W, bonds(pairs), 1, 0.5, 0.0, 0.6, 0.5)
        self.assertEqual([r["status"] for r in info["records"]], ["stick", "stick", "skipped"])
        self.assertEqual(info["records"][2]["reason"], "its atom is not inside its blob")
        # the parts still tile the whole
        self.assertAlmostEqual(sum(x.volume() for x in new), W.volume(), delta=1e-6 * W.volume())


if __name__ == "__main__":
    unittest.main()
