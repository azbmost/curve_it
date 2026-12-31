"""Multicolor Split v1.12.0: the last part divided between its chains (--rest-by-chain).

The cut, the choice of K, the sticks' check, the names and the window's rules are tested here on solids
made of cubes, with ChimeraX's side played by files written in the test, so these tests need no ChimeraX
and no local models.  The runs on a real duplex are in the local test_multicolor_split.py.
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from curve_it_lib import multicolor_split as ms  # noqa: E402

try:
    ms._import_mesh_libs()
    HAS_MESH_LIBS = True
except ms.SplitError:
    HAS_MESH_LIBS = False

SLIVER = 0.5        # A^3, the tool's at gridSpacing 0.5


def cube(lo, hi):
    size = tuple(float(h - l) for l, h in zip(lo, hi))
    return ms.mf.Manifold.cube(size).translate(tuple(float(x) for x in lo))


def below(x):
    """A chain's field: everything up to x, reaching out of the last part as the real fields do."""
    return cube((-5, -5, -5), (x, 15, 15))


@unittest.skipUnless(HAS_MESH_LIBS, "needs trimesh, manifold3d and scipy")
class DivideLastTests(unittest.TestCase):
    def setUp(self) -> None:
        self.last = cube((0, 0, 0), (10, 10, 10)) - cube((4, 4, 8), (6, 6, 10))      # a socket for a blob

    def assertFills(self, parts, last) -> None:
        self.assertAlmostEqual(sum(P.volume() for P in parts), last.volume(), delta=1e-6 * last.volume())
        union = ms.mf.Manifold.batch_boolean(parts, ms.mf.OpType.Add)
        self.assertLess(abs((last - union).volume()), 1e-6 * last.volume())
        for i, P in enumerate(parts):
            for Q in parts[i + 1:]:
                self.assertLess(abs((P ^ Q).volume()), 1e-6 * last.volume())

    def test_two_chains_fill_the_last_part(self) -> None:
        parts, infos = ms.divide_last(self.last, [below(3)], SLIVER)
        self.assertEqual([round(P.volume(), 3) for P in parts], [300.0, 692.0])
        self.assertFills(parts, self.last)
        self.assertEqual([(i["bodies"], i["slivers"], i["films"]) for i in infos], [(1, 0, 0), (1, 0, 0)])

    def test_three_chains_are_peeled_in_order(self) -> None:
        # chain 2's field is made against chain 3 only, so it covers chain 1's side too
        parts, _ = ms.divide_last(self.last, [below(2), below(7)], SLIVER)
        self.assertEqual([round(P.volume(), 3) for P in parts], [200.0, 492.0, 300.0])
        self.assertFills(parts, self.last)

    def test_a_fragment_goes_to_the_chain_around_it(self) -> None:
        stray = below(3) + cube((8, 8, 0), (8.5, 8.5, 0.5))         # 0.125 A^3 of chain 1 in chain 2
        parts, infos = ms.divide_last(self.last, [stray], SLIVER)
        self.assertEqual([round(P.volume(), 3) for P in parts], [300.0, 692.0])
        self.assertFills(parts, self.last)
        self.assertEqual((infos[0]["slivers"], infos[1]["received"]), (1, 1))
        self.assertAlmostEqual(infos[1]["received_volume"], 0.125, places=5)
        self.assertEqual([len(P.decompose()) for P in parts], [1, 1])

    def test_a_piece_of_a_real_size_keeps_its_chain(self) -> None:
        # a chain that reaches the last part in two places keeps both
        two = below(3) + cube((8, 8, -1), (11, 11, 2))
        parts, infos = ms.divide_last(self.last, [two], SLIVER)
        self.assertEqual((infos[0]["bodies"], infos[0]["slivers"]), (2, 0))
        self.assertAlmostEqual(parts[0].volume(), 300.0 + 8.0, places=3)
        self.assertFills(parts, self.last)

    def test_a_fragment_that_touches_only_its_own_part_stays(self) -> None:
        main, bit = cube((0, 0, 0), (4, 4, 4)), cube((4, 1, 1), (4.5, 1.5, 1.5))
        raw = [ms.concat_manifolds([main, bit]), cube((20, 0, 0), (24, 4, 4))]      # (side by side, not merged)
        self.assertEqual(len(raw[0].decompose()), 2)
        dropped, lost = ms.finish_parts(raw, SLIVER)                  # as the other passes do it
        self.assertAlmostEqual(lost[0]["dropped_volume"], 0.125, places=5)
        kept, infos = ms.finish_parts(raw, SLIVER, own_last=True)     # as divide_last does
        self.assertAlmostEqual(kept[0].volume(), 64.125, places=4)
        self.assertEqual((infos[0]["dropped_volume"], infos[0]["slivers"]), (0.0, 0))
        self.assertAlmostEqual(kept[1].volume(), dropped[1].volume(), places=6)

    def test_a_film_without_volume_is_left_out(self) -> None:
        body = cube((0, 0, 0), (4, 4, 4))
        flat = ms.to_manifold(np.array([[1, 1, 0.5], [1.1, 1, 0.5], [1, 1.1, 0.5], [1.05, 1.05, 0.500002]],
                                       dtype=np.float32),
                              np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]), "a film")
        self.assertLess(abs(flat.volume()), ms.FILM_VOLUME)
        filmed = ms.concat_manifolds([body, flat])
        self.assertEqual(len(filmed.decompose()), 2)
        with mock.patch.object(ms, "finish_parts", return_value=([filmed, body], [{}, {}])):
            parts, infos = ms.divide_last(self.last, [below(3)], SLIVER)
        self.assertEqual([i["films"] for i in infos], [1, 0])
        self.assertEqual([len(P.decompose()) for P in parts], [1, 1])
        self.assertAlmostEqual(parts[0].volume(), 64.0, places=4)


@unittest.skipUnless(HAS_MESH_LIBS, "needs trimesh, manifold3d and scipy")
class PointsInTests(unittest.TestCase):
    def test_a_point_the_ray_test_misses_is_settled_exactly(self) -> None:
        box = cube((0, 0, 0), (2, 2, 2))
        P = np.array([[1, 1, 1], [0.5, 1.5, 0.3], [3, 1, 1]], dtype=float)
        want = [True, True, False]
        with mock.patch.object(ms, "contains_once", return_value=np.array([False, True, True])):
            self.assertEqual(ms.points_in(box, P, want).tolist(), want)
        self.assertEqual(ms.points_in(box, P, want).tolist(), want)

    def test_no_points_and_no_solid(self) -> None:
        self.assertEqual(ms.points_in(cube((0, 0, 0), (1, 1, 1)), [], []).tolist(), [])
        self.assertEqual(ms.points_in(ms.mf.Manifold(), [[0, 0, 0]], [True]).tolist(), [False])

    def test_each_stick_is_looked_for_in_its_own_chain_s_part(self) -> None:
        # chain A left of x = 5, chain B right of it; the third stick is B's but lies on A's side,
        # and the fourth was never made
        parts = [cube((0, 0, 0), (5, 10, 10)), cube((5, 0, 0), (10, 10, 10))]
        tips = [(1, 5, 9), (8, 5, 9), (2, 5, 9), (9, 5, 9)]
        bonds = dict(blob_xyz=[list(t) for t in tips], rest_xyz=[[x, y, z - 1.4] for x, y, z in tips],
                     rest_atom=["A:1@C5'", "B:1@C5'", "B:2@C3'", "B:3@C3'"])
        records = [dict(status=s) for s in ("stick", "stick+ball", "stick", "skipped")]
        self.assertEqual(ms.sticks_by_chain(parts, ["A", "B"], bonds, records), [(1, 1), (1, 2)])


@unittest.skipUnless(HAS_MESH_LIBS, "needs trimesh, manifold3d and scipy")
class ChainFieldsTests(unittest.TestCase):
    """chain_fields with ChimeraX's side played by STL files, some of them broken."""

    def run_with(self, broken, ks, chains=2):
        calls, tmp = [], self.enterContext(tempfile.TemporaryDirectory())

        def fake(exe, params, work, phase):
            K = params["ks"][0]
            calls.append((phase, K, params["peel_only"], params["blobs"], params["export_ref"], params["others"]))
            files = {}
            for n, lab in enumerate(["S1"] + [f"H{k}" for k in range(2, chains)], 1):
                V, F = ms.arrays(cube((0, 0, 0), (n, 2, 2)))
                files[lab] = os.path.join(tmp, f"{lab}_{K:g}.stl")
                ms.export_stl(V, F[:-1] if (K, lab) in broken else F, files[lab])
            return dict(files=dict(fields={ms.field_key(K): {"0.120000": files}}), whole_crc="x")

        with mock.patch.object(ms, "run_chimerax", side_effect=fake), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            result = ms.chain_fields("cx", dict(pdb="m.pdb", blobs=True), dict(parts=[["C"]] * chains, others=[7]),
                                     0.12, ks, tmp)
        return result, calls, out.getvalue()

    def enterContext(self, cm):                 # (unittest's own is new in Python 3.11)
        value = cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        return value

    def test_the_first_clean_k_is_taken(self) -> None:
        (solids, K, man), calls, _ = self.run_with(broken=set(), ks=[14.8, 11.1])
        self.assertEqual((K, len(solids), len(calls)), (14.8, 1, 1))
        self.assertAlmostEqual(solids[0].volume(), 4.0, places=5)
        self.assertEqual(calls[0], ("chains", 14.8, True, False, False, [7]))
        self.assertEqual(man["whole_crc"], "x")

    def test_a_field_with_a_hole_sends_it_to_the_next_k(self) -> None:
        (solids, K, _), calls, said = self.run_with(broken={(14.8, "H2")}, ks=[14.8, 11.1, 18.5], chains=3)
        self.assertEqual((K, len(solids)), (11.1, 2))
        self.assertEqual([c[:2] for c in calls], [("chains", 14.8), ("chains_2", 11.1)])
        self.assertIn("K = 14.8 gives no clean boundary between the chains (H2: 3open); trying the next", said)

    def test_no_clean_k_is_an_error_that_says_what_to_try(self) -> None:
        with self.assertRaisesRegex(ms.SplitError, r"no clean boundary.*K 14\.8 \(S1: 3open\); K 11\.1.*--k or another"):
            self.run_with(broken={(14.8, "S1"), (11.1, "S1")}, ks=[14.8, 11.1])


class NameTests(unittest.TestCase):
    def test_the_parts_are_named_after_the_last_part_and_the_chain(self) -> None:
        self.assertEqual(ms.chain_part_labels("rest", ["A", "B"]), ["restA", "restB"])
        self.assertEqual(ms.chain_part_labels("body", ["AA", "1"]), ["bodyAA", "body1"])
        self.assertEqual(ms.chain_part_labels("A_or_B", ["A", "B"]), ["A_or_B_A", "A_or_B_B"])
        self.assertEqual(ms.chain_part_labels("rest", ["A", ""]), ["restA", "rest_blank"])
        self.assertEqual(ms.chain_part_labels("rest", ["*"]), ["rest"])      # safe in a file name

    def test_the_texts_name_the_range(self) -> None:
        self.assertEqual((ms.last_names(3), ms.last_names(3, 2), ms.last_names(2, 3)), ("P3", "P3-P4", "P2-P4"))
        self.assertEqual(ms.blob_names(2), "P1 is its own molmap surface, and P2 is")
        self.assertEqual(ms.blob_names(4), "P1-P3 are each their own molmap surface, and P4 is")
        self.assertEqual(ms.blob_names(3, 2), "P1-P2 are each their own molmap surface, and P3-P4 are")

    def test_the_note_on_filaments_counts_the_new_parts(self) -> None:
        self.assertEqual(ms.filament_note(3, True), [])
        self.assertEqual(ms.filament_note(4, False), [])
        self.assertEqual(ms.filament_note(4, True), ["4 parts and the pads (if any are written) need up to 5 "
                                                     "filaments -- more than one 4-slot AMS"])
        self.assertEqual(ms.filament_note(6, False), ["6 parts need 6 filaments -- more than one 4-slot AMS"])


class OptionTests(unittest.TestCase):
    def test_it_is_off_by_default(self) -> None:
        parser = ms.build_parser()
        self.assertFalse(parser.parse_args(["m.pdb", "--blobs"]).rest_by_chain)
        self.assertTrue(parser.parse_args(["m.pdb", "--blobs", "--rest-by-chain"]).rest_by_chain)

    def test_without_blob_parts_it_is_a_usage_error(self) -> None:
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    ms.main(["x.pdb", "--rest-by-chain", "--out=" + os.path.join(tmp, "out")])
            self.assertFalse(os.path.exists(os.path.join(tmp, "out")))        # nothing made
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--rest-by-chain goes with --blobs", err.getvalue())

    def test_the_window_gets_it_from_the_command_line(self) -> None:
        seen = {}
        with mock.patch.object(ms, "run_gui",
                               side_effect=lambda prefill=None, selftest=None: seen.update(prefill) or 0):
            self.assertEqual(ms.main(["x.pdb", "--gui", "--blobs", "--rest-by-chain"]), 0)
        self.assertIs(seen["rest_by_chain"], True)


class WindowRuleTests(unittest.TestCase):
    def test_the_box_needs_blob_parts_and_is_never_ticked_for_the_user(self) -> None:
        for parts_by in ("chains", "selections"):
            with self.subTest(parts_by=parts_by):
                self.assertNotIn("rest_by_chain", ms.gui_usable(set(), parts_by))
                was = ms.gui_usable(set(), parts_by)
                ticked, usable = ms.gui_settle({"blobs"}, parts_by, was)
                self.assertIn("rest_by_chain", usable)
                self.assertNotIn("rest_by_chain", ticked)
                ticked, usable = ms.gui_settle(ticked | {"rest_by_chain"}, parts_by, usable)
                self.assertIn("rest_by_chain", ticked)
                ticked, _ = ms.gui_settle(ticked - {"blobs"}, parts_by, usable)       # Blob parts off: off too
                self.assertNotIn("rest_by_chain", ticked)

    def test_it_has_an_explanation_with_a_valid_example(self) -> None:
        title, prose, example = ms.HELP["rest_by_chain"]
        self.assertIn(("rest_by_chain", title, False), ms.GUI_OPTIONS)
        self.assertIn("--rest-by-chain", prose)
        typed = [piece for piece, is_code in ms.example_segments(example) if is_code]
        self.assertEqual([p["label"] for p in ms.parse_selection_parts(typed)], ["phosA", "phosB", "rest"])


if __name__ == "__main__":
    unittest.main()
