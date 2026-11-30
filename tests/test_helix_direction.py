"""Curve It V3_20's helix direction (--helix-direction forward | reverse | legacy).

forward, the default, runs the lowest chain (A before B; A-Z, then a-z, then 0-9) from its lowest
to its highest residue number along the curve, so its first residue goes to the start of the curve,
whichever way the input helix points; reverse runs it the other way; legacy keeps the principal
axis's sign as numpy returns it (V3_19 and earlier). Get phase (V5_2) and Reverse Curve It (1.2.0)
must use the same direction. Templates are generated here, so this test needs no local fixtures.
"""

import argparse
import contextlib
import io
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

import curve_it
from curve_it_lib import get_curve_it_phaseV5_2 as phase_tool
from curve_it_lib import reverse_curve_it as reverse

NAMES = ["P", "OP1", "OP2", "C1'", "C2'", "O4'", "N1", "C2", "N3"]
OFFSETS = np.array([[7, 0, -.3], [8, .7, .2], [7.5, -1, .1], [5, 0, -.5], [5.8, 1, .1],
                    [4.5, .6, .7], [1.5, 0, .1], [2.5, 1, .1], [3.5, -.5, .1]])


def helix_pdb(strands, n=30, flip=False, shift=(5.0, -2.0, 3.0)):
    """A toy straight duplex along +z (or -z with flip, turned 180 deg about x).

    strands: (chain ID, residue number at each height i = 0..n-1) for each strand; the second
    strand sits half a turn round. Atoms are written strand by strand, heights upward.
    """
    lines = []
    for k, (chain, number) in enumerate(strands):
        for i in range(n):
            phase = 2 * np.pi * i / 10.5 + (np.pi if k % 2 else 0.0)
            c, s = np.cos(phase), np.sin(phase)
            rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            for name, offset in zip(NAMES, OFFSETS):
                xyz = offset @ rot + [0, 0, 3.4 * i]
                if flip:
                    xyz = xyz * [1, -1, -1]
                lines.append(curve_it.format_fake_pdb_atom_line(
                    len(lines) + 1, name, "DA", chain, number(i), xyz + shift, name[0]))
    return "\n".join(lines) + "\nEND\n"


def duplex(n=30, chains=("A", "B"), flip=False):
    """Chain 1 numbered 1..n upward, chain 2 numbered antiparallel (residue 1 at the top)."""
    return helix_pdb([(chains[0], lambda i: i + 1), (chains[1], lambda i: n - i)], n, flip)


OPEN_CURVE = np.column_stack([40 * np.sin(np.linspace(0, 1.2, 160)), np.zeros(160),
                              np.linspace(0, 120, 160)])


def run(template, direction, curve=OPEN_CURVE, path_type="open", phase=0.0,
        scale_mode="curve_to_helix"):
    atoms = curve_it.parse_pdb_atoms(template)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        xyz, mapped, _ = curve_it.embed_helix_on_curve(
            atoms, curve, path_type=path_type, helix_phase=phase, scale_mode=scale_mode,
            helix_direction=direction)
    return atoms, xyz, mapped, out.getvalue()


def station(atoms, xyz, mapped, chain, resseq):
    """Index of the curve point nearest the residue's mapped centroid."""
    idx = [i for i, a in enumerate(atoms) if a.chain_id.strip() == chain and a.res_seq == resseq]
    centroid = xyz[idx].mean(axis=0)
    return int(np.argmin(np.linalg.norm(mapped - centroid, axis=1)))


class ForwardAndReverseTests(unittest.TestCase):
    def test_forward_starts_chain_a_residue_1_whichever_way_the_input_points(self):
        n = 30
        for flip in (False, True):
            with self.subTest(flip=flip):
                atoms, xyz, mapped, log = run(duplex(n, flip=flip), "forward")
                stations = [station(atoms, xyz, mapped, "A", r) for r in range(1, n + 1)]
                self.assertTrue(np.all(np.diff(stations) > 0), "chain A must run with the curve")
                self.assertLess(stations[0], 10)
                self.assertGreater(stations[-1], len(mapped) - 11)
                self.assertIn("forward: chain A from residue 1 to 30", log)

    def test_reverse_runs_the_other_way(self):
        n = 30
        for flip in (False, True):
            with self.subTest(flip=flip):
                atoms, xyz, mapped, log = run(duplex(n, flip=flip), "reverse")
                stations = [station(atoms, xyz, mapped, "A", r) for r in range(1, n + 1)]
                self.assertTrue(np.all(np.diff(stations) < 0), "chain A must run against the curve")
                self.assertGreater(stations[0], len(mapped) - 11)
                self.assertIn("reverse: against chain A from residue 1 to 30", log)

    def test_legacy_keeps_the_principal_axis_sign(self):
        for flip in (False, True):
            template = duplex(30, flip=flip)
            atoms = curve_it.parse_pdb_atoms(template)
            coords = np.vstack([a.coord for a in atoms])
            _, eig_axis = curve_it.principal_axis(coords)
            _, axis, _, _, _ = curve_it.compute_helix_local_coords(coords)
            np.testing.assert_array_equal(axis, eig_axis)
            toward, note = curve_it.helix_direction_hint(atoms, coords, "legacy")
            self.assertIsNone(toward)
            self.assertIn("legacy", note)
            legacy = run(template, "legacy")[1]
            same_as = [name for name in ("forward", "reverse")
                       if np.array_equal(legacy, run(template, name)[1])]
            self.assertEqual(len(same_as), 1, "legacy must equal forward or reverse exactly")

    def test_closed_curve_puts_residue_1_at_the_seam(self):
        t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        ring = np.column_stack([60 * np.cos(t), np.zeros_like(t), 60 * np.sin(t)])
        n = 42
        for flip in (False, True):
            atoms, xyz, mapped, _ = run(duplex(n, flip=flip), "forward", curve=ring,
                                        path_type="closed")
            first = station(atoms, xyz, mapped, "A", 1)
            second = station(atoms, xyz, mapped, "A", 2)
            self.assertLess(min(first, len(mapped) - first), 6)
            self.assertGreater((second - first) % len(mapped), 0)
            self.assertLess((second - first) % len(mapped), len(mapped) // 4)


class ReferenceChainTests(unittest.TestCase):
    def test_lowest_chain_wins_not_the_first_in_the_file(self):
        # Chain C comes first and runs upward; chain B (the lowest letter) has residue 1 on top.
        n = 30
        atoms, xyz, mapped, log = run(duplex(n, chains=("C", "B")), "forward")
        self.assertIn("chain B from residue 1 to 30", log)
        self.assertLess(station(atoms, xyz, mapped, "B", 1), 10)
        self.assertGreater(station(atoms, xyz, mapped, "C", 1), len(mapped) - 11)

    def test_uppercase_before_lowercase_before_digits(self):
        self.assertEqual(sorted(["1", "a", "Z", "B", " ", "b"], key=curve_it.chain_sort_key),
                         ["B", "Z", "a", "b", "1", " "])
        n = 20
        log = run(duplex(n, chains=("a", "Z")), "forward")[3]
        self.assertIn("chain Z from residue 1 to 20", log)

    def test_single_residue_chains_are_passed_over(self):
        n = 20
        ion = curve_it.format_fake_pdb_atom_line(1, "MG", "MG", "A", 1, np.array([30.0, 0, 30]), "MG")
        template = ion + "\n" + duplex(n, chains=("B", "C"))
        log = run(template, "forward")[3]
        self.assertIn("chain B from residue 1 to 20", log)

    def test_hairpin_starts_at_its_first_residue(self):
        # One chain up (1..n) and back down (n+1..2n): residues 1 and 2n sit at the same end.
        n = 24
        template = helix_pdb([("A", lambda i: i + 1), ("A", lambda i: 2 * n - i)], n, flip=True)
        atoms, xyz, mapped, log = run(template, "forward")
        self.assertIn("towards the helix centre", log)
        self.assertLess(station(atoms, xyz, mapped, "A", 1), 10)
        atoms, xyz, mapped, _ = run(template, "reverse")
        self.assertGreater(station(atoms, xyz, mapped, "A", 1), len(mapped) - 11)


class GetPhaseAgreesTests(unittest.TestCase):
    def test_same_hint_as_curve_it(self):
        templates = [duplex(30), duplex(30, flip=True), duplex(30, chains=("C", "B")),
                     helix_pdb([("A", lambda i: i + 1), ("A", lambda i: 48 - i)], 24)]
        for template in templates:
            a1 = curve_it.parse_pdb_atoms(template)
            a2 = phase_tool.parse_pdb_atoms_from_text(template)
            coords = np.vstack([a.coord for a in a1])
            for mode in curve_it.HELIX_DIRECTIONS:
                v1, n1 = curve_it.helix_direction_hint(a1, coords, mode)
                v2, n2 = phase_tool.helix_direction_hint(a2, coords, mode)
                self.assertEqual(n1, n2)
                if v1 is None:
                    self.assertIsNone(v2)
                else:
                    np.testing.assert_array_equal(v1, v2)

    def test_phase_lands_where_get_phase_says_in_each_direction(self):
        # Get phase's helix_phase must turn the chosen atom to the target in a Curve It run that
        # uses the same direction; with the other direction it generally does not.
        template = duplex(30, flip=True)
        with tempfile.TemporaryDirectory() as tmp:
            pdb = Path(tmp) / "helix.pdb"
            xyz_file = Path(tmp) / "curve.xyz"
            pdb.write_text(template)
            np.savetxt(xyz_file, OPEN_CURVE, fmt="%.6f")
            atoms = curve_it.parse_pdb_atoms(template)
            target_atom = next(i for i, a in enumerate(atoms) if a.chain_id == "A"
                               and a.res_seq == 9 and a.atom_name == "P")
            for mode in ("forward", "reverse", "legacy"):
                with self.subTest(mode=mode):
                    args = phase_tool.build_arg_parser().parse_args([
                        str(pdb), str(xyz_file), "--chain", "A", "--resseq", "9", "--atom-name", "P",
                        "--scale-mode", "curve_to_helix", "--path-type", "open",
                        "--target-mode", "custom_vector", "--custom-vector", "1,2,0.5",
                        "--helix-direction", mode])
                    with contextlib.redirect_stdout(io.StringIO()):
                        report = phase_tool.compute_phase(args)
                    phase = float(re.search(r"Curve It --helix_phase \(deg\): ([-\d.]+)", report).group(1))
                    axis_point = np.array(re.search(
                        r"Mapped local-axis point for selected atom \(A\): (\S+) (\S+) (\S+)",
                        report).groups(), dtype=float)
                    target = np.array(re.search(r"Projected target unit vector: (\S+) (\S+) (\S+)",
                                                report).groups(), dtype=float)
                    if mode != "forward":
                        self.assertIn(f"--helix-direction {mode}", report)
                    _, xyz, _, _ = run(template, mode, phase=phase)
                    offset = xyz[target_atom] - axis_point
                    cosine = offset @ target / np.linalg.norm(offset)
                    self.assertGreater(cosine, np.cos(np.radians(0.5)))
                    self.assertLess(np.linalg.norm(offset), 10.0)
                    # The same phase in a run going the other way puts the atom far from that point.
                    other = "reverse" if mode == "forward" else "forward"
                    if np.array_equal(run(template, other)[1], run(template, mode)[1]):
                        continue            # legacy happens to equal this one
                    _, xyz_other, _, _ = run(template, other, phase=phase)
                    self.assertGreater(np.linalg.norm(xyz_other[target_atom] - axis_point), 20.0)


class ReverseCurveItTests(unittest.TestCase):
    def curved_file(self, template, direction, remarks=True):
        atoms, xyz, mapped, _ = run(template, direction)
        lines = []
        if remarks:
            lines += curve_it.build_generation_remarks(
                "template.pdb", "curve.xyz", "curve_to_helix", "open", 0.0, 0.0, "centroid", 0.0,
                "none", 200, 0, helix_direction=direction)
        lines += [curve_it.update_pdb_line_coords(a.line, p) for a, p in zip(atoms, xyz)]
        return "\n".join(lines) + "\nEND\n", mapped

    def test_remark_records_the_direction(self):
        remarks = "\n".join(curve_it.build_generation_remarks(
            "t.pdb", "c.xyz", "curve_to_helix", "open", 0, 0, "centroid", 0, "none", 200, 0,
            helix_direction="reverse"))
        self.assertIn("helix_direction=reverse", remarks)

    def test_round_trip_follows_the_remark(self):
        template = duplex(30, flip=True)
        for direction in ("forward", "reverse"):
            with self.subTest(direction=direction):
                curved, mapped = self.curved_file(template, direction)
                result = reverse.recover_curve(curved, template)
                self.assertEqual(result.helix_direction, direction)
                self.assertEqual(result.direction_source, "metadata")
                # Recovered samples run the way the template curve ran.
                self.assertLess(np.linalg.norm(result.points[0] - mapped[0]),
                                np.linalg.norm(result.points[0] - mapped[-1]))

    def test_old_remarks_mean_legacy_and_no_remarks_mean_forward(self):
        template = duplex(30, flip=True)
        curved, _ = self.curved_file(template, "legacy")
        old = curved.replace("REMARK 900 Options: helix_direction=legacy.\n", "")
        self.assertNotIn("helix_direction", old)
        self.assertEqual(reverse.recover_curve(old, template).helix_direction, "legacy")
        bare, _ = self.curved_file(template, "forward", remarks=False)
        result = reverse.recover_curve(bare, template)
        self.assertEqual(result.helix_direction, "forward")
        self.assertIn("default", result.direction_source)
        self.assertEqual(reverse.recover_curve(bare, template, helix_direction="reverse").helix_direction,
                         "reverse")


def _can_open_display():
    # CURVE_IT_NO_GUI_TESTS=1 skips the window test without opening a window (as in test_vect_io.py).
    import os
    if os.environ.get("CURVE_IT_NO_GUI_TESTS"):
        return False
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        root.destroy()
    except Exception:
        return False
    return True


@unittest.skipUnless(_can_open_display(), "tkinter cannot open a display")
class WindowTests(unittest.TestCase):
    def test_mapping_parameters_offer_the_three_directions(self):
        import tkinter
        from tkinter import ttk
        from unittest import mock

        def widgets(widget):
            yield widget
            for child in widget.winfo_children():
                yield from widgets(child)

        seen = {}

        def check(root):
            cards = {str(w.cget("text")): w for w in widgets(root) if isinstance(w, ttk.Labelframe)}
            card = cards["Mapping parameters"]
            labels = {str(w.cget("text")): w for w in card.winfo_children() if isinstance(w, ttk.Label)}
            label = labels["Helix direction:"]
            row = int(label.grid_info()["row"])
            menus = [w for w in card.winfo_children() if isinstance(w, ttk.OptionMenu)
                     and int(w.grid_info()["row"]) == row]
            self.assertEqual(len(menus), 1)
            menu = menus[0]["menu"]
            seen["choices"] = [menus[0].nametowidget(menu).entrycget(i, "label")
                               for i in range(menus[0].nametowidget(menu).index("end") + 1)]
            seen["value"] = root.globalgetvar(menus[0].cget("textvariable"))
            hint_rows = [int(w.grid_info()["row"]) for w in card.winfo_children()
                         if isinstance(w, ttk.Label) and str(w.cget("text")).startswith("Hint:")]
            seen["hint_rows"] = hint_rows
            seen["row"] = row

        def fake_mainloop(root, _n=0):
            root.withdraw()
            try:
                root.update_idletasks()
                check(root)
            finally:
                root.destroy()

        with mock.patch.object(tkinter.Tk, "mainloop", fake_mainloop), \
                mock.patch("tkinter.messagebox.showerror") as showerror:
            curve_it.launch_gui()
        self.assertFalse(showerror.called, showerror.call_args)
        self.assertEqual(seen["choices"], list(curve_it.HELIX_DIRECTIONS))
        self.assertEqual(seen["value"], "forward")
        self.assertEqual(seen["hint_rows"], [seen["row"] + 1])


class CommandLineTests(unittest.TestCase):
    def test_cli_and_gui_command_carry_the_option(self):
        parser_help = io.StringIO()
        with contextlib.redirect_stdout(parser_help), self.assertRaises(SystemExit):
            curve_it.main(["--help"])
        self.assertIn("--helix-direction {forward,reverse,legacy}", parser_help.getvalue())
        self.assertEqual(curve_it.DEFAULT_HELIX_DIRECTION, "forward")
        self.assertEqual(curve_it.APP_VERSION, "V3_20")


if __name__ == "__main__":
    unittest.main()
