#!/usr/bin/env python3
"""
Curve It (CLI + GUI; holonomy compensation, group-wise mapping, scale-anchor
control, path-start control, and axial twist control).

This script takes:
    (1) a PDB file containing a roughly straight DNA/RNA helix, protein helix,
        or other filament-like PDB structure, and
    (2) optionally, a curve file defining a 3D curve: coordinate XYZ/txt,
        molecular XYZ, or Geomview VECT.

It produces a new PDB in which the structure has been "bent" so that its
principal axis follows the curve.

If the curve file is omitted, a default planar circular ring is used
as the curve.

Curve interpolation (optional):
    You can optionally interpolate/resample the input curve points *before*
    embedding the helix. Two modes are supported:
        (1) interp_mode='n': resample to exactly n points evenly spaced along
            the curve by arc length.
        (2) interp_mode='p': insert p equally spaced points between every pair
            of adjacent input points.
    (CLI: --interp-mode {none,n,p} with --interp-n / --interp-p;
     GUI: see the 'Curve parameters' section.)

Two modes:
    - CLI mode (default when enough arguments are provided):
        behaves like the original curve_na.py, controlled by command-line options.
    - GUI mode (when no arguments or only --gui/-g are given):
        opens a simple Tkinter GUI where you can:
            * Choose the helix PDB file and see the estimated helix axis length.
            * Choose the curve file (XYZ/txt or VECT) and see its length, total curvature,
              and writhe (if curvature tools are available).
            * View the 3D curve using the view_xyzV3.py plotting code (if importable),
              with its components in the viewer's own colours or the DiLiuLab palette.
            * Adjust all mapping parameters (scale-mode, scale-anchor, path-type,
              helix_phase, twist, path-start).
            * Run the embedding and write the output PDB.

Geometry:
- The straight helix is decomposed into an axis coordinate (along its principal
  component) plus a radial offset in an orthonormal basis.
- The input curve is parametrized by arc length and equipped with a
  rotation-minimizing (parallel transport / Bishop) frame.
- Each atom group is treated as a rigid body: nucleic acid residues use
  phosphate/sugar/base groups, while protein and other residues are grouped
  residue-by-residue. The group center along the input axis is mapped to the
  curve, and all atoms in the group are transformed using the same local frame,
  preserving their internal geometry.
- For closed paths with numeric --scale-mode or --scale-mode none, holonomy of
  the frame is compensated per wrap to avoid twist discontinuities at the seam.

Inputs (CLI mode):
    helix_pdb: PDB file with a straight DNA/RNA helix, protein helix, or other
               filament-like structure (required in CLI)
    curve_xyz: XYZ-like file with curve points (optional)
               If omitted, a default ring curve is used.
    output_pdb: Output PDB file (optional, via -o/--output-pdb)

Scaling options (via --scale-mode / GUI):
    - 'curve_to_helix' (default):
        scale the curve so its length matches the helix axis length.
    - 'none':
        do not scale the PDB/helix or the curve; map the PDB/helix with its
        native axial spacing. For open curves, the curve must be at least as
        long as the PDB/helix principal-axis length, and only the needed
        initial curve portion is used. For closed curves, periodic wrapping is
        allowed.
    - 'helix_to_curve':
        keep the curve unchanged and distribute the PDB/helix over the full
        curve length.
    - <positive number, in Å>:
        scale the curve so its length equals this number, but **do not remap
        the helix to fill that length**; helix spacing is preserved and
        mismatches appear as gaps/overlaps (possibly clashes).

Scaling anchor (via --scale-anchor / GUI):
    - 'centroid' (default):
        scale the curve about its own centroid (center of mass of the points).
        This preserves the overall position of the path while changing its size.
    - 'origin':
        scale the curve about (0, 0, 0).
    - 'x,y,z':
        scale the curve about an explicit point in Å, e.g. '0,0,0' or '10,0,0'.
        The chosen anchor point stays fixed in space during scaling.

Path start (via --path-start / GUI):
    - For closed curves, a value between 0.0 and 1.0 (default 0.0) that controls
      where along the loop the helix starts to be embedded, i.e. where the PDB
      connectivity break lies on the loop. 0.0 uses the first point in the
      XYZ file as the seam; 0.25 places the seam one quarter of the way
      around the loop, etc. For open paths this option is ignored.

Additional behavior:
    - If a user-supplied curve file is rescaled ('curve_to_helix' or a
      numeric --scale-mode that changes length), a rescaled XYZ file is written
      alongside the original, named '<curve_basename>_rescaled.ext'. Its body
      is always plain coordinate rows, so a VECT input gets a '.xyz' sidecar.
    - '--helix_phase ANGLE' (degrees) rotates the helix cross-sections about
      their own axis before embedding.
    - '--twist ANGLE' (degrees) applies an additional linear twist of the helix
      about its own axis along its length before embedding. Positive values
      twist right-handed, negative values twist left-handed.
    - For closed paths with numeric --scale-mode or --scale-mode none, holonomy
      of the frame is compensated per lap to eliminate twist jumps.
    - If curve_it_lib/cal_xyz_total_curvature_writheV2.py is importable, the total curvature
      and writhe of the (scaled) curve are reported for closed paths, and
      are also shown in the GUI for loaded curves (assuming closed). The
      total curvature is the turning-angle sum of the polyline for
      polygon-like curves and wherever the periodic spline overshoots that
      sum, and the periodic spline curvature otherwise; the report names
      the estimator.

CLI examples:
    python curve_it.py helix.pdb
    python curve_it.py helix.pdb curve.xyz
    python curve_it.py helix.pdb curve.xyz --scale-mode none
    python curve_it.py helix.pdb curve.xyz --scale-mode helix_to_curve
    python curve_it.py helix.pdb curve.xyz --path-type closed --scale-mode 340.0
    python curve_it.py helix.pdb curve.xyz --scale-mode curve_to_helix --scale-anchor origin
    python curve_it.py helix.pdb curve.xyz --scale-mode 340.0 --scale-anchor 0,0,0
    python curve_it.py helix.pdb curve.xyz --helix_phase 90.0
    python curve_it.py helix.pdb curve.xyz --twist 360.0
    python curve_it.py --gui
    python curve_it.py  # (GUI mode, equivalent to --gui)

GUI usage:
    Simply run without arguments:
        python curve_it.py
    or
        python curve_it.py --gui
"""

import argparse
import contextlib
import io
import os
import shlex
import sys
import tempfile
import textwrap
from typing import List, Tuple, Dict, Optional, Any

import numpy as np

APP_NAME = "curve_it"
APP_VERSION = "V3_20"

# Which way the helix runs along the curve (see helix_direction_hint).
HELIX_DIRECTIONS = ("forward", "reverse", "legacy")
DEFAULT_HELIX_DIRECTION = "forward"
APP_TITLE = "AZBMOST Package Module #3 - Curve It: Sculpt PDB Structures Along Any 3D Curve"


# Optional import of Geomview VECT support.  It is only reached by .vect
# input or output, so a missing vect_io.py costs that format and nothing else.
try:
    from curve_it_lib import vect_io  # noqa: F401
    HAVE_VECT_IO = True
except Exception:
    vect_io = None  # type: ignore[assignment]
    HAVE_VECT_IO = False

VECT_MISSING_MESSAGE = (
    "This is a Geomview VECT file, which needs curve_it_lib/vect_io.py. "
    "Make sure that file is present beside curve_it.py."
)


# Optional import of the shared DiLiuLab figure palette (assets/
# diliulab_colors.json, read through lab_colors.py).  It only offers extra
# colours, so a missing lab_colors.py leaves every Palette menu at default.
try:
    from curve_it_lib import lab_colors  # noqa: F401
except Exception:
    lab_colors = None  # type: ignore[assignment]

LAB_COLORS_MISSING_MESSAGE = (
    "The DiLiuLab palette needs curve_it_lib/lab_colors.py. "
    "Make sure that file is present beside curve_it.py."
)


# Optional import of curve interpolation helper.
try:
    from curve_it_lib import interpolate_xyz  # noqa: F401
    HAVE_INTERPOLATE_XYZ = True
    # One shared corner threshold, so Curve It and svg2xyz cannot drift apart.
    DEFAULT_MIN_CORNER_ANGLE = interpolate_xyz.DEFAULT_MIN_CORNER_ANGLE
except Exception:
    HAVE_INTERPOLATE_XYZ = False
    # Only reached when the helper is missing, in which case interpolation
    # raises anyway; the value just has to exist for the argument parser.
    DEFAULT_MIN_CORNER_ANGLE = 20.0


# Optional import of curvature & writhe utilities + smoothing support
try:
    from curve_it_lib.cal_xyz_total_curvature_writheV2 import (
        calculate_polyline_writhe,
        fit_spline_and_calculate_curvature,
    )
    from scipy.signal import savgol_filter
    HAVE_CURVATURE_WRITHE = True
except Exception:
    HAVE_CURVATURE_WRITHE = False

# The optional Matplotlib viewer is imported lazily by the GUI so simple CLI
# commands such as --version do not trigger font/cache setup warnings.


class AtomRecord:
    """Container for an atom line, coordinates, and basic PDB metadata."""
    def __init__(
        self,
        line: str,
        coord: np.ndarray,
        atom_name: str,
        atom_name_norm: str,
        res_name: str,
        chain_id: str,
        res_seq: int,
        i_code: str,
        element: str,
    ):
        self.line = line
        self.coord = coord
        self.atom_name = atom_name          # raw atom name (trimmed)
        self.atom_name_norm = atom_name_norm  # normalized name (C1*,C1' -> C1')
        self.res_name = res_name
        self.chain_id = chain_id
        self.res_seq = res_seq
        self.i_code = i_code
        self.element = element  # guessed if not present in PDB


def normalize_atom_name(atom_name: str) -> str:
    """
    Normalize atom names:
    - strip spaces
    - uppercase
    - convert old '*' or '`' primes to "'"
    """
    name = atom_name.strip().upper()
    name = name.replace("*", "'").replace("`", "'")
    return name


def guess_element(line: str, atom_name_norm: str) -> str:
    """
    Guess element symbol from PDB line or atom name.
    Uses columns 77-78 if available; otherwise first letter in atom_name_norm.
    """
    elem = ""
    if len(line) >= 78:
        elem = line[76:78].strip()
    if not elem:
        letters = [c for c in atom_name_norm if c.isalpha()]
        if letters:
            elem = letters[0]
    return elem.upper()


def resource_path(filename: str) -> str:
    """Return a project resource path, including when bundled by PyInstaller."""
    base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, filename)


def parse_pdb_atoms(pdb_text: str) -> List[AtomRecord]:
    """
    Parse ATOM/HETATM records from a PDB string, extracting coordinates and
    basic metadata (atom name, residue, chain, element).

    Coordinates are taken from standard fixed-width columns (30:38, 38:46, 46:54).
    """
    atoms: List[AtomRecord] = []
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        coord = np.array([x, y, z], dtype=float)

        raw_name = line[12:16]
        atom_name = raw_name.strip()
        atom_name_norm = normalize_atom_name(atom_name)

        res_name = line[17:20].strip()
        chain_id = line[21].strip() if len(line) > 21 else ""
        res_seq_str = line[22:26] if len(line) > 26 else ""
        try:
            res_seq = int(res_seq_str.strip()) if res_seq_str.strip() else 0
        except ValueError:
            res_seq = 0
        i_code = line[26].strip() if len(line) > 26 else ""

        element = guess_element(line, atom_name_norm)

        atoms.append(
            AtomRecord(
                line.rstrip("\n"),
                coord,
                atom_name,
                atom_name_norm,
                res_name,
                chain_id,
                res_seq,
                i_code,
                element,
            )
        )
    return atoms


def first_token_is_integer(line: str) -> bool:
    """Return True if the first token in a line is an integer atom count."""
    parts = line.split()
    if not parts:
        return False
    try:
        int(parts[0])
        return len(parts) == 1
    except ValueError:
        return False


def parse_xyz_coordinate_line(line: str) -> Optional[List[float]]:
    """Return the first three numeric tokens in a coordinate line, if present."""
    floats: List[float] = []
    for tok in line.split():
        try:
            floats.append(float(tok))
        except ValueError:
            continue
        if len(floats) == 3:
            return floats
    return None


def curve_component_label(index: int) -> str:
    """Return spreadsheet-style labels: A, B, ..., Z, AA, AB, ..."""
    if index < 0:
        raise ValueError("Component index must be non-negative.")
    label = ""
    n = index
    while True:
        label = chr(ord("A") + (n % 26)) + label
        n = n // 26 - 1
        if n < 0:
            break
    return label


def curve_component_index(label: str) -> int:
    """Convert spreadsheet-style component labels to zero-based indices."""
    text = (label or "").strip().upper()
    if not text or not text.isalpha():
        raise ValueError(f"Invalid component label: {label!r}")
    value = 0
    for char in text:
        value = value * 26 + (ord(char) - ord("A") + 1)
    return value - 1


def describe_curve_components(components: List[np.ndarray]) -> str:
    """Return a compact description of parsed curve components."""
    parts = [
        f"{curve_component_label(i)}:{component.shape[0]}"
        for i, component in enumerate(components)
    ]
    return ", ".join(parts)


def combine_curve_components(components: List[np.ndarray],
                             indices: Optional[List[int]] = None) -> np.ndarray:
    """Concatenate selected components in file order into one polyline."""
    if indices is None:
        indices = list(range(len(components)))
    if not indices:
        raise ValueError("At least one curve component must be selected.")
    selected = [components[i] for i in indices]
    combined = np.vstack(selected)
    if combined.shape[0] < 2:
        raise ValueError("Selected curve component(s) must contain at least two points total.")
    return combined


def parse_curve_component_selection(selection: Optional[str], n_components: int) -> List[int]:
    """Parse component labels such as 'A,C' or 'A-C' into zero-based indices."""
    if n_components <= 0:
        raise ValueError("No curve components are available.")
    text = (selection or "all").strip()
    if not text or text.lower() in {"all", "*"}:
        return list(range(n_components))

    chosen: List[int] = []
    for token in text.replace(";", ",").replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_label, end_label = [part.strip() for part in token.split("-", 1)]
            start = curve_component_index(start_label)
            end = curve_component_index(end_label)
            if end < start:
                start, end = end, start
            chosen.extend(range(start, end + 1))
        else:
            chosen.append(curve_component_index(token))

    unique: List[int] = []
    for idx in sorted(chosen):
        if idx < 0 or idx >= n_components:
            max_label = curve_component_label(n_components - 1)
            bad_label = str(idx) if idx < 0 else curve_component_label(idx)
            raise ValueError(f"Component {bad_label} is out of range A-{max_label}.")
        if idx not in unique:
            unique.append(idx)
    if not unique:
        raise ValueError("No valid curve components were selected.")
    return unique


def format_curve_component_selection(indices: List[int]) -> str:
    """Return labels such as A,C,D for selected component indices."""
    return ",".join(curve_component_label(i) for i in indices)


def require_vect_io(xyz_text: str) -> bool:
    """True for VECT text, raising if the text is VECT but vect_io is absent.

    Detection is by the VECT magic word rather than by filename, so a .txt
    holding VECT is still read as VECT.  The raise matters: without it a VECT
    file would fall through to the coordinate reader and come back as the
    wrong curve rather than as an error.
    """
    if HAVE_VECT_IO:
        return vect_io.looks_like_vect(xyz_text)
    stripped = xyz_text.lstrip()
    if stripped[:4].upper() == "VECT":
        raise ValueError(VECT_MISSING_MESSAGE)
    return False


def read_vect_components_from_text(xyz_text: str) -> List[np.ndarray]:
    """Read the components of a VECT file, ignoring its closure and colours."""
    return read_vect_curves_from_text(xyz_text).components


def read_vect_curves_from_text(xyz_text: str) -> "vect_io.VectCurves":
    """Parse VECT text, raising a plain ValueError the GUI can show."""
    if not HAVE_VECT_IO:
        raise ValueError(VECT_MISSING_MESSAGE)
    curves = vect_io.read_vect_text(xyz_text)
    if sum(component.shape[0] for component in curves.components) < 2:
        raise ValueError("VECT file does not contain at least two 3D points.")
    return curves


def read_curve_closure_from_text(xyz_text: str) -> Optional[List[bool]]:
    """Return per-component closure when the file states it, else None.

    Only VECT records this.  A coordinate or molecular XYZ file leaves it
    unsaid, and this returns None rather than guessing, so that callers can
    tell "the file says open" apart from "the file does not say".
    """
    if not require_vect_io(xyz_text):
        return None
    return read_vect_curves_from_text(xyz_text).closed


def read_curve_closure(path: str) -> Optional[List[bool]]:
    """Per-component closure for a curve file on disk, or None if unstated."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return read_curve_closure_from_text(handle.read())
    except (OSError, ValueError):
        return None


def read_xyz_curve_components_from_text(xyz_text: str) -> List[np.ndarray]:
    """Read one or more curve components from XYZ-like text or VECT."""
    if require_vect_io(xyz_text):
        return read_vect_components_from_text(xyz_text)
    raw_lines = xyz_text.splitlines()
    nonempty_indices = [i for i, line in enumerate(raw_lines) if line.strip()]
    if not nonempty_indices:
        raise ValueError("XYZ file does not contain readable lines.")

    start_index = nonempty_indices[0]
    if first_token_is_integer(raw_lines[start_index]):
        atom_count = int(raw_lines[start_index].strip())
        data_lines = raw_lines[start_index + 2:start_index + 2 + atom_count]
        pts: List[List[float]] = []
        for line in data_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("!"):
                continue
            point = parse_xyz_coordinate_line(stripped)
            if point is not None:
                pts.append(point)
        if len(pts) < 2:
            raise ValueError("XYZ file does not contain at least two 3D points.")
        return [np.array(pts, dtype=float)]

    components: List[np.ndarray] = []
    current: List[List[float]] = []
    for line in raw_lines[start_index:]:
        stripped = line.strip()
        if not stripped:
            if current:
                components.append(np.array(current, dtype=float))
                current = []
            continue
        if stripped.startswith("#") or stripped.startswith("!"):
            continue
        point = parse_xyz_coordinate_line(stripped)
        if point is not None:
            current.append(point)
    if current:
        components.append(np.array(current, dtype=float))
    components = [component for component in components if component.shape[0] > 0]
    if not components or sum(component.shape[0] for component in components) < 2:
        raise ValueError("XYZ file does not contain at least two 3D points.")
    return components


def read_xyz_curve_components_from_text_as(xyz_text: str, input_format: str = "auto") -> List[np.ndarray]:
    """Read curve text as auto, coordinate XYZ/txt, molecular XYZ, or VECT."""
    fmt = (input_format or "auto").strip().lower()
    if fmt in {"auto", ""}:
        return read_xyz_curve_components_from_text(xyz_text)
    if fmt in {"vect", "geomview", "geomview_vect"}:
        if not HAVE_VECT_IO:
            raise ValueError(VECT_MISSING_MESSAGE)
        if not vect_io.looks_like_vect(xyz_text):
            raise ValueError("VECT input must begin with the word VECT.")
        return read_vect_components_from_text(xyz_text)
    if fmt not in {"coordinate", "coordinate_xyz", "plain", "plain_xyz", "molecular", "molecular_xyz"}:
        raise ValueError(f"Unsupported curve input format: {input_format}")

    # Reading VECT as coordinate or molecular XYZ silently yields the counts
    # line and the trailing colours as if they were points, so it is refused
    # rather than allowed to produce a curve with garbage at both ends.
    if HAVE_VECT_IO and vect_io.looks_like_vect(xyz_text):
        raise ValueError(
            "This is a Geomview VECT file. Choose the VECT input format; "
            "read as %s its counts and colours would be taken for points."
            % ("molecular XYZ" if fmt.startswith("molecular") else "coordinate XYZ"))

    raw_lines = xyz_text.splitlines()
    nonempty_indices = [i for i, line in enumerate(raw_lines) if line.strip()]
    if not nonempty_indices:
        raise ValueError("XYZ file does not contain readable lines.")

    start_index = nonempty_indices[0]
    if fmt in {"molecular", "molecular_xyz"}:
        if not first_token_is_integer(raw_lines[start_index]):
            raise ValueError("Molecular XYZ input must start with an atom-count line.")
        atom_count = int(raw_lines[start_index].strip().split()[0])
        data_lines = raw_lines[start_index + 2:start_index + 2 + atom_count]
        pts: List[List[float]] = []
        for line in data_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("!"):
                continue
            point = parse_xyz_coordinate_line(stripped)
            if point is not None:
                pts.append(point)
        if len(pts) < 2:
            raise ValueError("Molecular XYZ input does not contain at least two 3D points.")
        return [np.array(pts, dtype=float)]

    components: List[np.ndarray] = []
    current: List[List[float]] = []
    for line in raw_lines[start_index:]:
        stripped = line.strip()
        if not stripped:
            if current:
                components.append(np.array(current, dtype=float))
                current = []
            continue
        if stripped.startswith("#") or stripped.startswith("!"):
            continue
        point = parse_xyz_coordinate_line(stripped)
        if point is not None:
            current.append(point)
    if current:
        components.append(np.array(current, dtype=float))
    components = [component for component in components if component.shape[0] > 0]
    if not components or sum(component.shape[0] for component in components) < 2:
        raise ValueError("Coordinate XYZ/txt input does not contain at least two 3D points.")
    return components


def read_xyz_curve_from_text(xyz_text: str) -> np.ndarray:
    """
    Read a 3D polyline from a generic XYZ-like text file.

    Accepts:
    - Standard XYZ: first line = number of atoms, second = comment, remaining
      lines 'Element x y z'
    - Or a simple whitespace separated 'x y z' per line (with optional comments
      starting with # or !).

    Strategy:
    - If the first non-empty line is an atom count, treat the file as molecular
      XYZ and skip the first two non-empty/header lines.
    - Otherwise, on each non-comment line, collect numeric tokens and use the
      first three as x,y,z.
    """
    components = read_xyz_curve_components_from_text(xyz_text)
    return combine_curve_components(components)


def scale_xyz_components(components: List[np.ndarray], scale_factor: float) -> List[np.ndarray]:
    """Return XYZ components with every coordinate multiplied by scale_factor."""
    factor = float(scale_factor)
    if not np.isfinite(factor):
        raise ValueError("Scale factor must be a finite number.")
    return [np.asarray(component, dtype=float) * factor for component in components]


def write_plain_xyz_curve(path: str, points: np.ndarray) -> None:
    """Write curve points as plain whitespace-separated x y z lines."""
    with open(path, "w") as f:
        for p in np.asarray(points, dtype=float):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def write_molecular_xyz_curve(path: str,
                              points: np.ndarray,
                              element: str = "X",
                              comment: Optional[str] = None) -> None:
    """Write curve points as a molecular XYZ file with a dummy atom symbol."""
    pts = np.asarray(points, dtype=float)
    elem = (element or "X").strip() or "X"
    elem = elem[:2]
    if comment is None:
        comment = f"Generated by {APP_NAME} {APP_VERSION}"
    with open(path, "w") as f:
        f.write(f"{pts.shape[0]}\n")
        f.write(f"{comment}\n")
        for p in pts:
            f.write(f"{elem:<2} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


FAKE_PDB_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def sanitize_pdb_atom_name(atom_name: str) -> str:
    """Return a compact PDB atom name for fake-PDB output."""
    name = "".join(ch for ch in (atom_name or "CA").strip().upper() if ch.isalnum() or ch in {"'", "*"})
    return (name or "CA")[:4]


def sanitize_pdb_resname(resname: str) -> str:
    """Return a compact PDB residue name for fake-PDB output."""
    name = "".join(ch for ch in (resname or "ALA").strip().upper() if ch.isalnum())
    return (name or "ALA")[:3]


def sanitize_pdb_element(element: str, atom_name: str = "CA") -> str:
    """Return a one- or two-letter element symbol for fake-PDB output."""
    letters = "".join(ch for ch in (element or "").strip() if ch.isalpha())
    if not letters:
        letters = "".join(ch for ch in atom_name if ch.isalpha()) or "C"
    return letters[:2].upper()


def fake_pdb_chain_id(index: int) -> str:
    """Return a single-character PDB chain ID for a component index."""
    if index < 0 or index >= len(FAKE_PDB_CHAIN_IDS):
        raise ValueError(f"Fake PDB output supports up to {len(FAKE_PDB_CHAIN_IDS)} components/chains.")
    return FAKE_PDB_CHAIN_IDS[index]


def format_fake_pdb_atom_line(
    serial: int,
    atom_name: str,
    resname: str,
    chain_id: str,
    resseq: int,
    coord: np.ndarray,
    element: str,
) -> str:
    atom_field = sanitize_pdb_atom_name(atom_name).rjust(4)
    res_field = sanitize_pdb_resname(resname).rjust(3)
    elem_field = sanitize_pdb_element(element, atom_name).rjust(2)
    x, y, z = [float(v) for v in coord]
    return (
        f"ATOM  {serial:5d} {atom_field} {res_field} {chain_id:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {elem_field}"
    )


def format_fake_pdb_link_line(atom_name: str, resname: str, chain_id: str, resseq1: int, resseq2: int) -> str:
    atom_field = sanitize_pdb_atom_name(atom_name).rjust(4)
    res_field = sanitize_pdb_resname(resname).rjust(3)
    chars = list(" " * 80)
    chars[0:6] = list("LINK  ")
    chars[12:16] = list(atom_field)
    chars[17:20] = list(res_field)
    chars[21] = chain_id[:1] or " "
    chars[22:26] = list(f"{int(resseq1):4d}")
    chars[41:45] = list(atom_field)
    chars[47:50] = list(res_field)
    chars[51] = chain_id[:1] or " "
    chars[52:56] = list(f"{int(resseq2):4d}")
    return "".join(chars).rstrip()


def write_fake_pdb_from_components(
    path: str,
    components: List[np.ndarray],
    atom_name: str = "CA",
    resname: str = "ALA",
    element: str = "C",
    start_resseq: int = 1,
    closed_chain_indices: Optional[List[int]] = None,
) -> int:
    """Write XYZ components as a fake PDB with one atom per residue."""
    if start_resseq < 1:
        raise ValueError("Starting residue number must be at least 1.")
    if not components:
        raise ValueError("No XYZ components are available for fake PDB output.")
    atom_name = sanitize_pdb_atom_name(atom_name)
    resname = sanitize_pdb_resname(resname)
    element = sanitize_pdb_element(element, atom_name)
    closed_set = set(closed_chain_indices or [])
    total_atoms = int(sum(np.asarray(component).shape[0] for component in components))
    if total_atoms > 99999:
        raise ValueError("Fake PDB output supports up to 99999 atoms.")

    lines: List[str] = [
        f"REMARK Generated by {APP_NAME} {APP_VERSION} Convert XYZ fake-PDB output.",
        "REMARK Each XYZ point is represented as one atom in one residue.",
        "REMARK Blank-line-separated coordinate components are written as separate chains.",
    ]
    link_lines: List[str] = []
    atom_lines: List[str] = []
    serial = 1
    for component_index, component in enumerate(components):
        chain_id = fake_pdb_chain_id(component_index)
        pts = np.asarray(component, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Component {curve_component_label(component_index)} is not an N x 3 coordinate array.")
        if pts.shape[0] < 1:
            continue
        if start_resseq + pts.shape[0] - 1 > 9999:
            raise ValueError("Fake PDB output supports residue numbers up to 9999 per component.")
        first_resseq = start_resseq
        last_resseq = start_resseq + pts.shape[0] - 1
        if component_index in closed_set and pts.shape[0] >= 2:
            link_lines.append(format_fake_pdb_link_line(atom_name, resname, chain_id, last_resseq, first_resseq))
        for offset, point in enumerate(pts):
            atom_lines.append(
                format_fake_pdb_atom_line(
                    serial,
                    atom_name,
                    resname,
                    chain_id,
                    start_resseq + offset,
                    point,
                    element,
                )
            )
            serial += 1
        atom_lines.append(f"TER   {serial:5d}      {resname:>3s} {chain_id:1s}{last_resseq:4d}")
        serial += 1
    lines.extend(link_lines)
    lines.extend(atom_lines)
    lines.append("END")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return total_atoms


def generate_ring_curve(num_points: int = 200, radius: float = 10.0) -> np.ndarray:
    """
    Generate a default planar circular ring in the xy-plane.

    num_points: number of sample points along the ring
    radius: circle radius in Å
    """
    angles = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    z = np.zeros_like(x)
    pts = np.column_stack((x, y, z))
    return pts


def apply_curve_interpolation(points: np.ndarray,
                              interp_mode: str = "none",
                              interp_n: int = 200,
                              interp_p: int = 0,
                              closed: bool = False,
                              verbose: bool = False,
                              min_corner_angle: float =
                              DEFAULT_MIN_CORNER_ANGLE) -> np.ndarray:
    """Interpolate curve points before embedding.

    Two interpolation modes are supported (controlled by interp_mode):

      - 'n'   : resample the curve so the output contains exactly interp_n
               points evenly spaced by arc length.
      - 'p'   : insert interp_p equally spaced points between each adjacent
               input point pair.
      - 'none': do not change the input curve points (default).

    In mode 'n', vertices turning by at least min_corner_angle degrees are
    reproduced exactly, so a polygonal curve keeps its corners instead of
    having them clipped by evenly spaced samples.  Pass 0 for the older
    blind behaviour.  Mode 'p' is unaffected: it subdivides in place and
    already keeps every original vertex.

    closed controls whether the curve is treated as a closed loop for the
    interpolation step (for example, whether the last->first segment is
    included).
    """
    mode = (interp_mode or "none").strip().lower()
    if mode in ("none", "off", "false", "0", ""):
        return np.asarray(points, dtype=float)

    if not HAVE_INTERPOLATE_XYZ:
        raise ImportError(
            "Curve interpolation requested but interpolate_xyz.py could not be imported. "
            "Make sure curve_it_lib/interpolate_xyz.py is available."
        )

    pts_in = np.asarray(points, dtype=float)
    if mode in ("n", "n_points", "npoints", "num", "num_points"):
        n = int(interp_n)
        pts_out = interpolate_xyz.interpolate_curve(
            pts_in, mode="n", n=n, closed=closed,
            min_corner_angle=min_corner_angle,
        )
        if verbose:
            print(f"[INFO] Curve interpolation (n={n}, closed={closed}, "
                  f"min_corner_angle={float(min_corner_angle):g}): "
                  f"{pts_in.shape[0]} -> {pts_out.shape[0]} points")
        return pts_out

    if mode in ("p", "p_between", "pbetween", "insert"):
        p = int(interp_p)
        pts_out = interpolate_xyz.interpolate_curve(
            pts_in, mode="p", p=p, closed=closed
        )
        if verbose:
            print(f"[INFO] Curve interpolation (p={p}, closed={closed}): "
                  f"{pts_in.shape[0]} -> {pts_out.shape[0]} points")
        return pts_out

    raise ValueError(f"Unknown interp_mode '{interp_mode}'. Use 'none', 'n', or 'p'.")


def principal_axis(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Centroid and unit principal axis of an (N,3) array, the axis signed as numpy's eigh returns it."""
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must be an (N,3) array")
    center = coords.mean(axis=0)
    rel = coords - center
    cov = rel.T @ rel / coords.shape[0]
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, np.argmax(vals)]
    return center, axis / np.linalg.norm(axis)


def chain_sort_key(chain_id: str) -> Tuple[int, str]:
    """PDB chain order: A-Z, then a-z, then 0-9, then any other ID; a blank chain ID last."""
    cid = (chain_id or "").strip()
    if not cid:
        return (4, "")
    first = cid[0]
    if "A" <= first <= "Z":
        return (0, cid)
    if "a" <= first <= "z":
        return (1, cid)
    if "0" <= first <= "9":
        return (2, cid)
    return (3, cid)


def helix_direction_hint(atoms: List["AtomRecord"], coords: np.ndarray,
                         direction: str = DEFAULT_HELIX_DIRECTION,
                         tol: float = 1.0) -> Tuple[Optional[np.ndarray], str]:
    """Which way the helix runs along the curve, as a vector the helix axis must not point against.

    direction:
        - 'forward' (default): along the lowest chain (A before B; see chain_sort_key; chains of a
          single residue are passed over while a longer chain exists) from its lowest to its highest
          residue number, so that this chain's lowest-numbered residue goes to the start of the curve
          (the seam of a closed curve). The vector runs from the centroid of that residue to the
          centroid of the highest-numbered one. When the two lie within `tol` Angstrom of each other
          along the axis (a hairpin, say), it runs from the lowest-numbered residue towards the centre
          of the helix instead.
        - 'reverse': the opposite of 'forward'.
        - 'legacy': None, which keeps the principal axis exactly as numpy's eigh returns it, as Curve It
          V3_19 and earlier did. Its sign is arbitrary, so the helix may run either way along the curve.

    Returns (vector or None, a description for the log). When the chain sets no direction (one residue,
    or ends level with the helix centre), the result is (None, ...) and the legacy sign is kept.
    """
    if direction not in HELIX_DIRECTIONS:
        raise ValueError(f"helix direction must be one of {', '.join(HELIX_DIRECTIONS)}, not {direction!r}")
    if direction == "legacy":
        return None, "legacy: the principal axis as numpy returns it (Curve It V3_19 and earlier); its sign is arbitrary"

    residues: Dict[str, Dict[Tuple[int, str], List[int]]] = {}
    for i, atom in enumerate(atoms):
        residues.setdefault(atom.chain_id, {}).setdefault((atom.res_seq, atom.i_code), []).append(i)
    chains = sorted(residues, key=chain_sort_key)
    longer = [c for c in chains if len(residues[c]) > 1]
    chain = (longer or chains)[0]
    keys = sorted(residues[chain], key=lambda k: (k[0], k[1]))
    first, last = keys[0], keys[-1]
    c_first = coords[residues[chain][first]].mean(axis=0)
    c_last = coords[residues[chain][last]].mean(axis=0)
    center, axis = principal_axis(coords)
    label = "blank chain" if not chain.strip() else f"chain {chain}"
    name = lambda key: f"{key[0]}{key[1].strip()}"  # noqa: E731
    toward = c_last - c_first
    if abs(float(toward @ axis)) >= tol:
        how = f"{label} from residue {name(first)} to {name(last)}"
    else:
        toward = center - c_first
        if abs(float(toward @ axis)) < tol:
            return None, (f"{label} sets no direction (residues {name(first)} and {name(last)} lie level with "
                          "the helix centre), so the principal axis keeps numpy's sign")
        how = (f"{label} from residue {name(first)} towards the helix centre (residue {name(last)} lies at the "
               "same end)")
    if direction == "reverse":
        return -toward, f"reverse: against {how}"
    return toward, f"forward: {how}"


def compute_helix_local_coords(coords: np.ndarray,
                               toward: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray,
                                                                             np.ndarray, np.ndarray,
                                                                             np.ndarray]:
    """
    Given an (N,3) array of atom coordinates for a (roughly) straight helix,
    compute:

        center : (3,) mean position
        axis   : (3,) unit vector along best-fit helix axis (principal component)
        basis  : (3,3) matrix whose columns are (x_axis, y_axis, axis)
        s_vals : (N,) projection of each atom along 'axis'
        local  : (N,3) radial offsets expressed in 'basis' coordinates

    toward: when given (helix_direction_hint), the axis is turned to point along it, not against it;
    None keeps the sign numpy's eigh returns (Curve It V3_19 and earlier, and Corner Curve It's
    fallback for sides without a helical screw).

    For a perfectly straight helix, local[:,2] should be ~0 (all radial offsets
    lie in the plane perpendicular to the axis).
    """
    center, axis = principal_axis(coords)
    rel = coords - center
    if toward is not None and float(np.dot(axis, toward)) < 0.0:
        axis = -axis

    tmp = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tmp, axis)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(tmp, axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    basis = np.column_stack((x_axis, y_axis, axis))

    s_vals = rel @ axis
    radial = rel - np.outer(s_vals, axis)
    local = radial @ basis

    return center, axis, basis, s_vals, local


def compute_arc_lengths(points: np.ndarray) -> np.ndarray:
    """
    Compute cumulative arc-lengths along a polyline.

    points: (M,3) array
    returns: (M,) array s with s[0]=0 and s[i] = sum_{k < i} |p_{k+1}-p_k|
    """
    if points.shape[0] < 2:
        raise ValueError("Need at least two points to define a curve.")
    diffs = np.diff(points, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    s = np.zeros(points.shape[0], dtype=float)
    s[1:] = np.cumsum(seg_lengths)
    return s


def get_scale_anchor_point(scale_anchor: str, pts: np.ndarray) -> np.ndarray:
    """
    Return the anchor point for scaling the curve.

    scale_anchor:
        - 'centroid' (default): use the mean of the curve points.
        - 'origin': use (0,0,0).
        - 'x,y,z': explicit coordinates in Å, e.g. '10.0,0.0,0.0'.

    If parsing fails, falls back to the centroid and prints a warning.
    """
    if scale_anchor is None:
        scale_anchor = "centroid"
    opt = scale_anchor.strip()

    low = opt.lower()
    if low in ("centroid", "center", "centre"):
        return pts.mean(axis=0)
    if low == "origin":
        return np.zeros(3, dtype=float)

    try:
        parts = opt.split(",")
        if len(parts) == 3:
            vals = [float(p) for p in parts]
            return np.array(vals, dtype=float)
    except Exception:
        pass

    print(f"[WARNING] Could not parse --scale-anchor='{scale_anchor}', "
          "falling back to centroid.")
    return pts.mean(axis=0)


def _strip_closing_duplicate(points: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """If last point duplicates first (within eps), drop the last point."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] >= 2 and np.linalg.norm(pts[-1] - pts[0]) <= eps:
        return pts[:-1].copy()
    return pts.copy()


def _turning_angles_deg_closed(points: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Turning angles (degrees) between consecutive segments of a closed polyline."""
    pts = _strip_closing_duplicate(points, eps=1e-6)
    n = pts.shape[0]
    if n < 3:
        return np.zeros(0, dtype=float)

    ang: List[float] = []
    for i in range(n):
        v_prev = pts[i] - pts[i - 1]
        v_next = pts[(i + 1) % n] - pts[i]
        n1 = float(np.linalg.norm(v_prev))
        n2 = float(np.linalg.norm(v_next))
        if n1 <= eps or n2 <= eps:
            continue
        t1 = v_prev / n1
        t2 = v_next / n2
        dot = float(np.clip(np.dot(t1, t2), -1.0, 1.0))
        ang.append(float(np.degrees(np.arccos(dot))))

    if not ang:
        return np.zeros(0, dtype=float)
    return np.array(ang, dtype=float)


# How auto mode chooses the total-curvature estimator (V3_16).
# A vertex turning by less than this fraction of the sharpest turn counts as
# straight when looking for a polygon whose edges are cut into points.
POLYGON_STRAIGHT_FRACTION = 0.02
# Turning vertices allowed in one corner: a corner that falls between two
# evenly spaced samples is split over both, as in kp2xyz's KnotPlot polygons.
POLYGON_MAX_CORNER_RUN = 3
# Share of straight vertices a subdivided polygon must have.
POLYGON_MIN_STRAIGHT_SHARE = 0.5
# Relative excess of the periodic spline over the turning-angle sum that
# sampling a smooth curve explains: FLOOR + COEFF * rms_turn**2 (radians).
SPLINE_EXCESS_FLOOR = 0.005
SPLINE_EXCESS_COEFF = 0.25


def _circular_run_lengths(mask: np.ndarray) -> List[int]:
    """Lengths of the runs of True in a boolean array read as a closed loop."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not mask.any():
        return []
    if mask.all():
        return [int(mask.size)]
    # Start on a False entry so that no run is cut in two at the seam.
    rolled = np.roll(mask, -int(np.argmin(mask)))
    runs: List[int] = []
    count = 0
    for value in rolled:
        if value:
            count += 1
        elif count:
            runs.append(count)
            count = 0
    if count:
        runs.append(count)
    return runs


def curve_looks_polygonal(points: np.ndarray,
                          angle_large_deg: float = 45.0,
                          angle_small_deg: float = 1.0,
                          frac_nontrivial_threshold: float = 0.25,
                          straight_fraction: float = POLYGON_STRAIGHT_FRACTION,
                          max_corner_run: int = POLYGON_MAX_CORNER_RUN,
                          min_straight_share: float = POLYGON_MIN_STRAIGHT_SHARE) -> bool:
    """Detect a polygon: straight stretches that meet at corners.

    This matters because a periodic spline through such points rings at the
    corners and Savitzky–Golay smoothing rounds them, so both misstate the
    total curvature of the polyline Curve It maps onto. Either signature counts:

    * sharp corners on a mostly straight polyline: some vertex turns by
      angle_large_deg or more while at most frac_nontrivial_threshold of the
      vertices turn by more than angle_small_deg (the only test before V3_16);
    * a polygon whose edges are cut into collinear points, as kp2xyz writes
      KnotPlot's polygons, whatever its corner angles: at least
      min_straight_share of the vertices are straight (they turn by less than
      straight_fraction of the sharpest turn) and the others come in isolated
      runs of at most max_corner_run vertices.

    A sampled smooth curve turns by similar amounts at neighbouring vertices,
    however densely or coarsely it is sampled, so it meets neither test. A
    polygon given by its corners alone, with no points along its edges, cannot
    be told from a coarse sample of a smooth curve and is not reported here.
    """
    angles = _turning_angles_deg_closed(points)
    if angles.size == 0:
        return False
    max_ang = float(np.max(angles))
    frac_nontrivial = float(np.mean(angles > angle_small_deg))
    if (max_ang >= angle_large_deg) and (frac_nontrivial <= frac_nontrivial_threshold):
        return True
    if max_ang <= 0.0:
        return False
    turning = angles > straight_fraction * max_ang
    if float(np.mean(~turning)) < min_straight_share:
        return False
    runs = _circular_run_lengths(turning)
    return bool(runs) and max(runs) <= max_corner_run


def spline_excess_allowance(points: np.ndarray) -> float:
    """Relative excess of the spline over the turning-angle sum that sampling
    a smooth curve explains.

    A curve through the vertices of a polyline turns at least as much as the
    polyline does (Milnor), so the periodic spline never reports less than
    the turning-angle sum in exact arithmetic. For a sampled smooth curve the
    excess shrinks with the square of the turning angle per vertex: under
    0.12% once the root-mean-square turn is 5 degrees or less. The allowance,
    0.5% plus 0.25 * rms_turn**2 (radians), covers every smooth test curve
    sampled with 8 to 800 points (tests/test_total_curvature_choice.py). A
    larger excess means the spline is ringing between kinked points.
    """
    angles = np.radians(_turning_angles_deg_closed(points))
    if angles.size == 0:
        return SPLINE_EXCESS_FLOOR
    rms = float(np.sqrt(np.mean(angles ** 2)))
    return SPLINE_EXCESS_FLOOR + SPLINE_EXCESS_COEFF * rms ** 2


def compute_discrete_total_curvature(points: np.ndarray,
                                     closed: bool = True,
                                     eps: float = 1e-12) -> float:
    """Compute total curvature of a polyline as the sum of turning angles (radians).

    For closed curves, this is exact for polygons (curvature is concentrated at vertices).
    """
    if not closed:
        raise ValueError("compute_discrete_total_curvature is defined for closed curves only.")

    pts = _strip_closing_duplicate(points, eps=1e-6)
    n = pts.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 points for a closed curve.")

    total = 0.0
    for i in range(n):
        v_prev = pts[i] - pts[i - 1]
        v_next = pts[(i + 1) % n] - pts[i]
        n1 = float(np.linalg.norm(v_prev))
        n2 = float(np.linalg.norm(v_next))
        if n1 <= eps or n2 <= eps:
            continue
        t1 = v_prev / n1
        t2 = v_next / n2
        dot = float(np.clip(np.dot(t1, t2), -1.0, 1.0))
        total += float(np.arccos(dot))
    return total


def smooth_closed_curve(points: np.ndarray) -> np.ndarray:
    """
    Smooth a closed curve using the same Savitzky–Golay filter strategy
    as in cal_xyz_total_curvature_writhe.read_xyz(), but operating on an
    in-memory (N,3) array of points instead of reading from file.

    IMPORTANT:
        For curves with sharp corners (polygon-like polylines), Savitzky–Golay
        smoothing can introduce oscillations ('ringing') near corners that
        artificially inflate total curvature. In that case we skip smoothing
        and return the input unchanged.

    If there are too few points, returns the input unchanged.
    """
    if not HAVE_CURVATURE_WRITHE:
        return points

    pts = _strip_closing_duplicate(np.asarray(points, dtype=float), eps=1e-8)
    n = len(pts)
    if n < 7:
        return pts

    # Avoid corner ringing for polygon-like curves.
    if curve_looks_polygonal(pts):
        return pts

    # Choose an odd window size ~ N/18 but at least 7.
    smooth_window_size = max(7, (n // 18) * 2 + 1)
    polyorder = 3
    if smooth_window_size <= polyorder:
        smooth_window_size = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3

    half_window = smooth_window_size // 2

    pts_ext = np.concatenate((pts[-half_window:], pts, pts[:half_window]))

    if smooth_window_size >= len(pts_ext):
        smooth_window_size = len(pts_ext) - 1
        if smooth_window_size % 2 == 0:
            smooth_window_size -= 1

    smoothed_ext = savgol_filter(
        pts_ext,
        window_length=smooth_window_size,
        polyorder=polyorder,
        axis=0,
    )
    smoothed = smoothed_ext[half_window:-half_window]
    return smoothed



def smooth_closed_curve_force(points: np.ndarray) -> np.ndarray:
    """
    Smooth a closed curve with Savitzky-Golay *without* polygon/corner guard.

    This is only used when the user explicitly requests spline-based curvature
    on a cornered/polyline-like curve. It reproduces the original smoothing
    behavior (pre-V2.2) that can introduce corner rounding/overshoot.

    If there are too few points, returns the input unchanged.
    """

    
    if not HAVE_CURVATURE_WRITHE:
        return points

    pts = _strip_closing_duplicate(np.asarray(points, dtype=float), eps=1e-8)
    n = len(pts)
    if n < 7:
        return pts

    # Choose an odd window size ~ N/18 but at least 7.
    smooth_window_size = max(7, (n // 18) * 2 + 1)
    polyorder = 3
    if smooth_window_size <= polyorder:
        smooth_window_size = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3

    half_window = smooth_window_size // 2

    pts_ext = np.concatenate((pts[-half_window:], pts, pts[:half_window]))

    if smooth_window_size >= len(pts_ext):
        smooth_window_size = len(pts_ext) - 1
        if smooth_window_size % 2 == 0:
            smooth_window_size -= 1

    smoothed_ext = savgol_filter(
        pts_ext,
        window_length=smooth_window_size,
        polyorder=polyorder,
        axis=0,
    )
    smoothed = smoothed_ext[half_window:-half_window]
    return smoothed

def rotate_by_minimal_tangent_rotation(
    vector: np.ndarray,
    tangent_from: np.ndarray,
    tangent_to: np.ndarray,
    fallback_axis: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Rotate ``vector`` by the smallest rotation from one unit tangent to another."""
    rotation_axis = np.cross(tangent_from, tangent_to)
    sin_angle = float(np.linalg.norm(rotation_axis))
    cos_angle = float(np.clip(np.dot(tangent_from, tangent_to), -1.0, 1.0))

    if sin_angle < eps:
        if cos_angle >= 0.0:
            return np.asarray(vector, dtype=float).copy()
        axis = (
            np.asarray(fallback_axis, dtype=float).copy()
            if fallback_axis is not None
            else np.asarray(vector, dtype=float).copy()
        )
        axis -= np.dot(axis, tangent_from) * tangent_from
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < eps:
            raise ValueError("Could not choose an axis for a 180-degree curve turn.")
        axis /= axis_norm
        return -vector + 2.0 * np.dot(axis, vector) * axis

    rotation_axis /= sin_angle
    return (
        cos_angle * vector
        + sin_angle * np.cross(rotation_axis, vector)
        + (1.0 - cos_angle) * np.dot(rotation_axis, vector) * rotation_axis
    )


def compute_parallel_transport_frames(points: np.ndarray,
                                      eps: float = 1e-8
                                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a discrete parallel-transport (Bishop) frame along a polyline.

    Returns three (M,3) arrays: N, B, T at each point, where T is the unit
    tangent, and N,B span the normal plane. The frame is propagated by the
    exact minimal rotation between neighboring segment tangents. This avoids
    the spurious accumulated twist produced by repeated normal projection.
    """
    M = points.shape[0]
    if M < 2:
        raise ValueError("Need at least two points to define frames.")

    N = np.zeros((M, 3), dtype=float)
    B = np.zeros((M, 3), dtype=float)
    T = np.zeros((M, 3), dtype=float)

    v0 = points[1] - points[0]
    if np.linalg.norm(v0) < eps:
        raise ValueError("First two points of curve are coincident.")
    T0 = v0 / np.linalg.norm(v0)

    # Choose an arbitrary normal not parallel to T0.
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tmp, T0)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    N0 = tmp - np.dot(tmp, T0) * T0
    N0 /= np.linalg.norm(N0)
    B0 = np.cross(T0, N0)
    B0 /= np.linalg.norm(B0)

    N[0], B[0], T[0] = N0, B0, T0

    for i in range(1, M):
        v = points[i] - points[i - 1]
        if np.linalg.norm(v) < eps:
            N[i] = N[i - 1]
            B[i] = B[i - 1]
            T[i] = T[i - 1]
            continue

        Ti = v / np.linalg.norm(v)
        T[i] = Ti

        t_prev = T[i - 1]
        n_prev = N[i - 1]
        n_i = rotate_by_minimal_tangent_rotation(
            n_prev,
            t_prev,
            Ti,
            fallback_axis=B[i - 1],
            eps=eps,
        )

        # Remove roundoff only; the exact rotation keeps n_i normal to Ti.
        n_i -= np.dot(n_i, Ti) * Ti
        n_norm = float(np.linalg.norm(n_i))
        if n_norm < eps:
            raise ValueError("Could not propagate a stable frame across a curve turn.")
        n_i /= n_norm
        b_i = np.cross(Ti, n_i)
        b_i /= np.linalg.norm(b_i)

        N[i], B[i] = n_i, b_i

    return N, B, T


def sample_curve_with_frame(points: np.ndarray,
                            arc_lengths: np.ndarray,
                            N: np.ndarray,
                            B: np.ndarray,
                            T: np.ndarray,
                            s_query: float,
                            eps: float = 1e-8
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample position and frame at a given arc-length along the curve.
    """
    total = arc_lengths[-1]
    if s_query <= 0:
        return points[0], N[0], B[0], T[0]
    if s_query >= total:
        return points[-1], N[-1], B[-1], T[-1]

    idx = int(np.searchsorted(arc_lengths, s_query) - 1)
    idx = max(0, min(idx, len(points) - 2))

    s0, s1 = arc_lengths[idx], arc_lengths[idx + 1]
    t = (s_query - s0) / (s1 - s0 + eps)

    p0, p1 = points[idx], points[idx + 1]
    pos = (1.0 - t) * p0 + t * p1

    T_interp = (1.0 - t) * T[idx] + t * T[idx + 1]
    t_norm = np.linalg.norm(T_interp)
    if t_norm < eps:
        T_interp = T[idx]
    else:
        T_interp /= t_norm

    N_interp_raw = (1.0 - t) * N[idx] + t * N[idx + 1]
    N_proj = N_interp_raw - np.dot(N_interp_raw, T_interp) * T_interp
    n_norm = np.linalg.norm(N_proj)

    if n_norm < eps:
        N_proj = N[idx] - np.dot(N[idx], T_interp) * T_interp
        n_norm = np.linalg.norm(N_proj)
        if n_norm < eps:
            tmp = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(tmp, T_interp)) > 0.9:
                tmp = np.array([0.0, 1.0, 0.0])
            N_proj = tmp - np.dot(tmp, T_interp) * T_interp
            n_norm = np.linalg.norm(N_proj)

    N_s = N_proj / n_norm
    B_s = np.cross(T_interp, N_s)
    B_s /= np.linalg.norm(B_s)

    return pos, N_s, B_s, T_interp


def sample_curve_position(points: np.ndarray,
                          arc_lengths: np.ndarray,
                          s_query: float,
                          eps: float = 1e-8) -> np.ndarray:
    """
    Sample only the position on the curve at a given arc-length (no frame).

    points      : (M,3) curve points
    arc_lengths : (M,) cumulative arc-lengths with arc_lengths[0]=0, arc_lengths[-1]=total
    s_query     : arc-length in [0,total]; values outside are clamped

    This duplicates interpolate_xyz.sample_curve_position on purpose.  It is
    called by reparameterize_closed_curve, which implements --path-start and
    therefore has to keep working when the optional interpolate_xyz helper is
    absent.  Do not collapse the two copies: that would quietly make
    --path-start depend on an optional module.  Keep them in step instead.
    """
    total = arc_lengths[-1]
    if total <= eps:
        raise ValueError("Curve length is too small or degenerate.")

    if s_query <= 0.0:
        return points[0]
    if s_query >= total:
        return points[-1]

    idx = int(np.searchsorted(arc_lengths, s_query) - 1)
    idx = max(0, min(idx, len(points) - 2))

    s0, s1 = arc_lengths[idx], arc_lengths[idx + 1]
    # A zero-length segment is guarded explicitly.  Adding an epsilon to this
    # denominator instead would bias every sample toward its segment start.
    t = 0.0 if s1 <= s0 else (s_query - s0) / (s1 - s0)

    p0, p1 = points[idx], points[idx + 1]
    pos = (1.0 - t) * p0 + t * p1
    return pos


def reparameterize_closed_curve(points: np.ndarray,
                                arc_lengths: np.ndarray,
                                frac: float,
                                eps: float = 1e-8
                                ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reparameterize a *closed* curve so that arc-length s=0 corresponds to
    a fractional position 'frac' ∈ [0,1] along the original closed loop.

    points      : (M,3) array, representing one traversal of a closed curve.
                  For closed paths we assume the representation already includes
                  the closing segment (either last==first or last->first segment).
    arc_lengths : (M,) cumulative arc-lengths with arc_lengths[0]=0
                  and arc_lengths[-1]=total length of one loop.
    frac        : desired starting position as a fraction of total length.

    Returns:
        new_points : (M,3) array of reparameterized points (still closed)
        new_arc    : (M,) cumulative arc-lengths for new_points
    """
    if points.shape[0] < 2:
        raise ValueError("Need at least two points to reparameterize a curve.")

    total = float(arc_lengths[-1])
    if total <= eps:
        raise ValueError("Curve length is too small or degenerate.")

    f = float(frac)
    if f < 0.0 or f > 1.0:
        # Clamp and warn: caller should already have validated
        print(f"[WARNING] reparameterize_closed_curve: frac={f:.3f} outside [0,1]; clamping.")
        f = max(0.0, min(1.0, f))

    if f <= eps or f >= 1.0 - eps:
        # Very close to 0 or 1: effectively no shift
        return points.copy(), arc_lengths.copy()

    s_start = f * total
    M = points.shape[0]

    new_points = np.zeros_like(points)
    for j in range(M):
        # Original parameter positions along the loop
        s_j = float(arc_lengths[j])
        s_shift = s_j + s_start
        if s_shift >= total:
            s_shift -= total
        new_points[j] = sample_curve_position(points, arc_lengths, s_shift)

    new_arc = compute_arc_lengths(new_points)
    return new_points, new_arc


def has_prime(name_norm: str) -> bool:
    """Return True if atom name contains a prime (new or old naming converted)."""
    return "'" in name_norm


def is_phosphate_oxygen(name_norm: str) -> bool:
    """
    Heuristic to detect phosphate oxygens (old and new naming):
    OP1, OP2, OP3, O1P, O2P, O3P, O4P, and generic O?P patterns.
    """
    n = name_norm
    if n in {"OP1", "OP2", "O1P", "O2P"}:
        return True
    if len(n) == 3 and n[0] == "O" and n[2] == "P":
        return True
    return False


STANDARD_PROTEIN_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "CYX", "GLN", "GLU", "GLY",
    "HIS", "HID", "HIE", "HIP", "ILE", "LEU", "LYS", "MET", "MSE",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "SEC", "PYL", "ASX", "GLX", "UNK",
}

STANDARD_NUCLEIC_ACID_RESIDUES = {
    "A", "C", "G", "U", "T", "I",
    "DA", "DC", "DG", "DT", "DI", "DU",
    "ADE", "CYT", "GUA", "URA", "THY",
    "RA", "RC", "RG", "RU",
}


def classify_residue_type(res_name: str) -> str:
    """Classify residue chemistry for grouping during curve mapping."""
    name = (res_name or "").strip().upper()
    if name in STANDARD_NUCLEIC_ACID_RESIDUES:
        return "nucleic_acid"
    if name in STANDARD_PROTEIN_RESIDUES:
        return "protein"
    return "other"


def classify_atom_group(atom: AtomRecord) -> str:
    """
    Classify a nucleic acid atom into a group within its residue:
        'P' : phosphate group
        'S' : sugar group
        'B' : base group (or "other")

    Heuristics (robust to old/new naming):
        - P and OP*/O?P oxygens -> phosphate
        - C/O with prime (C1', C2', O4', O5', etc.) -> sugar
        - N atoms -> base
        - H atoms with prime in name -> sugar, else base
        - Everything else -> base
    """
    name = atom.atom_name_norm
    elem = atom.element.upper() if atom.element else ""

    if elem == "P":
        return "P"
    if elem == "O":
        if is_phosphate_oxygen(name):
            return "P"
        if has_prime(name):
            return "S"
        return "B"
    if elem == "C":
        if has_prime(name):
            return "S"
        return "B"
    if elem == "N":
        return "B"
    if elem == "H":
        if has_prime(name):
            return "S"
        return "B"
    return "B"


def build_atom_groups(
    atoms: List[AtomRecord],
    s_vals: np.ndarray
) -> Tuple[List[List[int]], np.ndarray]:
    """
    Build groups of atom indices.

    Nucleic acid residues are grouped by phosphate/sugar/base, matching the
    original Curve NA behavior. Protein and unknown residues are grouped as
    whole residues, which lets alpha-helical or otherwise elongated protein PDBs
    follow a target curve without using nucleic-acid-specific atom labels.

    Returns:
        group_atom_indices : list of list of atom indices
        group_s            : (G,) array of group center axis coordinate (s along helix)

    Every atom is assigned exactly one group; groups are keyed by
    (chain_id, res_seq, i_code, group_type).
    """
    groups_by_key: Dict[Tuple[str, int, str, str], int] = {}
    group_atom_indices: List[List[int]] = []

    for idx, atom in enumerate(atoms):
        residue_type = classify_residue_type(atom.res_name)
        if residue_type == "nucleic_acid":
            gtype = classify_atom_group(atom)
        else:
            gtype = "RES"
        key = (atom.chain_id, atom.res_seq, atom.i_code, gtype)
        if key not in groups_by_key:
            groups_by_key[key] = len(group_atom_indices)
            group_atom_indices.append([])
        gid = groups_by_key[key]
        group_atom_indices[gid].append(idx)

    group_s = np.zeros(len(group_atom_indices), dtype=float)
    for gid, idx_list in enumerate(group_atom_indices):
        group_s[gid] = float(s_vals[idx_list].mean())

    return group_atom_indices, group_s


def embed_helix_on_curve(atoms: List[AtomRecord],
                         curve_points: np.ndarray,
                         scale_mode: str = "curve_to_helix",
                         path_type: str = "open",
                         helix_phase: float = 0.0,
                         twist: float = 0.0,
                         scale_anchor: str = "centroid",
                         path_start: float = 0.0,
                         helix_direction: str = DEFAULT_HELIX_DIRECTION,
                         ) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Core geometry: map a straight helix onto a 3D curve.

    atoms       : list of AtomRecord (order defines output order)
    curve_points: (M,3) array of curve points
    scale_mode  :
        - 'curve_to_helix' (default): scale curve length to match helix length
          and distribute the helix evenly over the full curve.
        - 'none': preserve both the PDB/helix length and the curve length.
          For open curves, the curve must be at least as long as the PDB/helix
          principal-axis length, and only the needed initial portion of the
          curve is used. For closed curves, periodic wrapping is allowed.
        - 'helix_to_curve': keep curve unchanged and distribute the PDB/helix
          over the full curve length.
        - any positive number (as string or float): target curve length in Å.
          The curve is scaled to that length, but the helix axis coordinate
          itself is used for mapping, so its axial spacing is preserved.
    path_type   : 'open' (default) or 'closed'.
    helix_phase : global rotation (in degrees) of the helix cross-sections
                  about its own axis before embedding.
    twist       : total additional twist (in degrees) applied along the helix
                  axis before embedding. The twist is distributed linearly from
                  0° at the helix start to 'twist' at the helix end; positive
                  values correspond to right-handed twisting (looking along
                  the axis), negative to left-handed.
    scale_anchor: controls the anchor point used when scaling the curve
                  (centroid/origin/x,y,z).
    path_start  : for closed paths, a value in [0,1] choosing where along the
                  loop the helix starts (i.e. the location of the PDB seam).
                  Ignored for open paths.
    helix_direction: which way the helix runs along the curve (helix_direction_hint):
                  'forward' (default) puts the lowest chain's lowest-numbered
                  residue at the start of the curve and runs that chain from low to
                  high residue numbers along it; 'reverse' runs it the other way;
                  'legacy' keeps the arbitrary principal-axis sign of V3_19 and earlier.

    Returns:
        new_coords         : (N,3) array of curved helix coordinates.
        curve_pts_scaled   : (M',3) array of curve points after any scaling
                             and closure handling (and reparameterization).
        scaling_applied    : bool indicating whether a non-trivial scaling
                             (scale != 1) was applied to the curve.
    """
    # ---- Helix decomposition ----
    coords = np.vstack([a.coord for a in atoms])
    toward, direction_note = helix_direction_hint(atoms, coords, helix_direction)
    center, axis, basis, s_vals, local = compute_helix_local_coords(coords, toward)
    s_min = float(s_vals.min())
    s_max = float(s_vals.max())
    helix_len = s_max - s_min
    if helix_len <= 1e-6:
        raise ValueError("Helix length is too small or degenerate.")

    print(f"[INFO] Helix axis length (Å): {helix_len:.3f}")
    print(f"[INFO] Helix axis direction: ({axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f})")
    print(f"[INFO] Helix direction along the curve: {direction_note}")

    # ---- Apply linear twist along the helix axis (pre-mapping) ----
    twist_deg_total = float(twist)
    if abs(twist_deg_total) > 1e-12:
        twist_rad_total = np.deg2rad(twist_deg_total)
        t_norm = (s_vals - s_min) / helix_len  # ∈ [0,1]
        phi_arr = twist_rad_total * t_norm
        cos_phi = np.cos(phi_arr)
        sin_phi = np.sin(phi_arr)
        x = local[:, 0].copy()
        y = local[:, 1].copy()
        local[:, 0] = cos_phi * x - sin_phi * y
        local[:, 1] = sin_phi * x + cos_phi * y
        print(
            "[INFO] Applying linear twist of "
            f"{twist_deg_total:.3f} degrees from helix start to end."
        )
        if twist_deg_total > 0:
            print("       (positive = right-handed twist)")
        elif twist_deg_total < 0:
            print("       (negative = left-handed twist)")
    else:
        print("[INFO] twist = 0 (no additional twist along the helix axis).")

    # ---- Apply global phase rotation to the helix cross-section in its own frame ----
    phase_deg = float(helix_phase) % 360.0
    if abs(phase_deg) > 1e-12:
        phi = np.deg2rad(phase_deg)
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        local_xy = local[:, :2].copy()
        local[:, 0] = cos_phi * local_xy[:, 0] - sin_phi * local_xy[:, 1]
        local[:, 1] = sin_phi * local_xy[:, 0] + cos_phi * local_xy[:, 1]
        print(f"[INFO] Applying helix_phase rotation of {phase_deg:.3f} degrees.")
    else:
        print("[INFO] helix_phase = 0 (no additional rotation of helix cross-sections).")

    # ---- Prepare curve points and basic arc-lengths ----
    pts = np.asarray(curve_points, dtype=float)
    if pts.shape[0] < 2:
        raise ValueError("Curve must have at least two points.")

    closed = (path_type == "closed")
    if closed:
        dist_end = np.linalg.norm(pts[-1] - pts[0])
        if dist_end > 1e-6:
            pts = np.vstack([pts, pts[0]])
        print(f"[INFO] Path type: closed (points: {pts.shape[0]})")
    else:
        print(f"[INFO] Path type: open (points: {pts.shape[0]})")

    arc_raw = compute_arc_lengths(pts)
    L_curve = arc_raw[-1]
    if L_curve <= 1e-6:
        raise ValueError("Curve length is too small or degenerate.")

    # ---- Interpret scale_mode ----
    mode: Optional[str] = None
    target_length: Optional[float] = None
    if isinstance(scale_mode, str):
        sm_str = scale_mode.strip()
        try:
            target_length = float(sm_str)
            if target_length <= 0:
                raise ValueError
            mode = "target_length"
        except ValueError:
            mode = sm_str.lower()
    else:
        target_length = float(scale_mode)
        if target_length <= 0:
            raise ValueError("Numeric scale_mode must be > 0.")
        mode = "target_length"

    if mode == "none":
        if (not closed) and L_curve + 1e-6 < helix_len:
            raise ValueError(
                "scale_mode='none' preserves both helix and curve lengths, so an "
                "open curve must be at least as long as the input PDB/helix "
                f"principal-axis length. Open curve length = {L_curve:.3f} Å; "
                f"PDB/helix axis length = {helix_len:.3f} Å. Use a longer open "
                "curve, use --path-type closed for periodic wrapping, or choose "
                "--scale-mode curve_to_helix / helix_to_curve / numeric."
            )

        print(
            "[INFO] scale_mode='none': preserving both PDB/helix and curve "
            "lengths; no curve scaling and no helix stretching."
        )
        if closed and L_curve + 1e-6 < helix_len:
            print(
                "[INFO] Closed curve is shorter than the PDB/helix axis; periodic "
                "wrapping will be used."
            )
        elif (not closed) and L_curve > helix_len + 1e-6:
            print(
                "[INFO] Open curve is longer than the PDB/helix axis; mapping uses "
                "the initial portion of the curve and leaves the remaining curve unused."
            )

        # Reuse numeric target-length mapping with target length equal to the
        # existing curve length. This gives factor-1 curve scaling while keeping
        # native PDB/helix axial spacing along the curve.
        target_length = L_curve
        mode = "target_length"

    if mode == "target_length" and (not closed) and target_length is not None and target_length < helix_len:
        print(
            f"[WARNING] Numeric scale_mode ({target_length:.3f} Å) is smaller than "
            f"the estimated helix axis length ({helix_len:.3f} Å) with path_type='open'. "
            "Many atoms will accumulate near the end of the curve. Consider using "
            "--path-type closed in this situation."
        )

    scaling_applied = False

    # ---- Apply scaling (if any) ----
    if mode == "curve_to_helix":
        scale = helix_len / L_curve
        anchor_pt = get_scale_anchor_point(scale_anchor, pts)
        pts = anchor_pt + (pts - anchor_pt) * scale
        arc = compute_arc_lengths(pts)
        scaling_applied = abs(scale - 1.0) > 1e-8
        print(f"[INFO] Original curve length (Å): {L_curve:.3f}")
        print(f"[INFO] Scaling curve to helix length (factor {scale:.3f})")
        print(f"[INFO] Scale anchor: {anchor_pt[0]:.3f} {anchor_pt[1]:.3f} {anchor_pt[2]:.3f}")
        print(f"[INFO] Scaled curve length (Å): {arc[-1]:.3f}")
    elif mode == "helix_to_curve":
        arc = arc_raw.copy()
        print(f"[INFO] Curve length (Å): {arc[-1]:.3f} (helix distributed over full curve; no curve scaling)")
    elif mode == "target_length" and target_length is not None:
        scale = target_length / L_curve
        anchor_pt = get_scale_anchor_point(scale_anchor, pts)
        pts = anchor_pt + (pts - anchor_pt) * scale
        arc = compute_arc_lengths(pts)
        scaling_applied = abs(scale - 1.0) > 1e-8
        print(f"[INFO] Original curve length (Å): {L_curve:.3f}")
        print(f"[INFO] Target curve length (Å): {target_length:.3f}")
        print(f"[INFO] Scaling curve by factor: {scale:.3f}")
        print(f"[INFO] Scale anchor: {anchor_pt[0]:.3f} {anchor_pt[1]:.3f} {anchor_pt[2]:.3f}")
        print(f"[INFO] Scaled curve length (Å): {arc[-1]:.3f}")
    else:
        raise ValueError(
            f"Unknown scale_mode '{scale_mode}'. "
            "Use 'curve_to_helix', 'none', 'helix_to_curve', or a positive number."
        )

    # ---- Reparameterize closed curve based on path_start ----
    total = arc[-1]
    if closed:
        ps = float(path_start)
        if ps < 0.0 or ps > 1.0:
            print(f"[WARNING] path_start={ps:.3f} is outside [0,1]; clamping.")
            ps = max(0.0, min(1.0, ps))

        if ps > 1e-6 and ps < 1.0 - 1e-6:
            print(f"[INFO] Reparameterizing closed curve for path_start={ps:.3f}.")
            pts, arc = reparameterize_closed_curve(pts, arc, ps)
            total = arc[-1]
            print(f"[INFO] After reparameterization, curve length (Å): {total:.3f}")
        else:
            if ps <= 1e-6:
                print("[INFO] path_start ≈ 0.0 → no reparameterization.")
            else:
                print("[INFO] path_start ≈ 1.0 → treated as 0.0 (no reparameterization).")
    else:
        if abs(path_start) > 1e-8:
            print("[INFO] path_start specified but path_type='open'; "
                  "path_start is ignored for open curves.")

    # ---- Build rotation-minimizing frame along (possibly scaled & reparameterized) curve ----
    Nf, Bf, Tf = compute_parallel_transport_frames(pts)
    total = arc[-1]
    closed = (path_type == "closed")  # unchanged, but keep semantics

    print(f"[INFO] Total arc length used for mapping (Å): {total:.3f}")
    if closed:
        print("[INFO] Closed curve will be treated as periodic (helix may wrap or overlap).")
    else:
        print("[INFO] Path is open; no periodic wrapping.")

    # ---- Holonomy per loop (for closed curves) ----
    holonomy_angle = 0.0
    if closed:
        # Complete the final-to-initial tangent turn before comparing normals.
        # This measures one full traversal of the exact closed polyline.
        end_normal_aligned = rotate_by_minimal_tangent_rotation(
            Nf[-1],
            Tf[-1],
            Tf[0],
            fallback_axis=Bf[-1],
        )
        holonomy_angle = float(
            np.arctan2(
                np.dot(Bf[0], end_normal_aligned),
                np.dot(Nf[0], end_normal_aligned),
            )
        )
        mapped_writhe = float(calculate_polyline_writhe(pts))
        writhe_residual_angle = float(
            2.0 * np.pi * (mapped_writhe - np.rint(mapped_writhe))
        )
        consistency_delta = float(
            np.arctan2(
                np.sin(holonomy_angle - writhe_residual_angle),
                np.cos(holonomy_angle - writhe_residual_angle),
            )
        )
        print(f"[INFO] Exact mapped-polyline writhe: {mapped_writhe:.6f}")
        print(f"[INFO] Exact frame holonomy per loop (deg): {np.degrees(holonomy_angle):.3f}")
        print(
            "[INFO] Holonomy/writhe consistency delta (deg): "
            f"{np.degrees(consistency_delta):+.6f}"
        )
        if abs(consistency_delta) > 1.0e-4:
            raise ValueError(
                "Closed-frame holonomy is inconsistent with the writhe of the "
                "mapped polyline; refusing to report or map mismatched geometry."
            )
    else:
        print("[INFO] Path is open; holonomy angle not used.")

    # ---- Build atom groups and group-level axis coordinates ----
    group_atom_indices, group_s = build_atom_groups(atoms, s_vals)
    G = len(group_atom_indices)
    residue_types = {classify_residue_type(atom.res_name) for atom in atoms}
    if residue_types == {"nucleic_acid"}:
        grouping_note = "phosphate/sugar/base per residue"
    elif "nucleic_acid" in residue_types:
        grouping_note = "mixed: nucleic acids use phosphate/sugar/base; proteins/other residues use whole-residue groups"
    else:
        grouping_note = "whole-residue groups for protein/other residues"
    print(f"[INFO] Built {G} atom groups ({grouping_note}).")

    group_s_query = np.zeros(G, dtype=float)
    group_phi_lap = np.zeros(G, dtype=float)

    for gid in range(G):
        s_axis = group_s[gid]

        if mode == "target_length":
            # Numeric scale_mode: preserve helix spacing and allow multi-wrap.
            s_local = s_axis - s_min  # >= 0
            if closed and total > 0.0:
                lap = int(np.floor(s_local / total))
                s_mod = s_local % total
                s_q = s_mod
                group_phi_lap[gid] = lap * holonomy_angle
            else:
                s_q = s_local
                if s_q < 0.0:
                    s_q = 0.0
                elif s_q > total:
                    s_q = total
        else:
            # Other modes: helix is distributed once over [0,total].
            t_norm = (s_axis - s_min) / helix_len  # ∈ [0,1]
            s_q = t_norm * total
            if closed and total > 0.0:
                s_q = s_q % total
            else:
                if s_q < 0.0:
                    s_q = 0.0
                elif s_q > total:
                    s_q = total

        group_s_query[gid] = s_q

    # ---- Sample curve/frame at each group center ----
    group_pos = np.zeros((G, 3), dtype=float)
    group_N = np.zeros((G, 3), dtype=float)
    group_B = np.zeros((G, 3), dtype=float)
    group_T = np.zeros((G, 3), dtype=float)

    for gid in range(G):
        pos_g, N_g, B_g, T_g = sample_curve_with_frame(pts, arc, Nf, Bf, Tf, group_s_query[gid])
        group_pos[gid] = pos_g
        group_N[gid] = N_g
        group_B[gid] = B_g
        group_T[gid] = T_g

    # ---- Map atoms using group frames (rigid group mapping) ----
    new_coords = np.zeros_like(coords, dtype=float)

    # Precompute group index per atom
    atom_group_index = np.full(len(atoms), -1, dtype=int)
    for gid, idx_list in enumerate(group_atom_indices):
        for idx in idx_list:
            atom_group_index[idx] = gid

    for i, (s_axis, loc) in enumerate(zip(s_vals, local)):
        gid = atom_group_index[i]

        # Fallback: if grouping failed for some atom (should not happen),
        # revert to single-atom mapping with holonomy (no path_start offset).
        if gid < 0:
            u, v, w = loc
            phi_lap = 0.0

            if mode == "target_length":
                s_local = s_axis - s_min
                if closed and total > 0.0:
                    lap = int(np.floor(s_local / total))
                    s_mod = s_local % total
                    s_query = s_mod
                    phi_lap = lap * holonomy_angle
                else:
                    s_query = s_local
                    if s_query < 0.0:
                        s_query = 0.0
                    elif s_query > total:
                        s_query = total
            else:
                t_norm = (s_axis - s_min) / helix_len
                s_query = t_norm * total
                if closed and total > 0.0:
                    s_query = s_query % total
                else:
                    if s_query < 0.0:
                        s_query = 0.0
                    elif s_query > total:
                        s_query = total

            pos, N_s, B_s, T_s = sample_curve_with_frame(pts, arc, Nf, Bf, Tf, s_query)

            if closed and abs(phi_lap) > 1e-12:
                cphi = np.cos(phi_lap)
                sphi = np.sin(phi_lap)
                u_rot = cphi * u - sphi * v
                v_rot = sphi * u + cphi * v
            else:
                u_rot, v_rot = u, v

            new_coords[i] = pos + u_rot * N_s + v_rot * B_s + w * T_s
            continue

        # Normal group-based mapping
        s_group = group_s[gid]
        u = loc[0]
        v = loc[1]
        w_axis = s_axis - s_group

        phi_lap = group_phi_lap[gid]
        if closed and abs(phi_lap) > 1e-12:
            cphi = np.cos(phi_lap)
            sphi = np.sin(phi_lap)
            u_rot = cphi * u - sphi * v
            v_rot = sphi * u + cphi * v
        else:
            u_rot, v_rot = u, v

        pos_g = group_pos[gid]
        N_g = group_N[gid]
        B_g = group_B[gid]
        T_g = group_T[gid]

        new_coords[i] = pos_g + u_rot * N_g + v_rot * B_g + w_axis * T_g

    return new_coords, pts, scaling_applied


def update_pdb_line_coords(line: str, coord: np.ndarray) -> str:
    """
    Replace the X,Y,Z coordinate fields in a PDB ATOM/HETATM line with new
    values, preserving all other columns.
    """
    x, y, z = coord.tolist()
    if len(line) < 54:
        line = line.ljust(54)
    return f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"


def make_pdb_remark_lines(messages: List[str], remark_number: int = 900) -> List[str]:
    """Format provenance messages as wrapped PDB REMARK records."""
    lines: List[str] = []
    prefix = f"REMARK {remark_number:3d} "
    width = max(20, 80 - len(prefix))
    for message in messages:
        text = " ".join(str(message).split())
        if not text:
            lines.append(prefix.rstrip())
            continue
        wrapped = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
        if not wrapped:
            lines.append(prefix.rstrip())
        else:
            for part in wrapped:
                lines.append(f"{prefix}{part}")
    return lines


def build_generation_remarks(
    helix_pdb_path: Optional[str],
    curve_xyz_path: Optional[str],
    scale_mode: str,
    path_type: str,
    helix_phase: float,
    twist: float,
    scale_anchor: str,
    path_start: float,
    interp_mode: str,
    interp_n: int,
    interp_p: int,
    curve_components: Optional[str] = None,
    min_corner_angle: float = DEFAULT_MIN_CORNER_ANGLE,
    helix_direction: str = DEFAULT_HELIX_DIRECTION,
) -> List[str]:
    """Build PDB REMARK lines describing how Curve It generated the file."""
    curve_source = curve_xyz_path if curve_xyz_path else "default planar ring curve"
    messages = [
        f"Generated by {APP_NAME} {APP_VERSION}.",
        f"Input PDB: {helix_pdb_path if helix_pdb_path else 'GUI-loaded PDB'}.",
        f"Curve source: {curve_source}.",
        f"Options: scale_mode={scale_mode}; path_type={path_type}; scale_anchor={scale_anchor}.",
        (
            f"Options: helix_phase={float(helix_phase):.6g} deg; "
            f"twist={float(twist):.6g} deg; path_start={float(path_start):.6g}."
        ),
        f"Options: helix_direction={helix_direction}.",
        f"Options: interp_mode={interp_mode}; interp_n={int(interp_n)}; interp_p={int(interp_p)}.",
        f"Options: min_corner_angle={float(min_corner_angle):.6g} deg (interp_mode=n only).",
        "Method: principal-axis coordinates mapped onto the target curve with a rotation-minimizing frame and rigid atom-group transforms.",
    ]
    if curve_components:
        messages.insert(4, f"Curve components selected: {curve_components}.")
    return make_pdb_remark_lines(messages)


def estimate_helix_length(atoms: List[AtomRecord]) -> float:
    """
    Estimate helix axis length from a list of AtomRecords.
    """
    coords = np.vstack([a.coord for a in atoms])
    _, _, _, s_vals, _ = compute_helix_local_coords(coords)
    return float(s_vals.max() - s_vals.min())


def estimate_total_curvature(points: np.ndarray,
                             curvature_mode: str = "auto") -> Tuple[Optional[float], str]:
    """Total curvature (radians) of a closed curve, and the estimator used.

    curvature_mode:
        - 'auto' (default): the turning-angle sum of the polyline when the
          curve is polygon-like (curve_looks_polygonal), or when the periodic
          spline through the points exceeds that sum by more than sampling a
          smooth curve explains (spline_excess_allowance), because the spline
          is then ringing between kinked points. Otherwise the periodic spline
          curvature of the supplied coordinates, which is closer for a coarse
          sample of a smooth curve. The geometry is never changed.
        - 'polyline': always the turning-angle sum, the exact total curvature
          of the polyline Curve It maps onto.
        - 'spline': always the periodic spline, after Savitzky–Golay smoothing
          (requires the curvature tools); for sharp corners this can
          overestimate total curvature.

    The second value names the estimator for the GUI and the run report,
    for example 'polyline (auto: polygon-like curve)'.
    """
    mode = (curvature_mode or "auto").strip().lower()
    force_polyline = mode in ("polyline", "pline", "discrete")
    force_spline = mode in ("spline", "smooth", "periodic")

    def polyline_sum() -> Optional[float]:
        try:
            return compute_discrete_total_curvature(points, closed=True)
        except Exception as e:
            print(f"[WARNING] polyline total curvature failed: {e}")
            return None

    if force_polyline:
        return polyline_sum(), "polyline (manual)"
    if not HAVE_CURVATURE_WRITHE:
        return polyline_sum(), "polyline (fallback; spline unavailable)"
    if force_spline:
        try:
            # Smooth even polygon-like curves, as requested.
            return fit_spline_and_calculate_curvature(smooth_closed_curve_force(points)), "spline (manual)"
        except Exception as e:
            print(f"[WARNING] spline total curvature failed: {e}")
            return None, "spline (manual)"

    polyline = polyline_sum()
    if curve_looks_polygonal(points):
        return polyline, "polyline (auto: polygon-like curve)"
    try:
        spline = float(fit_spline_and_calculate_curvature(points))
    except Exception as e:
        print(f"[WARNING] spline total curvature failed: {e}")
        return polyline, "polyline (auto: spline failed)"
    if polyline is not None and polyline > 0.0:
        excess = spline / polyline - 1.0
        if excess > spline_excess_allowance(points):
            return polyline, f"polyline (auto: spline overshoot {100.0 * excess:.1f}%)"
    return spline, "spline (auto)"


def compute_curve_metrics(points: np.ndarray,
                          closed: bool = True,
                          curvature_mode: str = "auto",
                          return_method: bool = False) -> Tuple[Any, ...]:
    """Compute basic geometric metrics of a curve.

    Returns:
        length, total_curvature, writhe; with return_method=True also the
        name of the total-curvature estimator (see estimate_total_curvature).

    Args:
        points: (N,3) polyline points.
        closed: whether to treat the curve as closed.
        curvature_mode: 'auto' (default), 'polyline' or 'spline', as in
            estimate_total_curvature.
        return_method: also return the estimator name.

    Notes:
        - Length is computed from the given polyline points. For a closed
          curve, it includes the final-to-first closing segment unless that
          segment is already represented by a duplicated endpoint.
        - Total curvature and writhe are only meaningful for closed curves.
    """
    points_for_length = np.asarray(points, dtype=float)
    if closed and len(points_for_length) >= 2:
        if np.linalg.norm(points_for_length[-1] - points_for_length[0]) > 1.0e-12:
            points_for_length = np.vstack((points_for_length, points_for_length[0]))
    length = float(compute_arc_lengths(points_for_length)[-1])

    if not closed:
        return (length, None, None, "N/A (open curve)") if return_method else (length, None, None)

    wr: Optional[float] = None

    # --- Total curvature ---
    total_curv, method = estimate_total_curvature(points, curvature_mode)

    # --- Writhe ---
    if HAVE_CURVATURE_WRITHE:
        try:
            # Curvature mode never changes writhe: every Curve It report uses
            # the exact closed polyline supplied for mapping.
            wr = calculate_polyline_writhe(points)
        except Exception as e:
            print(f"[WARNING] compute_curve_metrics failed for writhe: {e}")
            wr = None

    if return_method:
        return length, total_curv, wr, method
    return length, total_curv, wr



def write_output_pdb(pdb_text: str,
                     new_coords: np.ndarray,
                     output_pdb: str,
                     remark_lines: Optional[List[str]] = None) -> None:
    """
    Write an output PDB by replacing coordinates in ATOM/HETATM records
    (in order) with new_coords.
    """
    print(f"[INFO] Writing output PDB: {output_pdb}")
    out_lines: List[str] = []
    if remark_lines:
        out_lines.extend(remark_lines)
    coord_idx = 0
    for line in pdb_text.splitlines():
        if (line.startswith("ATOM") or line.startswith("HETATM")) and coord_idx < len(new_coords):
            updated = update_pdb_line_coords(line.rstrip("\n"), new_coords[coord_idx])
            coord_idx += 1
            out_lines.append(updated)
        else:
            out_lines.append(line.rstrip("\n"))

    with open(output_pdb, "w") as f:
        f.write("\n".join(out_lines) + "\n")


CONVERT_OUTPUT_EXTENSIONS = {
    ".vect": "vect",
    ".pdb": "fake-pdb",
    ".ent": "fake-pdb",
}


def resolve_convert_target(requested: str, output_path: str) -> str:
    """Decide the output format, from the option or from the extension.

    A .xyz can be either coordinate or molecular XYZ, so it cannot settle the
    question on its own and falls back to molecular, which is what the Convert
    XYZ dialog offers first.
    """
    target = (requested or "auto").strip().lower()
    if target != "auto":
        return target
    ext = os.path.splitext(output_path)[1].lower()
    return CONVERT_OUTPUT_EXTENSIONS.get(ext, "molecular")


def resolve_convert_closure(setting: str,
                            components: List[np.ndarray],
                            stated: Optional[List[bool]]) -> List[bool]:
    """One closed/open flag per component for --convert-closed.

    'auto' believes a VECT input, because it is the one format that states
    closure, and otherwise says open -- it never guesses from the geometry,
    since a wrong guess here silently changes what the output file means.
    """
    n = len(components)
    text = (setting or "auto").strip().lower()
    if text in {"all", "closed", "yes"}:
        return [True] * n
    if text in {"none", "open", "no"}:
        return [False] * n
    if text == "auto":
        if stated is not None and len(stated) == n:
            return list(stated)
        return [False] * n
    indices = set(parse_curve_component_selection(setting, n))
    return [index in indices for index in range(n)]


# The first entry of each Palette menu: View curve's is the viewer's own
# colours, Convert XYZ's is whatever is typed into its Colours field.
VIEW_PALETTE_DEFAULT = "default"
VECT_PALETTE_CUSTOM = "custom"


def palette_menu_choices(first_label: str) -> List[str]:
    """What a Palette menu offers: `first_label`, then DiLiuLab at every tint."""
    if lab_colors is None:
        return [first_label]
    return lab_colors.palette_choices(first_label)


def view_curve_palette_colors(choice: Optional[str]) -> Optional[List[str]]:
    """The component colours View curve hands the viewer for a Palette choice.

    None for default, so view_xyzV3 keeps its own tab10 colours and is called
    exactly as it was before the palette existed.
    """
    if lab_colors is None:
        if (choice or "").strip().lower() in {"", VIEW_PALETTE_DEFAULT}:
            return None
        raise ValueError(LAB_COLORS_MISSING_MESSAGE)
    if lab_colors.is_default(choice):
        return None
    return lab_colors.resolve_palette(choice, [])


def vect_palette_colors_text(choice: Optional[str]) -> Optional[str]:
    """What a Convert XYZ Palette choice writes into Colours, e.g. DiLiuLab-T80.

    None for custom, which leaves Colours to what is typed there.
    """
    if lab_colors is None or not choice or choice == VECT_PALETTE_CUSTOM:
        return None
    tint = lab_colors.lab_tint_of(choice)
    return f"{lab_colors.PALETTE_NAME}-{tint}" if tint else None


def vect_palette_choice(colors_text: Optional[str]) -> str:
    """The Convert XYZ Palette choice that matches what Colours holds."""
    if not HAVE_VECT_IO:
        return VECT_PALETTE_CUSTOM
    return vect_io.color_spec_palette(colors_text) or VECT_PALETTE_CUSTOM


def run_convert_cli(args: argparse.Namespace) -> None:
    """Convert one curve file to another format (the CLI Convert XYZ)."""
    input_path, output_path = args.convert
    target = resolve_convert_target(args.convert_to, output_path)
    if target not in {"coordinate", "molecular", "fake-pdb", "fake_pdb", "vect"}:
        raise SystemExit(f"Unsupported --convert-to value: {args.convert_to}")
    if target == "fake_pdb":
        target = "fake-pdb"

    try:
        with open(input_path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError as exc:
        raise SystemExit(f"Failed to read {input_path}: {exc}")

    try:
        components = read_xyz_curve_components_from_text_as(text, input_format=args.convert_from)
        stated = read_curve_closure_from_text(text)
        scale_factor = float(args.convert_scale)
        components = scale_xyz_components(components, scale_factor)
        flags = resolve_convert_closure(args.convert_closed, components, stated)
    except Exception as exc:
        raise SystemExit(f"Failed to read {input_path}: {exc}")

    total_points = int(sum(component.shape[0] for component in components))
    print(f"[INFO] Read {len(components)} component(s), {total_points} point(s): "
          f"{describe_curve_components(components)}")
    if stated is not None:
        shut = sum(1 for flag in stated if flag)
        print(f"[INFO] The input states {shut} closed and {len(stated) - shut} open component(s).")

    try:
        if target == "vect":
            if not HAVE_VECT_IO:
                raise ValueError(VECT_MISSING_MESSAGE)
            vect_io.write_vect(
                output_path,
                components,
                closed=flags,
                colors=args.convert_color or None,
                source=os.path.basename(input_path),
                tool=f"{APP_NAME} {APP_VERSION}",
            )
            closed_label = format_curve_component_selection(
                [i for i, flag in enumerate(flags) if flag]) if any(flags) else "none"
            palette = vect_io.color_spec_palette(args.convert_color)
            palette_note = f", colours: {palette} palette" if palette else ""
            print(f"[INFO] Wrote Geomview VECT: {output_path} "
                  f"({len(components)} component(s), closed: {closed_label}{palette_note})")
        elif target == "fake-pdb":
            closed_indices = [i for i, flag in enumerate(flags) if flag]
            count = write_fake_pdb_from_components(
                output_path,
                components,
                atom_name=args.convert_atom_name,
                resname=args.convert_resname,
                element=args.convert_element,
                start_resseq=1,
                closed_chain_indices=closed_indices,
            )
            closed_label = format_curve_component_selection(closed_indices) if closed_indices else "none"
            print(f"[INFO] Wrote fake PDB: {output_path} ({count} atom(s), closed chains: {closed_label})")
        elif target == "molecular":
            points = combine_curve_components(components)
            write_molecular_xyz_curve(
                output_path, points, element=args.convert_element,
                comment=f"Curve points converted by {APP_NAME} {APP_VERSION}")
            if len(components) > 1:
                print(f"[WARN] Molecular XYZ has no component separator; "
                      f"{len(components)} components were joined into one block.")
            print(f"[INFO] Wrote molecular XYZ: {output_path} ({points.shape[0]} point(s))")
        else:
            points = combine_curve_components(components)
            write_plain_xyz_curve(output_path, points)
            if len(components) > 1:
                print(f"[WARN] {len(components)} components were joined into one block, "
                      f"which is what the Convert XYZ dialog does too. Write VECT to keep "
                      f"them apart, or select one component at a time.")
            print(f"[INFO] Wrote coordinate XYZ/txt: {output_path} ({points.shape[0]} point(s))")
    except Exception as exc:
        raise SystemExit(f"Failed to write {output_path}: {exc}")

    if scale_factor != 1.0:
        print(f"[INFO] Scale factor applied: {scale_factor:g}")


def write_rescaled_curve_xyz(curve_xyz_path: Optional[str],
                             scaled_curve_pts: np.ndarray,
                             scaling_applied: bool) -> None:
    """
    If the curve was scaled and an original XYZ path is known, write a
    '_rescaled' XYZ alongside it.
    """
    if curve_xyz_path is None or not scaling_applied:
        return

    curve_dir = os.path.dirname(curve_xyz_path)
    base_curve = os.path.basename(curve_xyz_path)
    stem_c, ext_c = os.path.splitext(base_curve)
    if not ext_c:
        ext_c = ".xyz"
    # The body written below is always plain coordinate rows, so a .vect input
    # must not hand its extension to the sidecar: that would produce a file
    # named VECT that no VECT reader could open.  Use Convert XYZ... to turn
    # the rescaled curve back into VECT.
    if ext_c.lower() == ".vect":
        ext_c = ".xyz"
    rescaled_name = f"{stem_c}_rescaled{ext_c}"
    rescaled_path = os.path.join(curve_dir, rescaled_name)
    print(f"[INFO] Writing rescaled curve XYZ: {rescaled_path}")
    with open(rescaled_path, "w") as f:
        for p in scaled_curve_pts:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def launch_gui() -> None:
    """
    Launch a simple Tkinter GUI for interactive use of Curve It.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except Exception as e:
        raise SystemExit(f"Tkinter GUI not available: {e}")

    # Local state
    atoms: Optional[List[AtomRecord]] = None
    pdb_text: Optional[str] = None
    helix_pdb_path: Optional[str] = None

    curve_points_raw: Optional[np.ndarray] = None
    curve_points: Optional[np.ndarray] = None  # interpolated curve used for embedding/viewing
    curve_xyz_path: Optional[str] = None
    curve_components_raw: Optional[List[np.ndarray]] = None
    selected_curve_component_indices: List[int] = []

    root = tk.Tk()
    root.title(f"{APP_NAME} {APP_VERSION} - {APP_TITLE}")
    from curve_it_lib import azbmost_ui as ui
    try:
        # The glyphs and purposes of the tools only Curve It has; the shared
        # azbmost files are left as every AZBMOST module has them.
        from curve_it_lib import curve_it_icons
        curve_it_icons.register(ui)
    except Exception:
        pass
    ui.apply_theme(root, "curve_it")
    root.geometry("1440x1000")
    root.minsize(1120, 700)
    loaded_gui_images: List[Any] = []

    def load_optional_icon(icon_filenames: List[str], subsample: int = 1) -> Optional[Any]:
        for icon_filename in icon_filenames:
            icon_path = resource_path(os.path.join("assets", icon_filename))
            if not os.path.isfile(icon_path):
                continue
            try:
                icon_image = tk.PhotoImage(file=icon_path)
                if subsample > 1:
                    icon_image = icon_image.subsample(subsample, subsample)
                loaded_gui_images.append(icon_image)
                return icon_image
            except Exception:
                continue
        return None

    icon_image = load_optional_icon(["icon.png"])
    if icon_image is not None:
        try:
            root.iconphoto(True, icon_image)
            root._curve_it_icon_image = icon_image
        except Exception:
            pass
    root._curve_it_loaded_gui_images = loaded_gui_images

    # --- Variables ---
    helix_path_var = tk.StringVar()
    curve_path_var = tk.StringVar()
    output_path_var = tk.StringVar()

    helix_len_var = tk.StringVar(value="N/A")
    curve_len_var = tk.StringVar(value="N/A")
    total_curv_var = tk.StringVar(value="N/A")
    writhe_var = tk.StringVar(value="N/A")
    curve_n_raw_var = tk.StringVar(value="N/A")
    curve_n_used_var = tk.StringVar(value="N/A")
    interp_out_path_var = tk.StringVar(value="N/A")
    curve_components_var = tk.StringVar(value="N/A")
    view_palette_var = tk.StringVar(value=VIEW_PALETTE_DEFAULT)

    scale_mode_var = tk.StringVar(value="curve_to_helix")
    numeric_length_var = tk.StringVar(value="340.0")  # example default

    scale_anchor_mode_var = tk.StringVar(value="centroid")
    scale_anchor_custom_var = tk.StringVar(value="0,0,0")

    path_type_var = tk.StringVar(value="closed")  # default closed in GUI
    helix_phase_var = tk.StringVar(value="0.0")
    twist_var = tk.StringVar(value="0.0")
    path_start_var = tk.DoubleVar(value=0.0)
    helix_direction_var = tk.StringVar(value=DEFAULT_HELIX_DIRECTION)

    # Curve interpolation (see interpolate_xyz.py)
    interp_mode_var = tk.StringVar(value="none")  # none | n | p
    interp_n_var = tk.StringVar(value="200")
    interp_p_var = tk.StringVar(value="0")
    min_corner_angle_var = tk.StringVar(value=f"{DEFAULT_MIN_CORNER_ANGLE:g}")


    # Total curvature estimation mode for GUI reporting
    #   auto    : detect polygon-like curves and choose polyline vs spline automatically
    #   polyline: always use polyline turning-angle sum (robust for sharp corners)
    #   spline  : always use smoothed periodic spline curvature (may overestimate at corners)
    curvature_mode_var = tk.StringVar(value="auto")
    curvature_used_var = tk.StringVar(value="N/A")


    help_topics = {
        "helix_pdb": (
            "Helix PDB",
            "Choose the input PDB to bend. The structure should have a meaningful roughly straight principal axis.\n\n"
            "Examples:\n"
            "- a straight DNA/RNA helix\n"
            "- an alpha helix or coiled-coil protein\n"
            "- an elongated filament-like PDB\n\n"
            "Compact globular proteins may not fit well because one principal axis is not a good shape description.\n\n"
            "A helix with corners already built (Bend Helix pivots, bent D/L junctions) goes to Other tools > Corner Curve It, which curves each side on its own arc and keeps the corners."
        ),
        "curve_xyz": (
            "Curve file",
            "Choose an optional curve file containing 3D points. Plain x y z rows, standard molecular XYZ, and Geomview VECT are all accepted, and the format is recognised from the contents rather than the extension.\n\n"
            "Example plain file:\n"
            "0 0 0\n"
            "5 0 2\n"
            "10 4 6\n\n"
            "A VECT file is what Geomview reads and what ridgerunner writes. It is the one curve format that states whether each component is a closed loop, so loading one sets Path type for you; changing Path type afterwards still wins.\n\n"
            "If no curve file is selected, Curve It uses a default planar ring."
        ),
        "curve_metrics": (
            "Curve Metrics",
            "Curve length is the polyline arc length. Writhe is calculated from "
            "that exact closed polyline, which is also the mapping path; changing "
            "curvature mode does not change the writhe calculation. Total curvature "
            "and writhe are reported for closed curves only.\n\n"
            "Use these as geometry checks before running the fit."
        ),
        "view_palette": (
            "View Palette",
            "Chooses the component colours View curve draws with.\n\n"
            "default is the viewer's own colours, unchanged: matplotlib's ten tab10 colours, repeating after ten.\n\n"
            "DiLiuLab is the lab's nine figure colours from gr_colors, in the order red, blue, magenta, cyan, orange, purple, green, yellow, mint green, repeating after nine, so component A is red, B blue, C magenta, and a tenth component J starts again at red. T100 is the full colour, and T80, T60, T40 and T20 are the same colours mixed toward white, so T40 and T20 are pale and can be hard to see on the viewer's white background. The palette's neutral black or gray is not used. The colours are read from assets/diliulab_colors.json.\n\n"
            "The palette colours a curve with more than one component. A single-component curve is drawn with its points coloured by position along it, from start to end, which no palette changes. The plain plot Curve It falls back to when its full viewer cannot be loaded ignores the palette too: it draws the curve as one gray line with every point in a single colour. Only the view changes: nothing Curve It writes depends on this menu. To colour the components of a VECT file, use Palette in Convert XYZ...."
        ),
        "curve_components": (
            "Curve Components",
            "Blank lines in a coordinate XYZ/txt file split the curve into components A, B, C, and so on. In a Geomview VECT file each polyline is one component, in the order the file lists them.\n\n"
            "Use Select components to choose which components are used for fitting. Selected components are concatenated in file order for fitting and metrics."
        ),
        "xyz_convert": (
            "XYZ Converter",
            "Convert curve coordinate files in one window.\n\n"
            "Coordinate XYZ/plain format:\n"
            "x y z\n"
            "x y z\n\n"
            "Molecular XYZ format:\n"
            "number_of_points\n"
            "comment line\n"
            "X x y z\n"
            "X x y z\n\n"
            "Geomview VECT format:\n"
            "VECT\n"
            "n_components n_points n_colours\n"
            "points per component (negative means closed)\n"
            "colours per component\n"
            "x y z ...\n"
            "r g b a ...\n\n"
            "VECT is what Geomview reads and what ridgerunner writes. It is the only format here that records whether each component is a closed loop, in the sign of its vertex count, so a closed component never repeats its first point. Loading a VECT input fills in Closed components from its header.\n\n"
            "Colours are one per component, separated by commas: red,blue or #ff0000 or 1 0 0 1, 0 0 1 1. A colour may also be one of the DiLiuLab colours by name, spelled the way the lab's colour lists spell it, the name followed by its tint, T100, T80, T60, T40 or T20: RedT80,BlueT80, or MintGreenT60 and GrayT40. Names mix freely with the other forms, as in RedT80, #00ff00, 0 0 1. The tint is what makes a name the lab's, so red on its own stays pure red; DiLiuLab red means RedT100. Fewer colours than components cycle. Leave it blank for opaque white. Palette writes a palette's name into Colours, such as DiLiuLab-T80: the lab's nine colours, red, blue, magenta and so on, repeating after nine; T40 and T20 are pale. custom removes a palette name. Colours are not geometry and are lost through any format that cannot hold them, which is all the others.\n\n"
            "Fake PDB output writes one atom per residue for molecular visualization. By default each point becomes atom CA in residue ALA; blank-line-separated coordinate components become chains A, B, C, and so on. Closed chains can be marked with LINK records, and a VECT input fills those in from its own header.\n\n"
            "Coordinate and molecular XYZ output join every component into one block. Only VECT and fake PDB keep them apart.\n\n"
            "The scale factor multiplies every output x/y/z coordinate before writing."
        ),
        "svg2xyz": (
            "SVG to XYZ",
            "Open the 2D drawing converter.\n\n"
            "It reads an SVG and writes a coordinate XYZ/txt curve file in which every z is the same constant, 0 by default. Each drawn path, polyline, polygon, line, rect, circle, and ellipse becomes one component, so a drawing holding several curves produces a curve file holding the same number of space curves, selectable as components A, B, C, and so on.\n\n"
            "Bezier and elliptical-arc geometry is flattened by adaptive subdivision at a tolerance you choose, so corners stay exact and arcs stay smooth. Group and element transforms are composed exactly, and hidden geometry, text, images, and anything inside defs are skipped.\n\n"
            "The SVG y axis points down the page, so it is flipped by default and the exported curve comes out with the same orientation as the drawing. Closed shapes are written without repeating the first point, which is the convention Curve It expects for Path type: closed.\n\n"
            "Pick individual curves with the components field, using the same A, B, C labels this GUI uses: A, or B,C, or A-C. Selection happens after sizing and centering, so a curve pulled out on its own stays in register with the rest of the drawing. Include and exclude select instead by id, class, or enclosing group name, and do reframe the output; that is how the decoration is dropped from a Plane It projection SVG."
        ),
        "kp2xyz": (
            "KnotPlot to XYZ",
            "Open the knot and link catalogue extractor.\n\n"
            "It pulls xyz coordinates out of the knot and link catalogue that ships with KnotPlot and writes them as coordinate XYZ/txt curve files that load directly as Curve It curve inputs. The shipped catalogue files are in KnotPlot's own binary format, so the tool drives KnotPlot itself to read them; a local KnotPlot installation is therefore required. Get it from https://knotplot.com/download/. The tool searches the usual install locations, and the KNOTPLOT environment variable can point at the binary, or KNOTPLOT_HOME at the install folder, when it lives somewhere else.\n\n"
            "Catalogue entries are named exactly the way KnotPlot names them, so ask for 4.1, 6.3.2, or 8.19 the same way you would type load 6.3.2 in KnotPlot. Generator commands work too: enter torus 2 3 for a trefoil built on the fly. Note that KnotPlot's torus p q winds p times about the axis and q times about the tube, and that not every text orders those two numbers the same way, so a (p,q) quoted in a paper may be this tool's torus q p; the knot type is the same either way, the shape is not. List the catalogue to see everything the installed copy provides.\n\n"
            "Preview extracts the current targets into a temporary folder and opens them in Curve It's own 3D curve viewer without touching the output folder, so a knot can be looked at before it is kept; Extract is what writes files. A link comes out as several components separated by blank lines, which Curve It reads as components A, B, C, and so on, so the whole link can be loaded at once and individual components selected afterward. A closed component is written without repeating its first vertex, which is the convention Curve It expects for Path type: closed. Closure is measured per component rather than assumed and is recorded in the # header, so a target that does come back as an open arc, typically a generator command rather than a catalogue entry, is labelled closed=no instead of being passed off as a loop. Resolution is set with the bead count, and on a multi-component link that count is the total across all components, divided between them roughly in proportion to their length.\n\n"
            "Dotted and underscored spellings are NOT interchangeable. The catalogue's basic/ folder holds 585 knot and link files, the ones carrying KnotPlot's own file header, 522 of them distinct by content, and 93 names appear in both spellings. Only 63 of those 93 pairs are byte-identical; the other 30 pairs differ, and 28 of those 30 are the two MIRROR IMAGES of the same knot type, one of each handedness. Measured with this project's own writhe tool, curve_it_lib/cal_xyz_total_curvature_writheV2.py at its defaults, 8.19 gives -8.6265 and 8_19 gives +8.6265, and 7.3 gives -7.1239 against +7.0459 for 7_3. Differing pairs include 7.3/7_3, 7.4/7_4, 7.7/7_7, 8.10/8_10, 8.13/8_13, and 8.19/8_19. Two of the 30 are NOT mirror pairs: 9.20/9_20, measured by the same tool as +6.3466435 and +6.3466357, and 9.35/9_35, +7.5392091 and +7.5392188, carry the SAME handedness, so neither pair is a chiral pair. They are not one conformation stored in a different orientation either: the two files differ by content hash and their writhes differ in the fifth decimal, so each of those pairs is two slightly DIFFERENT conformations of the same handedness. Listing the catalogue collapses only the byte-identical copies, by content hash, so both members of every differing pair are kept and offered. If handedness matters, as it does in DNA topology, pick the spelling deliberately and check the sign of the writhe.\n\n"
            "The tool can also write the MIRROR IMAGE of any catalogue entry, so either handedness is available even where the catalogue ships only one. Reflection negates exactly one coordinate: one negated axis is a true mirror, while negating two is merely a rotation, so one axis is used at a time. The default axis is z, which leaves x and y untouched, so the projection seen down the z axis is identical while every crossing swaps over and under, the textbook mirror of a knot diagram. Reflection negates the writhe, the linking number, and every other chirality-sensitive invariant; mirroring 8.19 turns writhe -8.6265 into +8.6265, matching KnotPlot's own 8_19 to eight significant figures. For an AMPHICHIRAL knot such as 4.1, whose shipped conformation measures +0.1524 by the same tool and mirrors to -0.1524, both near zero, the mirror is the SAME knot type, a different conformation and not a new knot. A reflected file is written as <stem>_mirror.xyz, or <stem>_mirror_A.xyz per component when split, and its # header records that the coordinates were reflected and on which axis, so a file on disk is never ambiguous about its handedness.\n\n"
            "These are KnotPlot's shipped conformations, exported as they are. The tool never relaxes, tightens, or smooths them, so the shape it writes is the shape KnotPlot ships. That is a promise about the shape, not about every coordinate: setting a bead count resamples the curve, which moves the vertices along that same shape, and the optional reflection above negates one axis. They are correct representatives of each knot and link type, though not tight or ropelength-minimizing ones."
        ),
        "read_ropelengthdata": (
            "Read ropelengthdata",
            "Open the reader for Jason Cantarella's ropelength data set of tight knots and links.\n\n"
            "The data set is a folder of tight, ropelength-minimised conformations: one <name>_best.vect per knot or link, and an index, ropelength_data.txt, giving each one's polygonal ropelength, ropelength bound, edges, residual and writhe. It comes from \"Knot Tightening By Constrained Gradient Descent\" (Ashton, Cantarella, Piatek, Rawdon) and \"The Shapes of Tight Composite Knots\" (Cantarella, La Pointe, Rawdon). The data set is not bundled: point the tool at the folder with Locate data folder..., which it remembers for next time, or with the ROPELENGTHDATA environment variable.\n\n"
            "Names are the data set's own: 3_1 is the trefoil, 6_3_2 the Borromean rings, and 3_1_#_3_1_m a connected sum, the square knot, _m marking a mirrored summand. Browse data set... lists them in crossing-number order, and its prime knots and links only box hides the sums.\n\n"
            "Each entry can be written as coordinate XYZ, Geomview VECT, fake PDB and molecular XYZ, through the same functions as Convert XYZ, and as GLB or STL rods through XYZ to 3D Model's. The data set is scaled to tube radius 0.5, so the tight rope is 1 thick; scale multiplies the coordinates, so 20 gives a rope 20 Å thick, as for B-DNA. Each entry is centred on its vertex mean unless told otherwise, closure comes from the VECT file, and no vertex is moved, resampled or smoothed. A link's components are written as A, B, C, so select one at a time with Select components...."
        ),
        "local_curvature_torsion": (
            "Local Curvature/Torsion",
            "Open the local curve analysis tool. It writes a CSV table with normalized path position, coordinates, local curvature, regularized local torsion, and local writhe density.\n\n"
            "The tool includes a quick example for a three-lobe trefoil knot, the (2,3) torus knot:\n"
            "x(t) = (2 + cos(3t)) cos(2t)\n"
            "y(t) = (2 + cos(3t)) sin(2t)\n"
            "z(t) = sin(3t)"
        ),
        "generate_helical_curve": (
            "Generate Helical Curve",
            "Open the circular helix curve generator.\n\n"
            "It writes a plain-coordinate XYZ file with one x y z point per line. The generated file can be loaded directly as a Curve It curve input."
        ),
        "generate_sc": (
            "Generate SC",
            "Open the plectonemic supercoil-axis generator.\n\n"
            "It writes a closed, plain-coordinate XYZ curve that can be loaded directly as a Curve It curve input; use path type closed.\n\n"
            "Generate SC V3_9 fits the exact serialized-polyline Gauss writhe used by Curve It and, for nonzero integer W, screens 256 deterministic reflection-paired projections for the requested signed crossing sum. Arm-phase trimming is enabled by default and can be disabled. The default design uses L = 1071 and maximizes qualifying views while retaining a minimum final measured central-arm radius of 13; users can instead select a qualifying-view target. The default arm-height family remains H0 = 2R. An opt-in H0 = 0 mode repeats the complete optimization and validation pipeline for nonzero W, with arm and loop endpoint directions calculated from exact parametric derivatives rather than plotted samples. At W = 0 it directly writes a verified planar ring because the arm/loop parameterization has collapsed. The GUI presents the final-radius field before qualifying views and dynamically disables fields that do not apply to the selected screening state. Its output filename automatically records L, W, radius/screening mode, opening-angle selection, and nondefault H0 mode until a custom name is entered. A final z-axis rotation restores the symmetric fixed-xz presentation used by V2.2, and its centered phase interval preserves |W| crossings for phase_trim < 1. The default automatic opening-angle objective minimizes total bending energy, proportional to integral kappa(s)^2 ds; alternatives minimize the largest local curvature or total curvature. Equal-lobes mode supports trimmed and untrimmed geometry, resolving the angle at each trim to preserve terminal/middle lobe equality. A manual mode retains a user-provided opening angle. An Angle search setting chooses how an automatic angle is found: quick, the default, optimizes it for the default-trim curve and keeps it during screening, while accurate screens and serializes every candidate angle and ranks them by the objective of the curve actually written, taking minutes rather than seconds. A Curve family setting adds a loosely interwound twisted ring: its fixed-xz view crosses itself N times between N + 1 equal lobes, and the end-on ellipse ratio or the lobe aspect is fitted so the writhe is exact; a loose crossing carries less than one unit of writhe, so N exceeds |W|. The report includes plectoneme_phase_turns = |theta_total|/(2*pi), the H0 construction mode, nominal construction radius and final measured arm radius, final-radius screening constraint, V2.2-style middle-segment peaks, lobe heights, symmetry rotation, multi-view diagnostics, curvature metrics, PCA/fixed-xz checks, and exact writhe."
        ),
        "plane_it": (
            "Plane It",
            "Open the Plane It companion tool.\n\n"
            "Plane It projects selected atoms or 3D points from PDB/XYZ/text files into 2D SVG using PCA or current XY coordinates. It also supports projection-basis output, JSON metadata, optional CSV output, line drawing, and DSSR base-pair lines."
        ),
        "curved_connector": (
            "Curved Connector",
            "Open the curved nucleic-acid connector screening tool.\n\n"
            "It screens connector lengths from a straight duplex template, bends each candidate along a practical clamped Euler-elastica proxy centerline, and writes ranked PDB assemblies plus connector_summary.tsv.\n\n"
            "The V3_4 tool can optionally enforce a sampled maximum local curvature limit during centerline optimization and includes the endpoint twist mismatch in output PDB filenames.\n\n"
            "The reported twist_mismatch_deg is an endpoint base-pair orientation mismatch, not integrated curve torsion or material twist energy."
        ),
        "xyz2model": (
            "XYZ to 3D Model",
            "Open the solid-model builder for 3D printing and rendering.\n\n"
            "It sweeps a round rod along every curve in a coordinate XYZ/txt file and writes a binary STL with all components in one multi-shell file, plus a binary GLB with one separately colored mesh per component. Closed loops and open strands are both handled; open ends receive rounded caps. An existing STL/OBJ/PLY/GLB/3MF/OFF mesh can also be loaded, in which case the tool only rescales it.\n\n"
            "The scale factor is applied to the centerline first, then the rod is swept, so the rod diameter is in final output units and the scale factor does not change it:\n"
            "input coordinates x scale -> centerline + diameter -> solid\n\n"
            "MODEL SIZE is the printed extent. A rod of radius r reaches r beyond the centerline on every axis, so the solid is exactly one rod diameter larger than the centerline extent on each of the three axes; compare that number against the build volume. The measured size read back from the finished mesh comes out slightly under MODEL SIZE because the tube is a 24-sided prism inscribed in the true circle.\n\n"
            "CLEARANCE is the closest approach between each pair of components, measured exactly segment to segment on the centerlines, less one rod diameter to give the gap between the finished surfaces. A gap at or below zero means those components fuse into one piece, so the report also names the thickest rod that keeps every component separate.\n\n"
            "Output names carry the rod diameter, so curve.xyz at diameter 2.0 writes curve-D2.0.stl and two rod sizes off one curve do not overwrite each other. A mesh input carries the scale factor instead.\n\n"
            "When the main window already has a curve file loaded, it opens with that file selected. Requires the trimesh package."
        ),
        "reverse_curve_it": (
            "Reverse Curve It",
            "Recover a centerline XYZ from a curved PDB and the original straight PDB template.\n\n"
            "The tool reverses local atom-group transforms, keeping the curve in the curved model's coordinate frame, in Angstrom. It matches atoms by chain, residue, atom name and alternate location, so record order and serial numbers may change.\n\n"
            "Use the complete original straight template. Curve It's saved REMARKs supply path type, helix direction and extra twist when available. Without saved twist, the tool estimates it from the atomic coordinates; enter estimate to force this fit, or a number to use a known angle. The report gives the estimated signed total twist, an approximate standard error and group fit errors. Global phase needs no input.\n\n"
            "The output samples the occupied path. Original vertices, unused endpoints and gaps cannot be reconstructed from the two models. Closed curves omit the repeated first point; select closed when loading that XYZ into Curve It. Groups need at least three noncollinear matched atoms, so a CA-only or P-only model is insufficient."
        ),
        "corner_curve_it": (
            "Corner Curve It",
            "Curve a helix whose corners are already built onto arcs in one plane, every corner in or out of phase with the curve.\n\n"
            "Use it for a duplex bent at RE_Helix Bend Helix pivots, or D- and L-RNA joined by bent mirror junctions. Each straight side gets its own arc, every corner is kept exactly as built, and each corner bends towards the inside of the curve (in) or away from it (out), chosen corner by corner, mixed if you like. A closed ring is solved so that it closes, flat, with the bending spread evenly and as little extra twist as the side lengths allow. Corner mode designs the arcs, so no curve file is needed.\n\n"
            "A corner bends about a direction that turns with the helix, so the lengths between corners decide where the bends point. Check phases reports, before solving, how much extra twist each side needs for the phases you chose, and which side lengths, or which flipped phase, would need less. It also says when the helix axes pass beside each other at the corners so that a ring with those phases cannot lie flat.\n\n"
            "The window opens with the main window's helix PDB. From the command line: curve_it.py bent.pdb --corners auto --corner-phase in,out,in,out."
        ),
        "multicolor_split": (
            "Multicolor Split",
            "Open the multicolour 3D-printing splitter.\n\n"
            "It turns a PDB or mmCIF model into one STL per colour for a multi-material printer, for example one fed by an AMS, one part per chain or chain group, or per atom selection written in ChimeraX's or UCSF Chimera's convention, such as each strand's backbone and then the bases. The parts tile the whole molmap surface exactly, with no gaps, no overlaps, and no wrong-colour slivers, because only one side of each colour boundary is built from a field and the other side is its exact complement.\n\n"
            "The tool runs UCSF ChimeraX headless for molmap and marching cubes, so a local ChimeraX installation is required. Get it from https://www.cgl.ucsf.edu/chimerax/download.html. The tool finds it automatically, and the CHIMERAX environment variable or the tool's own ChimeraX field can point at it when it lives somewhere else. It also needs the Python packages scipy, trimesh, and manifold3d, and UCSF Chimera 1.x only for selections written in Chimera's convention.\n\n"
            "It writes one STL per part, the whole as one more STL for reference only, a text and a JSON report with the level scan and the validation, and PNG and GLB previews; with blob parts and Pads, also one STL of pads under the blob faces the slicer's support would touch, where a pad fits at least 0.5 Å from the other parts and blobs; with Sticks, the last part reaches into the blobs along the bonds between them, a stick capped with a ball in each, so each blob is keyed into the rest; with Divide the rest by chain, each chain gets its own part of the rest, such as restA and restB. Models come out laid flat and without hydrogens by default. Import all the part STLs into the slicer at once so they stay registered.\n\n"
            "When the curved Output PDB exists, it opens with that file selected, otherwise with the loaded input PDB, and its default output folder, <stem>_molmap<resolution>_split, is then created next to that PDB. Every field and checkbox in the tool's own window has its own ? explanation, with an example for every entry field."
        ),
        "path_type": (
            "Path Type",
            "closed treats the curve as a periodic loop and can wrap the fitted PDB around the curve.\n\n"
            "open treats the curve as a path with distinct start and end points.\n\n"
            "Example: use closed for rings; use open for arcs, spirals, or drawn centerlines.\n\n"
            "A Geomview VECT curve states this in its own header, in the sign of each component's vertex count, and loading one sets this menu to match. Every other format leaves it unsaid. Whatever this menu shows when the run starts is what is used."
        ),
        "interp_mode": (
            "Interpolation Mode",
            "none uses the curve as-is.\n\n"
            "n resamples the curve to exactly n points, evenly spaced by arc length.\n\n"
            "p inserts p evenly spaced points between every adjacent pair of curve points."
        ),
        "min_corner_angle": (
            "Min Corner Angle",
            "Used only when interpolation mode is n.\n\n"
            "The smallest turning angle, in degrees, that makes a curve vertex count as a corner. It is a threshold, not an angle applied to the curve.\n\n"
            "Evenly spaced samples step straight over a sharp vertex, so resampling a polygonal curve clips its corners. Every vertex that turns by at least this much is reproduced exactly instead, and each smooth stretch between two kept corners is resampled on its own.\n\n"
            "On smooth, densely sampled curves no vertex reaches 20 degrees, so this changes nothing at all. On coarse polygonal curves it preserves contour length that blind resampling loses.\n\n"
            "Set it to 0 for the blind resampling Curve It used before this option existed.\n\n"
            "The same threshold and default are used by the SVG to XYZ tool, which shares this resampler."
        ),
        "interp_n": (
            "Interpolation n",
            "Used only when interpolation mode is n.\n\n"
            "Example: n = 400 creates a 400-point curve with approximately even arc-length spacing."
        ),
        "interp_p": (
            "Interpolation p",
            "Used only when interpolation mode is p.\n\n"
            "Example: p = 5 inserts five new points between every adjacent point pair."
        ),
        "curvature_mode": (
            "Curvature Mode",
            "auto reports the sum of the turning angles of the polyline when the curve is polygon-like: straight stretches meeting at corners, including a polygon whose edges are cut into collinear points, as kp2xyz writes KnotPlot's polygons, whatever its corner angles. "
            "It does the same when the periodic spline through the points turns more than the polyline by more than sampling a smooth curve explains, because the spline is then ringing between kinked points. "
            "Otherwise it reports the periodic spline curvature, which is closer for a coarse sample of a smooth curve. Curvature used names the estimator and the reason.\n\n"
            "Example: KnotPlot's torus 2 6, whose components are 40-sided polygons with corners of 17 to 24 degrees written as 400 points, gives 867.6 degrees, its turning-angle sum; a spline through the same points would give 1313.9 degrees.\n\n"
            "polyline always uses the sum of turning angles, the exact total curvature of the polyline Curve It maps onto.\n\n"
            "spline always uses a smoothed periodic spline and may overestimate curvature near sharp corners."
        ),
        "interp_file": (
            "Interpolated Curve File",
            "When interpolation is enabled and a curve file is loaded, Curve It writes a sibling file named <curve>_interpolated.<ext>."
        ),
        "scale_mode": (
            "Scale Mode",
            "curve_to_helix scales the curve length to match the input PDB axis length.\n\n"
            "none leaves both the PDB/helix and curve unscaled, then maps using native PDB axial spacing. Open curves must be at least as long as the PDB axis; closed curves can wrap periodically.\n\n"
            "helix_to_curve leaves the curve length unchanged but distributes the PDB over the full curve.\n\n"
            "numeric scales the curve to the numeric target length while preserving PDB axial spacing."
        ),
        "numeric_length": (
            "Numeric Length",
            "Used only when scale mode is numeric. Enter the target curve length in Angstrom.\n\n"
            "Example: 340.0"
        ),
        "scale_anchor": (
            "Scale Anchor",
            "centroid scales the curve around its own center.\n\n"
            "origin scales around 0,0,0.\n\n"
            "custom uses the x,y,z point in the custom anchor field."
        ),
        "custom_anchor": (
            "Custom Anchor",
            "Used only when scale anchor is custom. Enter three comma-separated coordinates in Angstrom.\n\n"
            "Examples:\n"
            "0,0,0\n"
            "10,0,0"
        ),
        "helix_phase": (
            "Phase",
            "Rotates all cross-sections around the input structure axis before fitting.\n\n"
            "Example: 90 rotates the fitted structure by 90 degrees around its local axis."
        ),
        "twist": (
            "Twist",
            "Adds a linear axial twist from the start to the end of the input PDB before fitting.\n\n"
            "Example: 360 applies one full additional turn."
        ),
        "path_start": (
            "Path Start",
            "For closed curves only, chooses where the PDB starts on the loop.\n\n"
            "0.0 uses the first curve point. 0.5 starts halfway around the loop. Open curves ignore this setting."
        ),
        "helix_direction": (
            "Helix Direction",
            "Which way the structure runs along the curve.\n\n"
            "forward (default): along the lowest chain (A before B; A-Z, then a-z, then 0-9) from its lowest to its "
            "highest residue number. That chain's first residue, residue 1 of chain A for a duplex, goes to the start "
            "of the curve (the seam of a closed curve), and the chain runs the way the curve's points run.\n\n"
            "reverse: the other way, so the chain runs against the curve's points.\n\n"
            "legacy: the sign of the principal axis as numpy returns it, as in Curve It V3_19 and earlier. That sign "
            "is arbitrary, so the structure may run either way. With legacy this version maps exactly as V3_19 did; "
            "use it only to rebuild an older model."
        ),
        "output_pdb": (
            "Output PDB",
            "Choose where to write the curved PDB. If left blank after loading a PDB, Curve It suggests <input>_curved.pdb.\n\n"
            "Generated PDB files include REMARK 900 lines describing the input files and options."
        ),
    }

    def show_help(topic_key: str) -> None:
        title, body = help_topics[topic_key]
        messagebox.showinfo(title, body)

    def help_button(parent: Any, topic_key: str) -> Any:
        return ui.HelpButton(parent, command=lambda: show_help(topic_key))

    def gui_min_corner_angle() -> float:
        """Read the min corner angle field, falling back to the default."""
        text = (min_corner_angle_var.get() or "").strip()
        if not text:
            return float(DEFAULT_MIN_CORNER_ANGLE)
        try:
            return float(text)
        except ValueError:
            return float(DEFAULT_MIN_CORNER_ANGLE)

    def compute_interpolated_curve(points_in: np.ndarray, show_error: bool = True) -> Optional[np.ndarray]:
        """Return curve points after applying the current interpolation settings.

        If interpolation is disabled (mode="none"), returns points_in unchanged.
        On failure, returns None (and optionally shows a GUI error message).
        """
        mode = (interp_mode_var.get() or "none").strip().lower()
        closed_interp = (path_type_var.get() == "closed")

        # Parse numeric parameters only when required by the chosen mode.
        if mode in ("none", "off", "false", "0", ""):
            return np.asarray(points_in, dtype=float)

        n_val = 0
        p_val = 0

        if mode in ("n", "n_points", "npoints", "num", "num_points"):
            try:
                n_val = int(interp_n_var.get().strip())
            except ValueError:
                if show_error:
                    messagebox.showerror("Invalid interpolation n",
                                         "Interpolation n must be an integer.")
                return None

        elif mode in ("p", "p_between", "pbetween", "insert"):
            try:
                p_val = int(interp_p_var.get().strip())
            except ValueError:
                if show_error:
                    messagebox.showerror("Invalid interpolation p",
                                         "Interpolation p must be an integer.")
                return None

        else:
            if show_error:
                messagebox.showerror("Invalid interpolation mode",
                                     f"Unknown interpolation mode '{mode}'. Use none, n, or p.")
            return None

        try:
            pts_out = apply_curve_interpolation(
                points_in,
                interp_mode=mode,
                interp_n=n_val,
                interp_p=p_val,
                closed=closed_interp,
                verbose=False,
                min_corner_angle=gui_min_corner_angle(),
            )
            return pts_out
        except Exception as e:
            if show_error:
                messagebox.showerror("Interpolation error", f"Failed to interpolate curve:\n{e}")
            return None

    def refresh_curve_metrics_from_points(pts_used: np.ndarray) -> None:
        """Update the displayed curve metrics for the given curve points."""
        closed = (path_type_var.get() == "closed")

        mode = (curvature_mode_var.get() or "auto").strip().lower()

        # The estimator is chosen from the computed values (auto mode compares
        # the spline with the turning-angle sum), so it is shown afterwards.
        length, total_curv, wr, method = compute_curve_metrics(
            pts_used,
            closed=closed,
            curvature_mode=mode,
            return_method=True,
        )
        curvature_used_var.set(method)
        curve_len_var.set(f"{length:.3f} Å")

        if not closed:
            total_curv_var.set("N/A (open curve)")
            writhe_var.set("N/A (open curve)")
            return

        if total_curv is not None:
            curv_pi = total_curv / np.pi
            curv_deg = np.degrees(total_curv)
            total_curv_var.set(f"{total_curv:.6f} ({curv_pi:.6f} * pi; {curv_deg:.3f}°)")
        else:
            if HAVE_CURVATURE_WRITHE:
                total_curv_var.set("N/A")
            else:
                total_curv_var.set("N/A (curvature tools not available)")

        if wr is not None:
            wr_deg = (wr - np.rint(wr)) * 360.0
            writhe_var.set(f"{wr:.6f} ({wr_deg:.3f}° residual)")
        else:
            writhe_var.set("N/A")

    def _default_interpolated_curve_path(input_path: str) -> str:
        """Return '<stem>_interpolated<ext>' in the same directory as input."""
        d = os.path.dirname(input_path)
        base = os.path.basename(input_path)
        stem, ext = os.path.splitext(base)
        if not ext:
            return os.path.join(d, stem + "_interpolated")
        return os.path.join(d, stem + "_interpolated" + ext)

    def refresh_curve_after_interpolation(show_error: bool = False) -> None:
        """Recompute curve_points from curve_points_raw using current interpolation settings.

        Also updates point-count fields and (when interpolation is enabled) writes
        '<curve>_interpolated.ext' next to the input curve file.
        """
        nonlocal curve_points
        if curve_points_raw is None:
            curve_points = None
            curve_n_used_var.set("N/A")
            interp_out_path_var.set("N/A")
            return

        pts_used = compute_interpolated_curve(curve_points_raw, show_error=show_error)
        if pts_used is None:
            return

        curve_points = pts_used
        curve_n_used_var.set(str(int(pts_used.shape[0])))

        # Write interpolated curve file (only when a user-supplied curve file exists
        # and interpolation mode is not 'none').
        mode = (interp_mode_var.get() or "none").strip().lower()
        if curve_xyz_path is None:
            interp_out_path_var.set("N/A (default curve)")
        elif mode in ("none", "off", "false", "0", ""):
            interp_out_path_var.set("N/A (mode none)")
        else:
            out_path = _default_interpolated_curve_path(curve_xyz_path)
            try:
                if HAVE_INTERPOLATE_XYZ and hasattr(interpolate_xyz, "write_xyz_curve"):
                    interpolate_xyz.write_xyz_curve(out_path, pts_used)
                else:
                    # Fallback writer: plain whitespace-separated x y z
                    with open(out_path, "w") as f:
                        for p in np.asarray(pts_used, dtype=float):
                            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
                interp_out_path_var.set(out_path)
            except Exception as e:
                interp_out_path_var.set(f"Write failed: {e}")
                if show_error:
                    messagebox.showerror(
                        "Write interpolated curve failed",
                        f"Failed to write interpolated curve:\n{e}",
                    )

        # Refresh displayed metrics (length/curvature/writhe) based on the
        # interpolated curve (the curve that will actually be used).
        refresh_curve_metrics_from_points(pts_used)

    # Keep interpolation/metrics in sync when path type changes (open vs closed).
    def on_path_type_changed_for_interp(*_args: Any) -> None:
        refresh_curve_after_interpolation(show_error=False)

    path_type_var.trace_add("write", on_path_type_changed_for_interp)

    def update_curve_component_fields() -> None:
        if curve_components_raw is None:
            curve_components_var.set("N/A")
            return
        n_components = len(curve_components_raw)
        selected = format_curve_component_selection(selected_curve_component_indices)
        details = describe_curve_components(curve_components_raw)
        curve_components_var.set(f"{n_components} component(s): {details}; selected {selected}")

    def set_selected_curve_components(indices: List[int], show_error: bool = False) -> bool:
        nonlocal curve_points_raw, selected_curve_component_indices
        if curve_components_raw is None:
            curve_points_raw = None
            curve_n_raw_var.set("N/A")
            curve_n_used_var.set("N/A")
            update_curve_component_fields()
            return False
        try:
            selected_points = combine_curve_components(curve_components_raw, indices)
        except Exception as e:
            if show_error:
                messagebox.showerror("Component selection error", str(e))
            return False
        selected_curve_component_indices = list(indices)
        curve_points_raw = selected_points
        curve_n_raw_var.set(
            f"{int(selected_points.shape[0])} ({format_curve_component_selection(indices)})"
        )
        update_curve_component_fields()
        refresh_curve_after_interpolation(show_error=show_error)
        return True

    def open_component_selection_dialog() -> None:
        nonlocal selected_curve_component_indices
        if curve_components_raw is None:
            messagebox.showwarning("No curve components", "Load a curve file first.")
            return

        dialog = tk.Toplevel(root)
        dialog.title("Select curve components")
        dialog.transient(root)
        dialog.geometry("400x360")
        ui.style_window(dialog)

        ttk.Label(
            dialog,
            text="Choose component(s) to use for fitting",
            style="Section.TLabel",
            anchor="w",
        ).grid(row=0, column=0, columnspan=3, sticky="we", padx=16, pady=(14, 2))

        ttk.Label(
            dialog,
            text="Selected components are concatenated in file order.",
            style="Hint.TLabel",
            anchor="w",
        ).grid(row=1, column=0, columnspan=3, sticky="we", padx=16, pady=(0, 8))

        listbox = tk.Listbox(dialog, selectmode=tk.MULTIPLE, exportselection=False, height=10,
                             font="AzbMono", activestyle="none")
        scrollbar = ttk.Scrollbar(dialog, orient="vertical", command=listbox.yview)
        listbox.configure(yscrollcommand=scrollbar.set)
        for i, component in enumerate(curve_components_raw):
            label = curve_component_label(i)
            listbox.insert("end", f"{label}    {component.shape[0]} points")
            if i in selected_curve_component_indices:
                listbox.selection_set(i)
        listbox.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=(16, 0), pady=4)
        scrollbar.grid(row=2, column=2, sticky="ns", padx=(2, 16), pady=4)

        def select_all_components() -> None:
            listbox.selection_set(0, "end")

        def apply_selection() -> None:
            nonlocal selected_curve_component_indices
            indices = list(listbox.curselection())
            if not indices:
                messagebox.showwarning("No components selected", "Select at least one component.")
                return
            if set_selected_curve_components(indices, show_error=True):
                dialog.destroy()

        ttk.Button(dialog, text="Select all", command=select_all_components).grid(
            row=3, column=0, sticky="w", padx=16, pady=(10, 14)
        )
        ttk.Button(dialog, text="Use selected", command=apply_selection, style="Accent.TButton").grid(
            row=3, column=1, sticky="e", padx=4, pady=(10, 14)
        )
        ttk.Button(dialog, text="Cancel", command=dialog.destroy).grid(
            row=3, column=2, sticky="e", padx=(4, 16), pady=(10, 14)
        )

        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grid_columnconfigure(0, weight=1)
        dialog.grid_columnconfigure(1, weight=1)
        dialog.grid_rowconfigure(2, weight=1)
        dialog.grab_set()
        dialog.wait_window()

    # --- Window layout: header, footer, form on the left, tools and log on the right ---
    header = ui.Header(
        root,
        "curve_it",
        version=APP_VERSION,
        subtitle="Sculpt PDB structures along any 3D curve  ·  AZBMOST module 3 of 3",
    )
    header.pack(side="top", fill="x")
    ui.hairline(root).pack(side="top", fill="x")
    footer = ui.Footer(root)
    footer.pack(side="bottom", fill="x")
    ui.hairline(root).pack(side="bottom", fill="x")
    body = ttk.Frame(root)
    body.pack(side="top", fill="both", expand=True)
    body.rowconfigure(0, weight=1)
    body.columnconfigure(0, weight=1, minsize=640)
    form_area = ui.ScrollFrame(body)
    form_area.grid(row=0, column=0, sticky="nsew")
    ui.hairline(body, orient="vertical").grid(row=0, column=1, sticky="ns")
    side_panel = ttk.Frame(body, padding=(14, 12, 20, 14), width=440)
    side_panel.grid(row=0, column=2, sticky="nsew")
    side_panel.grid_propagate(False)
    side_panel.columnconfigure(0, weight=1)
    side_panel.rowconfigure(1, weight=1)
    form = form_area.body
    form.configure(padding=(20, 16, 18, 20))
    form.columnconfigure(0, weight=1)

    # --- File selection frame ---
    file_frame = ui.Card(form, "Input files")
    file_frame.grid(row=0, column=0, sticky="we", pady=(0, 12))

    # Helix PDB
    ttk.Label(file_frame, text="Helix PDB:", style="Field.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 14), pady=4)
    helix_entry = ttk.Entry(file_frame, textvariable=helix_path_var, width=44)
    helix_entry.grid(row=0, column=1, sticky="we", pady=4)

    def browse_helix():
        nonlocal atoms, pdb_text, helix_pdb_path
        path = filedialog.askopenfilename(
            title="Select helix PDB file",
            filetypes=[("PDB files", "*.pdb *.PDB *.ent *.ENT"), ("All files", "*.*")]
        )
        if not path:
            return
        helix_pdb_path = path
        helix_path_var.set(path)
        try:
            with open(path, "r") as f:
                pdb_text_local = f.read()
            atoms_local = parse_pdb_atoms(pdb_text_local)
            if not atoms_local:
                raise ValueError("No ATOM/HETATM records found.")
            atoms = atoms_local
            pdb_text = pdb_text_local
            helix_len = estimate_helix_length(atoms)
            helix_len_var.set(f"{helix_len:.3f} Å")
            # Set a default output name if empty
            if not output_path_var.get().strip():
                base = os.path.basename(path)
                stem, ext = os.path.splitext(base)
                if not ext:
                    ext = ".pdb"
                out_name = f"{stem}_curved{ext}"
                out_path = os.path.join(os.path.dirname(path), out_name)
                output_path_var.set(out_path)
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Error reading PDB", f"Failed to read PDB:\n{e}")
            atoms = None
            pdb_text = None
            helix_len_var.set("N/A")

    ttk.Button(file_frame, text="Browse...", command=browse_helix).grid(
        row=0, column=2, sticky="we", padx=(8, 0), pady=4
    )
    help_button(file_frame, "helix_pdb").grid(row=0, column=3, sticky="w", padx=(8, 0), pady=4)

    # Curve XYZ
    ttk.Label(file_frame, text="Curve file:", style="Field.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 14), pady=4)
    curve_entry = ttk.Entry(file_frame, textvariable=curve_path_var, width=44)
    curve_entry.grid(row=1, column=1, sticky="we", pady=4)

    def load_curve_from_path(path: str) -> Optional[np.ndarray]:
        nonlocal curve_components_raw, curve_points_raw, curve_points, curve_xyz_path, selected_curve_component_indices
        try:
            with open(path, "r") as f:
                xyz_text = f.read()
            components_raw = read_xyz_curve_components_from_text(xyz_text)
            curve_components_raw = components_raw
            curve_points = None
            curve_xyz_path = path
            selected_curve_component_indices = list(range(len(components_raw)))

            # A Geomview VECT curve states closure in its own header, so set
            # Path type to match instead of leaving the GUI's default standing
            # over a file that says otherwise.  The menu stays editable, so a
            # deliberate choice afterwards is what the run uses.
            stated_closure = read_curve_closure_from_text(xyz_text)
            if stated_closure:
                path_type_var.set("closed" if all(stated_closure) else "open")

            # Select all components by default, then apply interpolation and
            # refresh the displayed metrics.
            set_selected_curve_components(selected_curve_component_indices, show_error=True)

            return curve_points
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Error reading curve", f"Failed to read curve:\n{e}")
            curve_components_raw = None
            curve_points_raw = None
            curve_points = None
            curve_xyz_path = None
            selected_curve_component_indices = []
            curve_components_var.set("N/A")
            curve_n_raw_var.set("N/A")
            curve_n_used_var.set("N/A")
            interp_out_path_var.set("N/A")
            curve_len_var.set("N/A")
            total_curv_var.set("N/A")
            writhe_var.set("N/A")
            return None

    def browse_curve():
        path = filedialog.askopenfilename(
            title="Select curve file",
            filetypes=[
                ("Curve files", "*.xyz *.XYZ *.txt *.TXT *.vect *.VECT"),
                ("XYZ / text files", "*.xyz *.XYZ *.txt *.TXT"),
                ("Geomview VECT", "*.vect *.VECT"),
                ("All files", "*.*"),
            ]
        )
        if not path:
            return
        curve_path_var.set(path)
        load_curve_from_path(path)

    ttk.Button(file_frame, text="Browse...", command=browse_curve).grid(
        row=1, column=2, sticky="we", padx=(8, 0), pady=4
    )
    help_button(file_frame, "curve_xyz").grid(row=1, column=3, sticky="w", padx=(8, 0), pady=4)

    # Curve metrics: read-only values (still selectable, so they can be copied)
    metrics_frame = ui.Card(form, "Curve metrics")
    metrics_frame.grid(row=2, column=0, sticky="we", pady=(0, 12))
    stats = ttk.Frame(metrics_frame)
    stats.grid(row=0, column=0, columnspan=6, sticky="we", pady=(0, 8))
    metrics_frame.columnconfigure(5, weight=1)

    def stat_tile(column: int, caption: str, variable: tk.StringVar, width: int) -> ttk.Entry:
        tile = ttk.Frame(stats)
        tile.grid(row=0, column=column, sticky="we", padx=(0 if column == 0 else 10, 0))
        stats.columnconfigure(column, weight=width)
        ttk.Label(tile, text=caption, style="Hint.TLabel").pack(anchor="w")
        entry = ttk.Entry(tile, textvariable=variable, width=width, state="readonly", style="Stat.TEntry")
        entry.pack(fill="x", pady=(2, 0))
        return entry

    stat_tile(0, "Helix length:", helix_len_var, 11)
    stat_tile(1, "Curve points:", curve_n_raw_var, 8)
    stat_tile(2, "Curve length:", curve_len_var, 11)

    def view_curve():
        if curve_points_raw is None:
            messagebox.showwarning("No curve", "Load a curve file first.")
            return

        # Ensure we are viewing the curve *after interpolation* using the
        # current interpolation settings.
        refresh_curve_after_interpolation(show_error=True)
        if curve_points is None:
            return

        closed = (path_type_var.get() == "closed")
        try:
            palette_colors = view_curve_palette_colors(view_palette_var.get())
        except ValueError as e:
            messagebox.showerror("Palette", str(e))
            return
        try:
            try:
                # Use the component-aware plotting helper from view_xyzV3.py when available.
                from curve_it_lib import view_xyzV3 as view_xyz
                if curve_components_raw is not None and len(curve_components_raw) > 1:
                    # colors= only when a palette is chosen, so the default
                    # call is the one every view_xyzV3 accepts; one too old to
                    # take colours still opens, in its own colours, rather
                    # than failing over to the plain plot below.
                    palette_kwargs: Dict[str, Any] = {}
                    if palette_colors is not None:
                        import inspect
                        if "colors" in inspect.signature(view_xyz.plot_curve_components).parameters:
                            palette_kwargs["colors"] = palette_colors
                        else:
                            append_log("[WARN] This view_xyzV3.py takes no colours, so View curve "
                                       "shows its own instead of the chosen palette.\n")
                    view_xyz.plot_curve_components(
                        curve_components_raw,
                        selected_indices=selected_curve_component_indices,
                        closed=closed,
                        **palette_kwargs,
                    )
                else:
                    view_xyz.plot_curve(curve_points, closed=closed)
                return
            except Exception:
                pass

            try:
                # Simple fallback 3D plot.
                import matplotlib.pyplot as plt
                from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

                pts = curve_points
                fig = plt.figure(figsize=(7, 6))
                ax = fig.add_subplot(111, projection="3d")
                ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="0.6", linewidth=1.0)
                ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=8)
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.set_zlabel("Z")
                ax.set_title("Curve")
                # Equal data ranges on all three axes, and a cubic box to
                # draw them into.  Without the box aspect matplotlib renders
                # z at 0.75 of the x and y lengths and the curve looks
                # flattened; this fallback cannot call view_xyzV3's helper,
                # which is the whole reason it exists.
                span = max((pts[:, k].max() - pts[:, k].min()) for k in range(3))
                span = span if span > 0 else 1.0
                for k, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                    middle = 0.5 * (pts[:, k].max() + pts[:, k].min())
                    setter(middle - 0.5 * span, middle + 0.5 * span)
                try:
                    ax.set_box_aspect((1.0, 1.0, 1.0))
                except Exception:
                    pass
                plt.tight_layout()
                plt.show()
            except Exception as e:
                raise RuntimeError(f"Matplotlib curve viewer is not available: {e}") from e
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Plot error", f"Failed to plot curve:\n{e}")

    def _default_xyz_conversion_path(input_path: str, suffix: str, extension: Optional[str] = None) -> str:
        d = os.path.dirname(input_path)
        base = os.path.basename(input_path)
        stem, ext = os.path.splitext(base)
        if not ext:
            ext = ".xyz"
        if extension:
            ext = extension if extension.startswith(".") else "." + extension
        return os.path.join(d, f"{stem}_{suffix}{ext}")

    def convert_xyz_file_dialog() -> None:
        dialog = tk.Toplevel(root)
        dialog.title("Convert XYZ")
        dialog.transient(root)
        dialog.minsize(720, 430)
        dialog.columnconfigure(1, weight=1)
        dialog_icon = load_optional_icon(["xyz_convert_icon.png"])
        if dialog_icon is not None:
            try:
                dialog.iconphoto(False, dialog_icon)
                dialog._xyz_convert_icon_image = dialog_icon
            except Exception:
                pass

        input_path_var = tk.StringVar()
        output_path_var = tk.StringVar()
        input_format_var = tk.StringVar(value="Auto")
        output_format_var = tk.StringVar(value="Molecular XYZ")
        scale_factor_var = tk.StringVar(value="1.0")
        molecular_element_var = tk.StringVar(value="X")
        pdb_atom_name_var = tk.StringVar(value="CA")
        pdb_element_var = tk.StringVar(value="C")
        pdb_resname_var = tk.StringVar(value="ALA")
        pdb_start_resseq_var = tk.StringVar(value="1")
        close_all_chains_var = tk.BooleanVar(value=True)
        closed_chains_var = tk.StringVar(value="")
        vect_close_all_var = tk.BooleanVar(value=False)
        vect_closed_var = tk.StringVar(value="")
        vect_color_var = tk.StringVar(value="")
        vect_palette_var = tk.StringVar(value=VECT_PALETTE_CUSTOM)
        component_summary_var = tk.StringVar(value="Choose an input file to preview components.")
        status_convert_var = tk.StringVar(value="Ready.")
        last_default_output = {"path": ""}
        last_vect_prefill = {"path": "", "text": ""}

        input_format_labels = {
            "Auto": "auto",
            "Coordinate XYZ/txt": "coordinate",
            "Molecular XYZ": "molecular",
            "Geomview VECT": "vect",
        }
        output_format_specs = {
            "Molecular XYZ": ("molecular", "molecular", ".xyz"),
            "Coordinate XYZ/txt": ("coordinate", "coordinates", ".xyz"),
            "Fake PDB": ("fake_pdb", "fake", ".pdb"),
            "Geomview VECT": ("vect", "vect", ".vect"),
        }

        def input_format_key() -> str:
            return input_format_labels.get(input_format_var.get(), "auto")

        def output_format_key() -> str:
            return output_format_specs.get(output_format_var.get(), output_format_specs["Molecular XYZ"])[0]

        def default_output_path() -> str:
            input_path = input_path_var.get().strip()
            if not input_path:
                return ""
            _mode, suffix, ext = output_format_specs.get(output_format_var.get(), output_format_specs["Molecular XYZ"])
            return _default_xyz_conversion_path(input_path, suffix, extension=ext)

        def refresh_default_output(force: bool = False) -> None:
            new_default = default_output_path()
            if not new_default:
                return
            current = output_path_var.get().strip()
            if force or not current or current == last_default_output.get("path", ""):
                output_path_var.set(new_default)
            last_default_output["path"] = new_default

        def read_conversion_components() -> List[np.ndarray]:
            input_path = input_path_var.get().strip()
            if not input_path:
                raise ValueError("Choose an input XYZ/txt file first.")
            with open(input_path, "r") as f:
                xyz_text = f.read()
            return read_xyz_curve_components_from_text_as(xyz_text, input_format=input_format_key())

        def prefill_vect_closure(input_path: str, n_components: int) -> Optional[List[bool]]:
            """Let a VECT input answer "which components are closed?" itself.

            The entry is only filled while it still holds what this filled in
            last, so a value the user typed is never overwritten.
            """
            stated = read_curve_closure(input_path)
            if stated is None or len(stated) != n_components:
                return stated
            text = format_curve_component_selection([i for i, flag in enumerate(stated) if flag])
            current = vect_closed_var.get().strip()
            if not current or current == last_vect_prefill.get("text", ""):
                vect_closed_var.set(text)
                last_vect_prefill.update(path=input_path, text=text)
            return stated

        def update_component_summary() -> None:
            input_path = input_path_var.get().strip()
            if not input_path:
                component_summary_var.set("Choose an input file to preview components.")
                return
            try:
                components = read_conversion_components()
                total_points = int(sum(component.shape[0] for component in components))
                summary = (
                    f"{len(components)} component(s), {total_points} point(s): "
                    f"{describe_curve_components(components)}"
                )
                stated = prefill_vect_closure(input_path, len(components))
                if stated:
                    shut = sum(1 for flag in stated if flag)
                    summary += f"; the file states {shut} closed, {len(stated) - shut} open"
                component_summary_var.set(summary)
            except Exception as exc:
                component_summary_var.set(f"Preview error: {exc}")

        def set_widget_enabled(widget: Any, enabled: bool, readonly: bool = False) -> None:
            try:
                widget.configure(state=("readonly" if readonly and enabled else "normal" if enabled else "disabled"))
            except Exception:
                pass

        molecular_widgets: List[Any] = []
        fake_pdb_widgets: List[Any] = []
        closed_chains_widgets: List[Any] = []
        vect_widgets: List[Any] = []
        vect_closed_widgets: List[Any] = []
        vect_readonly_widgets: List[Any] = []

        def update_conversion_state(*_args: Any) -> None:
            mode = output_format_key()
            molecular_on = mode == "molecular"
            fake_pdb_on = mode == "fake_pdb"
            vect_on = mode == "vect"
            for widget in molecular_widgets:
                set_widget_enabled(widget, molecular_on)
            for widget in fake_pdb_widgets:
                set_widget_enabled(widget, fake_pdb_on)
            closed_entry_on = fake_pdb_on and not bool(close_all_chains_var.get())
            for widget in closed_chains_widgets:
                set_widget_enabled(widget, closed_entry_on)
            for widget in vect_widgets:
                set_widget_enabled(widget, vect_on)
            for widget in vect_closed_widgets:
                set_widget_enabled(widget, vect_on and not bool(vect_close_all_var.get()))
            for widget in vect_readonly_widgets:
                set_widget_enabled(widget, vect_on, readonly=True)
            refresh_default_output(force=False)

        def browse_input() -> None:
            path = filedialog.askopenfilename(
                title="Select curve input",
                filetypes=[
                    ("Curve files", "*.xyz *.XYZ *.txt *.TXT *.dat *.DAT *.csv *.CSV *.vect *.VECT"),
                    ("XYZ / text files", "*.xyz *.XYZ *.txt *.TXT *.dat *.DAT *.csv *.CSV"),
                    ("Geomview VECT", "*.vect *.VECT"),
                    ("All files", "*.*"),
                ],
                parent=dialog,
            )
            if not path:
                return
            input_path_var.set(path)
            refresh_default_output(force=False)
            update_component_summary()

        def browse_output() -> None:
            _mode, _suffix, ext = output_format_specs.get(output_format_var.get(), output_format_specs["Molecular XYZ"])
            initial_output = output_path_var.get().strip() or default_output_path()
            output_path = filedialog.asksaveasfilename(
                title="Save converted file",
                defaultextension=ext,
                filetypes=[
                    ("PDB files", "*.pdb"),
                    ("XYZ files", "*.xyz"),
                    ("Geomview VECT", "*.vect"),
                    ("Text files", "*.txt"),
                    ("All files", "*.*"),
                ],
                initialdir=os.path.dirname(initial_output) if initial_output else "",
                initialfile=os.path.basename(initial_output) if initial_output else "",
                parent=dialog,
            )
            if output_path:
                output_path_var.set(output_path)

        def closed_chain_indices(n_components: int) -> List[int]:
            if output_format_key() != "fake_pdb":
                return []
            if bool(close_all_chains_var.get()):
                return list(range(n_components))
            text = closed_chains_var.get().strip()
            if not text:
                return []
            return parse_curve_component_selection(text, n_components)

        def vect_closed_flags(n_components: int) -> List[bool]:
            """One closed/open flag per component for VECT output."""
            if bool(vect_close_all_var.get()):
                return [True] * n_components
            text = vect_closed_var.get().strip()
            if not text:
                return [False] * n_components
            indices = set(parse_curve_component_selection(text, n_components))
            return [index in indices for index in range(n_components)]

        def run_conversion() -> None:
            try:
                components = read_conversion_components()
                output_path = output_path_var.get().strip()
                if not output_path:
                    raise ValueError("Choose an output path.")
                scale_factor = float(scale_factor_var.get().strip() or "1.0")
                components = scale_xyz_components(components, scale_factor)
                mode = output_format_key()
                total_points = int(sum(component.shape[0] for component in components))
                if mode == "molecular":
                    points = combine_curve_components(components)
                    write_molecular_xyz_curve(
                        output_path,
                        points,
                        element=molecular_element_var.get(),
                        comment=f"Curve points converted by {APP_NAME} {APP_VERSION}",
                    )
                    mode_label = "molecular XYZ"
                    count = int(points.shape[0])
                elif mode == "coordinate":
                    points = combine_curve_components(components)
                    write_plain_xyz_curve(output_path, points)
                    mode_label = "coordinate XYZ/txt"
                    count = int(points.shape[0])
                elif mode == "vect":
                    if not HAVE_VECT_IO:
                        raise ValueError(VECT_MISSING_MESSAGE)
                    flags = vect_closed_flags(len(components))
                    vect_io.write_vect(
                        output_path,
                        components,
                        closed=flags,
                        colors=vect_color_var.get().strip() or None,
                        source=os.path.basename(input_path_var.get().strip()),
                        tool=f"{APP_NAME} {APP_VERSION}",
                    )
                    closed_label = format_curve_component_selection(
                        [i for i, flag in enumerate(flags) if flag]) if any(flags) else "none"
                    mode_label = f"Geomview VECT; closed components: {closed_label}"
                    palette = vect_io.color_spec_palette(vect_color_var.get())
                    if palette:
                        mode_label += f"; colours: {palette} palette"
                    count = total_points
                else:
                    closed_indices = closed_chain_indices(len(components))
                    count = write_fake_pdb_from_components(
                        output_path,
                        components,
                        atom_name=pdb_atom_name_var.get(),
                        resname=pdb_resname_var.get(),
                        element=pdb_element_var.get(),
                        start_resseq=int(pdb_start_resseq_var.get().strip() or "1"),
                        closed_chain_indices=closed_indices,
                    )
                    closed_label = format_curve_component_selection(closed_indices) if closed_indices else "none"
                    mode_label = f"fake PDB; closed chains: {closed_label}"
                scale_note = f"; scale factor: {scale_factor:g}"
                status_convert_var.set(f"Wrote {count} point(s) as {mode_label}{scale_note}: {output_path}")
                component_summary_var.set(
                    f"{len(components)} component(s), {total_points} point(s): {describe_curve_components(components)}"
                )
            except Exception as exc:
                status_convert_var.set(f"ERROR: {exc}")
                messagebox.showerror("Conversion error", str(exc), parent=dialog)

        ui.style_window(dialog)
        ui.ToolHeader(
            dialog,
            "Convert XYZ",
            tool="convert_xyz",
            subtitle=("Convert between coordinate XYZ/txt, molecular XYZ and Geomview VECT, "
                      "or write a fake PDB for visualization."),
        ).grid(row=0, column=0, columnspan=3, sticky="we")
        ui.hairline(dialog).grid(row=1, column=0, columnspan=3, sticky="we", pady=(0, 12))

        ttk.Label(dialog, text="Input file:").grid(row=2, column=0, sticky="e", padx=12, pady=4)
        ttk.Entry(dialog, textvariable=input_path_var).grid(row=2, column=1, sticky="we", padx=4, pady=4)
        ttk.Button(dialog, text="Browse...", command=browse_input).grid(row=2, column=2, sticky="w", padx=12, pady=4)

        ttk.Label(dialog, text="Input format:").grid(row=3, column=0, sticky="e", padx=12, pady=4)
        input_combo = ttk.Combobox(dialog, textvariable=input_format_var, values=list(input_format_labels.keys()), width=22, state="readonly")
        input_combo.grid(row=3, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(dialog, text="Preview components", command=update_component_summary).grid(row=3, column=2, sticky="w", padx=12, pady=4)

        ttk.Label(dialog, text="Convert to:").grid(row=4, column=0, sticky="e", padx=12, pady=4)
        output_combo = ttk.Combobox(dialog, textvariable=output_format_var, values=list(output_format_specs.keys()), width=22, state="readonly")
        output_combo.grid(row=4, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(dialog, text="Output file:").grid(row=5, column=0, sticky="e", padx=12, pady=4)
        ttk.Entry(dialog, textvariable=output_path_var).grid(row=5, column=1, sticky="we", padx=4, pady=4)
        ttk.Button(dialog, text="Browse...", command=browse_output).grid(row=5, column=2, sticky="w", padx=12, pady=4)

        ttk.Label(dialog, text="Scale factor:").grid(row=6, column=0, sticky="e", padx=12, pady=4)
        ttk.Entry(dialog, textvariable=scale_factor_var, width=12).grid(row=6, column=1, sticky="w", padx=4, pady=4)
        ttk.Label(dialog, text="All output coordinates are multiplied by this value.").grid(row=6, column=2, sticky="w", padx=12, pady=4)

        ttk.Label(dialog, text="Components:").grid(row=7, column=0, sticky="ne", padx=12, pady=4)
        ttk.Label(dialog, textvariable=component_summary_var, wraplength=540, justify="left").grid(row=7, column=1, columnspan=2, sticky="we", padx=4, pady=4)

        molecular_frame = ttk.LabelFrame(dialog, text="Molecular XYZ output", padding=8)
        molecular_frame.grid(row=8, column=0, columnspan=3, sticky="we", padx=12, pady=(8, 4))
        molecular_frame.columnconfigure(1, weight=1)
        molecular_label = ttk.Label(molecular_frame, text="Atom symbol:")
        molecular_label.grid(row=0, column=0, sticky="e", padx=(0, 6), pady=2)
        molecular_entry = ttk.Entry(molecular_frame, textvariable=molecular_element_var, width=8)
        molecular_entry.grid(row=0, column=1, sticky="w", pady=2)
        molecular_widgets.extend([molecular_label, molecular_entry])

        fake_pdb_frame = ttk.LabelFrame(dialog, text="Fake PDB output", padding=8)
        fake_pdb_frame.grid(row=9, column=0, columnspan=3, sticky="we", padx=12, pady=4)
        for col in range(6):
            fake_pdb_frame.columnconfigure(col, weight=0)
        fake_pdb_frame.columnconfigure(5, weight=1)

        atom_label = ttk.Label(fake_pdb_frame, text="Atom name:")
        atom_label.grid(row=0, column=0, sticky="e", padx=(0, 6), pady=2)
        atom_entry = ttk.Entry(fake_pdb_frame, textvariable=pdb_atom_name_var, width=8)
        atom_entry.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=2)
        element_label = ttk.Label(fake_pdb_frame, text="Element:")
        element_label.grid(row=0, column=2, sticky="e", padx=(0, 6), pady=2)
        element_entry = ttk.Entry(fake_pdb_frame, textvariable=pdb_element_var, width=8)
        element_entry.grid(row=0, column=3, sticky="w", padx=(0, 12), pady=2)
        res_label = ttk.Label(fake_pdb_frame, text="Residue name:")
        res_label.grid(row=0, column=4, sticky="e", padx=(0, 6), pady=2)
        res_entry = ttk.Entry(fake_pdb_frame, textvariable=pdb_resname_var, width=8)
        res_entry.grid(row=0, column=5, sticky="w", pady=2)

        start_label = ttk.Label(fake_pdb_frame, text="Start res #:")
        start_label.grid(row=1, column=0, sticky="e", padx=(0, 6), pady=2)
        start_entry = ttk.Entry(fake_pdb_frame, textvariable=pdb_start_resseq_var, width=8)
        start_entry.grid(row=1, column=1, sticky="w", padx=(0, 12), pady=2)
        close_all_check = ttk.Checkbutton(fake_pdb_frame, text="Close all chains with LINK records", variable=close_all_chains_var)
        close_all_check.grid(row=1, column=2, columnspan=3, sticky="w", pady=2)
        closed_label = ttk.Label(fake_pdb_frame, text="Closed chains:")
        closed_label.grid(row=2, column=0, sticky="e", padx=(0, 6), pady=2)
        closed_entry = ttk.Entry(fake_pdb_frame, textvariable=closed_chains_var, width=20)
        closed_entry.grid(row=2, column=1, columnspan=2, sticky="w", padx=(0, 12), pady=2)
        closed_hint = ttk.Label(fake_pdb_frame, text="Example: A,C or A-C. Leave blank for open chains.")
        closed_hint.grid(row=2, column=3, columnspan=3, sticky="w", pady=2)
        fake_pdb_widgets.extend([
            atom_label, atom_entry, element_label, element_entry, res_label, res_entry,
            start_label, start_entry, close_all_check, closed_label, closed_hint,
        ])
        closed_chains_widgets.extend([closed_label, closed_entry, closed_hint])

        vect_frame = ttk.LabelFrame(dialog, text="Geomview VECT output", padding=8)
        vect_frame.grid(row=10, column=0, columnspan=3, sticky="we", padx=12, pady=4)
        for col in range(6):
            vect_frame.columnconfigure(col, weight=0)
        vect_frame.columnconfigure(5, weight=1)

        vect_close_all_check = ttk.Checkbutton(
            vect_frame, text="All components are closed loops", variable=vect_close_all_var)
        vect_close_all_check.grid(row=0, column=0, columnspan=3, sticky="w", pady=2)
        vect_closed_label = ttk.Label(vect_frame, text="Closed components:")
        vect_closed_label.grid(row=1, column=0, sticky="e", padx=(0, 6), pady=2)
        vect_closed_entry = ttk.Entry(vect_frame, textvariable=vect_closed_var, width=20)
        vect_closed_entry.grid(row=1, column=1, columnspan=2, sticky="w", padx=(0, 12), pady=2)
        vect_closed_hint = ttk.Label(
            vect_frame,
            text="Example: A,C or A-C. A VECT input fills this in from its own header.")
        vect_closed_hint.grid(row=1, column=3, columnspan=3, sticky="w", pady=2)
        vect_color_label = ttk.Label(vect_frame, text="Colours:")
        vect_color_label.grid(row=2, column=0, sticky="e", padx=(0, 6), pady=2)
        vect_color_entry = ttk.Entry(vect_frame, textvariable=vect_color_var, width=20)
        vect_color_entry.grid(row=2, column=1, columnspan=2, sticky="w", padx=(0, 12), pady=2)
        # Two lines, so that naming the lab colours does not widen the dialog.
        vect_color_hint = ttk.Label(
            vect_frame,
            text=("One per component: 'red,blue', '1 0 0 1, 0 0 1 1' or '#ff0000'. Blank is white.\n"
                  "DiLiuLab colours by name and tint mix in too: 'RedT80,BlueT80,#00f'."),
            justify="left")
        vect_color_hint.grid(row=2, column=3, columnspan=3, sticky="w", pady=2)
        vect_palette_label = ttk.Label(vect_frame, text="Palette:")
        vect_palette_label.grid(row=3, column=0, sticky="e", padx=(0, 6), pady=2)
        vect_palette_combo = ttk.Combobox(
            vect_frame, textvariable=vect_palette_var,
            values=palette_menu_choices(VECT_PALETTE_CUSTOM), width=16, state="readonly")
        vect_palette_combo.grid(row=3, column=1, columnspan=2, sticky="w", padx=(0, 12), pady=2)
        vect_palette_hint = ttk.Label(
            vect_frame,
            text="Writes a palette's name into Colours; custom removes that name.")
        vect_palette_hint.grid(row=3, column=3, columnspan=3, sticky="w", pady=2)
        vect_widgets.extend([
            vect_close_all_check, vect_closed_label, vect_closed_hint,
            vect_color_label, vect_color_entry, vect_color_hint,
            vect_palette_label, vect_palette_hint,
        ])
        vect_closed_widgets.append(vect_closed_entry)
        vect_readonly_widgets.append(vect_palette_combo)

        def on_vect_palette_selected(_event: Any = None) -> None:
            # A palette choice is only a shorthand for typing its name, so the
            # Colours field stays the one thing a conversion reads.
            text = vect_palette_colors_text(vect_palette_var.get())
            if text is not None:
                vect_color_var.set(text)
            elif vect_palette_choice(vect_color_var.get()) != VECT_PALETTE_CUSTOM:
                vect_color_var.set("")

        def sync_vect_palette(*_args: Any) -> None:
            vect_palette_var.set(vect_palette_choice(vect_color_var.get()))

        vect_palette_combo.bind("<<ComboboxSelected>>", on_vect_palette_selected)
        vect_color_var.trace_add("write", sync_vect_palette)

        status_label = ttk.Label(dialog, textvariable=status_convert_var, wraplength=660, justify="left")
        status_label.grid(row=11, column=0, columnspan=3, sticky="we", padx=12, pady=(8, 4))

        button_frame = ttk.Frame(dialog)
        button_frame.grid(row=12, column=0, columnspan=3, sticky="e", padx=12, pady=(4, 12))
        ttk.Button(button_frame, text="Close", command=dialog.destroy).pack(side="left", padx=(0, 8))
        ttk.Button(button_frame, text="Convert", command=run_conversion, style="Accent.TButton").pack(side="left")

        input_path_var.trace_add("write", lambda *_args: refresh_default_output(force=False))
        input_format_var.trace_add("write", lambda *_args: update_component_summary())
        output_format_var.trace_add("write", update_conversion_state)
        close_all_chains_var.trace_add("write", update_conversion_state)
        vect_close_all_var.trace_add("write", update_conversion_state)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        update_conversion_state()

    def launch_local_curvature_torsion_tool() -> None:
        script_path = resource_path(
            os.path.join("curve_it_lib", "cal_xyz_local_curvature_torsionV3_1.py")
        )
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the local curvature/torsion tool:\n{script_path}",
            )
            return
        try:
            import subprocess
            subprocess.Popen([sys.executable, script_path, "--gui"])
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch tool:\n{e}")

    def launch_generate_helical_curve_tool() -> None:
        script_path = resource_path(
            os.path.join("curve_it_lib", "generate_helix_xyzV2.py")
        )
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the helical curve generator:\n{script_path}",
            )
            return
        try:
            import subprocess
            subprocess.Popen([sys.executable, script_path, "--gui"])
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Generate Helical Curve:\n{e}")

    def launch_generate_sc_tool() -> None:
        script_path = resource_path(
            os.path.join("curve_it_lib", "generate_sc_xyzV3_9.py")
        )
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the Generate SC tool:\n{script_path}",
            )
            return
        try:
            import subprocess
            if getattr(sys, "frozen", False):
                command = [sys.executable, "--generate-sc-gui"]
            else:
                command = [sys.executable, script_path, "--gui"]
            subprocess.Popen(command)
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Generate SC:\n{e}")

    def launch_get_phase_tool() -> None:
        helix_path = (helix_pdb_path or helix_path_var.get()).strip()
        if not helix_path:
            messagebox.showwarning("No PDB", "Load or enter a helix PDB file first.")
            return

        try:
            from curve_it_lib import get_curve_it_phaseV5_2 as get_curve_it_phase
        except Exception as e:
            messagebox.showerror("Tool not found", f"Failed to load the phase helper:\n{e}")
            return

        try:
            smode = scale_mode_var.get()
            if smode == "numeric":
                smode_arg = numeric_length_var.get().strip()
                if not smode_arg:
                    raise ValueError("Numeric scale mode needs a numeric target length.")
            else:
                smode_arg = smode

            anch_mode = scale_anchor_mode_var.get()
            if anch_mode == "custom":
                anch_arg = scale_anchor_custom_var.get().strip()
                if not anch_arg:
                    raise ValueError("Custom scale anchor needs x,y,z coordinates.")
            else:
                anch_arg = anch_mode

            curve_path = (curve_xyz_path or curve_path_var.get()).strip()
            if not curve_path:
                curve_path = os.path.join(tempfile.gettempdir(), "curve_it_default_ring_phase.xyz")
                write_plain_xyz_curve(curve_path, generate_ring_curve())

            interp_n = int(interp_n_var.get().strip() or "200")
            interp_p = int(interp_p_var.get().strip() or "0")
            twist_deg = float(twist_var.get().strip() or "0")
            pstart = float(path_start_var.get())
        except Exception as e:
            messagebox.showerror("Phase helper setup error", str(e))
            return

        selected_component_arg = None
        if curve_components_raw is not None and len(curve_components_raw) > 1:
            selected_component_arg = format_curve_component_selection(selected_curve_component_indices)

        try:
            output_report = get_curve_it_phase.default_output_path(helix_path)
        except Exception:
            output_report = ""

        initial = argparse.Namespace(
            gui=True,
            input_pdb=helix_path,
            curve_xyz=curve_path,
            curve_it_dir=None,
            output=output_report,
            selection_mode="real",
            virtual_atom=None,
            real_atom=None,
            real_atom_selections=None,
            real_atom_count=1,
            atom_serial=None,
            atom_index0=None,
            atom_name=None,
            chain=None,
            resseq=None,
            icode=None,
            resname=None,
            scale_mode=smode_arg,
            path_type=path_type_var.get(),
            scale_anchor=anch_arg,
            path_start=pstart,
            twist=twist_deg,
            curve_components=selected_component_arg,
            interp_mode=interp_mode_var.get(),
            interp_n=interp_n,
            interp_p=interp_p,
            helix_direction=helix_direction_var.get(),
            target_mode="curvature_angle",
            curvature_angle_deg=0.0,
            normal_angle_deg=None,
            curvature_step=0.0,
            axis_point=np.array([0.0, 0.0, 0.0], dtype=float),
            axis_dir=np.array([0.0, 0.0, 1.0], dtype=float),
            target_point=np.array([0.0, 0.0, 0.0], dtype=float),
            custom_vector=np.array([1.0, 0.0, 0.0], dtype=float),
            side=None,
        )

        def transfer_phase(phase_deg: float, _report: str, report_path: str) -> None:
            helix_phase_var.set(f"{phase_deg:.6f}")
            status_var.set(f"Phase set to {phase_deg:.6f} deg.")
            append_log(f"[INFO] Phase helper set helix_phase={phase_deg:.6f} deg. Report: {report_path}\n")

        try:
            phase_window = get_curve_it_phase.run_gui(
                initial=initial,
                parent=root,
                on_phase=transfer_phase,
            )
            root._curve_it_phase_window = phase_window
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Get phase:\n{e}")

    def launch_plane_it_tool() -> None:
        script_path = resource_path("plane_it.py")
        if not os.path.isfile(script_path):
            script_path = resource_path(os.path.join("curve_it_lib", "plane_itV3_8.py"))
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the Plane It tool:\n{script_path}",
            )
            return
        try:
            import subprocess
            subprocess.Popen([sys.executable, script_path, "--gui"])
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Plane It:\n{e}")

    def launch_curved_connector_tool() -> None:
        script_path = resource_path(os.path.join("curve_it_lib", "curved_connectorV3_4.py"))
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the Curved Connector tool:\n{script_path}",
            )
            return
        try:
            import subprocess
            subprocess.Popen([sys.executable, script_path, "--gui"])
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Curved Connector:\n{e}")

    def launch_reverse_curve_it_tool() -> None:
        script_path = resource_path(os.path.join("curve_it_lib", "reverse_curve_it.py"))
        if not getattr(sys, "frozen", False) and not os.path.isfile(script_path):
            messagebox.showerror("Tool not found", f"Could not find Reverse Curve It:\n{script_path}")
            return
        template = (helix_pdb_path or helix_path_var.get()).strip()
        curved = output_path_var.get().strip()
        template = os.path.abspath(template) if template and os.path.isfile(template) else ""
        curved = os.path.abspath(curved) if curved and os.path.isfile(curved) else ""
        try:
            import subprocess
            prefix = ([sys.executable, "--reverse-curve-it"] if getattr(sys, "frozen", False)
                      else [sys.executable, script_path])
            subprocess.Popen(prefix + [curved, template, "--gui"])
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Reverse Curve It:\n{e}")

    def launch_corner_curve_it_tool() -> None:
        script_path = resource_path(os.path.join("curve_it_lib", "corner_curve_it.py"))
        if not getattr(sys, "frozen", False) and not os.path.isfile(script_path):
            messagebox.showerror("Tool not found", f"Could not find Corner Curve It:\n{script_path}")
            return
        helix = (helix_pdb_path or helix_path_var.get()).strip()
        helix = os.path.abspath(helix) if helix and os.path.isfile(helix) else ""
        try:
            import subprocess
            prefix = ([sys.executable, "--corner-curve-it"] if getattr(sys, "frozen", False)
                      else [sys.executable, script_path])
            subprocess.Popen(prefix + ([helix] if helix else []) + ["--gui"])
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Corner Curve It:\n{e}")

    def launch_xyz2model_tool() -> None:
        script_path = resource_path(os.path.join("curve_it_lib", "xyz2model.py"))
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the XYZ to 3D Model tool:\n{script_path}",
            )
            return
        try:
            import trimesh  # noqa: F401
        except Exception:
            messagebox.showerror(
                "Missing dependency",
                "XYZ to 3D Model needs the trimesh package to build STL/GLB meshes.\n\n"
                "Install it with:\n"
                "    python3 -m pip install trimesh",
            )
            return
        command = [sys.executable, script_path, "--gui"]
        curve_path = (curve_xyz_path or curve_path_var.get()).strip()
        if curve_path and os.path.isfile(curve_path):
            command = [sys.executable, script_path, curve_path, "--gui"]
        try:
            import subprocess
            subprocess.Popen(command)
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch XYZ to 3D Model:\n{e}")

    def launch_svg2xyz_tool() -> None:
        script_path = resource_path(os.path.join("curve_it_lib", "svg2xyz.py"))
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the SVG to XYZ tool:\n{script_path}",
            )
            return
        try:
            import subprocess
            if getattr(sys, "frozen", False):
                command = [sys.executable, "--svg2xyz-gui"]
            else:
                command = [sys.executable, script_path, "--gui"]
            subprocess.Popen(command)
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch SVG to XYZ:\n{e}")

    def launch_kp2xyz_tool() -> None:
        script_path = resource_path(os.path.join("curve_it_lib", "kp2xyz.py"))
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the KnotPlot to XYZ tool:\n{script_path}",
            )
            return
        # KnotPlot itself does the reading, so check for it before launching and
        # remind the user where to get it. The import is defensive: a missing or
        # broken helper module must not take the main window down with it.
        # BaseException, not Exception: a module that calls sys.exit() at import
        # time raises SystemExit, which Tkinter re-raises out of mainloop and
        # would close Curve It.
        try:
            from curve_it_lib import kp2xyz
            install = kp2xyz.find_knotplot()
        except BaseException as exc:
            # The module itself is unusable here, so the child process would fail
            # to import it too. There is nothing to open; say so and stop.
            messagebox.showerror(
                "Tool unavailable",
                "KnotPlot to XYZ could not be loaded:\n"
                f"{type(exc).__name__}: {exc}\n\n"
                f"Check the helper module:\n{script_path}",
            )
            return
        if not install:
            # The module is fine, only the external program is missing, so the
            # tool window is still worth opening: it has Locate KnotPlot... and
            # Re-check. Keep this a short reminder; the tool's own opening pane
            # lists every location that was probed.
            proceed = messagebox.askyesno(
                "KnotPlot not found",
                "KnotPlot is a separate program and is not bundled with Curve It.\n\n"
                "Download it from https://knotplot.com/download/, or set the KNOTPLOT "
                "environment variable to an existing KnotPlot binary.\n\n"
                "The tool's opening pane lists every location that was searched, and its "
                "Locate KnotPlot... button can point it at an install directly.\n\n"
                "Open KnotPlot to XYZ anyway?",
            )
            if not proceed:
                return
        try:
            import subprocess
            if getattr(sys, "frozen", False):
                command = [sys.executable, "--kp2xyz-gui"]
            else:
                command = [sys.executable, script_path, "--gui"]
            subprocess.Popen(command)
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch KnotPlot to XYZ:\n{e}")

    def launch_read_ropelengthdata_tool() -> None:
        # The tool finds the data folder itself, and opens whether or not it
        # does, so there is nothing to check here beyond the script.
        script_path = resource_path(os.path.join("curve_it_lib", "read_ropelengthdata.py"))
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the Read ropelengthdata tool:\n{script_path}",
            )
            return
        try:
            import subprocess
            if getattr(sys, "frozen", False):
                command = [sys.executable, "--read-ropelengthdata-gui"]
            else:
                command = [sys.executable, script_path, "--gui"]
            subprocess.Popen(command)
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Read ropelengthdata:\n{e}")

    def launch_multicolor_split_tool() -> None:
        script_path = resource_path(os.path.join("curve_it_lib", "multicolor_split.py"))
        if not os.path.isfile(script_path):
            messagebox.showerror(
                "Tool not found",
                f"Could not find the Multicolor Split tool:\n{script_path}",
            )
            return
        # The same defensive import as KnotPlot to XYZ. BaseException, not
        # Exception: a module that calls sys.exit() while importing raises
        # SystemExit, which Tkinter re-raises out of mainloop and would close
        # Curve It.
        try:
            from curve_it_lib import multicolor_split
        except BaseException as exc:
            messagebox.showerror(
                "Tool unavailable",
                "Multicolor Split could not be loaded:\n"
                f"{type(exc).__name__}: {exc}\n\n"
                f"Check the helper module:\n{script_path}",
            )
            return
        # find_spec locates the packages without importing them, so checking
        # does not load scipy, trimesh and manifold3d into Curve It itself.
        import importlib.util
        missing_packages = [
            name for name in ("scipy", "trimesh", "manifold3d")
            if importlib.util.find_spec(name) is None
        ]
        chimerax_found = True
        try:
            multicolor_split.find_chimerax()
        except multicolor_split.SplitError:
            chimerax_found = False
        if not chimerax_found:
            # A path chosen earlier in the tool's own ChimeraX field counts:
            # its window uses a remembered path that still works, and drops
            # one that does not before it searches, the same test as here. A
            # missing or corrupt prefs file is simply not a remembered path.
            try:
                import json
                remembered = json.loads(multicolor_split.GUI_PREFS.read_text()).get("chimerax")
                if remembered and multicolor_split._exe_ok(multicolor_split._normalise_exe(remembered)):
                    chimerax_found = True
            except Exception:
                pass
        if missing_packages or not chimerax_found:
            # The window is still useful without them (it reads the chains and
            # builds the command), so this is a reminder, not a refusal.
            notes = []
            if missing_packages:
                notes.append(
                    "Multicolor Split needs these Python packages, which are not installed: "
                    f"{', '.join(missing_packages)}.\n\n"
                    "Install them with:\n"
                    f"    python3 -m pip install {' '.join(missing_packages)}"
                )
            if not chimerax_found:
                env_path = os.environ.get("CHIMERAX")
                notes.append(
                    "UCSF ChimeraX is a separate program and is not bundled with Curve It; "
                    "the tool runs it headless for molmap and marching cubes.\n\n"
                    + (f"The CHIMERAX environment variable is set to {env_path}, which is not "
                       "a ChimeraX executable, so no search is made; correct or unset it.\n\n"
                       if env_path else "")
                    + "Download it from https://www.cgl.ucsf.edu/chimerax/download.html, or set "
                    "the CHIMERAX environment variable to an existing ChimeraX executable. "
                    "The tool's ChimeraX field can also point it at an install directly."
                )
            proceed = messagebox.askyesno(
                "Multicolor Split requirements",
                "\n\n".join(notes) + "\n\nOpen Multicolor Split anyway?",
            )
            if not proceed:
                return
        # Prefer the curved Output PDB once it has been written, otherwise the
        # loaded input PDB. Absolute, because the tool starts in its folder.
        pdb = None
        for candidate in (output_path_var.get(), helix_pdb_path or helix_path_var.get()):
            candidate = os.path.expanduser((candidate or "").strip())
            if candidate and os.path.isfile(candidate):
                pdb = os.path.abspath(candidate)
                break
        try:
            import subprocess
            if getattr(sys, "frozen", False):
                prefix = [sys.executable, "--multicolor-split"]
            else:
                prefix = [sys.executable, script_path]
            command = prefix + ([pdb] if pdb else []) + ["--gui"]
            # The tool's default output folder is relative to its working
            # directory, and Curve It's own is arbitrary: a Finder-launched app
            # starts in /, which is not writable. Starting it in the PDB's folder
            # puts the split next to the PDB; with no PDB, a folder the tool
            # cannot write to is swapped for the home folder.
            if pdb:
                cwd = os.path.dirname(pdb)
            elif os.access(os.getcwd(), os.W_OK):
                cwd = None
            else:
                cwd = os.path.expanduser("~")
            subprocess.Popen(command, cwd=cwd)
        except Exception as e:
            messagebox.showerror("Tool launch error", f"Failed to launch Multicolor Split:\n{e}")

    stat_tile(3, "Total curvature:", total_curv_var, 23)
    stat_tile(4, "Writhe:", writhe_var, 25)

    view_row = ttk.Frame(metrics_frame)
    view_row.grid(row=1, column=0, columnspan=6, sticky="w")
    ttk.Button(view_row, text="View curve", command=view_curve).grid(
        row=0, column=0, sticky="w"
    )
    help_button(view_row, "curve_metrics").grid(row=0, column=1, sticky="w", padx=(8, 0))

    # View curve's palette, directly under its button.  The label is drawn
    # without padding so the pair fits the column Select components... sets.
    # The menu is as wide as its longest entry in Tk's entry font, counted in
    # the "0" widths a Combobox width is measured in: 10 with the macOS
    # system font, and more with a wider one, so no entry is cut off.
    import tkinter.font as tkfont
    view_palette_choices = palette_menu_choices(VIEW_PALETTE_DEFAULT)
    entry_font = tkfont.nametofont("TkTextFont")
    view_palette_width = max(10, -(-max(entry_font.measure(c) for c in view_palette_choices)
                                   // max(1, entry_font.measure("0"))))
    view_palette_cell = ttk.Frame(view_row)
    view_palette_cell.grid(row=0, column=2, sticky="w", padx=(22, 0))
    ttk.Label(view_palette_cell, text="Palette:", style="Field.TLabel").pack(side="left")
    view_palette_combo = ttk.Combobox(
        view_palette_cell,
        textvariable=view_palette_var,
        values=view_palette_choices,
        width=view_palette_width,
        state="readonly",
    )
    view_palette_combo.pack(side="left", padx=(8, 0))
    help_button(view_row, "view_palette").grid(row=0, column=3, sticky="w", padx=(8, 0))

    ttk.Label(file_frame, text="Components:", style="Field.TLabel").grid(row=2, column=0, sticky="w", padx=(0, 14), pady=4)
    components_entry = ttk.Entry(file_frame, textvariable=curve_components_var, width=48, state="readonly")
    components_entry.grid(row=2, column=1, sticky="we", pady=4)
    ttk.Button(file_frame, text="Select components...", command=open_component_selection_dialog).grid(
        row=2, column=2, sticky="we", padx=(8, 0), pady=4
    )
    help_button(file_frame, "curve_components").grid(row=2, column=3, sticky="w", padx=(8, 0), pady=4)

    file_frame.grid_columnconfigure(1, weight=1)

    # --- Curve parameters frame ---
    curve_param_frame = ui.Card(form, "Curve parameters")
    curve_param_frame.grid(row=3, column=0, sticky="we", pady=(0, 12))

    def param_label(frame: Any, text: str, row: int, column: int) -> None:
        ttk.Label(frame, text=text, style="Field.TLabel").grid(
            row=row, column=column, sticky="w", padx=(0 if column == 0 else 20, 8), pady=4
        )

    param_label(curve_param_frame, "Interpolation mode:", 0, 0)
    interp_mode_menu = ui.OptionMenu(curve_param_frame, interp_mode_var, "none", "n", "p")
    interp_mode_menu.grid(row=0, column=1, sticky="we", pady=4)
    help_button(curve_param_frame, "interp_mode").grid(row=0, column=2, sticky="w", padx=(6, 0), pady=4)

    param_label(curve_param_frame, "n points (mode 'n'):", 0, 3)
    interp_n_entry = ttk.Entry(curve_param_frame, textvariable=interp_n_var, width=10)
    interp_n_entry.grid(row=0, column=4, sticky="we", pady=4)
    help_button(curve_param_frame, "interp_n").grid(row=0, column=5, sticky="w", padx=(6, 0), pady=4)

    param_label(curve_param_frame, "p inserted/segment:", 0, 6)
    interp_p_entry = ttk.Entry(curve_param_frame, textvariable=interp_p_var, width=10)
    interp_p_entry.grid(row=0, column=7, sticky="we", pady=4)
    help_button(curve_param_frame, "interp_p").grid(row=0, column=8, sticky="w", padx=(6, 0), pady=4)

    param_label(curve_param_frame, "Min corner angle (mode 'n'):", 1, 0)
    min_corner_angle_entry = ttk.Entry(curve_param_frame, textvariable=min_corner_angle_var, width=10)
    min_corner_angle_entry.grid(row=1, column=1, sticky="we", pady=4)
    help_button(curve_param_frame, "min_corner_angle").grid(row=1, column=2, sticky="w", padx=(6, 0), pady=4)

    param_label(curve_param_frame, "Points after interpolation:", 1, 3)
    curve_n_used_entry = ttk.Entry(curve_param_frame, textvariable=curve_n_used_var, width=10, state="readonly")
    curve_n_used_entry.grid(row=1, column=4, sticky="we", pady=4)

    param_label(curve_param_frame, "Curvature mode:", 2, 0)
    curvature_mode_menu = ui.OptionMenu(curve_param_frame, curvature_mode_var, "auto", "polyline", "spline")
    curvature_mode_menu.grid(row=2, column=1, sticky="we", pady=4)
    help_button(curve_param_frame, "curvature_mode").grid(row=2, column=2, sticky="w", padx=(6, 0), pady=4)

    param_label(curve_param_frame, "Curvature used:", 2, 3)
    curvature_used_entry = ttk.Entry(
        curve_param_frame, textvariable=curvature_used_var, width=26, state="readonly"
    )
    curvature_used_entry.grid(row=2, column=4, columnspan=5, sticky="we", pady=4)

    param_label(curve_param_frame, "Interpolated curve file:", 3, 0)
    interp_out_entry = ttk.Entry(curve_param_frame, textvariable=interp_out_path_var, width=48, state="readonly")
    interp_out_entry.grid(row=3, column=1, columnspan=7, sticky="we", pady=4)
    help_button(curve_param_frame, "interp_file").grid(row=3, column=8, sticky="w", padx=(6, 0), pady=4)

    def update_interp_widgets(*_args: Any):
        mode = (interp_mode_var.get() or "none").strip().lower()
        min_corner_angle_entry.config(state="normal" if mode == "n" else "disabled")
        if mode == "n":
            interp_n_entry.config(state="normal")
            interp_p_entry.config(state="disabled")
        elif mode == "p":
            interp_n_entry.config(state="disabled")
            interp_p_entry.config(state="normal")
        else:
            interp_n_entry.config(state="disabled")
            interp_p_entry.config(state="disabled")

    interp_mode_var.trace_add("write", update_interp_widgets)
    update_interp_widgets()

    # Recompute interpolated curve + displayed metrics when parameters change.
    def on_interp_params_committed(event=None):
        refresh_curve_after_interpolation(show_error=False)

    def on_interp_mode_changed(*_args: Any):
        refresh_curve_after_interpolation(show_error=False)

    interp_n_entry.bind("<Return>", on_interp_params_committed)
    interp_n_entry.bind("<FocusOut>", on_interp_params_committed)
    interp_p_entry.bind("<Return>", on_interp_params_committed)
    interp_p_entry.bind("<FocusOut>", on_interp_params_committed)
    interp_mode_var.trace_add("write", on_interp_mode_changed)


    def on_curvature_mode_changed(*_args: Any) -> None:
        # Curvature mode affects only reporting; curve geometry is unchanged.
        if curve_points is not None:
            refresh_curve_metrics_from_points(curve_points)
        elif curve_points_raw is not None:
            pts_used = compute_interpolated_curve(curve_points_raw, show_error=False)
            if pts_used is not None:
                refresh_curve_metrics_from_points(pts_used)

    curvature_mode_var.trace_add("write", on_curvature_mode_changed)

    for col in (1, 4, 7):
        curve_param_frame.grid_columnconfigure(col, weight=1)

    curve_hint = (
        "Hint: interpolation changes the curve used for fitting the PDB and for metrics; "
        "'n' resamples to a total point count and keeps vertices sharper than the "
        "min corner angle exactly; 'p' inserts points per segment. "
        "Curvature auto mode uses the polyline's turning-angle sum for polygon-like curves "
        "and wherever the spline overshoots it."
    )
    curve_hint_label = ttk.Label(curve_param_frame, text=curve_hint, style="Hint.TLabel", wraplength=820,
                                 justify="left")
    curve_hint_label.grid(row=4, column=0, columnspan=9, sticky="w", pady=(8, 0))
    curve_param_frame.bind(
        "<Configure>", lambda event: curve_hint_label.configure(wraplength=max(240, event.width - 36)), add="+"
    )

    # --- Parameters frame ---
    param_frame = ui.Card(form, "Mapping parameters")
    param_frame.grid(row=4, column=0, sticky="we")

    # Scale mode and numeric target length
    param_label(param_frame, "Scale mode:", 0, 0)
    scale_mode_menu = ui.OptionMenu(
        param_frame,
        scale_mode_var,
        "curve_to_helix",
        "none",
        "helix_to_curve",
        "numeric",
    )
    scale_mode_menu.grid(row=0, column=1, sticky="we", pady=4)
    help_button(param_frame, "scale_mode").grid(row=0, column=2, sticky="w", padx=(6, 0), pady=4)

    param_label(param_frame, "Numeric length (Å):", 0, 3)
    numeric_length_entry = ttk.Entry(param_frame, textvariable=numeric_length_var, width=10)
    numeric_length_entry.grid(row=0, column=4, sticky="we", pady=4)
    help_button(param_frame, "numeric_length").grid(row=0, column=5, sticky="w", padx=(6, 0), pady=4)

    # Enable the numeric length entry only when scale_mode = 'numeric'
    def update_scale_mode_widgets(*_args: Any):
        if scale_mode_var.get() == "numeric":
            numeric_length_entry.config(state="normal")
        else:
            numeric_length_entry.config(state="disabled")

    scale_mode_var.trace_add("write", update_scale_mode_widgets)
    update_scale_mode_widgets()

    # Scale anchor
    param_label(param_frame, "Scale anchor:", 1, 0)
    scale_anchor_menu = ui.OptionMenu(
        param_frame,
        scale_anchor_mode_var,
        "centroid",
        "origin",
        "custom",
    )
    scale_anchor_menu.grid(row=1, column=1, sticky="we", pady=4)
    help_button(param_frame, "scale_anchor").grid(row=1, column=2, sticky="w", padx=(6, 0), pady=4)

    param_label(param_frame, "Custom anchor x,y,z:", 1, 3)
    scale_anchor_entry = ttk.Entry(param_frame, textvariable=scale_anchor_custom_var, width=14)
    scale_anchor_entry.grid(row=1, column=4, sticky="we", pady=4)
    help_button(param_frame, "custom_anchor").grid(row=1, column=5, sticky="w", padx=(6, 0), pady=4)

    # Enable custom anchor entry only when scale_anchor = 'custom'
    def update_scale_anchor_widgets(*_args: Any):
        if scale_anchor_mode_var.get() == "custom":
            scale_anchor_entry.config(state="normal")
        else:
            scale_anchor_entry.config(state="disabled")

    scale_anchor_mode_var.trace_add("write", update_scale_anchor_widgets)
    update_scale_anchor_widgets()

    # Path type
    param_label(param_frame, "Path type:", 2, 0)
    path_type_menu = ui.OptionMenu(param_frame, path_type_var, "closed", "open")
    path_type_menu.grid(row=2, column=1, sticky="we", pady=4)
    help_button(param_frame, "path_type").grid(row=2, column=2, sticky="w", padx=(6, 0), pady=4)

    # Phase & Twist
    param_label(param_frame, "Phase (deg):", 3, 0)
    helix_phase_entry = ttk.Entry(param_frame, textvariable=helix_phase_var, width=10)
    helix_phase_entry.grid(row=3, column=1, sticky="we", pady=4)
    phase_tool_frame = ttk.Frame(param_frame)
    phase_tool_frame.grid(row=3, column=2, sticky="w", padx=(6, 0), pady=4)
    help_button(phase_tool_frame, "helix_phase").pack(side="left")
    ttk.Button(phase_tool_frame, text="Get phase", command=launch_get_phase_tool, style="Small.TButton").pack(
        side="left", padx=(8, 0)
    )

    param_label(param_frame, "Twist (deg):", 3, 3)
    twist_entry = ttk.Entry(param_frame, textvariable=twist_var, width=10)
    twist_entry.grid(row=3, column=4, sticky="we", pady=4)
    help_button(param_frame, "twist").grid(row=3, column=5, sticky="w", padx=(6, 0), pady=4)

    # Path start (closed curves): slider + entry, coupled
    param_label(param_frame, "Path start (0–1, closed only):", 2, 3)
    path_start_cell = ttk.Frame(param_frame)
    path_start_cell.grid(row=2, column=4, columnspan=2, sticky="we", pady=4)
    path_start_cell.columnconfigure(0, weight=1)

    def snap_path_start(value: str) -> None:
        # The classic slider moved in steps of 0.01; keep that resolution.
        snapped = round(float(value) / 0.01) * 0.01
        if abs(snapped - path_start_var.get()) > 1e-12:
            path_start_var.set(round(snapped, 2))

    path_start_scale = ttk.Scale(
        path_start_cell,
        from_=0.0,
        to=1.0,
        orient=tk.HORIZONTAL,
        variable=path_start_var,
        length=180,
        command=snap_path_start,
    )
    path_start_scale.grid(row=0, column=0, sticky="we")

    # Entry field coupled to the slider
    path_start_entry_var = tk.StringVar(value="0.00")
    path_start_entry = ttk.Entry(path_start_cell, textvariable=path_start_entry_var, width=6)
    path_start_entry.grid(row=0, column=1, sticky="w", padx=(10, 0))
    help_button(path_start_cell, "path_start").grid(row=0, column=2, sticky="w", padx=(6, 0))

    # When slider moves, update the entry text
    def on_path_start_var_changed(*_args: Any) -> None:
        val = path_start_var.get()
        path_start_entry_var.set(f"{val:.2f}")

    path_start_var.trace_add("write", on_path_start_var_changed)
    on_path_start_var_changed()

    # When entry is edited (Enter or focus-out), update the slider (clamped to [0,1])
    def on_path_start_entry_changed(event=None):
        txt = path_start_entry_var.get().strip()
        try:
            val = float(txt)
        except ValueError:
            return
        if val < 0.0:
            val = 0.0
        elif val > 1.0:
            val = 1.0
        path_start_var.set(val)
        path_start_entry_var.set(f"{val:.2f}")

    path_start_entry.bind("<Return>", on_path_start_entry_changed)
    path_start_entry.bind("<FocusOut>", on_path_start_entry_changed)

    # Enable path_start controls only when path_type = 'closed'
    def update_path_type_widgets(*_args: Any):
        closed = (path_type_var.get() == "closed")
        state = "normal" if closed else "disabled"
        path_start_scale.config(state=state)
        path_start_entry.config(state=state)

    path_type_var.trace_add("write", update_path_type_widgets)
    update_path_type_widgets()

    # Helix direction along the curve
    param_label(param_frame, "Helix direction:", 4, 0)
    helix_direction_menu = ui.OptionMenu(param_frame, helix_direction_var, *HELIX_DIRECTIONS)
    helix_direction_menu.grid(row=4, column=1, sticky="we", pady=4)
    help_button(param_frame, "helix_direction").grid(row=4, column=2, sticky="w", padx=(6, 0), pady=4)

    for col in (1, 4):
        param_frame.grid_columnconfigure(col, weight=1)

    mapping_hint = (
        "Hint: curve_to_helix scales the curve to the PDB axis length; none preserves native PDB spacing on the unscaled curve; "
        "helix_to_curve distributes the PDB over the full unscaled curve; numeric sets a curve target length without stretching PDB spacing. "
        "path_start affects closed curves only; phase rotates cross-sections, and twist adds linear axial twist. "
        "Helix direction forward runs the lowest chain from low to high residue numbers along the curve; reverse runs it back."
    )
    mapping_hint_label = ttk.Label(param_frame, text=mapping_hint, style="Hint.TLabel", wraplength=820,
                                   justify="left")
    mapping_hint_label.grid(row=5, column=0, columnspan=6, sticky="w", pady=(8, 0))
    param_frame.bind(
        "<Configure>", lambda event: mapping_hint_label.configure(wraplength=max(240, event.width - 36)), add="+"
    )

    # --- Output and run frame ---
    out_frame = ui.Card(form, "Output and run")
    out_frame.grid(row=1, column=0, sticky="we", pady=(0, 12))

    ttk.Label(out_frame, text="Output PDB:", style="Field.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 14), pady=4)
    output_entry = ttk.Entry(out_frame, textvariable=output_path_var, width=44)
    output_entry.grid(row=0, column=1, columnspan=2, sticky="we", pady=4)

    def choose_output_path():
        initialdir = os.path.dirname(helix_path_var.get()) if helix_path_var.get() else "."
        path = filedialog.asksaveasfilename(
            title="Select output PDB file",
            defaultextension=".pdb",
            filetypes=[("PDB files", "*.pdb"), ("All files", "*.*")],
            initialdir=initialdir,
            initialfile=os.path.basename(output_path_var.get() or ""),
        )
        if path:
            output_path_var.set(path)

    ttk.Button(out_frame, text="Browse...", command=choose_output_path).grid(
        row=0, column=3, sticky="we", padx=(8, 0), pady=4
    )
    help_button(out_frame, "output_pdb").grid(row=0, column=4, sticky="w", padx=(8, 0), pady=4)

    status_var = tk.StringVar(value="Ready.")
    status_label = footer.status
    status_label.configure(textvariable=status_var)

    # Icons for the Other tools list, by help topic.
    tool_icons = {
        "xyz_convert": "convert_xyz", "svg2xyz": "svg2xyz", "kp2xyz": "kp2xyz",
        "read_ropelengthdata": "read_ropelengthdata",
        "generate_helical_curve": "generate_helix", "generate_sc": "generate_sc",
        "local_curvature_torsion": "local_curvature", "plane_it": "plane_it",
        "curved_connector": "curved_connector", "xyz2model": "xyz2model",
        "multicolor_split": "multicolor_split", "reverse_curve_it": "reverse_curve_it",
        "corner_curve_it": "generic",
    }
    # Tools without an entry in the shared azbmost_ui descriptions bring their own.
    tool_descriptions = {
        "corner_curve_it": "Curve a helix with built corners onto arcs in one plane, each corner in or out.",
    }

    # --- Other tools frame ---
    tools_frame = ui.ToolList(side_panel, title="Other tools")
    tools_frame.grid(row=0, column=0, sticky="we")
    tool_rows: List[Any] = []

    def add_tool_button(row: int, col: int, label: str, command: Any, topic_key: str) -> None:
        # One entry of the Other tools list (row/col give the order: curve
        # producers first, then the tools that use a curve or a structure).
        icon = tool_icons.get(topic_key, "generic")
        tool_rows.append(tools_frame.add(
            label,
            command=command,
            description=tool_descriptions.get(topic_key) or ui.tool_description(icon),
            icon=f"tool:{icon}",
            help_command=lambda: show_help(topic_key),
        ))

    # Grouped by purpose: first the tools that produce a curve file,
    # converting one from another format or generating one from parameters;
    # then the tools that use a curve or a structure, to analyze it, project
    # it, build on it or split it into printable parts.
    add_tool_button(0, 0, "Convert XYZ...", convert_xyz_file_dialog, "xyz_convert")
    add_tool_button(0, 1, "SVG to XYZ...", launch_svg2xyz_tool, "svg2xyz")
    add_tool_button(0, 2, "KnotPlot to XYZ...", launch_kp2xyz_tool, "kp2xyz")
    add_tool_button(0, 3, "Read ropelengthdata...", launch_read_ropelengthdata_tool, "read_ropelengthdata")
    add_tool_button(0, 4, "Generate helical curve...", launch_generate_helical_curve_tool, "generate_helical_curve")
    add_tool_button(0, 5, "Generate SC...", launch_generate_sc_tool, "generate_sc")
    add_tool_button(1, 0, "Local curvature/torsion...", launch_local_curvature_torsion_tool, "local_curvature_torsion")
    add_tool_button(1, 1, "Plane It...", launch_plane_it_tool, "plane_it")
    add_tool_button(1, 2, "Curved Connector...", launch_curved_connector_tool, "curved_connector")
    add_tool_button(1, 3, "XYZ to 3D Model...", launch_xyz2model_tool, "xyz2model")
    add_tool_button(1, 4, "Multicolor Split...", launch_multicolor_split_tool, "multicolor_split")
    add_tool_button(2, 0, "Reverse Curve It...", launch_reverse_curve_it_tool, "reverse_curve_it")
    add_tool_button(2, 1, "Corner Curve It...", launch_corner_curve_it_tool, "corner_curve_it")

    # --- Run log frame ---
    log_frame = ttk.Frame(side_panel)
    log_frame.grid(row=1, column=0, sticky="nsew", pady=(14, 0))
    ttk.Label(log_frame, text="Run log", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
    log_view = ui.LogView(log_frame, wrap="word", height=8)
    log_view.grid(row=1, column=0, columnspan=3, sticky="nsew")
    log_text = log_view.text
    log_text.configure(state="disabled")

    def append_log(text: str) -> None:
        if not text:
            return
        log_text.configure(state="normal")
        log_text.insert("end", text)
        log_text.see("end")
        log_text.configure(state="disabled")
        root.update_idletasks()

    def clear_log() -> None:
        log_text.configure(state="normal")
        log_text.delete("1.0", "end")
        log_text.configure(state="disabled")

    class TkLogWriter(io.StringIO):
        def write(self, text: str) -> int:
            append_log(text)
            return len(text)

        def flush(self) -> None:
            return None

    def format_cli_command(
        input_pdb: str,
        input_curve: Optional[str],
        output_pdb: str,
        scale_mode: str,
        path_type: str,
        helix_phase: float,
        twist: float,
        scale_anchor: str,
        path_start: float,
        interp_mode: str,
        interp_n: int,
        interp_p: int,
        curve_components: Optional[str] = None,
        min_corner_angle: Optional[float] = None,
        helix_direction: str = DEFAULT_HELIX_DIRECTION,
    ) -> str:
        """Return a copyable CLI equivalent for the current GUI run."""
        cmd = [
            "python3",
            "curve_it.py",
            input_pdb,
        ]
        if input_curve:
            cmd.append(input_curve)
        cmd.extend([
            "--scale-mode", scale_mode,
            "--path-type", path_type,
            "--helix_phase", f"{helix_phase:.12g}",
            "--twist", f"{twist:.12g}",
            "--scale-anchor", scale_anchor,
            "--path-start", f"{path_start:.12g}",
            "--interp-mode", interp_mode,
            "--interp-n", str(interp_n),
            "--interp-p", str(interp_p),
        ])
        if min_corner_angle is not None and float(min_corner_angle) != float(DEFAULT_MIN_CORNER_ANGLE):
            cmd.extend(["--min-corner-angle", f"{float(min_corner_angle):g}"])
        if curve_components:
            cmd.extend(["--curve-components", curve_components])
        if helix_direction != DEFAULT_HELIX_DIRECTION:
            cmd.extend(["--helix-direction", helix_direction])
        cmd.extend(["-o", output_pdb])
        quoted = [shlex.quote(str(part)) for part in cmd]
        if len(" ".join(quoted)) <= 100:
            return " ".join(quoted)
        first = " ".join(quoted[:3])
        rest = " \\\n    ".join(quoted[3:])
        return f"{first} \\\n    {rest}"

    ttk.Button(log_frame, text="Clear", command=clear_log, style="Small.TButton").grid(
        row=0, column=2, sticky="e", pady=(0, 6)
    )
    log_frame.grid_columnconfigure(0, weight=1)
    log_frame.grid_rowconfigure(1, weight=1)

    def run_embedding():
        nonlocal atoms, pdb_text, curve_points_raw, curve_points, curve_xyz_path

        if atoms is None or pdb_text is None:
            messagebox.showwarning("No PDB", "Please load a helix PDB file first.")
            return

        pts: np.ndarray
        if curve_points_raw is None:
            # Use default ring
            pts_raw = generate_ring_curve()
            pts_used = compute_interpolated_curve(pts_raw, show_error=True)
            if pts_used is None:
                return
            pts = pts_used
            curve_xyz_path = None
            status_var.set("Using default ring curve (after interpolation).")
        else:
            # Ensure we embed along the curve after applying the current
            # interpolation settings.
            refresh_curve_after_interpolation(show_error=True)
            if curve_points is None:
                return
            pts = curve_points

        # Build scale_mode argument
        smode = scale_mode_var.get()
        if smode == "numeric":
            smode_arg = numeric_length_var.get().strip()
            if not smode_arg:
                messagebox.showerror("Missing numeric length",
                                     "Please enter a numeric target length in Å.")
                return
        else:
            smode_arg = smode

        # Build scale_anchor argument
        anch_mode = scale_anchor_mode_var.get()
        if anch_mode == "custom":
            anch_arg = scale_anchor_custom_var.get().strip()
            if not anch_arg:
                messagebox.showerror(
                    "Missing custom anchor",
                    "Please enter custom anchor coordinates as x,y,z."
                )
                return
        else:
            anch_arg = anch_mode

        # Path type
        ptype = path_type_var.get()

        # Phase
        try:
            hphase = float(helix_phase_var.get())
        except ValueError:
            messagebox.showerror("Invalid phase",
                                 "Phase must be a number (degrees).")
            return

        # Twist
        try:
            twist_deg = float(twist_var.get())
        except ValueError:
            messagebox.showerror("Invalid twist",
                                 "Twist must be a number (degrees).")
            return

        pstart = float(path_start_var.get())

        out_path = output_path_var.get().strip()
        if not out_path:
            # Derive default from helix PDB path
            if helix_pdb_path:
                base = os.path.basename(helix_pdb_path)
                stem, ext = os.path.splitext(base)
                if not ext:
                    ext = ".pdb"
                out_name = f"{stem}_curved{ext}"
                out_path = os.path.join(os.path.dirname(helix_pdb_path), out_name)
                output_path_var.set(out_path)
            else:
                messagebox.showerror("No output path",
                                     "Please specify an output PDB file.")
                return

        try:
            interp_n_meta = int(interp_n_var.get().strip())
        except ValueError:
            interp_n_meta = 0
        try:
            interp_p_meta = int(interp_p_var.get().strip())
        except ValueError:
            interp_p_meta = 0
        selected_component_arg = None
        if curve_components_raw is not None and curve_xyz_path is not None and len(curve_components_raw) > 1:
            selected_component_arg = format_curve_component_selection(selected_curve_component_indices)
        cli_command = format_cli_command(
            input_pdb=helix_pdb_path or helix_path_var.get().strip(),
            input_curve=curve_xyz_path,
            output_pdb=out_path,
            scale_mode=smode_arg,
            path_type=ptype,
            helix_phase=hphase,
            twist=twist_deg,
            scale_anchor=anch_arg,
            path_start=pstart,
            interp_mode=interp_mode_var.get(),
            interp_n=interp_n_meta,
            interp_p=interp_p_meta,
            curve_components=selected_component_arg,
            min_corner_angle=gui_min_corner_angle(),
            helix_direction=helix_direction_var.get(),
        )

        try:
            clear_log()
            status_var.set("Running embedding...")
            append_log(f"[INFO] Starting {APP_NAME} {APP_VERSION} GUI run.\n")
            append_log("[INFO] CLI equivalent:\n")
            append_log(f"{cli_command}\n")
            if curve_xyz_path is None:
                append_log("[INFO] CLI note: no curve file argument means the default planar ring curve is used.\n")
            root.update_idletasks()

            log_writer = TkLogWriter()
            with contextlib.redirect_stdout(log_writer), contextlib.redirect_stderr(log_writer):
                new_coords, scaled_curve_pts, scaling_applied = embed_helix_on_curve(
                    atoms,
                    pts,
                    scale_mode=smode_arg,
                    path_type=ptype,
                    helix_phase=hphase,
                    twist=twist_deg,
                    scale_anchor=anch_arg,
                    path_start=pstart,
                    helix_direction=helix_direction_var.get(),
                )

                remark_lines = build_generation_remarks(
                    helix_pdb_path=helix_pdb_path,
                    curve_xyz_path=curve_xyz_path,
                    scale_mode=smode_arg,
                    path_type=ptype,
                    helix_phase=hphase,
                    twist=twist_deg,
                    scale_anchor=anch_arg,
                    path_start=pstart,
                    interp_mode=interp_mode_var.get(),
                    interp_n=interp_n_meta,
                    interp_p=interp_p_meta,
                    curve_components=selected_component_arg,
                    min_corner_angle=gui_min_corner_angle(),
                    helix_direction=helix_direction_var.get(),
                )

                write_output_pdb(pdb_text, new_coords, out_path, remark_lines=remark_lines)
                write_rescaled_curve_xyz(curve_xyz_path, scaled_curve_pts, scaling_applied)
                print(f"[INFO] GUI run finished successfully. Output: {out_path}")

            status_var.set(f"Done. Wrote PDB to {out_path}")
            messagebox.showinfo("Success", f"Embedding finished.\nOutput: {out_path}")
        except Exception as e:
            import traceback
            append_log(traceback.format_exc())
            status_var.set("Error during embedding.")
            messagebox.showerror("Embedding error", f"An error occurred:\n{e}")

    footer.add_button("Quit", root.destroy)
    footer.add_button("Run", run_embedding, primary=True)

    out_frame.grid_columnconfigure(1, weight=1)

    root.mainloop()


def run_corner_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Corner mode from the command line (curve_it_lib/corner_curve_it.py does the work)."""
    if args.curve_xyz is not None:
        parser.error("corner mode designs its own arcs: give the helix PDB without a curve file")
    ignored = [flag for flag, value, default in (
        ("--scale-mode", args.scale_mode, "curve_to_helix"), ("--helix_phase", args.helix_phase, 0.0),
        ("--twist", args.twist, 0.0), ("--path-start", args.path_start, 0.0),
        ("--interp-mode", args.interp_mode, "none"), ("--curve-components", args.curve_components, "all"),
        ("--helix-direction", args.helix_direction, DEFAULT_HELIX_DIRECTION),
    ) if value != default]
    if ignored:
        print(f"[INFO] Corner mode solves its own arcs, phases and twists, so it ignores {', '.join(ignored)}.")
    path_type = args.path_type or "closed"
    if path_type == "closed" and args.corner_radius is not None:
        print("[INFO] --corner-radius applies to open paths; a closed ring solves its radii.")
    try:
        from curve_it_lib import corner_curve_it
    except Exception as exc:
        raise SystemExit(f"Corner mode needs curve_it_lib/corner_curve_it.py and scipy: {exc}")
    try:
        corner_curve_it.run(args.helix_pdb, args.corners or "auto", args.corner_phase, path_type,
                            args.corner_radius, args.output_pdb, args.corner_curve,
                            check_only=args.corner_check)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Corner mode failed: {exc}")


def main(argv: Optional[List[str]] = None) -> None:
    if argv is None:
        argv = sys.argv[1:]

    # Pass through before parsing: the helper owns all subsequent options.
    # This also lets a frozen app launch the tool without a Python interpreter.
    if argv[:1] == ["--reverse-curve-it"]:
        try:
            from curve_it_lib import reverse_curve_it
        except Exception as exc:
            raise SystemExit(f"Failed to launch Reverse Curve It: {exc}")
        sys.exit(reverse_curve_it.main(argv[1:]))

    # Corner Curve It, like Reverse Curve It, owns every option after its flag; a
    # frozen app also opens its window this way (--corner-curve-it --gui).
    if argv[:1] == ["--corner-curve-it"]:
        try:
            from curve_it_lib import corner_curve_it
        except BaseException as exc:
            raise SystemExit(f"Failed to launch Corner Curve It: {exc}")
        sys.exit(corner_curve_it.main(argv[1:]))

    # Multicolor Split runs each split as a child process of its own GUI. In a
    # frozen one-file build sys.executable is this app, not a Python, so that
    # child comes back in through this flag, and everything after it belongs to
    # the tool; "--multicolor-split --gui" likewise opens its window there. It
    # is handled before the parser is built so none of Curve It's options can
    # claim the tool's, and sys.exit() hands the tool's own exit code
    # (0/1/2/3/130) back to the parent, whose GUI reads it.
    if argv[:1] == ["--multicolor-split"]:
        # BaseException so that a sys.exit() raised while importing the helper
        # is reported as a launch failure instead of a bare, silent exit. Only
        # the import is guarded: the tool's own SystemExit, from --version or a
        # usage error, must keep its exit code.
        try:
            from curve_it_lib import multicolor_split
        except BaseException as exc:
            raise SystemExit(f"Failed to launch Multicolor Split: {exc}")
        sys.exit(multicolor_split.main(argv[1:]))

    parser = argparse.ArgumentParser(
        description=("Embed a roughly straight DNA/RNA helix, protein helix, "
                     "or other filament-like PDB structure along a 3D curve "
                     "defined by an XYZ-like file (or a default ring), using "
                     "a rotation-minimizing (parallel transport/Bishop) frame, "
                     "chemistry-aware residue/group mapping, and "
                     "holonomy compensation for closed multi-wrap cases. "
                     "If no arguments or only --gui are provided, a GUI is launched."),
        epilog=("Recover a curve: curve_it.py --reverse-curve-it curved.pdb template.pdb -o curve.xyz. "
                "Curve a helix with corners: curve_it.py bent.pdb --corners auto --corner-phase in "
                "(see 'helix with corners' above)."),
    )
    parser.add_argument(
        "helix_pdb",
        nargs="?",
        help=("Input PDB file containing a roughly straight DNA/RNA helix, "
              "protein helix, or other filament-like structure (CLI mode)."),
    )
    parser.add_argument(
        "curve_xyz",
        nargs="?",
        default=None,
        help=("Optional curve file containing 3D points of the target curve "
              "(CLI mode): coordinate XYZ/txt, molecular XYZ, or Geomview "
              "VECT. If omitted, a default planar ring curve is used."),
    )
    parser.add_argument(
        "-o", "--output-pdb",
        dest="output_pdb",
        default=None,
        help=("Output PDB file (CLI mode). "
              "If omitted, '<helix_pdb_basename>_curved.pdb' is used."),
    )
    parser.add_argument(
        "--scale-mode",
        default="curve_to_helix",
        help=("How to reconcile length mismatch between helix and curve. "
              "Use 'curve_to_helix' (default) to scale the curve length to "
              "match the helix; 'none' to leave both PDB/helix and curve "
              "unscaled while mapping with native PDB axial spacing; "
              "'helix_to_curve' to leave the curve unchanged while distributing "
              "the PDB over the full curve; or provide a positive number in Å (e.g. "
              "'--scale-mode 340.0') to scale the curve to that target length "
              "without stretching the helix; in that numeric mode, any "
              "mismatch shows up as gaps or overlaps."),
    )
    parser.add_argument(
        "--path-type",
        choices=["open", "closed"],
        default=None,
        help=("Whether the input curve should be treated as an open path or a "
              "closed periodic loop. A Geomview VECT curve states this per "
              "component and is believed when this option is not given; every "
              "other curve format leaves it unsaid and defaults to open. "
              "Giving the option always wins."),
    )
    parser.add_argument(
        "--helix_phase",
        type=float,
        default=0.0,
        help=("Global phase (in degrees) to rotate the helix cross-sections "
              "about its own axis before embedding (default: 0)."),
    )
    parser.add_argument(
        "--twist",
        type=float,
        default=0.0,
        help=("Additional linear twist (in degrees) applied along the helix axis "
              "before embedding. The twist is distributed from 0° at the helix "
              "start to the given angle at the helix end. Positive values "
              "correspond to right-handed twisting, negative values to "
              "left-handed twisting."),
    )
    parser.add_argument(
        "--scale-anchor",
        default="centroid",
        help=("Anchor point for scaling the curve. "
              "Use 'centroid' (default) to scale about the curve centroid, "
              "'origin' to scale about (0,0,0), or provide an explicit point "
              "as 'x,y,z' in Å, e.g. --scale-anchor 0,0,0 or --scale-anchor 10,0,0."),
    )
    parser.add_argument(
        "--path-start",
        type=float,
        default=0.0,
        help=("For closed curves, choose the starting position along the loop "
              "for the helix, as a fraction in [0,1]. 0.0 uses the first point "
              "in the XYZ file as the seam; 0.5 moves the break halfway around "
              "the loop. Ignored for open curves."),
    )
    parser.add_argument(
        "--helix-direction",
        choices=list(HELIX_DIRECTIONS),
        default=DEFAULT_HELIX_DIRECTION,
        help=("Which way the helix runs along the curve. 'forward' (default): along "
              "the lowest chain (A before B; A-Z, then a-z, then 0-9) from its lowest "
              "to its highest residue number, so that this chain's first residue "
              "(residue 1 of chain A, typically) goes to the start of the curve (the "
              "seam of a closed curve). 'reverse': the other "
              "way. 'legacy': the principal axis's sign as numpy returns it, which is "
              "arbitrary, as in Curve It V3_19 and earlier; with it this version maps "
              "exactly as V3_19 did, to rebuild an older model. Corner mode ignores it."),
    )
    parser.add_argument(
        "--interp-mode",
        choices=["none", "n", "p"],
        default="none",
        help=("Curve interpolation before embedding. 'none' (default) uses the curve as-is; "
              "'n' resamples the curve to exactly --interp-n points evenly spaced by arc length; "
              "'p' inserts --interp-p points between each pair of adjacent curve points."),
    )
    parser.add_argument(
        "--interp-n",
        type=int,
        default=200,
        help=("When --interp-mode n: total number of points in the interpolated curve (>=2 open, >=3 closed). "
              "Default: 200."),
    )
    parser.add_argument(
        "--interp-p",
        type=int,
        default=0,
        help=("When --interp-mode p: number of extra points to insert between each adjacent point pair (>=0). "
              "Default: 0."),
    )
    parser.add_argument(
        "--min-corner-angle",
        type=float,
        default=DEFAULT_MIN_CORNER_ANGLE,
        help=("When --interp-mode n: smallest turning angle, in degrees, that counts as a corner. "
              "Corners are reproduced exactly and each smooth span between them is resampled on "
              "its own, so a polygonal curve keeps its shape instead of having the corners clipped "
              "by evenly spaced samples. 0 resamples blindly, which is what Curve It did before "
              "this option existed. Ignored by --interp-mode none and p. "
              f"Default: {DEFAULT_MIN_CORNER_ANGLE:g}."),
    )
    parser.add_argument(
        "--curve-components",
        default="all",
        help=("For curve files holding several components, choose which to use. Components are "
              "blank-line-separated in a plain XYZ/txt file and are the polylines of a Geomview "
              "VECT file. They are labeled A, B, C... in file order. Examples: 'A', 'B,C', 'A-C', "
              "or 'all' (default). Molecular XYZ files are treated as one component."),
    )

    corner_group = parser.add_argument_group(
        "helix with corners (corner mode)",
        "For a helix whose corners are already built, such as a duplex bent at RE_Helix Bend Helix "
        "pivots or D- and L-RNA joined by bent mirror junctions. Each straight side is curved on "
        "its own arc, all arcs in one plane, and every corner is kept as built and bends towards "
        "the inside of the curve (in) or away from it (out). Corner mode designs the arcs, so give "
        "the PDB without a curve file; --path-type defaults to closed, and a closed ring needs its "
        "chain ends in the middle of a side. The window is Other tools > Corner Curve It.")
    corner_group.add_argument(
        "--corners",
        default=None,
        metavar="SPEC",
        help=("Switch on corner mode. auto finds the corners on the longest chain, where two "
              "straight stretches of helix meet at 10 degrees or more or B-DNA meets Z-DNA "
              "(auto:B looks on chain B); "
              "or list the last residue before each corner, on one chain, in the chain's order, "
              "e.g. A28,A79,A129,A180."),
    )
    corner_group.add_argument(
        "--corner-phase",
        default="in",
        metavar="PHASES",
        help=("in or out for every corner, or one per corner in the chain's order, e.g. "
              "in,out,in,out. Default: in."),
    )
    corner_group.add_argument(
        "--corner-radius",
        default=None,
        metavar="R",
        help=("--path-type open only: the arc radius of every side in Angstrom, or straight "
              "(the default), which only turns the corners into one plane. A closed ring solves "
              "its radii."),
    )
    corner_group.add_argument(
        "--corner-curve",
        default=None,
        metavar="XYZ",
        help="Also write the mapped axis as a curve file, one component per side.",
    )
    corner_group.add_argument(
        "--corner-check",
        action="store_true",
        help=("Only report the corners, the extra twist each side needs for the phases and the "
              "side lengths that would need less; write nothing. Uses --corners auto when "
              "--corners is not given."),
    )

    convert_group = parser.add_argument_group(
        "curve file conversion",
        "The command-line form of Convert XYZ..., and the only place Curve It "
        "writes Geomview VECT.")
    convert_group.add_argument(
        "--convert",
        nargs=2,
        metavar=("INPUT", "OUTPUT"),
        default=None,
        help=("Convert one curve file to another format and exit. Every other "
              "option except the --convert-* ones is ignored."),
    )
    convert_group.add_argument(
        "--convert-from",
        choices=["auto", "coordinate", "molecular", "vect"],
        default="auto",
        help=("Input format. Default: auto, which detects Geomview VECT by its "
              "header word and molecular XYZ by its atom-count line."),
    )
    convert_group.add_argument(
        "--convert-to",
        choices=["auto", "coordinate", "molecular", "fake-pdb", "vect"],
        default="auto",
        help=("Output format. Default: auto, from the OUTPUT extension: .vect "
              "writes VECT and .pdb writes a fake PDB. A .xyz could be either "
              "XYZ form, so it writes molecular; say coordinate for the other."),
    )
    convert_group.add_argument(
        "--convert-scale",
        type=float,
        default=1.0,
        help="Multiply every output coordinate by this value. Default: 1.0.",
    )
    convert_group.add_argument(
        "--convert-closed",
        default="auto",
        help=("Which components are closed loops, for the formats that record "
              "it: VECT in the sign of each vertex count, fake PDB in LINK "
              "records. 'all', 'none', a selection such as 'A,C' or 'A-C', or "
              "'auto' (default), which believes a VECT input and otherwise "
              "writes them open rather than guessing from the geometry."),
    )
    convert_group.add_argument(
        "--convert-color",
        default=None,
        help=("VECT output only: one colour per component, separated by commas. "
              "Names, #hex, or 3-4 numbers -- 'red,blue', '#ff0000', "
              "'1 0 0 1, 0 0 1 1'. Each may also be one DiLiuLab colour by name, "
              "spelled as in the lab's colour lists with its tint, RedT80, "
              "MintGreenT60 or GrayT40 (T100, T80, T60, T40, T20), and mixed "
              "with the other forms -- 'RedT80,BlueT80', 'RedT80, #00ff00'; "
              "without a tint, red stays pure red. "
              "Fewer colours than components cycle. "
              "Or the name of a whole palette: DiLiuLab gives the components the "
              "lab's nine figure colours from gr_colors in turn, red, blue, "
              "magenta, cyan, orange, purple, green, yellow, mint green, "
              "repeating after nine, and DiLiuLab-T80, -T60, -T40 or -T20 the "
              "same colours mixed toward white (T40 and T20 are pale). The "
              "palette is read from assets/diliulab_colors.json. "
              "Default: opaque white."),
    )
    convert_group.add_argument(
        "--convert-element",
        default="X",
        help="Atom symbol for molecular XYZ output, and element for fake PDB. Default: X.",
    )
    convert_group.add_argument(
        "--convert-atom-name",
        default="CA",
        help="Fake PDB output only: atom name. Default: CA.",
    )
    convert_group.add_argument(
        "--convert-resname",
        default="ALA",
        help="Fake PDB output only: residue name. Default: ALA.",
    )

    parser.add_argument(
        "--gui", "-g",
        action="store_true",
        help="Launch GUI mode instead of CLI.",
    )
    parser.add_argument(
        "--generate-sc-gui",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--svg2xyz-gui",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--kp2xyz-gui",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--read-ropelengthdata-gui",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "-v", "--version",
        action="version",
        version=f"{APP_NAME} {APP_VERSION}",
        help="Show the Curve It version and exit.",
    )

    args = parser.parse_args(argv)

    # Frozen one-file apps cannot execute an extracted helper .py by passing
    # it to sys.executable (which is the app binary, not a Python interpreter).
    # This hidden dispatch keeps the Other tools launcher functional there.
    if args.generate_sc_gui:
        try:
            from curve_it_lib import generate_sc_xyzV3_9
            generate_sc_xyzV3_9.run_gui()
        except Exception as exc:
            raise SystemExit(f"Failed to launch Generate SC: {exc}")
        return

    if args.svg2xyz_gui:
        try:
            from curve_it_lib import svg2xyz
            svg2xyz.run_gui()
        except Exception as exc:
            raise SystemExit(f"Failed to launch SVG to XYZ: {exc}")
        return

    if args.kp2xyz_gui:
        # BaseException so that a sys.exit() raised while importing the helper
        # is reported as a launch failure instead of a bare, silent exit.
        try:
            from curve_it_lib import kp2xyz
            kp2xyz.run_gui()
        except BaseException as exc:
            raise SystemExit(f"Failed to launch KnotPlot to XYZ: {exc}")
        return

    if args.read_ropelengthdata_gui:
        try:
            from curve_it_lib import read_ropelengthdata
            read_ropelengthdata.run_gui()
        except BaseException as exc:
            raise SystemExit(f"Failed to launch Read ropelengthdata: {exc}")
        return

    if args.convert is not None:
        run_convert_cli(args)
        return

    # Decide whether to use GUI:
    non_gui_tokens = [a for a in argv if a not in ("--gui", "-g")]
    use_gui = (len(non_gui_tokens) == 0)
    if use_gui:
        launch_gui()
        return

    # --- CLI mode ---
    if args.helix_pdb is None:
        parser.error("helix_pdb is required in CLI mode. "
                     "Run with no arguments or --gui for GUI mode.")

    if args.corners is not None or args.corner_check:
        run_corner_cli(args, parser)
        return

    helix_pdb_path = args.helix_pdb
    curve_xyz_path = args.curve_xyz

    # Determine output filename (possibly defaulted).
    if args.output_pdb is None:
        helix_dir = os.path.dirname(helix_pdb_path)
        base = os.path.basename(helix_pdb_path)
        stem, ext = os.path.splitext(base)
        if not ext:
            ext = ".pdb"
        out_name = f"{stem}_curved{ext}"
        output_pdb = os.path.join(helix_dir, out_name)
        print(f"[INFO] Output PDB not specified, using default: {output_pdb}")
    else:
        output_pdb = args.output_pdb

    # Read helix PDB.
    print(f"[INFO] Reading helix PDB: {helix_pdb_path}")
    with open(helix_pdb_path, "r") as f:
        pdb_text = f.read()
    atoms = parse_pdb_atoms(pdb_text)
    if not atoms:
        raise SystemExit("No valid ATOM/HETATM records found in input PDB.")
    print(f"[INFO] Parsed {len(atoms)} atoms from PDB.")

    # Read or generate curve.
    curve_component_selection_label: Optional[str] = None
    curve_closure_for_selection: Optional[List[bool]] = None
    if curve_xyz_path is None:
        print("[INFO] No curve XYZ provided; using default planar ring curve.")
        curve_points = generate_ring_curve()
        print(f"[INFO] Generated ring with {curve_points.shape[0]} points, radius 10.0 Å.")
    else:
        print(f"[INFO] Reading curve XYZ: {curve_xyz_path}")
        with open(curve_xyz_path, "r") as f:
            xyz_text = f.read()
        try:
            curve_components = read_xyz_curve_components_from_text(xyz_text)
            selected_curve_components = parse_curve_component_selection(
                args.curve_components,
                len(curve_components),
            )
            curve_points = combine_curve_components(curve_components, selected_curve_components)
            stated_closure = read_curve_closure_from_text(xyz_text)
            if stated_closure is not None:
                curve_closure_for_selection = [stated_closure[i]
                                               for i in selected_curve_components]
        except Exception as e:
            raise SystemExit(f"Failed to read curve components: {e}")

        explicit_components = (args.curve_components or "all").strip().lower() not in {"all", "*", ""}
        if len(curve_components) > 1 or explicit_components:
            curve_component_selection_label = format_curve_component_selection(selected_curve_components)
            print(
                f"[INFO] Parsed {len(curve_components)} curve component(s): "
                f"{describe_curve_components(curve_components)}"
            )
            print(
                f"[INFO] Using curve component(s): {curve_component_selection_label} "
                f"({curve_points.shape[0]} points total)."
            )
        else:
            print(f"[INFO] Parsed {curve_points.shape[0]} points from curve file.")

    # Resolve --path-type.  An explicit option always wins; otherwise a VECT
    # curve is believed, because it is the one input format that states
    # closure instead of leaving it to be guessed from the last gap.  A
    # partially closed selection is not a path type Curve It can honour, so it
    # is reported and left open rather than silently rounded either way.
    if args.path_type is None:
        stated = curve_closure_for_selection
        if stated and all(stated):
            args.path_type = "closed"
            print("[INFO] Curve file states a closed curve; using --path-type closed.")
        elif stated and any(stated):
            args.path_type = "open"
            print("[WARN] Curve file states a mix of closed and open components; "
                  "using --path-type open. Pass --path-type closed to override.")
        else:
            args.path_type = "open"
            if stated:
                print("[INFO] Curve file states an open curve; using --path-type open.")

    # Optional curve interpolation (resample/insert points before embedding).
    interp_closed = (args.path_type == "closed")
    try:
        curve_points = apply_curve_interpolation(
            curve_points,
            interp_mode=args.interp_mode,
            interp_n=args.interp_n,
            interp_p=args.interp_p,
            min_corner_angle=args.min_corner_angle,
            closed=interp_closed,
            verbose=True,
        )
    except Exception as e:
        raise SystemExit(f"Interpolation failed: {e}")

    print(f"[INFO] Embedding helix along curve (scale_mode={args.scale_mode}, "
          f"path_type={args.path_type}, helix_phase={args.helix_phase}, "
          f"twist={args.twist}, path_start={args.path_start}, "
          f"helix_direction={args.helix_direction})")

    new_coords, scaled_curve_pts, scaling_applied = embed_helix_on_curve(
        atoms,
        curve_points,
        scale_mode=args.scale_mode,
        path_type=args.path_type,
        helix_phase=args.helix_phase,
        twist=args.twist,
        scale_anchor=args.scale_anchor,
        path_start=args.path_start,
        helix_direction=args.helix_direction,
    )

    # Report total curvature and writhe of the (scaled) curve when possible
    if HAVE_CURVATURE_WRITHE:
        if args.path_type == "closed":
            try:
                # Auto mode: the turning-angle sum for polygon-like curves and
                # wherever the periodic spline overshoots it, else the spline.
                total_curv, curvature_method = estimate_total_curvature(scaled_curve_pts, "auto")
                wr = calculate_polyline_writhe(scaled_curve_pts)
                wr_deg = (wr - np.rint(wr)) * 360.0
                print("\n[INFO] Geometric invariants of (scaled) closed curve:")
                if total_curv is not None:
                    curv_pi = total_curv / np.pi
                    curv_deg = np.degrees(total_curv)
                    print(f"       Total curvature: {total_curv:.6f} "
                          f"(≈ {curv_pi:.6f} * pi; {curv_deg:.3f}°)")
                else:
                    print("       Total curvature: N/A")
                print(f"       Curvature estimator: {curvature_method}")
                print(f"       Mapped-polyline writhe: {wr:.6f} "
                      f"(residual {wr_deg:.3f}°)")
            except Exception as e:
                print(f"[WARNING] Failed to compute curvature/writhe: {e}")
        else:
            print("[INFO] path_type='open' – skipping total curvature/writhe "
                  "computation (curvature/writhe script assumes closed curves).")
    else:
        print("[INFO] curve_it_lib/cal_xyz_total_curvature_writheV2.py not importable; "
              "skipping curvature/writhe report.")

    remark_lines = build_generation_remarks(
        helix_pdb_path=helix_pdb_path,
        curve_xyz_path=curve_xyz_path,
        scale_mode=args.scale_mode,
        path_type=args.path_type,
        helix_phase=args.helix_phase,
        twist=args.twist,
        scale_anchor=args.scale_anchor,
        path_start=args.path_start,
        interp_mode=args.interp_mode,
        interp_n=args.interp_n,
        interp_p=args.interp_p,
        curve_components=curve_component_selection_label,
        min_corner_angle=args.min_corner_angle,
        helix_direction=args.helix_direction,
    )

    write_rescaled_curve_xyz(curve_xyz_path, scaled_curve_pts, scaling_applied)
    write_output_pdb(pdb_text, new_coords, output_pdb, remark_lines=remark_lines)
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
