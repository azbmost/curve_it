#!/usr/bin/env python3
"""
multicolor_split.py -- split a PDB/mmCIF model's chains into separate molmap
solids that tile the whole molmap surface EXACTLY, for multicolour printing
(one filament per part on an AMS / multi-material printer).

    python3 multicolor_split.py                      # no arguments -> GUI
    python3 multicolor_split.py --gui [options]      # GUI, pre-filled from options
    python3 multicolor_split.py MODEL.pdb            # every chain its own colour
    python3 multicolor_split.py MODEL.pdb --parts A C
    python3 multicolor_split.py MODEL.pdb --parts A,B C          # A+B = one colour
    python3 multicolor_split.py MODEL.pdb --resolution 3.7       # K rescaled + checked
    python3 multicolor_split.py MODEL.pdb --no-lay-flat          # keep the PDB frame
    python3 multicolor_split.py MODEL.pdb --palette DiLiuLab     # lab colours in the previews
    python3 multicolor_split.py MODEL.pdb --part 'bbA=/A & backbone' \
        --part 'bbB=/B & backbone' --part rest     # atom selections as parts (ChimeraX's)
    python3 multicolor_split.py MODEL.pdb --selection-syntax chimera \
        --part "bbA=:.A@P,OP1,OP2,O5',C5',C4',O4',C3',O3',C2',C1'" --part rest   # Chimera's
    python3 multicolor_split.py MODEL.pdb --blobs --part "phosA=/A@P,OP1,OP2,O5',O3'" \
        --part "phosB=/B@P,OP1,OP2,O5',O3'" --part rest   # blobs, each its own molmap
    python3 multicolor_split.py MODEL.pdb --blobs --pads ...  # + pads under the blobs
                                                             # where the support touches
    python3 multicolor_split.py MODEL.pdb --blobs --sticks ...  # + sticks of the last part
                                                               # into the blobs, along bonds
    python3 multicolor_split.py MODEL.pdb --blobs --rest-by-chain ...  # + the last part divided
                                                                      # between its chains

This is Curve It's "Multicolor Split..." tool; it also runs on its own.  In the
GUI every field, checkbox and group of buttons has a round ? that opens an
explanation of the setting, with an example for every entry field.  The GUI greys
out what the ticked boxes leave unused: Divide the rest by chain, Pads, Sticks and
Blob skin until Blob parts is ticked (Sticks also until the parts are atom selections), and the pad
and stick settings until their box is ticked; ticking Blob parts ticks Pads and
Sticks, and Sticks ticks "Sticks may cut necks between unbonded groups".  A greyed-out field's value is not used.

Output (default): ./<structure stem>_molmap<resolution>_split/ holding
    <tag>_p1_chainA.stl, <tag>_p2_chainC.stl, ...   one per part (tag = the folder name;
                                                    <tag>_p1_bbA.stl for a part --part names)
    <tag>_pads.stl                                  with --pads: all the pads, one part
    <tag>_whole.stl                                 reference only
    <tag>_report.txt / .json                        scan + validation
    <tag>_preview.png / .glb                        local previews
    <tag>_work/                                     ChimeraX jobs + logs (<tag>_work_failed/
                                                    for a run that did not finish)
Outputs are written to a staging folder; only once the report is complete
are the previous run's files for the same tag moved into _previous_<timestamp>/
and the new ones moved in, so the folder holds one complete set per tag
(a run that ends with an error or is stopped leaves the previous set in place).

Exit codes: 0 all checks pass (warnings allowed) / 3 exported but a check
FAILED / 1 error / 2 usage error / 130 interrupted or stopped.

Needs UCSF ChimeraX (molmap + marching cubes, run headless) and a python3 with
numpy, scipy, trimesh and manifold3d (tested with /opt/anaconda3/bin/python3);
matplotlib for the preview PNG, tkinter for the GUI, and UCSF Chimera 1.x only
for selections written in Chimera's convention.  STL units are Angstroms;
slicers read them as mm, so 1:1 is 1 A -> 1 mm (--scale changes that).

METHOD  (the two-colour BR strand-split procedure, generalised to N parts)
--------------------------------------------------------------------------
0. Parts.  A part is one or more whole chains (--parts), or an atom selection
   (--part) in ChimeraX's convention or UCSF Chimera's (--selection-syntax),
   evaluated once, before any map is made, by the program whose convention it
   is: Chimera names the atoms it selects by chain, residue and atom name and
   ChimeraX takes exactly those, so both conventions give the same parts from
   the same atoms.  An atom two selections share goes to the earlier part
   (--overlap error refuses the run instead), rest takes every atom no other
   part takes, and every later ChimeraX job maps exactly those atoms, by index,
   checked against a fingerprint of their names.  All below is the same for
   chains and selections.

   Blob parts (--blobs) replace steps 2-3's ownership fields for parts that
   are separate blobs (phosphate groups): every part but the last is cut by
   its OWN molmap M_i -- its atoms' density alone -- at the contour level,
   clipped to the whole (an overlap goes to the earlier blob), and the last
   part is the whole minus the blobs.  A blob's own surface lies a hair inside
   the whole's where it faces out (the other atoms add a trace of density), so
   cut exactly the last part would film over most of each blob (on the
   switchback666 duplex at 3.7 A, 96 % of the phosphates' outward surface,
   80 % by more than 0.0001 A, with one blob sealed in; about half of the film
   is under 10 um at 1 mm per A, which slicers should drop on walls, not
   tested, but the files, previews and near-flat tops show it); so where the
   other atoms' density M_o is below blob_skin * |grad T| and M_i > M_o, the
   blob field is T itself and the blob reaches the surface (--blob-skin,
   default 0.2 A; 0 = the exact molmap).  M_o / |grad T| estimates the skin,
   low for thicker ones: at 0.2 A the blob takes skins up to about 0.3 A.
   No K; the level scan stops at the nearest clean level (the one a full scan
   would pick); dust anchors for the last part (and for exact blobs) come from
   where each part's density dominates.

1. Maps.  One molmap of all selected chains, T, at gridSpacing 0.5 A, and one
   molmap per part on the SAME grid (onGrid), of the heavy atoms (hydrogens
   are left out unless --keep-hydrogens).  molmap Gaussians are additive,
   so T == sum of the part maps (checked every run, ~3e-7).  At molmap's
   default grid (resolution/3) the colour interface cannot be resolved finer
   than ~1 mm, whatever else is done.  Every surface is contoured at voxel
   step 1 (every grid point) -- forced and verified.

2. Ownership field.  For part k against a set of rival parts:
        F = T - K * max( max_rivals M_j - M_k , 0 )      inside the whole (T >= L)
        F = T                                             outside it
   F is T wherever part k is the densest, and drops steeply below the contour
   level across the medial surface to a rival, so marching cubes interpolates
   a smooth sub-voxel cut face.  Inside the whole this is bit-identical to
   ChimeraX's `volume subtract` / `volume threshold minimum 0 set 0` /
   `volume add scaleFactors 1,-K` chain.  Restricting it to the inside is a
   deliberate departure from that chain: applied everywhere, the penalty also
   pulls the field-built skin inside the whole's skin wherever the part owns
   the surface, and the complement inherits a wrong-colour film there (2-20
   A^3 per model at 4 A; detached flakes at 3 A and below).  Masked, a part's
   skin coincides with the whole's except within about half a voxel of a
   colour edge, where a feather-edge film under 0.1 A thick can remain.
   K = 16 is a slope PER VOXEL, valid at gridSpacing 0.5 and resolution 4:
   in the sweep it was validated on, below ~12 field-built parts interfered
   and at >= 20 marching cubes tore; another model can differ (the
   switchback666 example gives clean fields for every K from 8 to 24).
   For another grid or resolution K is rescaled to its per-voxel equivalent
   K0 = 16 * (res/4) * (0.5/grid) and confirmed by a scan (the clean candidate
   nearest K0 wins).  K only moves the colour boundary by hundredths of a mm.

3. Exact tiling by peeling.  Two field-built solids leave a ~0.25 A void
   between them, which prints as a visible groove.  So only ONE side of every
   colour boundary comes from a field; the other side is its exact complement
   (manifold3d booleans):
        R0 = whole
        P_k = R_(k-1) & F_k ,   R_k = R_(k-1) - F_k      k = 1 .. N-1
        P_N = R_(N-1)
   where F_k is part k's field against the LATER parts only.  Ignoring the
   earlier parts hands every void strip to the neighbour whose territory it
   lies in.  The booleans can still leave tiny fragments along the
   boundaries, not only where three parts meet (the two-part switchback666
   example at 4 A leaves 3, 0.0035 A^3 in all; anything under 4 voxels counts
   as one); each is handed to the neighbouring part it shares the most
   surface with, so the tiling stays exact and no pits are left (a fragment
   touching nothing is dropped and reported).  Junction lines can shift by
   up to about one voxel (~0.4 A).  For two parts this is
   exactly "strand X from the field, strand Y = duplex - X".  The earlier
   part of each pair carries the field-built face, so the colour boundary
   sits ~0.1-0.2 A into it (reported).  Sealed cavities are kept as cavities.

4. Contour level: pinned by scan, never inherited.  Candidates: guess +/-
   0.008 in 0.002 steps (guess = molmap's own auto level -- the contour that
   encloses 95 % of the map's density -- rounded to 3 decimals, unless
   given).  A level is accepted only when the whole AND every part's own
   field-built solid are closed 2-manifolds (0 open, 0 non-manifold edges)
   with at most one piece per cluster of the part's own atoms (see "pieces"
   below), and the peeled parts come out likewise, summing to the whole to
   +/-0.001 % with no overlap and no void.  The accepted level nearest the guess wins; if
   none, the scan is widened once, then the run stops and prints the table.
     * surface dust (default 20 A) runs on every contour, after the surface
       is actually built.  On the whole it removes specks and fills enclosed
       cavities smaller than the dust size, but never removes the whole's
       largest piece or a piece that carries a part's main piece (a small
       ligand survives when its chain is a part of its own, not when it is
       joined to another chain in one part).  On the part fields it only
       fills small cavities -- it never removes a piece, so a part's detached
       bit (the tail after a chain break, a small part anywhere in the order)
       keeps its colour wherever the whole keeps it.  (At a two-part boundary
       a filled cavity goes to the later part.)
     * zero-area triangles (two corners welded onto one point where the
       contour passes exactly through a grid point) are dropped, as slicers
       do, and counted -- they are not treated as defects.
     * pieces: heavy atoms within 4 A of each other form one molecule (a
       base-paired duplex is one).  The whole must have one piece per
       molecule, so separate molecules (three rings) are never accepted
       welded through a hair-line neck, and a connected model is never
       accepted pinched apart; if no clean level matches, the whole's count
       at the level guess is used.  Each part (and its own field solid) may
       have at most one piece per cluster of its own atoms -- normally 1, 2
       for a chain with a break.

5. Validation (report + JSON): parts sum vs whole (+0.0000 % expected), pieces,
   cavities, manifoldness, pinch edges after vertex welding (where the
   complement's reclaimed shell closes to zero thickness, the boolean result
   keeps one vertex copy per sheet at a single point; each copy is moved
   1/1000 of the median edge (or 32 float32 steps if larger; about 0.5 um at
   1 mm per A) into its own solid before writing, leaving the copies up to
   twice that apart, so the files have none and slicers that weld equal
   coordinates find no non-manifold edge -- --keep-pinch-edges writes them as
   v1.4.1 did), real pairwise overlap, void, the exported files
   re-read from disk, thin-neck and separate-piece warnings, and the
   colour-boundary offset.

6. Pads (--pads, with --blobs).  In the printed frame (laid flat by default,
   +Z up, the bed at the whole's lowest point), a blob face is taken to touch
   the slicer's support when it is one of the whole's faces, faces down at a
   slope from horizontal below --support-angle (the slicer's support threshold
   angle or more, default 45, plus the 1 degree Bambu Studio adds:
   n_z < -cos(46), with the normal averaged over 1 A of the blob's surface).
   Each patch of such faces gets one pad, which fills the space straight
   below the faces down to one flat bottom, --pad-thickness (default 0.8 A)
   below the patch's lowest point, so that thickness is the least distance
   from the blob to the pad's bottom; below the model's lowest point if need
   be, so the print may stand up to that much taller, and down to the pads'
   lowest point when it would end less than two layers (0.4 mm at the
   exported size) above it; its top is the blob's own faces turned over, so
   pad and blob share faces exactly.  A face is left bare when its column
   comes within 0.5 A of anything but its own blob -- the other parts and the
   other bodies of its own part (exact point-to-triangle distances at samples
   of the column, with a margin of 5 %; manifold3d's min_gap on each finished pad is
   the gate, and a pad that fails it is rebuilt alone with its margin widened
   to 15, 30 and 60 %, then dropped) -- or meets its own blob below; each
   edge-connected patch (at a bowtie vertex only its largest fan) becomes one
   prism with vertical walls, pads under 0.5 mm^2 at the exported size are
   dropped, and all pads go into <tag>_pads.stl, one part.  The report checks
   that the pads are closed, keep 0.5 A from every part but their own blob,
   and lie outside the model.

7. Sticks (--sticks, with --blobs and --part).  Before the parts are written,
   the ChimeraX selection job lists every bond (ChimeraX's own connectivity,
   hydrogens left out) between an atom of a blob part and an atom of the last
   part: with the phosphate groups taken as P, OP1, OP2, O5' and O3' these are
   O5'-C5' and O3'-C3'; without O5' and O3', P-O5' and P-O3'.  The last
   part's atom usually lies inside the blob, so for each bond the tool finds
   E, where the line from the blob's atom back along the bond first leaves its
   blob, and keeps the bond only if at least half of a stick's cross-section
   just behind E is the last part and the line does not leave the blob into
   one of its cavities (last-part atoms the blob encloses: a stick there would
   key nothing).  The stick, --stick-diameter across (1.5 A),
   runs from half its diameter behind E to the blob's atom, where it ends
   flat, or is capped by a ball of --stick-ball (default 0: none).  It is accepted if the part of it
   inside the blob keeps --stick-wall (0.6 A) from the blob-coloured surface
   (blob faces on the whole's surface: by the last part's own surface a root
   meets its own colour) and its blob body stays one piece -- or, by default
   (--stick-cut-necks), falls into pieces that each hold whole groups of
   bonded atoms (one phosphate group, one base): the map can merge the blobs
   of neighbouring groups through a thin neck, and a stick may part them
   there, as a finer map would, but never cuts one group apart or cuts off a
   lump with none of the part's atoms (ChimeraX's bonds give the groups; an
   atom is placed by its winding number); a stick that fails with its ball is
   tried without it, then left out, and sticks that split a body wrongly only
   together are dropped from the last.  Each blob solid (an outer
   shell with its cavities) loses its own sticks only (solids do not touch,
   so the part is reassembled without a boolean), the last part gains
   exactly what they take, and the parts are finished again, so the tiling
   stays exact and no part's outer faces change; the checks, the files and
   the previews see the sticks.  The pads do not: they are made on the parts
   as they are without sticks, so a set with sticks has the pads of the same
   set without them, byte for byte (the sticks are an add-on inside the
   blobs), and the report measures them against the last part with its
   sticks too.  The report checks, on the finished parts, the wall (from the
   faces of the sticks' holes), that no blob was split and that every part's
   area on the whole's surface is unchanged.

8. The rest by chain (--rest-by-chain, with --blobs).  The last part of a set
   with blob parts is one colour, whichever chains its atoms belong to.  With
   this it is divided between them: each chain that has atoms in it gets its
   own part (rest -> restA, restB), in the file's order.  It is cut where
   steps 2 and 3 would part the chains themselves: a second ChimeraX job makes,
   on the same grid, the molmap C_k of every atom each of these chains has in
   the print, its blobs' atoms included, and from them the peeling fields of
   step 2, chain k against the later ones, at the level the blob run chose.
   Then, as in step 3,
        R0 = the last part, sticks and all
        P_k = R_(k-1) & F_k ,   R_k = R_(k-1) - F_k ,   the last chain: what is left
   so the new parts fill the old one exactly.  Whole chains, not their
   last-part atoms alone, set the boundary: a chain's density leads around its
   own blobs too, so nothing beside a blob goes to another chain, and the
   boundary is the one a split by chains has.  K is K0 = 16 * (res/4) *
   (0.5/grid), or --k; where K0's fields are not clean, the K scan's other
   values are tried, nearest first.  It is done last: the level scan, the
   blobs, the sticks, the pads and the whole are those of the same set without
   it, byte for byte.  A stick is cut to the chain whose density leads along
   it, its own; the report counts them.

Slicing (Bambu Studio): import all part STLs AT ONCE -> one object with one
sub-model per part, already registered; give each part a filament; check
"First layer filament sequence".  Models are laid flat by default
(--no-lay-flat keeps the PDB frame): purge scales with layer count.  With
--pads, <tag>_pads.stl is one more sub-model, in a filament the parts can be
freed from (PVA / BVOH, which dissolve, or PETG with PLA parts), and the object
keeps its exported up direction: scaling the whole object uniformly scales the
pads with it, but tilting or flipping it misplaces them.  Enable flush
into infill / support.  When the whole is one piece the colours fuse into one
solid -- nothing comes apart.
"""
import argparse
import collections
import glob
import gzip
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

__version__ = "1.12.0"
TOOL_NAME = "Multicolor Split"

try:
    import numpy as np
except ImportError:                                   # pragma: no cover
    if "--version" in sys.argv[1:]:
        print(__version__)
        sys.exit(0)
    sys.stderr.write("multicolor_split.py needs a python3 with numpy, scipy, trimesh and "
                     "manifold3d (e.g. /opt/anaconda3/bin/python3); this one has no numpy.\n")
    sys.exit(1)

# The DiLiuLab figure colours for --palette; without lab_colors.py only the
# tool's own colours are offered.
try:
    from . import lab_colors
except ImportError:
    try:
        import lab_colors  # type: ignore[no-redef]
    except ImportError:
        lab_colors = None  # type: ignore[assignment]

# The documented, validated operating point (the BR wrapping B-DNA sweep)
DOC_RESOLUTION = 4.0
DOC_GRID = 0.5
DOC_K = 16.0
DEFAULT_DUST = 20.0
DEFAULT_SPAN = 0.008
DEFAULT_STEP = 0.002
K_SCAN_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5)
DEFAULT_BLOB_SKIN = 0.2   # A: with --blobs, a skin of the last part estimated thinner than this goes to
                          # the blob where the blob's density exceeds the other atoms' together
MAX_BLOB_SKIN = 1.0
# Pads (--pads) under the blob faces the slicer will support
DEFAULT_SUPPORT_ANGLE = 45.0   # degrees from horizontal: the slicer's support threshold angle, or more
DEFAULT_PAD_THICKNESS = 0.8    # A (x --scale mm)
MAX_PAD_THICKNESS = 5.0
PAD_GAP = 0.5                  # A (x --scale mm): a pad keeps this far from every part but its own blob
PAD_MIN_AREA = 0.5             # mm^2 of top: smaller pads are dropped (narrower than a few lines)
PAD_COLOR = (0.35, 0.35, 0.35)  # the pads in the previews
# Sticks (--sticks): pegs of the last part pushed into the blobs along the bonds between them
DEFAULT_STICK_DIAMETER = 1.5   # A (x --scale mm)
DEFAULT_STICK_BALL = 0.0       # A: diameter of the ball capping a stick, on the blob's atom; 0 = none
MAX_STICK_DIAMETER = 4.0
MAX_STICK_BALL = 6.0
DEFAULT_STICK_WALL = 0.6       # A of its blob a stick keeps between it and the blob-coloured
                               # surface (at least MIN_STICK_WALL, so no pad is lost to a stick)
STICK_SEGMENTS = 16            # facets around a stick or a ball
STICK_EDGE = 0.8               # A: longest edge along a stick, about the parts' own mesh
STICK_SAMPLE = 0.2             # A: spacing of the points a stick's wall is measured from
MIN_STICK_WALL = 0.55          # A: above the 0.525 A the pads keep from the last part, sampling included
MAX_STICK_WALL = 2.0

SLIVER_VOXELS = 4.0  # a boolean body under this many voxels (0.5 A^3 at grid 0.5) is a fragment
FILM_VOLUME = 1e-6  # A^3: a shell of less is a film without volume that a boolean left on a surface
TOL_REL = 1e-5      # sum / overlap / void tolerance as a fraction of the whole (0.001 %)
PINCH_WARN = 20     # pinch edges per part worth a look: max(20, PINCH_WARN_REL * triangles)
PINCH_WARN_REL = 2e-4
LAYER_H = 0.2       # mm, for the layer-count estimate
AMS_SLOTS = 4
CONTACT_CUTOFF = 4.0  # A: atoms closer than this belong to one molecule (piece of the whole)

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_FAIL, EXIT_STOPPED = 0, 1, 2, 3, 130

SOLVENT_NAMES = {"HOH", "WAT", "DOD", "H2O", "TIP", "TIP3", "SOL", "T3P", "SPC"}

PALETTE = [("blue", (0.30, 0.47, 0.66)), ("orange", (0.96, 0.52, 0.09)),
           ("green", (0.33, 0.64, 0.29)), ("red", (0.89, 0.34, 0.34)),
           ("purple", (0.70, 0.47, 0.64)), ("teal", (0.45, 0.72, 0.70)),
           ("yellow", (0.93, 0.79, 0.23)), ("brown", (0.62, 0.46, 0.36))]
SWATCH_MAX = 8      # parts the GUI's Palette row shows a swatch for


def check_palette(spec):
    """A --palette value or the GUI's Palette choice -> "default" or
    "DiLiuLab T80" style; ValueError for anything else, and for DiLiuLab
    when lab_colors.py is missing."""
    if lab_colors is not None:
        return lab_colors.check_palette(spec)
    if spec is None or str(spec).strip().lower() in ("", "default", "none", "auto"):
        return "default"
    raise ValueError(f"palette {spec!r} needs lab_colors.py from curve_it_lib, which was not "
                     f"found; only default is available")


def palette_arg(value):
    """argparse type= for --palette: a bad value is a usage error."""
    try:
        return check_palette(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def palette_option(label):
    """The command-line spelling of a palette: --palette=DiLiuLab-T80."""
    return "--palette=" + check_palette(label).replace(" ", "-")


def palette_choices():
    """What the GUI's Palette menu offers: default, then DiLiuLab at every tint."""
    return lab_colors.palette_choices("default") if lab_colors is not None else ["default"]


def part_colors(spec="default"):
    """[(name, rgb 0-1), ...] for the parts, P1 first, repeating: PALETTE for
    "default", else the nine DiLiuLab colours at the tint `spec` names, in the
    lab's order (the neutral is not used: every part is a colour)."""
    label = check_palette(spec)
    if label == "default":
        return PALETTE
    return [(name, lab_colors.hex_to_rgb01(code))
            for name, code in lab_colors.lab_named_colors(lab_colors.lab_tint_of(label))]


SCRIPT_PATH = Path(__file__).resolve()


def resource_path(relative_path):
    """Return a resource path that also works from a PyInstaller bundle."""
    source_dir = os.path.dirname(os.path.abspath(__file__))
    source_root = (os.path.dirname(source_dir)
                   if os.path.basename(source_dir) == "curve_it_lib" else source_dir)
    base_dir = getattr(sys, "_MEIPASS", source_root)
    return os.path.join(base_dir, relative_path)


def set_optional_window_icon(root, tk_module, icon_filenames, image_attr):
    """Set a Tk window icon if one of the optional PNG assets is available."""
    for icon_filename in icon_filenames:
        icon_path = resource_path(os.path.join("assets", icon_filename))
        if not os.path.isfile(icon_path):
            continue
        try:
            icon_image = tk_module.PhotoImage(file=icon_path)
            root.iconphoto(True, icon_image)
            setattr(root, image_attr, icon_image)
            return
        except Exception:
            continue


def self_command(unbuffered=False):
    """The argv prefix that runs this tool again: the GUI's Run split and
    Show command, and the report's REPRODUCE line.

    In a frozen Curve It build sys.executable is the Curve It app itself,
    which cannot run a .py file; Curve It forwards everything after
    --multicolor-split to this module's main(), so the app is called with
    that flag instead.  Otherwise it is this python running this file
    (with -u for unbuffered output when asked).
    """
    if getattr(sys, "frozen", False):
        return [sys.executable, "--multicolor-split"]
    return [sys.executable] + (["-u"] if unbuffered else []) + [str(SCRIPT_PATH)]


def log(msg=""):
    print(msg, flush=True)


class SplitError(Exception):
    """A user-facing failure: printed without a traceback."""


# ======================================================== parameter checking
def parse_k_list(text):
    ks = []
    for tok in re.split(r"[,\s]+", str(text).strip()):
        if not tok:
            continue
        k = float(tok)                      # ValueError for junk
        if not math.isfinite(k) or k <= 0:
            raise ValueError(f"K candidate {tok!r} must be a positive number")
        ks.append(k)
    if not ks:
        raise ValueError("empty K candidate list")
    return sorted(set(ks))


def check_numbers(v):
    """Shared by the CLI and the GUI.  v: name -> float or None.  Returns a
    list of plain-language problems (empty = fine)."""
    errs = []
    pos = ("resolution", "grid", "span", "step", "scale", "k", "level", "level_guess")
    for name, x in v.items():
        if x is None:
            continue
        if not math.isfinite(x):
            errs.append(f"{name} must be a finite number (got {x})")
        elif name in pos and x <= 0:
            errs.append(f"{name} must be positive (got {x:g})")
        elif name == "dust" and x < 0:
            errs.append(f"dust must be >= 0 (got {x:g})")
        elif name == "blob_skin" and not 0 <= x <= MAX_BLOB_SKIN:
            errs.append(f"blob skin must be from 0 to {MAX_BLOB_SKIN:g} A (got {x:g})")
        elif name == "support_angle" and not 0 < x < 90:
            errs.append(f"support angle must be between 0 and 90 degrees (got {x:g})")
        elif name == "pad_thickness" and not 0 < x <= MAX_PAD_THICKNESS:
            errs.append(f"pad thickness must be above 0 and at most {MAX_PAD_THICKNESS:g} A (got {x:g})")
        elif name == "stick_diameter" and not 0 < x <= MAX_STICK_DIAMETER:
            errs.append(f"stick diameter must be above 0 and at most {MAX_STICK_DIAMETER:g} A (got {x:g})")
        elif name == "stick_ball" and not 0 <= x <= MAX_STICK_BALL:
            errs.append(f"stick ball diameter must be from 0 to {MAX_STICK_BALL:g} A (got {x:g})")
        elif name == "stick_wall" and not MIN_STICK_WALL <= x <= MAX_STICK_WALL:
            errs.append(f"stick wall must be from {MIN_STICK_WALL:g} to {MAX_STICK_WALL:g} A (got {x:g})")
    d, b = v.get("stick_diameter"), v.get("stick_ball")
    if d is not None or b is not None:      # (a blank one is its default)
        dd = DEFAULT_STICK_DIAMETER if d is None else d
        bb = DEFAULT_STICK_BALL if b is None else b
        if math.isfinite(bb) and math.isfinite(dd) and 0 < bb <= dd:
            errs.append(f"stick ball diameter {bb:g} A{' (the default)' if b is None else ''} must be "
                        f"larger than the stick's, {dd:g} A{' (the default)' if d is None else ''}, or 0 "
                        f"for no ball")
    s, st = v.get("span"), v.get("step")
    if s and st and math.isfinite(s) and math.isfinite(st) and 0 < s < st:
        errs.append(f"level scan step {st:g} is larger than the span {s:g}: only the guess "
                    f"would be tried (the scan step is in contour units, not the voxel step)")
    return errs


# ============================================================ structure input
def _read_text(path):
    path = Path(path)
    if path.is_dir():
        raise SplitError(f"{path} is a folder, not a structure file")
    try:
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "rt", errors="replace") as fh:
                return fh.read()
        return path.read_text(errors="replace")
    except OSError as e:
        raise SplitError(f"cannot read {path}: {e}")


def read_structure(path, exclude_solvent=True):
    """Chains of the FIRST model, in order of appearance.

    Returns dict(fmt, n_models, chains=[dict(id, atoms, residues, first, last,
    resnames, xyz, is_h)]).  Used for chain detection (CLI default parts, GUI
    table) and for counting separate molecules; the authoritative atom
    selection for the maps is done by ChimeraX itself.
    """
    path = Path(path)
    text = _read_text(path)
    name = path.name.lower()[:-3] if path.name.lower().endswith(".gz") else path.name.lower()
    head = text.lstrip()[:200].lower()
    if name.endswith((".cif", ".mmcif")) or head.startswith("data_"):
        chains, nmod = _read_cif(text, exclude_solvent)
        fmt = "mmcif"
    else:
        chains, nmod = _read_pdb(text, exclude_solvent)
        fmt = "pdb"
    out = []
    for cid, c in chains.items():
        res = c["res"]
        out.append(dict(id=cid, atoms=c["atoms"], residues=len(set(res)),
                        first=res[0].strip() if res else "",
                        last=res[-1].strip() if res else "",
                        resnames=dict(c["resnames"]),
                        xyz=np.array(c["xyz"], dtype=np.float64).reshape(-1, 3),
                        is_h=np.array(c["is_h"], dtype=bool)))
    return dict(fmt=fmt, n_models=nmod, chains=out)


def _add_atom(chains, cid, reskey, resn, xyz=None, is_h=False):
    c = chains.setdefault(cid, dict(atoms=0, res=[], resnames=collections.Counter(),
                                    xyz=[], is_h=[]))
    c["atoms"] += 1
    if not c["res"] or c["res"][-1] != reskey:
        c["res"].append(reskey)
        c["resnames"][resn] += 1
    if xyz is not None:
        c["xyz"].append(xyz)
        c["is_h"].append(bool(is_h))


def _xyz(a, b, c):
    try:
        return (float(a), float(b), float(c))
    except ValueError:
        return None


def _hydrogen(elem, name):
    e = (elem or "").strip().upper()
    if e:
        return e in ("H", "D")
    n = (name or "").strip().upper()
    return bool(re.match(r"^\d?[HD]", n))


def _read_pdb(text, exclude_solvent):
    chains = collections.OrderedDict()
    nmodels = 0
    in_first = True
    for line in text.splitlines():
        rec = line[:6]
        if rec.startswith("MODEL"):
            nmodels += 1
            in_first = nmodels == 1
            continue
        if rec not in ("ATOM  ", "HETATM") or not in_first:
            continue
        resn = line[17:20].strip()
        if exclude_solvent and resn in SOLVENT_NAMES:
            continue
        cid = line[21] if len(line) > 21 else " "
        _add_atom(chains, cid, line[22:27], resn, _xyz(line[30:38], line[38:46], line[46:54]),
                  _hydrogen(line[76:78] if len(line) > 76 else "", line[12:16]))
    return chains, max(nmodels, 1)


_CIF_TOKEN = re.compile(r"'[^']*'(?=\s|$)|\"[^\"]*\"(?=\s|$)|\S+")


def _read_cif(text, exclude_solvent):
    lines = text.splitlines()
    cols, start = [], None
    for i, ln in enumerate(lines):
        if ln.strip() == "loop_" and i + 1 < len(lines) \
                and lines[i + 1].strip().startswith("_atom_site."):
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                cols.append(lines[j].strip().split(".", 1)[1].split()[0])
                j += 1
            start = j
            break
    if start is None:
        raise SplitError("no _atom_site loop found in the mmCIF file")
    idx = {c: n for n, c in enumerate(cols)}
    ch = idx.get("auth_asym_id", idx.get("label_asym_id"))
    if ch is None:
        raise SplitError("mmCIF _atom_site has no auth_asym_id / label_asym_id")
    resn_i = idx.get("auth_comp_id", idx.get("label_comp_id"))
    seq_i = idx.get("auth_seq_id", idx.get("label_seq_id"))
    ins_i = idx.get("pdbx_PDB_ins_code")
    mod_i = idx.get("pdbx_PDB_model_num")
    grp_i = idx.get("group_PDB")
    xi, yi, zi = idx.get("Cartn_x"), idx.get("Cartn_y"), idx.get("Cartn_z")
    el_i = idx.get("type_symbol")
    nm_i = idx.get("auth_atom_id", idx.get("label_atom_id"))
    toks = []
    for ln in lines[start:]:
        s = ln.strip()
        if s.startswith(("loop_", "_", "data_")) or s.startswith("#"):
            if toks or s.startswith(("loop_", "_", "data_")):
                break
            continue
        toks.extend(t.strip("'\"") for t in _CIF_TOKEN.findall(s))
    n = len(cols)
    chains = collections.OrderedDict()
    first_model, models = None, set()
    for r in range(len(toks) // n):
        row = toks[r * n:(r + 1) * n]
        if grp_i is not None and row[grp_i] not in ("ATOM", "HETATM"):
            continue
        if mod_i is not None:
            models.add(row[mod_i])
            if first_model is None:
                first_model = row[mod_i]
            if row[mod_i] != first_model:
                continue
        resn = row[resn_i] if resn_i is not None else "?"
        if exclude_solvent and resn in SOLVENT_NAMES:
            continue
        key = (row[seq_i] if seq_i is not None else "?") + \
              (row[ins_i] if ins_i is not None and row[ins_i] not in ("?", ".") else "")
        xyz = _xyz(row[xi], row[yi], row[zi]) if None not in (xi, yi, zi) else None
        _add_atom(chains, row[ch], key, resn, xyz,
                  _hydrogen(row[el_i] if el_i is not None else "",
                            row[nm_i] if nm_i is not None else ""))
    return chains, max(len(models), 1)


def analyse_molecules(info, parts, resolution, dust):
    """Molecules and clusters from the atoms.  Heavy atoms within CONTACT_CUTOFF
    of each other belong to one molecule (hydrogens never join molecules).

    Returns dict(n, n_all, closest, removed, clusters):
      n         molecules the whole should show as separate pieces; a molecule
                whose molmap blob is smaller than the dust size is removed by
                dust -- unless it is a part's main molecule;
      removed   [(chains, heavy atoms)] of the molecules dust will remove;
      clusters  per part: its own heavy-atom clusters inside kept molecules, i.e.
                the most pieces that part's solid may have (a chain break gives 2);
      closest   closest heavy-atom approach between two separate molecules.
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def components(X):
        if len(X) == 1:
            return 1, np.zeros(1, dtype=np.int64)
        pairs = cKDTree(X).query_pairs(CONTACT_CUTOFF, output_type="ndarray")
        A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(X), len(X)))
        return connected_components(A, directed=False)

    X, owner, chain = [], [], []
    for pi, p in enumerate(parts):
        for c in info["chains"]:
            if c["id"] in p and len(c["xyz"]):
                heavy = ~c["is_h"]
                xyz = c["xyz"][heavy] if heavy.any() else c["xyz"]
                X.append(xyz)
                owner.append(np.full(len(xyz), pi))
                chain += [c["id"]] * len(xyz)
    if not X:
        return None
    X, owner, chain = np.concatenate(X), np.concatenate(owner), np.array(chain)
    n_all, lab = components(X)
    main = {int(np.bincount(lab[owner == pi]).argmax()) for pi in range(len(parts))
            if (owner == pi).any()}
    kept, removed = set(), []
    for k in range(n_all):
        sel = lab == k
        if float(np.ptp(X[sel], axis=0).max()) + resolution >= dust or k in main:
            kept.add(k)
        else:
            removed.append((sorted(set(chain[sel].tolist())), int(sel.sum())))
    clusters = []
    for pi in range(len(parts)):
        idx = np.where(owner == pi)[0]
        if not len(idx):
            clusters.append(1)
            continue
        nc, cl = components(X[idx])
        clusters.append(max(1, sum(1 for k in range(nc) if int(lab[idx[cl == k][0]]) in kept)))
    closest = None
    if 1 < n_all <= 64:
        best = np.inf
        for k in range(n_all):
            d, _ = cKDTree(X[lab == k]).query(X[lab != k], k=1)
            best = min(best, float(d.min()))
        closest = best
    return dict(n=len(kept), n_all=int(n_all), closest=closest, removed=removed, clusters=clusters)


def parse_parts(tokens, available):
    """['A', 'C'] / ['A,B', 'C'] / 'A,B C' / 'A, B C' / 'A+B | C'  ->  [['A','B'], ['C']].

    Whitespace or '|' separates parts; ',' or '+' joins chains into one part
    (spaces around a joiner are allowed).
    """
    if isinstance(tokens, str):
        tokens = [tokens]
    text = " ".join(tokens).replace("|", " ")
    text = re.sub(r"\s*([,+])\s*", r"\1", text)
    parts = []
    for tok in text.split():
        if tok[0] in ",+" or tok[-1] in ",+" or re.search(r"[,+]{2}", tok):
            raise SplitError(f"part '{tok}' has an empty chain name -- join chains like A,B")
        parts.append(re.split(r"[,+]", tok))
    seen = {}
    for p in parts:
        for c in p:
            if c not in available:
                hint = ""
                if re.search(r"\.(pdb|ent|cif|mmcif)(\.gz)?$", c, re.I):
                    hint = " (put the structure file BEFORE --parts)"
                raise SplitError(f"chain '{c}' is not in the structure "
                                 f"(has: {' '.join(available)}){hint}")
            if c in seen:
                raise SplitError(f"chain '{c}' is listed in more than one part")
            seen[c] = True
    if len(parts) < 2:
        raise SplitError("need at least two parts (colours) to split; got "
                         f"{parts or 'none'}")
    return parts


SELECTION_SYNTAXES = ("chimerax", "chimera")
OVERLAP_RULES = ("first", "error")
REST_WORD = "rest"
_PART_NAME = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_+-]*)\s*=\s*(.+?)\s*$", re.S)
_NAME_LIKE = re.compile(r"^([\w\s+-]*?)\s*=")        # text before '=' with no selection symbols


def selection_label(spec):
    """A file-name label for an unnamed selection, from its words: /A &
    backbone -> A_backbone, /A & ~backbone -> A_not_backbone."""
    words = [{"~": "not", "|": "or"}.get(w, w) for w in re.findall(r"~|\||[A-Za-z0-9]+", spec)]
    label = ""
    for w in words:
        if len(label) + len(w) + bool(label) > 24:
            break
        label += ("_" if label else "") + w
    return label or (words[0][:24] if words else "sel")


def selection_line_label(text):
    """The label a --part value gets: its name, rest, or selection_label()."""
    m = _PART_NAME.match(text)
    if m:
        return safe_tag(m.group(1))
    return REST_WORD if text.strip().lower() == REST_WORD else selection_label(text)


def parse_selection_parts(values, syntax="chimerax"):
    """--part values -> [dict(label, spec, kind, syntax, name)], in peeling order.

    Each value is one part: an atom specification in ChimeraX's or Chimera's
    convention, optionally named as NAME=SPEC (the name goes into the file
    name), or the word rest, for every atom no other part takes.  An
    unnamed selection is labelled from its words (selection_label)."""
    syntax = str(syntax or "chimerax").strip().lower()
    if syntax not in SELECTION_SYNTAXES:
        raise SplitError(f"unknown selection syntax {syntax!r}: use chimerax or chimera")
    parts = []
    for k, raw in enumerate(values or [], 1):
        text = str(raw).strip()
        name = None
        m = _PART_NAME.match(text)
        if m:
            name, text = m.group(1), m.group(2).strip()
        else:
            bad = _NAME_LIKE.match(text)
            if bad and bad.group(1).strip():
                word = bad.group(1).strip()
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*", word):
                    raise SplitError(f"part {k} ({raw!r}) has no selection after its name")
                raise SplitError(f"part {k} ({raw!r}): the name {word!r} before '=' must be one "
                                 f"word that starts with a letter, using letters, digits and _ + - "
                                 f"(e.g. bbA=/A & backbone)")
        if not text:
            raise SplitError(f"part {k} ({raw!r}) has no selection")
        if ";" in text or "\n" in text or "\r" in text:
            raise SplitError(f"part {k} ({raw!r}): a selection may not contain ';' or a line break "
                             f"-- give each part as its own --part")
        kind = "rest" if text.lower() == REST_WORD else "spec"
        label = selection_line_label(str(raw).strip())
        parts.append(dict(label=label, spec=REST_WORD if kind == "rest" else text, kind=kind,
                          syntax=syntax, name=name))
    if sum(p["kind"] == "rest" for p in parts) > 1:
        raise SplitError("rest may be given only once: it already takes every atom no other part takes")
    if len(parts) < 2:
        raise SplitError("need at least two parts (colours) to split; got "
                         f"{len(parts)} --part value(s)")
    return parts


_CHIMERA_CHAIN = re.compile(r":[^\s@&|~()]*\.[A-Za-z0-9]")                  # :.A  :12.A
_CHIMERAX_CHAIN = re.compile(r"(^|[\s&|~(])/[A-Za-z0-9]|#[\d.]+/[A-Za-z0-9]")   # /A  #1/A
_CHIMERAX_ONLY_WORDS = re.compile(r"\b(backbone|mainchain|sidechain|sideonly|side|"
                                  r"nucleic(?!\s+acid))\b", re.I)


def convention_hint(spec, syntax):
    """For a selection that fails: a pointer to the other convention when it
    looks written in that one, else ""."""
    if syntax == "chimerax" and _CHIMERA_CHAIN.search(spec):
        return ("; :.A and :12.A are Chimera's convention (ChimeraX writes /A and /A:12) -- or "
                "choose the Chimera convention")
    if syntax == "chimera":
        if _CHIMERAX_CHAIN.search(spec):
            return ("; /A is ChimeraX's convention (Chimera writes :.A) -- or choose the ChimeraX "
                    "convention")
        m = _CHIMERAX_ONLY_WORDS.search(spec)
        if m:
            return (f"; {m.group(1)} is a ChimeraX keyword Chimera does not have -- list the atom "
                    f"names instead, e.g. :.A{CHIMERA_DNA_BACKBONE} for a DNA backbone and "
                    f":.A & ~@P,OP1,... for its bases, or choose the ChimeraX convention")
    return ""


def selection_part_arg(p):
    """One part as the --part value that rebuilds it."""
    return (f"{p['name']}={p['spec']}" if p.get("name") else p["spec"])


# The atom names ChimeraX's backbone keyword covers (ChimeraX 1.x, hydrogens
# and older or other programs' names included), for writing it in Chimera's
# convention, which has no such keyword and whose * does not match a primed
# name.  H1, H2 and H3 are a protein's N-terminal hydrogens but a nucleotide's
# base hydrogens, so they are listed only for a chain with no nucleotide.
NA_BACKBONE_NAMES = ("P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "HP", "O5'", "C5'", "C4'",
                     "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "H5'", "H5''", "H4'", "H3'",
                     "H2'", "H2''", "HO2'", "H1'", "HO3'", "HO5'", "H5T", "H3T")
AA_BACKBONE_NAMES = ("N", "CA", "C", "O", "OXT", "OT1", "OT2", "H", "HN", "HA", "HA1", "HA2",
                     "HA3", "HT1", "HT2", "HT3")
AA_TERMINAL_H = ("H1", "H2", "H3")
CHIMERA_DNA_BACKBONE = "@P,OP1,OP2,O5',C5',C4',O4',C3',O3',C2',C1'"   # its heavy atoms only
_NUCLEOTIDE = re.compile(r"^(D?[ACGTUI]|R[ACGU]|ADE|CYT|GUA|THY|URA)[35N]?$")
_AMINO_ACIDS = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
                "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE", "SEC",
                "PYL", "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "CYX", "CYM", "ASH", "GLH", "LYN"}


def backbone_parts(chains, syntax="chimerax"):
    """--part values for "each chain's backbone its own colour, then the
    rest": one bb<chain> line per chain with an ID and a nucleotide or
    amino-acid residue, in file order, then rest.  chains is
    read_structure()'s list; both conventions select the same atoms."""
    lines = []
    for c in chains:
        cid = str(c["id"]).strip()
        names = set(c.get("resnames") or ())
        na = any(_NUCLEOTIDE.match(n) for n in names)
        aa = bool(names & _AMINO_ACIDS)
        if not cid or not (na or aa):
            continue
        if syntax == "chimera":
            atoms = (NA_BACKBONE_NAMES if na else ()) + \
                    (AA_BACKBONE_NAMES + (() if na else AA_TERMINAL_H) if aa else ())
            spec = f":.{cid}@" + ",".join(atoms)
        else:
            spec = f"/{cid} & backbone"
        lines.append(f"bb{re.sub(r'[^A-Za-z0-9_+-]', '_', cid)} = {spec}")
    return lines + [REST_WORD] if lines else []


def part_label(chains):
    return ("chain" if len(chains) == 1 else "chains") + "+".join(chains)


def safe_tag(s):
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", s).strip("_") or "model"


def structure_stem(structure):
    name = Path(structure).name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    return Path(name).stem


def default_tag(structure, resolution):
    """The naming convention: <structure file stem>_molmap<resolution>_split,
    used for the output folder AND as the prefix of every file in it."""
    return safe_tag(f"{structure_stem(structure)}_molmap{float(resolution):g}_split")


# ================================================================== ChimeraX
def _exe_ok(p):
    return p and Path(p).is_file() and os.access(p, os.X_OK)


def _normalise_exe(p):
    p = str(Path(p).expanduser())
    if p.rstrip("/").endswith(".app"):                 # a macOS app bundle
        p = str(Path(p) / "Contents" / "MacOS" / "ChimeraX")
    return p


def find_chimerax(user=None):
    """An explicitly given path (or $CHIMERAX) must work; only when neither is
    given is ChimeraX searched for."""
    for given, what in ((user, "--chimerax"), (os.environ.get("CHIMERAX"), "$CHIMERAX")):
        if given:
            p = _normalise_exe(given)
            if not _exe_ok(p):
                raise SplitError(f"ChimeraX not found at {given} ({what}); give the executable, "
                                 f"e.g. /Applications/ChimeraX.app/Contents/MacOS/ChimeraX")
            return p
    cands = ["/Applications/ChimeraX.app/Contents/MacOS/ChimeraX"]
    cands += sorted(glob.glob("/Applications/ChimeraX*.app/Contents/MacOS/ChimeraX"), reverse=True)
    cands += sorted(glob.glob(os.path.expanduser(
        "~/Applications/ChimeraX*.app/Contents/MacOS/ChimeraX")), reverse=True)
    cands += [shutil.which("chimerax"), shutil.which("ChimeraX"),
              "/usr/bin/chimerax", "/usr/local/bin/chimerax"]
    cands += sorted(glob.glob(r"C:\Program Files\ChimeraX*\bin\ChimeraX-console.exe"), reverse=True)
    for c in cands:
        if _exe_ok(c):
            return str(c)
    raise SplitError("ChimeraX not found -- install it or pass --chimerax PATH "
                     "(or set the CHIMERAX environment variable)")


def _chimera_exe(p):
    p = str(Path(p).expanduser())
    if p.rstrip("/").endswith(".app"):                 # a macOS app bundle
        p = str(Path(p) / "Contents" / "MacOS" / "chimera")
    return p


def _is_chimerax(p):
    # macOS paths ignore case, so ChimeraX.app/Contents/MacOS/chimera exists
    # too; ChimeraX must never stand in for Chimera
    return "chimerax" in str(p).lower()


def find_chimera(user=None):
    """UCSF Chimera, which reads selections written in Chimera's own
    atom-specification convention.  An explicitly given path (or $CHIMERA)
    must work; only when neither is given is Chimera searched for."""
    for given, what in ((user, "--chimera"), (os.environ.get("CHIMERA"), "$CHIMERA")):
        if given:
            p = _chimera_exe(given)
            if _is_chimerax(p):
                raise SplitError(f"{given} ({what}) is ChimeraX: selections in Chimera's convention "
                                 f"need UCSF Chimera 1.x, e.g. /Applications/Chimera.app/Contents/MacOS/"
                                 f"chimera -- or use --selection-syntax chimerax")
            if not _exe_ok(p):
                raise SplitError(f"UCSF Chimera not found at {given} ({what}); give the executable, "
                                 f"e.g. /Applications/Chimera.app/Contents/MacOS/chimera")
            return p
    cands = ["/Applications/Chimera.app/Contents/MacOS/chimera"]
    cands += sorted(glob.glob("/Applications/Chimera*.app/Contents/MacOS/chimera"), reverse=True)
    cands += sorted(glob.glob(os.path.expanduser(
        "~/Applications/Chimera*.app/Contents/MacOS/chimera")), reverse=True)
    cands += [shutil.which("chimera"), "/usr/local/bin/chimera"]
    cands += sorted(glob.glob("/opt/UCSF/Chimera*/bin/chimera"), reverse=True)
    cands += sorted(glob.glob(r"C:\Program Files\Chimera*\bin\chimera.exe"), reverse=True)
    for c in cands:
        if c and _exe_ok(c) and not _is_chimerax(c):
            return str(c)
    raise SplitError("UCSF Chimera not found -- selections in Chimera's convention are read by "
                     "Chimera itself: install it (https://www.cgl.ucsf.edu/chimera/download.html), "
                     "pass --chimera PATH or set the CHIMERA environment variable, or write the "
                     "selections in ChimeraX's convention (--selection-syntax chimerax)")


# The ChimeraX side: maps, fields, marching cubes.  Runs INSIDE ChimeraX's
# python; parameters come from a JSON file whose path replaces @@PARAMS@@.
CHIMERAX_JOB = r'''
# Generated by multicolor_split.py @@VERSION@@ -- a ChimeraX Python job.
#   ChimeraX --nogui --exit --script <this file>
# Builds the whole map T and the per-part maps on one grid, forms the
# ownership fields (masked to the inside of the whole at each level), and
# exports every requested contour as STL at voxel step 1, de-dusted.
import json, math, os, traceback, zlib
import numpy as np
from chimerax.core.commands import run
from chimerax.map import Volume, volume_from_grid_data
from chimerax.map_data import ArrayGridData
from chimerax.atomic import AtomicStructure, selected_atoms
from chimerax.surface import connected_pieces

PARAMS = @@PARAMS@@


class UserError(Exception):
    """A problem with the input: reported without a traceback."""


def say(msg):
    print("[chimerax] " + msg, flush=True)


def open_structure(P, man):
    run(session, "close", log=False)
    run(session, 'open "%s"' % P["pdb"], log=False)
    structs = [m for m in session.models if isinstance(m, AtomicStructure)]
    if not structs:
        raise UserError("no atomic structure could be read from " + P["pdb"])
    s0 = structs[0]
    base = s0.atomspec
    man["structure_spec"] = base
    man["n_structures"] = len(structs)
    if len(structs) > 1:
        say("%d structures/models opened -- using the first, %s" % (len(structs), base))
    extra = ""
    if P["exclude_solvent"]:
        extra += " & ~solvent"
    if P["exclude_hydrogens"]:
        extra += " & ~H"
    return s0, base, extra


def atom_keys(atoms):
    """chain:residue[insertion]@name for every atom, the names Chimera's
    selections come back as."""
    r = atoms.residues
    return ["%s:%d%s@%s" % (c.strip(), n, ic.strip(), a)
            for c, n, ic, a in zip(r.chain_ids, r.numbers, r.insertion_codes, atoms.names)]


def fingerprint(keys, idx):
    import hashlib
    h = hashlib.sha1()
    for i in idx:
        h.update(keys[i].encode("utf-8") + b"\n")
    return h.hexdigest()


def select_job(P, man):
    """Selection mode: turn each part's atom specification into the atoms it
    takes, once, so every later job maps exactly the same atoms.  An atom two
    parts select goes to the earlier part; rest takes every remaining atom."""
    s0, base, extra = open_structure(P, man)
    atoms = s0.atoms
    keys = atom_keys(atoms)
    run(session, "select clear", log=False)
    run(session, "select %s%s" % (base, extra), log=False)
    considered = np.array(atoms.selected, dtype=bool)
    sels = P["selections"]
    masks, raws, not_found = [], [], []
    for k, p in enumerate(sels, 1):
        if p["kind"] == "rest":
            masks.append(None)
            raws.append(0)
            not_found.append(0)
            continue
        if p["syntax"] == "chimerax":
            run(session, "select clear", log=False)
            try:
                run(session, "select (%s) & %s" % (p["spec"], base), log=False)
            except Exception as e:
                text = str(e).strip()
                raise UserError("P%d (%s): ChimeraX cannot read the selection %r: %s%s" % (
                    k, p["label"], p["spec"], text.splitlines()[0] if text else type(e).__name__,
                    p.get("hint", "")))
            raw = np.array(atoms.selected, dtype=bool)
            not_found.append(0)
        else:                                   # Chimera named its atoms; take those
            want = set(p["keys"])
            raw = np.array([key in want for key in keys], dtype=bool)
            not_found.append(len(want - set(keys)))
        raws.append(int(raw.sum()))
        masks.append(raw & considered)
    run(session, "select clear", log=False)
    counts = {}
    for i in np.nonzero(considered)[0]:
        counts[keys[i]] = counts.get(keys[i], 0) + 1
    twice = sorted(key for key, n in counts.items() if n > 1)
    owner = np.full(len(atoms), -1, dtype=np.int64)
    shared, lost = [], [dict() for _ in sels]
    for k, m in enumerate(masks):
        if m is None:
            continue
        for j in range(k):
            if masks[j] is not None:
                both = m & masks[j]
                if both.any():
                    shared.append(dict(earlier=j, later=k, count=int(both.sum()),
                                       examples=[keys[i] for i in np.nonzero(both)[0][:5]]))
        taken = m & (owner >= 0)
        for j, n in zip(*np.unique(owner[taken], return_counts=True)):
            lost[k][str(int(j))] = int(n)
        owner[m & (owner < 0)] = k
    if shared and P.get("overlap") == "error":
        raise UserError("the part selections share atoms: " + "; ".join(
            "P%d and P%d share %d (%s%s)" % (s["earlier"] + 1, s["later"] + 1, s["count"],
                                            ", ".join(s["examples"]), ", ..." if s["count"] > 5 else "")
            for s in shared) + " -- write them so no atom is in two parts, or leave out "
                               "--overlap error to let the earlier part keep them")
    for k, m in enumerate(masks):
        if m is None:                           # rest: what no other part took
            owner[considered & (owner < 0)] = k
    out = []
    for k, p in enumerate(sels):
        idx = np.nonzero(owner == k)[0]
        if not len(idx):
            if masks[k] is not None and masks[k].any():
                why = "every atom it selects belongs to an earlier part"
            elif p["kind"] == "rest":
                why = "the other parts take every atom"
            elif raws[k]:
                why = ("the %d atom(s) it selects are all solvent or hydrogens, which are left out"
                       % raws[k])
            elif not_found[k]:
                why = ("Chimera selected %d atom(s), but none of them is in the structure as ChimeraX "
                       "reads it (e.g. %s)" % (len(p["keys"]), ", ".join(p["keys"][:3])))
            else:
                chains = sorted({str(c).strip() for c in s0.residues.chain_ids} - {""})
                why = "it selects no atoms (the structure%s has chain(s) %s)%s" % (
                    ", %s," % base if p["syntax"] == "chimerax" else "",
                    " ".join(chains) or "with blank IDs only", p.get("hint", ""))
            raise UserError("P%d (%s) has no atoms: %s" % (k + 1, p["label"], why))
        out.append(dict(selected=int(masks[k].sum()) if masks[k] is not None else int(len(idx)),
                        n_atoms=int(len(idx)), lost=lost[k], not_found=int(not_found[k]),
                        indices=idx.tolist(), fingerprint=fingerprint(keys, idx)))
    left = np.nonzero(considered & (owner < 0))[0]
    part_idx = np.nonzero(owner >= 0)[0]
    elements = atoms.element_names
    bonds = None
    if P.get("bonds"):                      # --sticks: the bonds from a blob part to the last part
        last = len(sels) - 1
        a1, a2 = s0.bonds.atoms
        i1, i2 = atoms.indices(a1), atoms.indices(a2)
        ok = (i1 >= 0) & (i2 >= 0)
        i1, i2 = i1[ok], i2[ok]
        hyd = np.array([str(e) in ("H", "D") for e in elements], dtype=bool)
        ok = ~hyd[i1] & ~hyd[i2]            # never along a bond to a hydrogen, kept or not
        i1, i2 = i1[ok], i2[ok]
        o1, o2 = owner[i1], owner[i2]       # solvent left out is in no part (-1)
        fwd = (o1 >= 0) & (o1 < last) & (o2 == last)
        rev = (o2 >= 0) & (o2 < last) & (o1 == last)
        bi = np.concatenate([i1[fwd], i2[rev]])
        ri = np.concatenate([i2[fwd], i1[rev]])
        order = np.lexsort((ri, bi))
        bi, ri = bi[order], ri[order]
        xyz = np.asarray(atoms.coords, dtype=float)
        # each blob atom's group: the atoms of its part joined to it by bonds (one
        # phosphate group, one base, ...), so a stick may part two groups whose
        # blobs only merged in the map without ever cutting one group apart
        root = np.arange(len(atoms))

        def find(i):
            while root[i] != i:
                root[i] = root[root[i]]
                i = root[i]
            return i
        for x, y in zip(i1[(o1 == o2) & (o1 >= 0) & (o1 < last)], i2[(o1 == o2) & (o1 >= 0) & (o1 < last)]):
            rx, ry = find(x), find(y)
            if rx != ry:
                root[max(rx, ry)] = min(rx, ry)
        gi = np.nonzero((owner >= 0) & (owner < last) & ~hyd)[0]
        _, group = np.unique([find(i) for i in gi], return_inverse=True)
        bonds = dict(part=owner[bi].tolist(), blob_atom=[keys[i] for i in bi],
                     rest_atom=[keys[i] for i in ri], blob_xyz=xyz[bi].round(4).tolist(),
                     rest_xyz=xyz[ri].round(4).tolist(),
                     between_blobs=int(((o1 >= 0) & (o1 < last) & (o2 >= 0) & (o2 < last)
                                        & (o1 != o2)).sum()),
                     groups=dict(part=owner[gi].tolist(), group=np.asarray(group).ravel().tolist(),
                                 xyz=xyz[gi].round(4).tolist()))
    man["selection"] = dict(
        n_considered=int(considered.sum()), unassigned=int(len(left)),
        unassigned_examples=[keys[i] for i in left[:5]], shared=shared, parts=out,
        names_twice=len(twice), names_twice_examples=twice[:5],
        atoms=dict(part=owner[part_idx].tolist(),
                   coords=np.asarray(atoms.coords, dtype=float)[part_idx].round(4).tolist(),
                   is_h=[str(elements[i]) in ("H", "D") for i in part_idx],
                   chain=[keys[i].split(":", 1)[0] for i in part_idx]))
    if bonds is not None:
        man["selection"]["bonds"] = bonds
    if P.get("rest_by_chain"):              # --rest-by-chain: the last part's chains, in file order, each
        last = len(sels) - 1                # with every atom it has in the print, in whichever part
        cids = np.array([str(c).strip() for c in atoms.residues.chain_ids])
        in_last = cids[owner == last]
        chains = list(dict.fromkeys(in_last.tolist()))
        groups = []
        for c in chains:
            idx = np.nonzero((owner >= 0) & (cids == c))[0]
            groups.append(dict(chain=c, n_last=int((in_last == c).sum()), indices=idx.tolist(),
                               fingerprint=fingerprint(keys, idx)))
        man["selection"]["last_chains"] = dict(
            groups=groups, others=np.nonzero((owner >= 0) & ~np.isin(cids, chains))[0].tolist())
    say("parts selected: " + ", ".join("P%d %d atoms" % (k + 1, o["n_atoms"])
                                       for k, o in enumerate(out)))


def job(P, man):
    s0, base, extra = open_structure(P, man)

    def select(chains):
        run(session, "select %s/%s%s" % (base, ",".join(chains), extra), log=False)
        return len(selected_atoms(session))

    def molmap_sel(opts):
        v = run(session, "molmap sel %.10g %s replace false" % (P["resolution"], opts), log=False)
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        if not isinstance(v, Volume):
            v = [m for m in session.models if isinstance(m, Volume)][-1]
        return v

    parts = P["parts"]
    part_atoms = P.get("part_atoms")            # selection mode: each part's atoms, by index
    others = list(P.get("others") or [])        # in the whole's map but in none of these parts (the chains
    #                                             the last part does not have, --rest-by-chain)
    if part_atoms is not None:
        atoms = s0.atoms
        keys = atom_keys(atoms)
        for k, (idx, fp) in enumerate(zip(part_atoms, P["part_fingerprints"]), 1):
            if max(idx) >= len(atoms) or fingerprint(keys, idx) != fp:
                raise UserError("P%d: the structure's atoms no longer match the ones selected for "
                                "it -- was the file changed during the run?" % k)

        def select_part(k):
            run(session, "select clear", log=False)
            atoms[np.asarray(part_atoms[k], dtype=np.int64)].selected = True
            return len(part_atoms[k])

        run(session, "select clear", log=False)
        union = sorted({i for idx in part_atoms for i in idx} | set(others))
        atoms[np.asarray(union, dtype=np.int64)].selected = True
        n_all = len(union)
    else:
        allch = [c for p in parts for c in p] + others
        n_all = select(allch)
    if n_all == 0:
        raise UserError("the selected chains contain no atoms")
    T = molmap_sel("gridSpacing %.10g" % P["grid"])
    Ta = np.array(T.full_matrix(), dtype=np.float32, copy=True)
    man["n_atoms_all"] = n_all
    man["grid"] = dict(size=[int(x) for x in T.data.size],
                       origin=[float(x) for x in T.data.origin],
                       step=[float(x) for x in T.data.step])
    man["T_max"] = float(Ta.max())
    man["whole_crc"] = "%08x" % (zlib.crc32(Ta.tobytes()) & 0xffffffff)
    say("whole map: %d atoms, grid %s at %.3g A" % (n_all, "x".join(map(str, T.data.size)), P["grid"]))

    M, natoms = [], []
    for k, chains in enumerate(parts):
        n = select_part(k) if part_atoms is not None else select(chains)
        if n == 0:
            raise UserError("part %s selects no atoms%s" % (
                "+".join(chains), " (after excluding solvent / hydrogens)" if extra else ""))
        v = molmap_sel("onGrid #%s" % T.id_string)
        M.append(np.array(v.full_matrix(), dtype=np.float32, copy=True))
        natoms.append(n)
        run(session, "close #%s" % v.id_string, log=False)
    run(session, "select clear", log=False)
    man["n_atoms_parts"] = natoms
    man["additivity_max_abs"] = float(np.abs(np.sum(M, axis=0, dtype=np.float32) - Ta).max())

    auto = None
    try:
        if T.surfaces:
            auto = float(T.surfaces[0].level)
    except Exception:
        auto = None
    if auto is None:     # fallback: the level enclosing 95 % of the map mass (molmap's rule)
        s = np.sort(Ta.ravel())[::-1]
        cs = np.cumsum(s, dtype=np.float64)
        auto = float(s[min(np.searchsorted(cs, 0.95 * cs[-1]), len(s) - 1)])
    man["auto_level"] = auto
    guess = P["level_guess"] if P["level_guess"] is not None else round(auto, 3)
    man["guess"] = guess
    if P["levels"]:
        levels = [float(x) for x in P["levels"]]
    elif P.get("guess_only"):
        levels = [guess]
    else:
        n = int(math.floor(P["span"] / P["step"] + 1e-9))
        levels = [round(guess + i * P["step"], 6) for i in range(-n, n + 1)]
    levels = sorted(set(L for L in levels if L > 0))
    man["levels"] = levels
    if not levels:
        raise UserError("no positive contour level to try (guess %.4g, span %.4g)" % (guess, P["span"]))
    say("auto level %.5f, guess %.4f, %d candidate level(s)" % (auto, guess, len(levels)))

    owner = np.argmax(np.stack(M), axis=0)
    man["voxel_counts"] = {"%.6f" % L: np.bincount(owner[Ta >= L], minlength=len(M)).tolist()
                           for L in levels}
    del owner

    out = P["out_dir"]
    os.makedirs(out, exist_ok=True)
    grid = T.data
    origin = np.asarray(grid.origin, dtype=np.float64)
    steps_seen, protected = set(), []

    def vq(xyz):
        """Vertex positions quantised to 0.001 A -- to recognise shared vertices."""
        return np.round((np.asarray(xyz, dtype=np.float64) - origin) * 1000.0).astype(np.int64)

    def piece_volume(verts, tris):
        t = np.asarray(verts, dtype=np.float64)[tris]
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)

    def export(v, level, path, label, anchors_out=None, keep_rows=None, keep_outer=False, save=True):
        # step 1 = every voxel.  Headless ChimeraX keeps full maps at step 1,
        # but force it AND verify it before anything is written.
        run(session, "volume #%s level %.10g style surface step 1 region all" % (v.id_string, level), log=False)
        st = tuple(int(x) for x in v.region[2])
        if st != (1, 1, 1):
            raise RuntimeError("volume #%s is at step %s, not 1 -- refusing to export" % (v.id_string, st))
        steps_seen.add(st)
        # Build the contour NOW: with log=False no 'command finished' trigger
        # fires, so the surface would otherwise only be computed inside `save`
        # -- after `surface dust`, which would then see no triangles.
        v.update_drawings()
        s = v.surfaces[0] if v.surfaces else None
        if s is None or s.vertices is None or abs(float(s.level) - level) > 1e-6 * max(1.0, abs(level)):
            raise RuntimeError("surface of #%s was not built at level %.10g" % (v.id_string, level))
        run(session, "surface dust #%s size %.10g" % (v.id_string, P["dust"]), log=False)
        tris = s.triangles
        m = s.triangle_mask
        pieces = connected_pieces(tris) if len(tris) and (m is not None or anchors_out is not None) else []
        if pieces:
            verts = s.vertices
            vols = [piece_volume(verts, tris[ti]) for vi, ti in pieces]
            big = max(range(len(pieces)), key=lambda i: len(pieces[i][1]))
            if m is not None:
                m = np.array(m, dtype=bool, copy=True)
                hit = None
                if keep_rows is not None and len(keep_rows):
                    rows = np.vstack([keep_rows, vq(verts)])
                    _, inv = np.unique(rows, axis=0, return_inverse=True)
                    inv = inv.reshape(-1)
                    hit = np.isin(inv[len(keep_rows):], inv[:len(keep_rows)])
                changed = False
                for i, (vi, ti) in enumerate(pieces):
                    # dust may FILL small cavities (negative volume) everywhere, but
                    # never removes: any piece of a part field (a part's chain-break
                    # tail, a small part), the whole's largest piece, or a piece of
                    # the whole that carries a part's main piece
                    if m[ti].all() or vols[i] <= 0:
                        continue
                    why = "field" if keep_outer else ("largest" if i == big else
                          ("part piece" if hit is not None and hit[vi].any() else None))
                    if why:
                        m[ti] = True
                        changed = True
                        if why != "field":
                            protected.append("%s(%s)@%.6f" % (label, why, level))
                if changed:
                    s.triangle_mask = m
            if anchors_out is not None:
                vi = pieces[big][0]
                sel = vi[np.linspace(0, len(vi) - 1, num=min(512, len(vi))).astype(np.int64)]
                anchors_out.append(vq(verts[sel]))
        if save:
            run(session, 'save "%s" models #%s' % (path, v.id_string), log=False)

    files = {"ref": {}, "fields": {}}
    anchors = {L: [] for L in levels}
    N = len(M)
    if P.get("blobs"):
        # blob parts: part i (all but the last) is its OWN molmap at the level.
        # Where the other atoms' density M_o covers the blob with a skin of the
        # remainder thinner than blob_skin (estimated as M_o / |grad T|) and the
        # blob's own density exceeds the other atoms' together (M_i > M_o), the
        # field is T itself, so the blob
        # reaches the surface there instead of lying a hair beneath it.
        skin = float(P.get("blob_skin") or 0.0)
        if skin > 0:
            gz, gy, gx = np.gradient(Ta, *[float(s) for s in grid.step[::-1]])   # z, y, x order
            reach = (np.float32(skin) * np.sqrt(gz * gz + gy * gy + gx * gx)).astype(np.float32)
            del gz, gy, gx
        files["fields"]["blob"] = {}
        for i in range(N - 1):
            label = "B%d" % (i + 1)
            other = Ta - M[i]
            F = M[i] if skin <= 0 else \
                np.where((other < reach) & (M[i] > other), Ta, M[i]).astype(np.float32)
            del other
            for L in levels:
                g = ArrayGridData(F, origin=grid.origin, step=grid.step,
                                  name="blob_%s_L%.6f" % (label, L))
                v = volume_from_grid_data(g, session, style="surface", show_dialog=False)
                v.position = T.position
                p = "%s/%s_L%.6f.stl" % (out, label, L)
                export(v, L, p, label, anchors_out=anchors[L], keep_outer=True)
                files["fields"]["blob"].setdefault("%.6f" % L, {})[label] = p
                run(session, "close #%s" % v.id_string, log=False)
            del F
        # Dust spares a piece of the whole only through anchor vertices it
        # shares with a part's field.  A blob field shares the whole's
        # vertices only where the skin rule made it T, and the last part has
        # no field at all, so these get an anchor-only contour of a field that
        # is T wherever the part's density beats every other part's -- what
        # the S_i field of the ownership mode is there.
        for i in [N - 1] + (list(range(N - 1)) if skin <= 0 else []):
            rival = np.maximum.reduce([M[j] for j in range(N) if j != i])
            mine = M[i] >= rival
            del rival
            for L in levels:
                A = np.where(Ta >= np.float32(L), np.where(mine, Ta, np.float32(0)), Ta)
                g = ArrayGridData(A.astype(np.float32), origin=grid.origin, step=grid.step,
                                  name="anchor_P%d_L%.6f" % (i + 1, L))
                v = volume_from_grid_data(g, session, style="surface", show_dialog=False)
                v.position = T.position
                export(v, L, None, "P%d" % (i + 1), anchors_out=anchors[L], keep_outer=True,
                       save=False)
                run(session, "close #%s" % v.id_string, log=False)
                del A
            del mine
        say("blob parts: %d field(s) x %d level(s) exported" % (N - 1, len(levels)))
    # (label, own part, rivals): S_i = part i against all others (the part's
    # own field-built solid), H_k = part k against LATER parts (peeling, k>=2)
    specs = [("S%d" % (i + 1), i, [j for j in range(N) if j != i]) for i in range(N)]
    specs += [("H%d" % (k + 1), k, list(range(k + 1, N))) for k in range(1, N - 1)]
    if P.get("peel_only"):                      # --rest-by-chain: only the fields the peeling uses
        specs = [x for x in specs if x[0] == "S1" or x[0][0] == "H"]
    for K in ([] if P.get("blobs") else P["ks"]):
        kk = "%.12g" % K
        files["fields"][kk] = {}
        for label, own, rivals in specs:
            R = M[rivals[0]] if len(rivals) == 1 else np.maximum.reduce([M[j] for j in rivals])
            F = (Ta - np.float32(K) * np.maximum(R - M[own], np.float32(0))).astype(np.float32)
            del R
            for L in levels:
                # the penalty acts only INSIDE the whole; outside, the field is
                # T itself, so the part's skin coincides with the whole's
                Fm = np.where(Ta >= np.float32(L), F, Ta).astype(np.float32)
                g = ArrayGridData(Fm, origin=grid.origin, step=grid.step,
                                  name="field_%s_K%s_L%.6f" % (label, kk, L))
                v = volume_from_grid_data(g, session, style="surface", show_dialog=False)
                v.position = T.position
                p = "%s/%s_K%s_L%.6f.stl" % (out, label, kk, L)
                export(v, L, p, label, anchors_out=anchors[L] if label.startswith("S") else None,
                       keep_outer=True)
                files["fields"][kk].setdefault("%.6f" % L, {})[label] = p
                run(session, "close #%s" % v.id_string, log=False)
                del Fm
            del F
        say("K=%s: %d field(s) x %d level(s) exported" % (kk, len(specs), len(levels)))
    # the whole LAST, so dust can spare every piece that carries a part's main piece
    if P["export_ref"]:
        for L in levels:
            p = "%s/ref_L%.6f.stl" % (out, L)
            keep = np.vstack(anchors[L]) if anchors[L] else None
            export(T, L, p, "whole", keep_rows=keep)
            files["ref"]["%.6f" % L] = p
    man["files"] = files
    man["export_steps"] = sorted(list(x) for x in steps_seen)
    man["dust_protected"] = protected


man = {"ok": False}
P = None
try:
    P = json.load(open(PARAMS))
    try:
        from chimerax.core import version as _v
        man["chimerax_version"] = str(_v)
    except Exception:
        pass
    if P.get("mode") == "select":
        select_job(P, man)
    else:
        job(P, man)
    man["ok"] = True
except UserError as e:
    man["error"] = str(e)
    man["user_error"] = True
    say("ERROR " + str(e))
except Exception as e:
    man["error"] = "%s: %s" % (type(e).__name__, e)
    man["traceback"] = traceback.format_exc()
    say("ERROR " + man["error"])
with open(P["manifest"] if P else PARAMS + ".manifest.json", "w") as fh:
    json.dump(man, fh)
'''


def run_chimerax(exe, params, work, phase):
    """Write params + job into the (space-free) work dir, run ChimeraX headless."""
    scan_dir = work / f"scan_{phase}"
    scan_dir.mkdir(parents=True, exist_ok=True)
    params = dict(params, out_dir=str(scan_dir),
                  manifest=str(work / f"manifest_{phase}.json"))
    pfile = work / f"params_{phase}.json"
    pfile.write_text(json.dumps(params, indent=1))
    jfile = work / f"chimerax_job_{phase}.py"
    jfile.write_text(CHIMERAX_JOB.replace("@@PARAMS@@", repr(str(pfile)))
                     .replace("@@VERSION@@", __version__))
    t0 = time.time()
    try:
        proc = subprocess.Popen([exe, "--nogui", "--exit", "--script", jfile.name],
                                cwd=str(work), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
    except OSError as e:
        raise SplitError(f"cannot start ChimeraX ({exe}): {e}")
    lines = []
    try:
        for line in proc.stdout:
            lines.append(line)
            if line.startswith("[chimerax]"):
                log("   " + line.rstrip())
        proc.wait()
    finally:
        if proc.poll() is None:                 # interrupted: do not leave ChimeraX running
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        (work / f"chimerax_{phase}.log").write_text("".join(lines))
    mpath = Path(params["manifest"])
    if not mpath.exists():
        mpath = Path(str(pfile) + ".manifest.json")
    if not mpath.exists():
        tail = "".join(lines[-25:])
        raise SplitError(f"ChimeraX exited ({proc.returncode}) without a result:\n{tail}")
    man = json.loads(mpath.read_text())
    if not man.get("ok"):
        if man.get("user_error"):
            raise SplitError(man.get("error", "?"))
        raise SplitError("ChimeraX job failed: " + man.get("error", "?") + "\n" +
                         man.get("traceback", "") + f"(full log: work/chimerax_{phase}.log)")
    log(f"   ChimeraX {phase} job done in {time.time() - t0:.0f} s")
    return man


# The Chimera side, for selections in Chimera's convention: UCSF Chimera reads
# the structure and evaluates each part's atom specification itself, so its
# own rules apply, and names the atoms it picks by chain, residue and atom
# name; ChimeraX then takes exactly those atoms.  Chimera runs Python 2.7.
CHIMERA_JOB = r'''
# Generated by multicolor_split.py @@VERSION@@ -- a UCSF Chimera job.
#   chimera --nogui --silent --script "<this file> <params.json>"
import json, re, sys, traceback
out = {"ok": False}
params = None
try:
    params = json.load(open(sys.argv[1]))
    import chimera
    from chimera.specifier import evalSpec
    out["chimera_version"] = str(chimera.version.release)
    models = chimera.openModels.open(params["pdb"])
    if not models:
        out["user_error"] = True
        raise ValueError("Chimera could not read " + params["pdb"])
    models = models[:1]                          # the first model, as the ChimeraX side uses
    keys = []
    for name, spec, hint in zip(params["names"], params["specs"], params["hints"]):
        try:
            atoms = evalSpec(spec, models=models).atoms()
        except Exception as e:                   # (%r would print u'...' in Python 2)
            out["user_error"] = True
            why = re.sub(r"\s*\(, line \d+\)$", "", " ".join(str(e).split()))
            raise ValueError("%s: Chimera cannot read the selection '%s': %s%s" % (
                name, spec, why or type(e).__name__, hint))
        found = set()
        for a in atoms:
            rid = a.residue.id
            found.add("%s:%d%s@%s" % (rid.chainId.strip(), rid.position,
                                      rid.insertionCode.strip(), a.name))
        keys.append(sorted(found))
    out["keys"] = keys
    out["ok"] = True
except Exception as e:
    if out.get("user_error"):
        out["error"] = e.args[0] if e.args else str(e)
    else:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        out["traceback"] = traceback.format_exc()
with open(params["manifest"] if params else sys.argv[1] + ".manifest.json", "w") as fh:
    json.dump(out, fh)
'''


def run_chimera(exe, pdb, specs, work, names=None):
    """Evaluate `specs` in UCSF Chimera; returns its manifest, whose "keys"
    list the atoms each spec picks as chain:residue[insertion]@name.  names
    (default: the specs themselves) say which part an error is about."""
    pfile = work / "params_chimera.json"
    manifest = work / "manifest_chimera.json"
    specs = list(specs)
    pfile.write_text(json.dumps(dict(pdb=str(pdb), specs=specs, manifest=str(manifest),
                                     names=list(names) if names is not None else specs,
                                     hints=[convention_hint(x, "chimera") for x in specs]),
                                indent=1))
    jfile = work / "chimera_job_select.py"
    jfile.write_text(CHIMERA_JOB.replace("@@VERSION@@", __version__))
    t0 = time.time()
    try:                                        # an exception here also stops Chimera
        proc = subprocess.run([exe, "--nogui", "--silent", "--script", f"{jfile.name} {pfile.name}"],
                              cwd=str(work), capture_output=True, text=True, timeout=900)
    except OSError as e:
        raise SplitError(f"cannot start Chimera ({exe}): {e}")
    except subprocess.TimeoutExpired:
        raise SplitError("Chimera did not finish evaluating the selections within 15 minutes")
    (work / "chimera_select.log").write_text((proc.stdout or "") + (proc.stderr or ""))
    if not manifest.exists():
        tail = "".join(((proc.stdout or "") + (proc.stderr or "")).splitlines(True)[-25:])
        raise SplitError(f"Chimera exited ({proc.returncode}) without a result:\n{tail}")
    man = json.loads(manifest.read_text())
    if not man.get("ok"):
        if man.get("user_error"):
            raise SplitError(man.get("error", "?"))
        raise SplitError("Chimera job failed: " + man.get("error", "?") + "\n" +
                         man.get("traceback", "") + "(full log: work/chimera_select.log)")
    log(f"   Chimera selection job done in {time.time() - t0:.0f} s")
    return man


# ================================================================ mesh tools
def _import_mesh_libs():
    try:
        import trimesh            # noqa: F401
        import manifold3d as mf   # noqa: F401
        import scipy              # noqa: F401
    except ImportError as e:
        raise SplitError(f"missing python package ({e.name}); run this with a python3 that has "
                         f"numpy, scipy, trimesh and manifold3d, e.g. /opt/anaconda3/bin/python3 "
                         f"(or `pip install trimesh manifold3d scipy`)")
    globals()["trimesh"] = trimesh
    globals()["mf"] = mf


def weld(V, F):
    """Exact float32 vertex welding -- what a slicer does when it reads an STL
    -- then drop the zero-area triangles that welding collapses (a corner
    repeated), exactly as slicers do.  Returns (V, F, n_dropped)."""
    V32 = np.ascontiguousarray(np.asarray(V, dtype=np.float32))
    if len(V32) == 0:
        return V32.reshape(0, 3), np.zeros((0, 3), np.int64), 0
    uniq, inv = np.unique(V32, axis=0, return_inverse=True)
    G = inv.reshape(-1)[np.asarray(F, dtype=np.int64)]
    keep = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
    n_deg = int((~keep).sum())
    G = G[keep]
    used, remap = np.unique(G, return_inverse=True)
    return uniq[used], remap.reshape(-1, 3).astype(np.int64), n_deg


def unpinch(V, F):
    """Pull apart the vertex copies a boolean result keeps at one point.

    manifold3d represents two sheets of a surface that touch along a line --
    where the complement closes to zero thickness -- with a separate vertex
    for each sheet at the same position, so its mesh is a true 2-manifold.  An
    STL has no vertex identities, only coordinates: a slicer that welds equal
    coordinates, as Bambu Studio and PrusaSlicer do, fuses the copies, each
    such line then has edges shared by four triangles, and the slicer reports
    them as non-manifold edges.  Each copy is moved toward the centroid of its
    own triangles and into its own solid, by a step far below any printer's
    resolution -- 1/1000 of the median edge, and at least 32 float32 steps at
    the mesh's size, so the copies stay apart once written as float32 -- which
    keeps the file a 2-manifold after welding.

    Returns (V, n_moved, step, n_left): n_left copies still share a position
    (0 unless two copies' own triangles point the same way)."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return V, 0, 0.0, 0

    def shared(P):
        _, inv, counts = np.unique(P.astype(np.float32), axis=0, return_inverse=True,
                                   return_counts=True)
        return np.nonzero(counts[inv.reshape(-1)] > 1)[0]

    idx = shared(V)
    if not len(idx):
        return V, 0, 0.0, 0
    tri = V[F]
    ring = np.zeros_like(V)
    np.add.at(ring, F.reshape(-1), np.repeat(tri.mean(axis=1), 3, axis=0))
    normal = np.zeros_like(V)
    np.add.at(normal, F.reshape(-1), np.repeat(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                                               3, axis=0))
    count = np.bincount(F.reshape(-1), minlength=len(V)).astype(np.float64)

    def unit(X):
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return np.divide(X, n, out=np.zeros_like(X), where=n > 0)

    toward = unit(ring[idx] / np.maximum(count[idx], 1.0)[:, None] - V[idx])
    inward = unit(-normal[idx])                 # manifold3d winds its triangles outward
    direction = unit(toward + inward)
    ok = np.linalg.norm(direction, axis=1) > 0
    edges = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2)
    step = max(1e-3 * float(np.median(edges)),
               32.0 * float(np.spacing(np.float32(np.abs(V).max()))))
    out = V.copy()
    out[idx[ok]] += direction[ok] * step
    left = shared(out)
    return out, int(ok.sum()), step, int(len(np.intersect1d(left, idx)))


def read_stl(path):
    m = trimesh.load(str(path), force="mesh", process=False)
    if len(m.faces) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), 0
    return weld(m.vertices, m.faces)


def mesh_stats(V, F, n_deg=0):
    """Topology of a welded mesh: open / pinch (>2 faces) edges, shells split
    into outer pieces and cavities, volume, genus (None when not a 2-manifold)."""
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return dict(faces=0, degenerate=n_deg, open_edges=0, pinch_edges=0, bodies=0, outer=0,
                    cavities=0, volume=0.0, genus=None, clean=False)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    open_e, pinch = int((cnt == 1).sum()), int((cnt > 2).sum())
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    A = coo_matrix((np.ones(len(ue)), (ue[:, 0], ue[:, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    used = np.unique(F)
    tri = np.asarray(V, dtype=np.float64)[F]
    fvol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    flab = lab[F[:, 0]]
    comps = np.unique(flab)
    cvol = np.bincount(flab, weights=fvol, minlength=int(lab.max()) + 1)[comps]
    bodies = int(len(comps))
    euler = len(used) - len(ue) + len(F)
    clean = bool(open_e == 0 and pinch == 0)
    return dict(faces=int(len(F)), degenerate=int(n_deg), open_edges=open_e,
                pinch_edges=pinch, bodies=bodies, outer=int((cvol > 0).sum()),
                cavities=int((cvol < 0).sum()), volume=float(fvol.sum()),
                genus=int(round(bodies - euler / 2)) if clean else None, clean=clean)


def to_manifold(V, F, what):
    # (np.require copies only when needed: manifold3d takes no read-only array,
    # such as the views arrays() returns)
    mesh = mf.Mesh(vert_properties=np.require(V, dtype=np.float32, requirements=["C", "W"]),
                   tri_verts=np.require(F, dtype=np.uint32, requirements=["C", "W"]))
    M = mf.Manifold(mesh)
    if M.status() != mf.Error.NoError:
        raise SplitError(f"{what} is not a valid manifold ({M.status()})")
    return M


def to_manifold_or_none(V, F):
    M = mf.Manifold(mf.Mesh(vert_properties=np.require(V, dtype=np.float32, requirements=["C", "W"]),
                            tri_verts=np.require(F, dtype=np.uint32, requirements=["C", "W"])))
    return M if M.status() == mf.Error.NoError else None


def arrays(M):
    m = M.to_mesh()
    V = np.asarray(m.vert_properties, dtype=np.float32)[:, :3]
    F = np.asarray(m.tri_verts, dtype=np.int64)
    return V, F


def concat_manifolds(bodies):
    """One Manifold from disjoint bodies -- outer shells AND inverted cavity
    shells.  (Manifold.compose drops cavity shells: a hollow part would come
    out filled.)"""
    if len(bodies) == 1:
        return bodies[0]
    Vs, Fs, off = [], [], 0
    for b in bodies:
        V, F = arrays(b)
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    M = mf.Manifold(mf.Mesh(vert_properties=np.ascontiguousarray(np.concatenate(Vs), dtype=np.float32),
                            tri_verts=np.ascontiguousarray(np.concatenate(Fs), dtype=np.uint32)))
    if M.status() != mf.Error.NoError:
        raise SplitError(f"could not reassemble a part from its bodies ({M.status()})")
    return M


def _bbox_touch(a, b, pad=1e-3):
    A, B = a.bounding_box(), b.bounding_box()
    return all(A[i] <= B[i + 3] + pad and B[i] <= A[i + 3] + pad for i in range(3))


def _bbox_contains(outer, inner, pad=1e-3):
    return all(outer[i] - pad <= inner[i] and inner[i + 3] <= outer[i + 3] + pad for i in range(3))


def whole_solids(M):
    """The whole's pieces as solids: each outer shell together with the cavities
    it encloses.  A body floating inside a cavity (cargo in a cage) is its own
    piece."""
    bodies = M.decompose()
    pos = [b for b in bodies if b.volume() > 0]
    neg = [b for b in bodies if b.volume() < 0]
    if not neg:
        return pos
    groups = [[p] for p in pos]
    for n in neg:
        nb = n.bounding_box()
        inside = [i for i, p in enumerate(pos)
                  if p.volume() > -n.volume() and _bbox_contains(p.bounding_box(), nb)]
        if inside:
            groups[min(inside, key=lambda i: pos[i].volume())].append(n)
    return [concat_manifolds(g) for g in groups]


def _pinch_edges(M):
    return mesh_stats(*weld(*arrays(M))[:2])["pinch_edges"]


FINISH_KEYS = ("bodies", "cavities", "slivers", "sliver_volume", "received", "received_volume",
               "dropped_volume")


def finish_parts(raw, sliver, keep_own=False, own_last=False):
    """Clean the peeled parts.  Bodies below `sliver` (SLIVER_VOXELS voxels,
    0.5 A^3 at gridSpacing 0.5) are boolean fragments (they form where three parts meet):
    each positive fragment goes to the neighbouring part it shares the most
    surface with -- preferring one it merges into without a new pinch edge --
    so the tiling stays exact; a fragment touching nothing is dropped (counted);
    a fragment-sized cavity is filled.  Every other body is kept, cavities
    included (a real ion or ligand piece is far larger than a few voxels).
    keep_own: for the sticks' second pass, where the last part has gained
    what the sticks take and its numerical slivers must not change the other
    parts' surfaces: a
    fragment that touches its own part goes back to it, and one of no real
    volume (under 1e-5 A^3, a film along a face) that does not is dropped
    rather than handed to another part.
    own_last: a fragment that touches no other part goes back to its own, if
    it touches that, instead of being dropped (divide_last, whose parts do not
    include the blobs)."""
    parts, infos, loose = [], [], []
    for idx, P in enumerate(raw):
        info = dict(bodies=0, cavities=0, slivers=0, sliver_volume=0.0,
                    received=0, received_volume=0.0, dropped_volume=0.0)
        bodies = P.decompose()
        if not bodies:
            parts.append(P)
            infos.append(info)
            continue
        vols = [b.volume() for b in bodies]
        keep = [(b, v) for b, v in zip(bodies, vols) if abs(v) >= sliver]
        tiny = [(b, v) for b, v in zip(bodies, vols) if abs(v) < sliver]
        parts.append(concat_manifolds([b for b, _ in keep]) if tiny and keep else
                     (P if not tiny else mf.Manifold()))
        info.update(bodies=int(sum(v > 0 for _, v in keep)), cavities=int(sum(v < 0 for _, v in keep)),
                    slivers=len(tiny), sliver_volume=float(sum(abs(v) for _, v in tiny)))
        infos.append(info)
        loose += [(idx, b, v) for b, v in tiny if v > 0]
    for own, b, v in loose:
        ab = b.surface_area()
        cands = []
        for j, Pj in enumerate(parts):
            if (j == own and not keep_own) or Pj.is_empty() or not _bbox_touch(b, Pj):
                continue
            U = Pj + b
            contact = (ab + Pj.surface_area() - U.surface_area()) / 2.0
            if contact > 1e-9:
                cands.append((contact, j, U))
        if not cands and own_last and not parts[own].is_empty():
            U = parts[own] + b
            if (ab + parts[own].surface_area() - U.surface_area()) / 2.0 > 1e-9:
                parts[own] = U
                infos[own]["slivers"] -= 1             # it stayed: not handed on
                infos[own]["sliver_volume"] -= v
                continue
        if not cands:
            infos[own]["dropped_volume"] += v
            continue
        cands.sort(key=lambda t: -t[0])
        mine = [cand for cand in cands if cand[1] == own]
        if keep_own and mine:
            j, U = mine[0][1], mine[0][2]
            parts[j] = U
            infos[j]["slivers"] -= 1               # it stayed: not handed on after all
            infos[j]["sliver_volume"] -= v
            continue
        if keep_own and v < 1e-5:
            infos[own]["dropped_volume"] += v
            continue
        choice = cands[0]
        if len(cands) > 1:
            for cand in cands:
                if cand[0] < 0.5 * cands[0][0]:
                    break
                if _pinch_edges(cand[2]) <= _pinch_edges(parts[cand[1]]):
                    choice = cand
                    break
        _, j, U = choice
        parts[j] = U
        infos[j]["received"] += 1
        infos[j]["received_volume"] += v
    return parts, infos


def outer_bodies(M):
    return [b for b in M.decompose() if b.volume() > 0]


def surface_is_on(V, refV, tol=1e-4):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(refV).query(V, distance_upper_bound=tol * 10)
    return d <= tol


def tri_areas(V, F):
    t = np.asarray(V, dtype=np.float64)[F]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def area_on_surface(V, F, ref, tol=1e-4):
    """Area of the faces (V, F) that lie on the surface of ref = (refV, refF):
    each face's centroid within `tol` of one of ref's triangles (exact
    point-to-triangle distance).  Geometric, so a face that a boolean cut
    into smaller triangles still counts (surface_is_on matches vertices)."""
    from scipy.spatial import cKDTree
    if not len(F):
        return 0.0
    rV, rF = ref
    T = np.asarray(rV, dtype=np.float64)[rF]
    cen = T.mean(axis=1)
    rmax = float(np.linalg.norm(T - cen[:, None], axis=2).max())
    X = np.asarray(V, dtype=np.float64)[F]
    d = nearest_face_distance(X.mean(axis=1), cKDTree(cen), T[:, 0], T[:, 1], T[:, 2], tol + rmax, kq=16)
    return float(tri_areas(V, F)[d <= tol].sum())


# ============================================================== construction
def blob_names(N, n_last=1):
    """'P1 is its own molmap surface, and P2 is' / 'P1-P3 are each ... P4 is';
    n_last: the parts the last one was divided into ('... P4-P5 are')."""
    return (("P1 is its own molmap surface" if N == 2 else
             f"P1-P{N - 1} are each their own molmap surface")
            + (f", and P{N} is" if n_last == 1 else f", and {last_names(N, n_last)} are"))


def last_names(N, n_last=1):
    """What the texts call the last part: P3, or P3-P4 once it is divided
    between two chains (--rest-by-chain)."""
    return f"P{N}" if n_last == 1 else f"P{N}-P{N + n_last - 1}"


def filament_note(n_parts, pads):
    """The note on more filaments than one AMS holds, as a list (empty when they fit)."""
    n_fil = n_parts + (1 if pads else 0)
    if n_fil <= AMS_SLOTS:
        return []
    return [f"{n_parts} parts" + (" and the pads (if any are written)" if pads else "") +
            f" need {'up to ' if pads else ''}{n_fil} filaments -- more than one {AMS_SLOTS}-slot AMS"]


def field_key(K):
    """The key of one K's fields in a ChimeraX job's files; blob parts have
    no K."""
    return "blob" if K is None else f"{K:.12g}"


def peel(ref, fields):
    """P_k = R_(k-1) & F_k, R_k = R_(k-1) - F_k; the last part is the remainder."""
    R, parts = ref, []
    for F in fields:
        parts.append(R ^ F)
        R = R - F
    parts.append(R)
    return parts


def fmt_mesh(s, expected=None, at_most=False):
    """Compact scan-table cell for one mesh's stats."""
    if s["faces"] == 0:
        return "empty"
    bits = []
    if s["open_edges"]:
        bits.append(f"{s['open_edges']}open")
    if s["pinch_edges"]:
        bits.append(f"{s['pinch_edges']}NM")
    pcs = s.get("pieces_in_whole", s["outer"])
    if expected is not None and (pcs > expected if at_most else pcs != expected) or pcs == 0:
        bits.append(f"{pcs}pc")
    return ",".join(bits) or "ok"


_STL_CACHE = {}


def read_stl_cached(path):
    if path not in _STL_CACHE:
        _STL_CACHE[path] = read_stl(path)
    return _STL_CACHE[path]


def whole_counts(files, levels):
    """Pieces (outer shells) of the clean whole at each level."""
    counts = {}
    for L in levels:
        s = mesh_stats(*read_stl_cached(files["ref"][f"{L:.6f}"]))
        if s["clean"] and s["faces"]:
            counts[L] = s["outer"]
    return counts


def expected_pieces(counts, guess, n_mol, pinned):
    """(pieces the whole must have, why)."""
    if pinned:
        return (next(iter(counts.values())) if counts else None), "the pinned level"
    if n_mol and n_mol in counts.values():
        return n_mol, (f"{n_mol} separate molecule(s)" if n_mol > 1 else "one connected molecule") \
            + f" (heavy atoms within {CONTACT_CUTOFF:g} A)"
    near = [L for L in counts if abs(L - round(guess, 6)) < 1e-9]
    if near:
        return counts[near[0]], "the whole at the level guess (no clean level matches the molecule count)"
    if counts:
        return min(counts.values()), "the fewest pieces in the scan"
    return None, "no clean level"


def evaluate(files, L, K, N, strict, expected_whole, clusters, sliver, construct=True, force=False):
    """Check one (K, level) candidate.  Returns a JSON-able record.

    clusters: per part, the most pieces its solid may have (its own heavy-atom
    clusters).  force: build the parts even if a check fails (a pinned level),
    as long as the meshes the construction needs are valid manifolds.
    """
    Ls = f"{L:.6f}"
    rec = dict(level=L, k=K, accepted=False, reasons=[])
    ref_V, ref_F, ref_deg = read_stl_cached(files["ref"][Ls])
    rs = mesh_stats(ref_V, ref_F, ref_deg)
    rec["whole"] = rs
    rec["fields"] = {}
    if rs["faces"] == 0:
        rec["reasons"].append("whole: empty (level above the map maximum?)")
        rec["fields_ok"] = False
        return rec
    whole_ok = rs["clean"] and (expected_whole is None or rs["outer"] == expected_whole)
    if not whole_ok:
        rec["reasons"].append("whole: " + fmt_mesh(rs, expected_whole)
                              + (f" (expected {expected_whole})" if rs["clean"] and
                                 expected_whole is not None else ""))
    ref = None
    if rs["clean"]:
        try:
            ref = to_manifold(ref_V, ref_F, "whole")
        except SplitError as e:
            whole_ok = False
            rec["reasons"].append(str(e))
    flds = files["fields"][field_key(K)][Ls]
    blobs = "B1" in flds                    # blob parts: B_i, no S_N, no H_k
    meshes = {}
    fields_ok = True
    for label in sorted(flds, key=lambda s: (s[0] != "S", int(s[1:]))):
        V, F, nd = read_stl(flds[label])
        s = mesh_stats(V, F, nd)
        rec["fields"][label] = s
        meshes[label] = (V, F)
        if not s["clean"] or s["faces"] == 0:
            fields_ok = False
            rec["reasons"].append(f"{label}: " + fmt_mesh(s))
    # the documented rule: each part's own field-built solid is ONE piece -- here,
    # inside the whole, at most one piece per cluster of the part's own atoms
    if strict and ref is not None:
        for i in range(1, N + 1):
            lab = f"B{i}" if blobs else f"S{i}"
            s = rec["fields"].get(lab)          # (the last blob-mode part has no field)
            if s is None or not s["clean"] or not s["faces"]:
                continue
            try:
                pcs = len(outer_bodies(to_manifold(*meshes[lab], lab) ^ ref))
            except SplitError as e:
                fields_ok = False
                rec["reasons"].append(f"{lab}: {e}")
                continue
            s["pieces_in_whole"], s["expected_bodies"] = pcs, clusters[i - 1]
            if pcs < 1 or pcs > clusters[i - 1]:
                fields_ok = False
                rec["reasons"].append(f"{lab}: {pcs}pc (at most {clusters[i - 1]})")
    rec["fields_ok"] = whole_ok and fields_ok
    if not construct or ref is None or (not rec["fields_ok"] and not force):
        return rec
    try:
        order = [f"B{k}" for k in range(1, N)] if blobs else ["S1"] + [f"H{k}" for k in range(2, N)]
        fields = [to_manifold(*meshes[lab], lab) for lab in order]
        parts, pinfo = finish_parts(peel(ref, fields), sliver)
    except SplitError as e:
        rec["reasons"].append(str(e))
        rec["buildable"] = False
        return rec
    rec["buildable"] = True
    Vw = ref.volume()
    for P, info, cl in zip(parts, pinfo, clusters):
        V, F = arrays(P)
        ws = mesh_stats(*weld(V, F)) if len(F) else mesh_stats(V, F)
        info.update(volume=P.volume(), genus=P.genus(), triangles=int(P.num_tri()),
                    welded_pinch_edges=ws["pinch_edges"], welded_open_edges=ws["open_edges"],
                    expected_bodies=cl)
    total = sum(p["volume"] for p in pinfo)
    rec["parts"] = pinfo
    rec["whole_volume"] = Vw
    rec["sum_err"] = (total - Vw) / Vw if Vw > 0 else float("inf")
    union = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    rec["void"] = max(0.0, float((ref - union).volume()))
    ov = {}
    for i in range(N):
        for j in range(i + 1, N):
            ov[f"{i + 1}-{j + 1}"] = max(0.0, float((parts[i] ^ parts[j]).volume()))
    rec["overlap"] = ov
    rec["pinch_total"] = int(sum(p["welded_pinch_edges"] for p in pinfo))
    for i, p in enumerate(pinfo, 1):
        if p["volume"] < sliver:
            rec["reasons"].append(f"part {i}: empty")
        elif strict and p["bodies"] > p["expected_bodies"]:
            rec["reasons"].append(f"part {i}: {p['bodies']} pieces (at most {p['expected_bodies']})")
        if p["welded_open_edges"]:
            rec["reasons"].append(f"part {i}: {p['welded_open_edges']} open edges")
    if abs(rec["sum_err"]) > TOL_REL:
        rec["reasons"].append(f"sum {100 * rec['sum_err']:+.4f}%")
    if max(ov.values(), default=0.0) > TOL_REL * Vw:
        rec["reasons"].append(f"overlap {max(ov.values()):.3g}")
    if rec["void"] > TOL_REL * Vw:
        rec["reasons"].append(f"void {rec['void']:.3g}")
    rec["accepted"] = not rec["reasons"]
    rec["_built"] = (ref, (ref_V, ref_F, ref_deg), parts,
                     [{k: v for k, v in p.items() if k in FINISH_KEYS} for p in pinfo])
    return rec


def build_final(files, L, K, N, sliver, built=None):
    """Rebuild the chosen candidate, keeping the manifold objects.  S (each
    part's own field solid inside the whole) feeds only the report's boundary
    statistics: if one is not a valid manifold S is returned as None.
    built: what evaluate() made for this candidate (the same calls on the
    same files), reused instead of peeling again."""
    Ls = f"{L:.6f}"
    flds = files["fields"][field_key(K)][Ls]
    if built is not None:
        ref, ref_mesh, parts, infos = built
    else:
        ref_mesh = read_stl_cached(files["ref"][Ls])
        ref = to_manifold(ref_mesh[0], ref_mesh[1], "whole")
    if "B1" in flds:                        # blob parts: no own-field statistics
        if built is None:
            fields = [to_manifold(*read_stl(flds[f"B{k}"])[:2], f"B{k}") for k in range(1, N)]
            parts, infos = finish_parts(peel(ref, fields), sliver)
        return ref, ref_mesh, None, parts, infos
    S1 = to_manifold(*read_stl(flds["S1"])[:2], "S1")
    if built is None:
        fields = [S1] + [to_manifold(*read_stl(flds[f"H{k}"])[:2], f"H{k}") for k in range(2, N)]
    S = [S1 ^ ref]
    for i in range(2, N + 1):
        try:
            S.append(to_manifold(*read_stl(flds[f"S{i}"])[:2], f"S{i}") ^ ref)
        except SplitError:
            S = None
            break
    if built is None:
        parts, infos = finish_parts(peel(ref, fields), sliver)
    return ref, ref_mesh, S, parts, infos


# ============================================================ outputs & report
def placement(refV, lay_flat, scale):
    """4x4 transform applied to every exported mesh (identical for all parts)."""
    A = np.eye(4)
    if lay_flat:
        X = np.asarray(refV, dtype=np.float64)
        c = X.mean(axis=0)
        _, vecs = np.linalg.eigh(np.cov((X - c).T))
        R = vecs[:, ::-1].T.copy()          # rows: longest -> x, middle -> y, shortest -> z
        # eigh leaves each axis's sign to the LAPACK build: fix them, so the
        # model (and its pads) come out the same way up everywhere -- x and z
        # each point along their largest component, y completes a right-handed
        # frame
        for r in (0, 2):
            if R[r, np.argmax(np.abs(R[r]))] < 0:
                R[r] *= -1
        R[1] = np.cross(R[2], R[0])
        Y = (X - c) @ R.T
        t = -np.array([(Y[:, 0].min() + Y[:, 0].max()) / 2,
                       (Y[:, 1].min() + Y[:, 1].max()) / 2, Y[:, 2].min()])
        A[:3, :3] = R
        A[:3, 3] = t - R @ c
    S = np.diag([scale, scale, scale, 1.0])
    return S @ A


def apply(A, V):
    return np.asarray(V, dtype=np.float64) @ A[:3, :3].T + A[:3, 3]


# ============================================================ pads under blobs
def _edges(F):
    """(directed edges in the faces' own order, their undirected keys, inverse, counts)."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return e, key, inv.reshape(-1), cnt


def pad_patches(F, V=None):
    """Split a face set into edge-connected patches that are each a 2-manifold
    with boundary.  At a vertex where the set is more than one fan (more than
    two boundary edges, a bowtie) only the largest fan is kept (by area when V
    is given, else by face count), until no bowtie is left."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(F, dtype=np.int64)
    while len(F):
        e, key, inv, cnt = _edges(F)
        nb = np.bincount(key[cnt[inv] == 1].reshape(-1), minlength=int(F.max()) + 1)
        bad = np.flatnonzero(nb > 2)
        if not len(bad):
            break
        weight = tri_areas(V, F) if V is not None else np.ones(len(F))
        drop = np.zeros(len(F), bool)
        for v in bad:
            at = np.flatnonzero((F == v).any(axis=1) & ~drop)
            if len(at) < 2:
                continue
            # fans: faces at v joined through an edge that contains v (they share another vertex)
            others = [set(F[f].tolist()) - {int(v)} for f in at]
            parent = list(range(len(at)))

            def root(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            for i in range(len(at)):
                for j in range(i + 1, len(at)):
                    if others[i] & others[j]:
                        parent[root(i)] = root(j)
            fans = {}
            for i in range(len(at)):
                fans.setdefault(root(i), []).append(at[i])
            if len(fans) < 2:
                continue
            best = max(fans.values(), key=lambda fs: weight[fs].sum())
            for fs in fans.values():
                if fs is not best:
                    drop[fs] = True
        if not drop.any():                   # a bowtie of one fan with itself: give it up
            F = F[~np.isin(F, bad).any(axis=1)]
        else:
            F = F[~drop]
    if not len(F):
        return []
    _, _, inv, _ = _edges(F)
    fid = np.tile(np.arange(len(F)), 3)
    order = np.argsort(inv, kind="stable")
    si, sf = inv[order], fid[order]
    same = si[1:] == si[:-1]
    G = coo_matrix((np.ones(int(same.sum())), (sf[:-1][same], sf[1:][same])), shape=(len(F), len(F)))
    _, lab = connected_components(G, directed=False)
    return [F[lab == k] for k in range(int(lab.max()) + 1)]


def pad_bottom(z, thickness, low, snap):
    """The bottom of a pad under a top at height z: the thickness lower, or the
    lowest point `low` when it would end less than `snap` above it."""
    b = np.asarray(z, dtype=np.float64) - thickness
    return np.where(b < low + snap, low, b)


def pad_floor(z, thickness, low, snap):
    """The flat bottom of a pad whose top's lowest point is at z: the thickness
    lower, so the thickness is the least distance from the blob to the bottom,
    or the pads' lowest point `low` when it would end less than `snap` above it."""
    return float(pad_bottom(float(np.min(z)), thickness, low, snap))


def pad_prism(V, F, thickness, low, snap):
    """The closed solid under a patch: its top is the patch's own faces turned
    over (the same vertices, so pad and blob share faces exactly), its bottom
    flat, at pad_floor() of the patch's lowest corner, and vertical walls along
    the patch's boundary."""
    used, Fl = np.unique(F, return_inverse=True)
    Fl = Fl.reshape(-1, 3)
    top = np.asarray(V, dtype=np.float64)[used]
    bottom = top.copy()
    bottom[:, 2] = pad_floor(top[:, 2], thickness, low, snap)
    n = len(used)
    e, _, inv, cnt = _edges(Fl)
    b = e[cnt[inv] == 1]                    # boundary edges, in the faces' own direction
    u, v = b[:, 0], b[:, 1]
    tris = np.vstack([Fl[:, [0, 2, 1]], Fl + n, np.stack([u, v, v + n], 1), np.stack([u, v + n, u + n], 1)])
    return np.vstack([top, bottom]), tris


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def point_triangle_distance(P, A, B, C):
    """Exact distance from each point P[i] to the triangle (A[i], B[i], C[i])
    (Ericson, Real-Time Collision Detection 5.1.5), vectorised."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    bp = P - B
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    cp = P - C
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        s = va + vb + vc
        v, w = vb / s, vc / s
        Q = A + ab * v[:, None] + ac * w[:, None]                    # inside the face
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        Q = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None], B + (C - B) * t[:, None], Q)
        t = d2 / (d2 - d6)
        Q = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], A + ac * t[:, None], Q)
        Q = np.where(((d6 >= 0) & (d5 <= d6))[:, None], C, Q)
        t = d1 / (d1 - d3)
        Q = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], A + ab * t[:, None], Q)
        Q = np.where(((d3 >= 0) & (d4 <= d3))[:, None], B, Q)
        Q = np.where(((d1 <= 0) & (d2 <= 0))[:, None], A, Q)
    d = np.linalg.norm(P - Q, axis=1)
    bad = ~np.isfinite(d)                       # a zero-area face: its nearest corner
    if bad.any():
        d[bad] = np.min([np.linalg.norm(P[bad] - X[bad], axis=1) for X in (A, B, C)], axis=0)
    return d


def nearest_face_distance(P, tree, TA, TB, TC, reach, kq=96, chunk=20000):
    """Exact distance from each point to the nearest of the faces (TA, TB, TC)
    whose centroids `tree` holds, for faces within `reach` of the point in
    centroid distance (np.inf where none): k nearest centroids, then the full
    ball for points with more than kq within reach."""
    dist = np.full(len(P), np.inf)
    for a0 in range(0, len(P), chunk):
        Pc = P[a0:a0 + chunk]
        dd, ii = tree.query(Pc, k=kq, distance_upper_bound=reach)
        ok = np.isfinite(dd)
        rows, cols = np.nonzero(ok)
        best = np.full(len(Pc), np.inf)
        if len(rows):
            fi = ii[rows, cols]
            np.minimum.at(best, rows, point_triangle_distance(Pc[rows], TA[fi], TB[fi], TC[fi]))
        short = np.flatnonzero(ok[:, -1])          # more than kq faces within reach
        if len(short):
            lists = tree.query_ball_point(Pc[short], reach)
            lens = np.array([len(x) for x in lists])
            if lens.sum():
                fi = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
                rows = np.repeat(short, lens)
                np.minimum.at(best, rows, point_triangle_distance(Pc[rows], TA[fi], TB[fi], TC[fi]))
        dist[a0:a0 + len(Pc)] = best
    return dist


def face_bodies(F):
    """Each face's body: faces joined through shared vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(F, dtype=np.int64)
    if not len(F):
        return np.zeros(0, np.int64)
    n = int(F.max()) + 1
    G = coo_matrix((np.ones(2 * len(F)), (np.concatenate([F[:, 0], F[:, 1]]), np.concatenate([F[:, 1], F[:, 2]]))),
                   shape=(n, n))
    _, lab = connected_components(G, directed=False)
    return lab[F[:, 0]]


def solid_bodies(V, F):
    """Each face's solid: face_bodies(), with every cavity shell (negative
    volume) joined to the solid around it -- the nearest outer shell, since
    from inside a solid its own surface comes first."""
    from scipy.spatial import cKDTree
    lab = face_bodies(F)
    if not len(lab):
        return lab
    V = np.asarray(V, dtype=np.float64)
    t = V[np.asarray(F, dtype=np.int64)]
    vol = np.bincount(lab, weights=np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0)
    inner = np.flatnonzero(vol < 0)
    outer = np.flatnonzero(vol > 0)
    if not len(inner) or not len(outer):
        return lab
    is_outer = np.isin(lab, outer)
    ov = np.asarray(F)[is_outer].ravel()
    ol = np.repeat(lab[is_outer], 3)
    tree = cKDTree(V[ov])
    for c in inner:
        cv = np.unique(np.asarray(F)[lab == c].ravel())
        _, nearest = tree.query(V[cv])
        lab[lab == c] = np.bincount(ol[nearest]).argmax()
    return lab


def make_pads(meshes, whole, n_blobs, angle, thickness, gap, bed, snap, min_area, layer=0.2,
              unit=1.0, log=None):
    """Pads under the blob parts' faces that the slicer will support.

    meshes: every part's exported (V, F), the blobs first and the last part
    last; whole: the exported whole (V, F); all in the printed frame (+Z up,
    the bed at z = bed).  unit: output units per A (--scale).

    A blob face needs support when it is one of the whole's faces (the same
    three float32 corners), faces down at a slope from horizontal below the
    slicer's support threshold angle -- Bambu Studio adds 1 degree, so
    n_z < -cos(angle + 1), with the normal averaged over 1 A of the blob's
    surface and the face's own normal pointing down too.  Each patch of such
    faces gets a pad that fills the space below them down to one flat bottom
    (pad_floor), `thickness` below the patch's lowest point, below the model's
    lowest point if need be (the print then stands that much taller), and
    down to the pads' lowest point when it would end less than `snap` above
    it, so no pad hangs over a gap too thin for support.  A face is left
    bare when its column meets its own blob below or comes within `gap` of
    anything but its own blob -- the other parts and the other bodies of its
    own part -- measured exactly to every face nearby from samples of the
    column (corners, edge points and centre every 0.1 A deep), with a margin
    of 5 % of the gap.  Each edge-connected patch of faces becomes one prism
    (its top the blob's own faces turned over, so pad and blob share faces
    exactly; at a bowtie vertex only the largest fan is kept); pads with less
    than `min_area` of top are dropped; manifold3d's min_gap on each finished
    pad is the gate: a pad that comes within the gap is rebuilt alone with its
    faces' margin widened (to 15, 30, 60 %), the pads that passed staying as
    they are, and one still too close at 60 % is dropped.  A blob's cavity
    counts as the blob itself.  Returns (V, F, info): all pads as one mesh, and per
    blob part the area and bodies that need support, the area and bodies
    padded, the pads' count, volume and smallest gap, plus the pads' overlap
    with the whole and with their blobs and the layers they are in."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    say = log or (lambda *_: None)
    cos_a = math.cos(math.radians(min(angle + 1.0, 89.0)))
    margins = (0.05, 0.15, 0.3, 0.6)
    wV = np.asarray(whole[0], dtype=np.float32)
    wF = np.asarray(whole[1], dtype=np.int64)
    # the whole's faces as sorted vertex-id triples, to find a blob's exposed faces
    wv = np.ascontiguousarray(wV).view(np.dtype((np.void, 12))).ravel()
    w_order = np.argsort(wv)
    w_sorted = wv[w_order]
    nid = len(wV) + 1
    big = nid ** 3 >= 2 ** 62

    def keys(ids):
        ids = np.sort(ids, axis=1)
        if big:
            return np.array([hash(tuple(r)) for r in ids.tolist()], dtype=np.int64)
        return (ids[:, 0] * nid + ids[:, 1]) * nid + ids[:, 2]

    w_keys = keys(wF)
    Vs = [np.asarray(V, dtype=np.float64) for V, _ in meshes]
    Fs = [np.asarray(F, dtype=np.int64) for _, F in meshes]
    bodies = [solid_bodies(V, F) for V, F in zip(Vs[:n_blobs], Fs[:n_blobs])]
    manifolds = [to_manifold(np.asarray(V, dtype=np.float32), F, f"P{i + 1}") for i, (V, F) in enumerate(meshes)]
    w = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5],
                  [1 / 3, 1 / 3, 1 / 3], [.75, .25, 0], [.25, .75, 0], [0, .75, .25], [0, .25, .75],
                  [.25, 0, .75], [.75, 0, .25]])
    # first the faces that need support, in every blob part: the pads' lowest
    # point (a pad may reach below the model) decides where pads reach down to it
    pre = []
    for k in range(n_blobs):
        V, F = Vs[k], Fs[k]
        if not len(F):
            pre.append(None)
            continue
        t = V[F]
        nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = 0.5 * np.linalg.norm(nrm, axis=1)
        unit_n = nrm / np.maximum(2 * area, 1e-30)[:, None]
        # exposed: the whole's own faces
        vv = np.ascontiguousarray(np.asarray(V, dtype=np.float32)).view(np.dtype((np.void, 12))).ravel()
        pos = np.clip(np.searchsorted(w_sorted, vv), 0, len(w_sorted) - 1)
        vid = np.where(w_sorted[pos] == vv, w_order[pos], -1)
        fid = vid[F]
        exposed = (fid >= 0).all(axis=1)
        exposed[exposed] = np.isin(keys(fid[exposed]), w_keys)
        E = np.flatnonzero(exposed)
        cand = np.zeros(0, np.int64)
        if len(E):
            # the slope, from the normal averaged over 1 A of the exposed surface
            cE = t[E].mean(axis=1)
            pairs = cKDTree(cE).query_pairs(1.0 * unit, output_type="ndarray")
            n = len(E)
            Wm = coo_matrix((np.ones(2 * len(pairs) + n),
                             (np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n)]),
                              np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n)]))), shape=(n, n)).tocsr()
            sm = Wm @ (area[E][:, None] * unit_n[E])
            sm /= np.maximum(np.linalg.norm(sm, axis=1), 1e-30)[:, None]
            cand = E[(sm[:, 2] < -cos_a) & (unit_n[E, 2] < -min(0.05, cos_a)) & (area[E] > 1e-9 * unit * unit)]
        pre.append(dict(t=t, area=area, cand=cand))
    low = min([bed] + [float(p["t"][p["cand"]][:, :, 2].min()) - thickness
                       for p in pre if p is not None and len(p["cand"])])
    per, keep_all, zspans, overlap_blob = [], [], [], 0.0
    for k in range(n_blobs):
        V, F, lab = Vs[k], Fs[k], bodies[k]
        row = dict(part=k + 1, support_area=0.0, padded_area=0.0, pads=0, volume=0.0, min_gap=None,
                   bodies_support=0, bodies_padded=0, dropped_small=0, dropped_close=0, invalid=0)
        per.append(row)
        if pre[k] is None or not len(pre[k]["cand"]):
            continue
        t, area, cand = pre[k]["t"], pre[k]["area"], pre[k]["cand"]
        row["support_area"] = float(area[cand].sum())
        row["bodies_support"] = int(len(np.unique(lab[cand])))
        # each face's column, sampled every 0.1 A down to the flat bottom of the
        # deepest pad it can be part of (the edge-connected faces around it that
        # need support); a pad of fewer faces ends no lower, so a face whose
        # column clears its neighbours here clears them in any pad.  Then the
        # nearest distance to anything but its own blob
        cf = F[cand]
        _, _, einv, _ = _edges(cf)
        efid = np.tile(np.arange(len(cf)), 3)
        eord = np.argsort(einv, kind="stable")
        esame = einv[eord][1:] == einv[eord][:-1]
        _, comp = connected_components(coo_matrix(
            (np.ones(int(esame.sum())), (efid[eord][:-1][esame], efid[eord][1:][esame])),
            shape=(len(cf), len(cf))), directed=False)
        zlow = np.full(int(comp.max()) + 1, np.inf)
        np.minimum.at(zlow, comp, t[cand][:, :, 2].min(axis=1))
        floor = pad_bottom(zlow, thickness, low, snap)[comp]
        pts = np.einsum("pk,ckd->cpd", w, t[cand])
        zt = pts[..., 2]
        depth = zt - floor[:, None]
        npts = pts.shape[1]
        nst = np.ceil(depth.max(axis=1) / (0.1 * unit) - 1e-9).astype(np.int64) + 1
        counts = npts * nst
        offs = np.concatenate([[0], np.cumsum(counts)])
        P = np.empty((int(offs[-1]), 3))
        for n_ in np.unique(nst):
            sel_ = np.flatnonzero(nst == n_)
            fr = np.linspace(0.0, 1.0, int(n_))
            col = np.repeat(pts[sel_][:, :, None, :], int(n_), axis=2)
            col[..., 2] = zt[sel_][..., None] - fr[None, None, :] * depth[sel_][..., None]
            P[(offs[sel_][:, None] + np.arange(npts * int(n_))[None, :]).ravel()] = col.reshape(-1, 3)
        face_of = np.repeat(np.arange(len(cand)), counts)
        thr = gap * (1 + margins[-1])
        dist = np.full(len(P), np.inf)
        # the other parts: points provably farther than thr (nearest vertex minus
        # the longest edge) need no exact distance
        oth = [j for j in range(len(meshes)) if j != k and len(Fs[j])]
        if oth:
            OA = np.concatenate([Vs[j][Fs[j][:, 0]] for j in oth])
            OB = np.concatenate([Vs[j][Fs[j][:, 1]] for j in oth])
            OC = np.concatenate([Vs[j][Fs[j][:, 2]] for j in oth])
            emax = float(max(np.linalg.norm(OB - OA, axis=1).max(), np.linalg.norm(OC - OB, axis=1).max(),
                             np.linalg.norm(OA - OC, axis=1).max()))
            OV = np.concatenate([Vs[j] for j in oth])
            dv, _ = cKDTree(OV).query(P, distance_upper_bound=thr + emax)
            near = np.flatnonzero(dv < thr + emax)
            if len(near):
                cen = (OA + OB + OC) / 3.0
                rmax = float(max(np.linalg.norm(X - cen, axis=1).max() for X in (OA, OB, OC)))
                dist[near] = nearest_face_distance(P[near], cKDTree(cen), OA, OB, OC, thr + rmax)
        # the other bodies of this part, where their boxes come near
        nb = int(lab.max()) + 1
        blo = np.full((nb, 3), np.inf)
        bhi = np.full((nb, 3), -np.inf)
        np.minimum.at(blo, lab, t.min(axis=1))
        np.maximum.at(bhi, lab, t.max(axis=1))
        cand_body = lab[cand]
        for b in np.unique(cand_body):
            sel = np.flatnonzero(cand_body == b)
            rows = np.flatnonzero(np.isin(face_of, sel))
            lo, hi = P[rows].min(axis=0) - thr, P[rows].max(axis=0) + thr
            nbs = np.flatnonzero((blo <= hi).all(axis=1) & (bhi >= lo).all(axis=1))
            nbs = nbs[nbs != b]
            if not len(nbs):
                continue
            fsel = np.flatnonzero(np.isin(lab, nbs))
            BA, BB, BC = V[F[fsel, 0]], V[F[fsel, 1]], V[F[fsel, 2]]
            cen = (BA + BB + BC) / 3.0
            rmax = float(max(np.linalg.norm(X - cen, axis=1).max() for X in (BA, BB, BC)))
            dist[rows] = np.minimum(dist[rows], nearest_face_distance(P[rows], cKDTree(cen), BA, BB, BC,
                                                                      thr + rmax))
        dmin = np.minimum.reduceat(dist, offs[:-1])
        # its own blob must not lie below, within the column
        blob = trimesh.Trimesh(V, F, process=False)
        org = pts.reshape(-1, 3) - np.array([0.0, 0.0, 1e-4 * unit])
        loc, ray, _ = blob.ray.intersects_location(org, np.tile([0.0, 0.0, -1.0], (len(org), 1)),
                                                   multiple_hits=False)
        below = np.full(len(org), np.inf)
        if len(ray):
            below[ray] = org[ray, 2] - loc[:, 2]
        free = ~(below < depth.reshape(-1)).reshape(len(cand), -1).any(axis=1)
        # the gate: manifold3d's exact min_gap to the other parts and to the
        # other bodies of this part
        others = [manifolds[j] for j in range(len(meshes)) if j != k and len(Fs[j])]
        others_m = mf.Manifold.batch_boolean(others, mf.OpType.Add) if others else None
        vbody = np.zeros(len(V), np.int64)
        vbody[F.ravel()] = np.repeat(lab, 3)
        vtree = cKDTree(V)

        def top_area(bV, bF):               # the pad's faces that are its blob's faces
            on = vtree.query(bV, distance_upper_bound=1e-3 * unit)[0] <= 1e-4 * unit
            return float(tri_areas(bV, bF)[on[bF].all(axis=1)].sum())

        body_m = {}

        def body_manifold(b):
            if b not in body_m:
                body_m[b] = to_manifold_or_none(V, F[lab == b])
            return body_m[b]

        def gap_to_own_part(comp):
            x0, y0, z0, x1, y1, z1 = comp.bounding_box()
            cV, _ = arrays(comp)
            dv, vi = vtree.query(cV)
            top = dv <= 1e-6 * unit            # the pad's top: its own blob's vertices
            mine = np.bincount(vbody[vi[top] if top.any() else vi]).argmax()
            near = np.flatnonzero((blo[:, 0] <= x1 + gap) & (bhi[:, 0] >= x0 - gap) &
                                  (blo[:, 1] <= y1 + gap) & (bhi[:, 1] >= y0 - gap) &
                                  (blo[:, 2] <= z1 + gap) & (bhi[:, 2] >= z0 - gap))
            g = 2 * gap
            for b in near:
                if b != mine and body_manifold(b) is not None:
                    g = min(g, float(comp.min_gap(body_manifold(b), 2 * gap)))
            return g, mine

        # build, gate and keep pad by pad: a pad that comes within the gap has
        # its faces' margin widened and is rebuilt; the pads that passed stay
        cap = 2 * gap                        # min_gap's search length: a gap this big means "at least"
        row_of = {tuple(sorted(f)): r for r, f in enumerate(F[cand].tolist())}
        level = np.zeros(len(cand), np.int64)
        done = np.zeros(len(cand), bool)
        mgrid = np.asarray(margins)
        accepted, acc_mine, small, close, invalid = [], [], 0, 0, 0
        for _round in range(4 * len(margins) + 4):     # each round settles faces or widens margins
            live = ~done & free & (dmin >= gap * (1 + mgrid[level]))
            if not live.any():
                break
            solids, rows_in = [], []
            for patch in pad_patches(F[cand[live]], V):
                rows = np.array([row_of[tuple(sorted(f))] for f in patch.tolist()], dtype=np.int64)
                M = to_manifold_or_none(*pad_prism(V, patch, thickness, low, snap))
                if M is None:
                    invalid += 1
                    done[rows] = True
                else:
                    solids.append(M)
                    rows_in.append(rows)
            built = np.zeros(len(cand), bool)
            if rows_in:
                built[np.concatenate(rows_in)] = True
            done[live & ~built] = True        # dropped at a bowtie
            if not solids:
                break
            comps, comp_rows = [], []
            for b in mf.Manifold.batch_boolean(solids, mf.OpType.Add).decompose():
                if b.volume() <= 0:
                    continue
                bV, bF = arrays(b)
                dv, vi = vtree.query(bV, distance_upper_bound=1e-3 * unit)
                topv = set(vi[dv <= 1e-4 * unit].tolist())
                rows = np.flatnonzero(built & np.isin(F[cand], list(topv)).all(axis=1)) if topv else \
                    np.zeros(0, np.int64)
                if top_area(bV, bF) >= min_area:
                    comps.append(b)
                    comp_rows.append(rows)
                else:
                    small += 1
                    done[rows] = True
            assigned = np.zeros(len(cand), bool)
            for rows in comp_rows:
                assigned[rows] = True
            done[built & ~assigned] = True    # (a face no pad accounts for is settled bare)
            if not comps:
                break
            # the other parts: all this round's pads at once, one by one only if needed
            Mr = mf.Manifold.batch_boolean(comps, mf.OpType.Add)
            all_clear = others_m is None or float(Mr.min_gap(others_m, cap)) >= gap
            for c, rows in zip(comps, comp_rows):
                g_own, mine = gap_to_own_part(c)
                ok = g_own >= gap and (all_clear or float(c.min_gap(others_m, cap)) >= gap)
                if ok:
                    accepted.append(c)
                    acc_mine.append(mine)
                    done[rows] = True
                elif not len(rows) or (level[rows] >= len(margins) - 1).any():
                    close += 1                # still too close at the widest margin: dropped
                    done[rows] = True
                else:
                    level[rows] += 1
        row["invalid"], row["dropped_small"], row["dropped_close"] = invalid, small, close
        comps = accepted
        if comps:
            Mk = mf.Manifold.batch_boolean(comps, mf.OpType.Add)
            g_other = float(Mk.min_gap(others_m, cap)) if others_m is not None else cap
            g_own = min(gap_to_own_part(c)[0] for c in comps)
            row["padded_area"] = top_area(*arrays(Mk))
            row["pads"] = len(comps)
            row["volume"] = float(Mk.volume())
            row["min_gap"] = min(g_other, g_own)
            row["bodies_padded"] = int(len(set(acc_mine)))
            keep_all.append(Mk)
            zspans += [(c.bounding_box()[2], c.bounding_box()[5]) for c in comps]
            # (each pad against the blob it sits on: one boolean of all the pads
            # against the whole part leaves slivers where the faces coincide)
            overlap_blob += sum(max(0.0, float((c ^ body_manifold(b)).volume()))
                                for c, b in zip(comps, acc_mine) if body_manifold(b) is not None)
        say(f"    pads under P{k + 1}: {row['pads']} pad(s) under {row['bodies_padded']} of the "
            f"{row['bodies_support']} blob(s) the support would touch; "
            f"{row['padded_area'] / unit ** 2:,.1f} of {row['support_area'] / unit ** 2:,.1f} A^2")
    gaps = [r["min_gap"] for r in per if r["min_gap"] is not None]
    lowest = min([bed] + [z0 for z0, _ in zspans])     # the print's lowest point, pads included
    height = float(wV[:, 2].max()) - lowest
    in_layers = set()
    for z0, z1 in zspans:
        in_layers.update(range(int(math.floor((z0 - lowest) / layer + 1e-9)),
                               int(math.ceil((z1 - lowest) / layer - 1e-9))))
    info = dict(parts=per, count=sum(r["pads"] for r in per), volume=sum(r["volume"] for r in per),
                min_gap=min(gaps) if gaps else None,
                min_gap_is_bound=bool(gaps) and min(gaps) >= 2 * gap * (1 - 1e-9),
                overlap_whole=0.0, overlap_blob=overlap_blob,
                layers=len(in_layers), layers_total=int(math.ceil(height / layer - 1e-9)),
                lowest=lowest, lift=bed - lowest)
    if not keep_all:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), info
    allpads = mf.Manifold.batch_boolean(keep_all, mf.OpType.Add)
    whole_m = to_manifold(wV, wF, "the whole")
    info["overlap_whole"] = max(0.0, float((allpads ^ whole_m).volume()))
    pV, pF = arrays(allpads)
    return pV, pF, info


def pads_in_angstrom(info, scale):
    """make_pads() works in printed units (mm at --scale); the JSON, like the
    text report, gives A, A^2 and A^3."""
    if not info:
        return {}
    s = float(scale)
    out = dict(info)
    for key, power in (("min_gap", 1), ("volume", 3), ("overlap_whole", 3), ("overlap_blob", 3),
                       ("lowest", 1), ("lift", 1)):
        if out.get(key) is not None:
            out[key] = out[key] / s ** power
    out["parts"] = []
    for r in info.get("parts", []):
        r = dict(r)
        for key, power in (("support_area", 2), ("padded_area", 2), ("volume", 3), ("min_gap", 1)):
            if r.get(key) is not None:
                r[key] = r[key] / s ** power
        out["parts"].append(r)
    return out


# ------------------------------------------------- sticks from the last part into the blobs
def stick_shape(E, b, u, diameter, ball, anchor):
    """One stick: a cylinder of `diameter` on the bond's axis u, from `anchor`
    behind the entry point E (mostly in the last part) to the blob's atom b,
    and a ball of diameter `ball` centred on b (0: none), every edge cut to at
    most STICK_EDGE like the parts' own mesh."""
    E, b, u = (np.asarray(x, dtype=np.float64) for x in (E, b, u))
    h = float(np.linalg.norm(b - E)) + anchor
    cyl = mf.Manifold.extrude(mf.CrossSection.circle(diameter / 2.0, STICK_SEGMENTS), h,
                              max(0, int(math.ceil(h / STICK_EDGE)) - 1))
    a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, u)
    x /= np.linalg.norm(x)
    M = np.zeros((3, 4))
    M[:, 0], M[:, 1], M[:, 2], M[:, 3] = x, np.cross(u, x), u, E - anchor * u
    S = cyl.transform(M)
    if ball > 0:
        S = S + mf.Manifold.sphere(ball / 2.0, STICK_SEGMENTS).translate(tuple(float(c) for c in b))
    # the end caps too: one long triangle widens every later distance search (pads)
    return S.refine_to_length(STICK_EDGE)


def _solids(M, sliver):
    """A part's solids: each outer shell (at least `sliver`) with the cavity
    shells it encloses (as whole_solids does), and the rest, left as they are:
    the cavities no solid takes and the small fragments the part was handed
    when it was finished (one on the surface carries a little of its colour).
    Only shells of no volume, which a boolean can leave, are dropped."""
    pieces = M.decompose()
    outer = [x for x in pieces if x.volume() >= sliver]
    holes = [x for x in pieces if x.volume() <= -sliver]
    groups = [[x] for x in outer]
    loose = [x for x in pieces if 1e-9 <= abs(x.volume()) < sliver]
    for h in holes:
        hb = h.bounding_box()
        inside = [n for n, x in enumerate(outer) if x.volume() > -h.volume() and _bbox_contains(x.bounding_box(), hb)]
        if inside:
            groups[min(inside, key=lambda n: outer[n].volume())].append(h)
        else:
            loose.append(h)
    return [concat_manifolds(g) for g in groups], loose


def winding_numbers(M, P):
    """The winding number of the closed mesh M about each point of P: 1
    inside, 0 outside (a cavity counts as outside), about 1/2 on the surface.
    Exact, where a ray test can miss on an edge."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if not len(P) or M.is_empty():
        return np.zeros(len(P))
    V, F = arrays(M)
    T = np.asarray(V, dtype=np.float64)[F]
    out = np.empty(len(P))
    for n, p in enumerate(P):
        a, b, c = T[:, 0] - p, T[:, 1] - p, T[:, 2] - p
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
               + np.einsum("ij,ij->i", c, a) * lb)
        out[n] = np.arctan2(num, den).sum() / (2 * np.pi)
    return out


def groups_in(pieces, xyz, group):
    """For each piece (a manifold), the groups with an atom inside it.  An atom
    on a piece's surface, such as a stick's own atom on the stick's flat end,
    counts for no piece."""
    out = []
    for x in pieces:
        bb = np.asarray(x.bounding_box(), dtype=np.float64)
        near = np.nonzero(np.all((xyz >= bb[:3] - 1e-6) & (xyz <= bb[3:] + 1e-6), axis=1))[0]
        w = winding_numbers(x, xyz[near])
        out.append(set(group[near[w > 0.75]].tolist()))
    return out


def parts_whole_groups(pieces, xyz, group):
    """True when every piece holds an atom of the groups and no group has atoms
    in two pieces: cut this way, a blob is only parted between groups."""
    held, seen = groups_in(pieces, xyz, group), set()
    for h in held:
        if not h or seen & h:
            return False
        seen |= h
    return True


def group_splits(P, xyz, group, sliver):
    """(pieces holding no atom of the groups, groups with atoms in two
    pieces) for a part P: what a stick that cut a group apart would raise."""
    held = groups_in(_solids(P, sliver)[0], xyz, group)
    count = collections.Counter(g for h in held for g in h)
    return sum(1 for h in held if not h), sum(1 for n in count.values() if n > 1)


def contains_once(mesh, points):
    """mesh.contains(points), through a ray object of its own that goes, with
    the ray scene it builds, as soon as the test is done.

    trimesh keeps the scene that mesh.contains() builds in mesh.ray for as long
    as the mesh lives, and the mesh and mesh.ray hold each other, so both stay
    until Python's cycle collector runs.  With Embree every scene opens its own
    Embree device and holds one of the process's thread-local storage keys:
    macOS gives a process 512, about 470 of them free once trimesh is loaded,
    and when they run out the process crashes (segmentation fault).  Up to
    v1.11.0 make_sticks kept one scene per blob solid, and those of the parts
    already done were still alive, so the 252-bp figure-eight knot at molmap
    3.7 A (242 + 243 phosphate blobs) crashed there."""
    return type(mesh.ray)(mesh).contains_points(points)


def make_sticks(parts, ref, bonds, n_blobs, diameter, ball, wall, sliver, log=None, necks=False):
    """Sticks of the last part pushed into the blob parts along the bonds
    between them.

    parts: the built parts (blob parts first, the last part last) and ref the
    whole, all in the PDB frame (A); bonds: from the ChimeraX selection job
    (each bond's blob part, blob atom and last-part atom, names and
    coordinates).  For each bond, u runs from the last part's atom r to the
    blob's atom b, and E is where the line, followed from b back along -u,
    first leaves b's blob part.  The stick is a cylinder of `diameter` from
    diameter/2 behind E (mostly in the last part) to b, and a ball of `ball`
    (0: none) centred on b.  A bond is skipped when b is not inside its blob,
    when the line leaves the blob into one of its cavities (a stick there
    would key nothing), or when less than half of the stick's cross-section
    just behind E is the last part (the bond leaves the blob through the
    surface or into another blob); a stick is accepted only if the part of it
    inside the blob keeps `wall` from the blob-coloured surface (the blob
    parts' faces on the whole's surface) and its blob body stays one piece --
    or, with `necks` and bonds["groups"] (each blob atom's group: the atoms of
    its part bonded to it), falls into pieces that each hold whole groups, so
    the stick only parts groups whose blobs merged in the map, through a neck,
    and never cuts one group apart; a stick that fails with its ball is tried
    without it, then dropped.  Each
    blob solid (an outer shell with its cavities) loses its own sticks only,
    and the last part gains exactly what they take from it (the solid's
    intersection with its sticks), so the tiling stays exact and no part's
    outer faces change; the parts are finished again (fragments handed on).
    When no stick is accepted the parts are returned as they were.

    The wall and the pieces are then measured again on the finished parts:
    info["final_min_wall"] from the new blob faces (where a stick now is) to
    the blob-coloured surface, and parts[k]["bodies_after"] from the second
    finishing.

    Returns (new parts, finish infos of the new pass or None, info)."""
    from scipy.spatial import cKDTree
    t0 = time.time()
    say = log or (lambda msg: None)
    N = len(parts)
    part = np.asarray(bonds["part"], dtype=np.int64)
    B = np.asarray(bonds["blob_xyz"], dtype=np.float64).reshape(-1, 3)
    Rr = np.asarray(bonds["rest_xyz"], dtype=np.float64).reshape(-1, 3)
    nb = len(part)
    G = bonds.get("groups") if necks else None
    if G is not None:
        gpart = np.asarray(G["part"], dtype=np.int64)
        ggroup = np.asarray(G["group"], dtype=np.int64)
        gxyz = np.asarray(G["xyz"], dtype=np.float64).reshape(-1, 3)
    cut_why = "it would cut a group of bonded atoms apart" if G is not None else "it would cut its blob in two"

    def parted_well(pieces, k):
        """One piece, or (with necks) pieces that each hold whole groups of blob part k."""
        if len(pieces) == 1:
            return True
        if G is None:
            return False
        mine_ = gpart == k
        return parts_whole_groups(pieces, gxyz[mine_], ggroup[mine_])
    vec = B - Rr
    length = np.linalg.norm(vec, axis=1) if nb else np.zeros(0)
    u = vec / np.maximum(length, 1e-12)[:, None] if nb else np.zeros((0, 3))
    E = np.full((nb, 3), np.nan)
    status, reason = ["skipped"] * nb, [""] * nb
    anchor = diameter / 2.0
    rest_mesh = trimesh.Trimesh(*arrays(parts[N - 1]), process=False)
    search = 2.0 * wall
    # the blob-coloured surface: blob faces on the whole's surface.  The wall is
    # measured to these only: near its root a stick lies by the last part's own
    # surface, where its colour meets its own colour
    # found geometrically (each face's centroid on one of the whole's
    # triangles): the faces along the colour line were cut by the split, so
    # their corners are not the whole's and matching vertices would miss them
    rV, rF = arrays(ref)
    rT = np.asarray(rV, dtype=np.float64)[rF]
    rcen = rT.mean(axis=1)
    rtree, rr = cKDTree(rcen), float(np.linalg.norm(rT - rcen[:, None], axis=2).max())

    def coloured(P):
        V, F = arrays(P)
        if not len(F):
            return np.zeros((0, 3, 3))
        X = np.asarray(V, dtype=np.float64)[F]
        d = nearest_face_distance(X.mean(axis=1), rtree, rT[:, 0], rT[:, 1], rT[:, 2], 1e-4 + rr, kq=16)
        return X[d <= 1e-4]

    def face_tree(tri):
        cen = tri.mean(axis=1)
        return (cKDTree(cen), tri[:, 0], tri[:, 1], tri[:, 2],
                float(np.linalg.norm(tri - cen[:, None], axis=2).max())) if len(tri) else None

    surf = face_tree(np.concatenate([coloured(parts[k]) for k in range(n_blobs)] or [np.zeros((0, 3, 3))]))

    def wall_from(P, tree):
        """Distance from the points P to the blob-coloured surface `tree`."""
        if tree is None or not len(P):
            return np.inf
        return float(nearest_face_distance(P, tree[0], tree[1], tree[2], tree[3], search + tree[4]).min())

    def shell(T):
        """Distance from the solid T (inside a blob) to the blob-coloured surface."""
        if T.is_empty():
            return np.inf
        return wall_from(arrays(T.refine_to_length(STICK_SAMPLE))[0].astype(np.float64), surf)
    new_blobs, by_part, walls, cut_any, taken, parted = [], [], {}, False, [], set()
    for k in range(n_blobs):
        idx = np.nonzero(part == k)[0]
        blob = parts[k]
        solids, loose = _solids(blob, sliver) if not blob.is_empty() else ([], [])
        rec = dict(part=k + 1, bonds=int(len(idx)), with_ball=0, without_ball=0, skipped=int(len(idx)),
                   moved_volume=0.0, bodies_before=len(solids), bodies_after=len(solids), parted=0)
        if not len(idx) or blob.is_empty():
            for i in idx:
                reason[i] = "its blob part is empty"
            new_blobs.append(blob)
            by_part.append(rec)
            continue
        mesh = trimesh.Trimesh(*arrays(blob), process=False)
        # which faces belong to a cavity shell (a shell of negative volume)
        lab = face_bodies(mesh.faces)
        t = mesh.vertices[mesh.faces]
        vol = np.bincount(lab, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0)
        in_cavity = vol[lab] < 0
        inside = mesh.contains(B[idx])
        for i in idx[~inside]:
            reason[i] = "its atom is not inside its blob"
        cand = idx[inside]
        if len(cand):
            loc, ray, tri_i = mesh.ray.intersects_location(B[cand], -u[cand], multiple_hits=False)
            hit = np.full(len(cand), np.nan)
            hit[ray] = np.linalg.norm(loc - B[cand[ray]], axis=1)
            cav = np.zeros(len(cand), bool)
            cav[ray] = in_cavity[tri_i]
            for j in np.nonzero(np.isnan(hit))[0]:
                reason[cand[j]] = "no blob surface along the bond"
            for j in np.nonzero(cav)[0]:
                reason[cand[j]] = "the bond leaves the blob into a cavity of it"
            ok = ~np.isnan(hit) & ~cav
            cand, hit = cand[ok], hit[ok]
            E[cand] = B[cand] - hit[:, None] * u[cand]
            # just behind E, at least half of the stick's cross-section must be the
            # last part, so a stick never hangs on a film of it
            if len(cand):
                uu = u[cand]
                xa = np.cross(np.where(np.abs(uu[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]), uu)
                xa /= np.linalg.norm(xa, axis=1)[:, None]
                ya = np.cross(uu, xa)
                ang = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
                off = np.concatenate([np.zeros((1, len(cand), 3)), 0.8 * (diameter / 2.0) * (
                    np.cos(ang)[:, None, None] * xa[None] + np.sin(ang)[:, None, None] * ya[None])])
                pts = (E[cand] - 0.05 * uu)[None] + off          # (9, n, 3)
                frac = rest_mesh.contains(pts.reshape(-1, 3)).reshape(len(off), -1).mean(axis=0)
                behind = frac >= 0.5
            else:
                behind = np.zeros(0, bool)
            for i in cand[~behind]:
                reason[i] = "the bond does not leave the blob into the last part"
            cand = cand[behind]
        # each atom's solid: the first, in order, whose box and mesh hold it.
        # A solid's mesh is tested once, for all the atoms in its box still
        # without a solid, and its ray scene goes at once (contains_once)
        home = np.full(nb, -1)
        for j, x in enumerate(solids):
            bb = np.asarray(x.bounding_box(), dtype=np.float64)
            todo = cand[(home[cand] < 0) & np.all((B[cand] >= bb[:3] - 1e-6) & (B[cand] <= bb[3:] + 1e-6), axis=1)]
            if len(todo):
                home[todo[contains_once(trimesh.Trimesh(*arrays(x), process=False), B[todo])]] = j
        for i in cand[home[cand] < 0]:
            reason[i] = "its atom is not inside its blob"
        cand = [i for i in cand if home[i] >= 0]
        shapes = {}
        for i in cand:
            for with_ball in ((True, False) if ball > 0 else (False,)):
                S = stick_shape(E[i], B[i], u[i], diameter, ball if with_ball else 0.0, anchor)
                # only the blob solid that holds the atom is cut: where the stick's
                # root passes another blob, that blob keeps its own
                T, rem = solids[home[i]].split(S)
                sh = shell(T)
                if sh < wall * (1 - 1e-6):
                    reason[i] = f"closer than {wall:g} A to the blob-coloured surface"
                    continue
                pieces = _solids(rem, sliver)[0]
                if not parted_well(pieces, k):
                    reason[i] = cut_why
                    continue
                if len(pieces) > 1:
                    parted.add(i)
                shapes[i] = (S, with_ball)
                walls[i] = min(search, sh)
                status[i], reason[i] = ("stick+ball" if with_ball else "stick"), ""
                break
        # sticks that pass one by one can still split a solid together: drop the later ones
        cut = {}
        for j in range(len(solids)):
            mine = [i for i in cand if home[i] == j and i in shapes]
            while mine:
                Su = mf.Manifold.batch_boolean([shapes[i][0] for i in mine], mf.OpType.Add)
                rem = solids[j] - Su
                if parted_well(_solids(rem, sliver)[0], k):
                    cut[j] = rem
                    # what the sticks take from this solid, and nothing else, goes to the last part
                    taken.append(solids[j] ^ Su)
                    break
                i = mine.pop()
                del shapes[i]
                parted.discard(i)
                status[i], reason[i] = "skipped", cut_why + ", with its neighbours"
        acc = [i for i in idx if i in shapes]
        if acc:
            # each solid loses its own sticks only; the solids do not touch, so
            # the part is put back together without a boolean
            new = concat_manifolds([cut.get(j, x) for j, x in enumerate(solids)] + loose)
            rec["moved_volume"] = float(blob.volume() - new.volume())
            cut_any = True
        else:
            new = blob
        rec["with_ball"] = sum(1 for i in acc if shapes[i][1])
        rec["without_ball"] = sum(1 for i in acc if not shapes[i][1])
        rec["skipped"] = int(len(idx)) - len(acc)
        rec["parted"] = sum(1 for i in acc if i in parted)
        new_blobs.append(new)
        by_part.append(rec)
    infos, final_wall = None, None
    if cut_any:
        new_blobs += [parts[j] for j in range(n_blobs, N - 1)]
        # the last part keeps its own mesh and gains what the sticks took: rebuilt
        # as the whole minus the cut blobs, it came out with zero-volume slivers
        # lying on the blobs' outer faces, which the pads took for the last part
        last = parts[N - 1] + mf.Manifold.batch_boolean(taken, mf.OpType.Add)
        new_parts, infos = finish_parts(new_blobs + [last], sliver, keep_own=True)
        # measured again on the finished parts: the blob faces that are new (the
        # walls of the sticks' holes), sampled densely, to the blob-coloured surface
        walls_final = []
        made_k = {k: [i for i in range(nb) if part[i] == k and status[i] != "skipped"] for k in range(n_blobs)}
        for k in range(n_blobs):
            if not by_part[k]["with_ball"] + by_part[k]["without_ball"]:
                continue
            by_part[k]["bodies_after"] = infos[k]["bodies"]
            V0 = arrays(parts[k])[0]
            V, F = arrays(new_parts[k])
            old = {v.tobytes() for v in np.ascontiguousarray(V0, dtype=np.float32)}
            fresh = ~np.array([v.tobytes() in old for v in np.ascontiguousarray(V, dtype=np.float32)])
            hole = np.asarray(V, dtype=np.float64)[F[fresh[F].any(axis=1)]]
            if len(hole):
                w = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                              [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.float64)
                w /= w.sum(axis=1)[:, None]
                P = np.einsum("pk,fkd->fpd", w, hole).reshape(-1, 3)
                # keep the points on a stick or ball: the faces the cut re-triangulated
                # around a hole are mostly the old blob/last-part boundary, which
                # runs out to the colour line on the surface
                on = np.zeros(len(P), bool)
                ptree = cKDTree(P)
                eps = 0.02
                for i in made_k[k]:
                    a0, b0 = E[i] - anchor * u[i], B[i]    # the cylinder's flat ends
                    R = ball / 2.0 if status[i] == "stick+ball" else 0.0
                    L = float(np.linalg.norm(b0 - a0))
                    sel = np.asarray(ptree.query_ball_point((a0 + b0) / 2.0, L / 2.0 + max(anchor, R) + 0.1),
                                     dtype=np.int64)
                    if not len(sel):
                        continue
                    X = P[sel]
                    ax = (X - a0) @ u[i]
                    rho = np.linalg.norm(X - a0 - ax[:, None] * u[i], axis=1)
                    hit = (ax >= -eps) & (ax <= L + eps) & (rho <= anchor + eps)
                    if R > 0:
                        hit |= np.linalg.norm(X - b0, axis=1) <= R + eps
                    on[sel[hit]] = True
                walls_final.append(wall_from(P[on], face_tree(coloured(new_parts[k]))))
        final_wall = min(walls_final) if walls_final else None
    else:
        new_parts = parts
    depth = np.linalg.norm(B - E, axis=1) if nb else np.zeros(0)
    made = [i for i in range(nb) if status[i] != "skipped"]
    pairs = collections.Counter("%s-%s" % (bonds["blob_atom"][i].split("@")[-1],
                                           bonds["rest_atom"][i].split("@")[-1]) for i in range(nb))
    why = collections.Counter(reason[i] for i in range(nb) if status[i] == "skipped")
    info = dict(diameter=float(diameter), ball=float(ball), wall=float(wall), segments=STICK_SEGMENTS,
                bonds=nb, pairs=dict(sorted(pairs.items())),
                bond_length=[float(length.min()), float(length.max())] if nb else None,
                made=len(made), with_ball=sum(1 for i in made if status[i] == "stick+ball"),
                without_ball=sum(1 for i in made if status[i] == "stick"), skipped=nb - len(made),
                skip_reasons=dict(why), between_blobs=int(bonds.get("between_blobs", 0)),
                cut_necks=G is not None, parted=sum(r["parted"] for r in by_part),
                depth=[float(np.min(depth[made])), float(np.median(depth[made])),
                       float(np.max(depth[made]))] if made else None,
                min_wall=float(min(walls[i] for i in made)) if made else None,
                min_wall_is_bound=bool(made) and min(walls[i] for i in made) >= search,
                final_min_wall=None if final_wall is None or not np.isfinite(final_wall) else float(final_wall),
                parts=by_part, seconds=time.time() - t0,
                records=[dict(blob_atom=bonds["blob_atom"][i], rest_atom=bonds["rest_atom"][i],
                              part=int(part[i]) + 1, length=float(length[i]),
                              depth=None if np.isnan(depth[i]) else float(depth[i]),
                              status=status[i], reason=reason[i]) for i in range(nb)])
    say(f"    sticks: {len(made)} of {nb} bond(s) "
        f"({info['with_ball']} with a ball, {info['without_ball']} without), {nb - len(made)} skipped, "
        f"in {info['seconds']:.0f} s")
    return new_parts, infos, info


# ------------------------------------------------- the last part divided between its chains
def chain_part_labels(label, chains):
    """File-name labels for the last part's chains: rest -> restA, restB; a
    label of several words keeps them apart (A_or_B -> A_or_B_A)."""
    return [safe_tag(f"{label}{'_' if '_' in label else ''}{c or '_blank'}") for c in chains]


def chain_fields(exe, base, job, L, ks, work):
    """The solids that part the last part's chains (--rest-by-chain) at level
    L: the ownership fields a split by these chains peels with, chain k
    against the later ones, made by the same ChimeraX job on the same map.
    job: the chains as parts, with all their atoms in the print, and the
    print's other atoms ("others"), which count in the map only.  The first K
    of ks whose fields are all closed 2-manifolds is taken.  Returns (solids,
    K, the job's manifest)."""
    n, why = len(job["parts"]), []
    for i, K in enumerate(ks, 1):
        man = run_chimerax(exe, dict(base, levels=[L], ks=[K], blobs=False, export_ref=False, peel_only=True, **job),
                           work, "chains" if i == 1 else f"chains_{i}")
        files = man["files"]["fields"][field_key(K)][f"{L:.6f}"]
        solids, bad = [], []
        for lab in ["S1"] + [f"H{k}" for k in range(2, n)]:
            V, F, nd = read_stl(files[lab])
            s = mesh_stats(V, F, nd)
            M = to_manifold_or_none(V, F) if s["clean"] and s["faces"] else None
            if M is None:
                bad.append(f"{lab}: {fmt_mesh(s)}")
            solids.append(M)
        if not bad:
            return solids, K, man
        why.append(f"K {K:g} ({', '.join(bad)})")
        log(f"    K = {K:g} gives no clean boundary between the chains ({', '.join(bad)})"
            + ("; trying the next" if i < len(ks) else ""))
    raise SplitError("--rest-by-chain found no clean boundary between the chains at this contour level: "
                     + "; ".join(why) + ".  Try another --k or another --level")


def divide_last(last, fields, sliver):
    """The last part cut into one part per chain.  fields: the chains' solids
    from chain_fields, one for each chain but the last.  Each part is what is
    left of the last part inside its solid and the last chain gets the
    remainder, as peel() does for the whole, so the parts fill the last part
    exactly and the blobs are not touched.  The cut's fragments go to the
    neighbouring chain's part, or stay with their own when they touch no other
    (finish_parts); shells without volume, which a boolean can leave lying on
    a surface, are dropped.  Returns (parts, finish infos)."""
    # as_original() keeps the shape and drops what the solid remembers of the booleans behind it: with
    # the sticks' history every union with a fragment took seconds (109 s for 48 of them, 6 s without it)
    raw = [P.as_original() for P in peel(last, fields)]
    parts, infos = finish_parts(raw, sliver, own_last=True)
    out = []
    for P, info in zip(parts, infos):
        bodies = P.decompose()
        keep = [b for b in bodies if abs(b.volume()) > FILM_VOLUME]
        info["films"] = len(bodies) - len(keep)
        out.append(concat_manifolds(keep) if keep else P)
    return out, infos


def points_in(M, points, expected):
    """Which points lie inside M.  The quick ray test can miss a point, so
    every answer that is not the expected one is settled by winding number."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points) or M.is_empty():
        return np.zeros(len(points), bool)
    hit = np.asarray(contains_once(trimesh.Trimesh(*arrays(M), process=False), points), dtype=bool)
    doubt = np.nonzero(hit != np.asarray(expected, dtype=bool))[0]
    if len(doubt):
        hit[doubt] = winding_numbers(M, points[doubt]) > 0.5
    return hit


def sticks_by_chain(parts, chains, bonds, records):
    """(sticks that lie in their own chain's part, sticks made), per chain:
    a stick belongs to the chain of the last part's atom of its bond, and is
    looked for 0.2 A before its end at the blob's atom."""
    made = np.array([r["status"] != "skipped" for r in records], dtype=bool)
    chain = np.array([str(x).split(":", 1)[0] for x in bonds["rest_atom"]])
    B = np.asarray(bonds["blob_xyz"], dtype=np.float64).reshape(-1, 3)
    vec = B - np.asarray(bonds["rest_xyz"], dtype=np.float64).reshape(-1, 3)
    tip = B - 0.2 * vec / np.maximum(np.linalg.norm(vec, axis=1), 1e-12)[:, None]
    out = []
    for M, c in zip(parts, chains):
        mine = made & (chain == c)
        out.append((int(points_in(M, tip[mine], np.ones(int(mine.sum()), bool)).sum()), int(mine.sum())))
    return out


def export_stl(V, F, path):
    trimesh.Trimesh(vertices=np.asarray(V, dtype=np.float64), faces=F,
                    process=False).export(str(path))


def splat_views(meshes, colors, views, width=760, height=520):
    """Tiny software renderer: dense surface samples, z-buffered per pixel."""
    rng = np.random.default_rng(0)
    pts, nrm, col = [], [], []
    allV = np.concatenate([V for V, _ in meshes])
    ext = allV.max(0) - allV.min(0)
    tot_area = sum(tri_areas(V, F).sum() for V, F in meshes)
    px = min(width, height) / max(ext.max(), 1e-6) * 0.9
    nsamp = int(min(8e6, max(3e5, 3.0 * tot_area * px * px)))
    for (V, F), c in zip(meshes, colors):
        a = tri_areas(V, F)
        if a.sum() == 0:
            continue
        n = max(1, int(nsamp * a.sum() / tot_area))
        fi = rng.choice(len(F), n, p=a / a.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        t = np.asarray(V, dtype=np.float64)[F[fi]]
        pts.append(t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]))
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nrm.append(fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12))
        col.append(np.tile(np.asarray(c, dtype=np.float64), (n, 1)))
    P, N, C = np.concatenate(pts), np.concatenate(nrm), np.concatenate(col)
    P = P - allV.mean(axis=0)
    images = []
    for elev, azim in views:
        el, az = math.radians(elev), math.radians(azim)
        Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, math.cos(el - math.pi / 2), -math.sin(el - math.pi / 2)],
                       [0, math.sin(el - math.pi / 2), math.cos(el - math.pi / 2)]])
        Rv = Rx @ Rz
        Q, Nq = P @ Rv.T, N @ Rv.T
        lo, hi = Q[:, :2].min(0), Q[:, :2].max(0)
        s = min((width - 20) / max(hi[0] - lo[0], 1e-6), (height - 20) / max(hi[1] - lo[1], 1e-6))
        x = ((Q[:, 0] - lo[0]) * s + 10).astype(np.int64)
        y = ((hi[1] - Q[:, 1]) * s + 10).astype(np.int64)
        light = np.array([-0.35, 0.45, 0.82])
        light /= np.linalg.norm(light)
        shade = 0.28 + 0.72 * np.abs(Nq @ light)
        rgb = np.clip(C * shade[:, None], 0, 1)
        img = np.ones((height, width, 3))
        zbuf = np.full(height * width, -np.inf)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx, yy = np.clip(x + dx, 0, width - 1), np.clip(y + dy, 0, height - 1)
            idx = yy * width + xx
            order = np.lexsort((-Q[:, 2], idx))
            first = np.ones(len(order), bool)
            first[1:] = idx[order][1:] != idx[order][:-1]
            sel = order[first]
            better = Q[sel, 2] > zbuf[idx[sel]]
            sel = sel[better]
            zbuf[idx[sel]] = Q[sel, 2]
            img.reshape(-1, 3)[idx[sel]] = rgb[sel]
        # depth-aware hole fill: a pixel far BEHIND its 3x3 neighbourhood is a
        # gap in the front surface showing a back layer -- take the front colour
        Z = zbuf.reshape(height, width)
        tol = 1.5 / s            # ~1.5 px of depth, in model units
        for _ in range(2):
            Zp = np.pad(Z, 1, constant_values=-np.inf)
            Ip = np.pad(img, ((1, 1), (1, 1), (0, 0)), constant_values=1.0)
            stack_z = np.stack([Zp[dy:dy + height, dx:dx + width]
                                for dy in range(3) for dx in range(3)])
            stack_c = np.stack([Ip[dy:dy + height, dx:dx + width]
                                for dy in range(3) for dx in range(3)])
            k = np.argmax(stack_z, axis=0)
            zfront = np.take_along_axis(stack_z, k[None], 0)[0]
            leak = np.isfinite(zfront) & (Z < zfront - tol)
            if not leak.any():
                break
            cfront = np.take_along_axis(stack_c, k[None, :, :, None], 0)[0]
            img[leak] = cfront[leak]
            Z = np.where(leak, zfront, Z)
        images.append(img)
    return images


def render_preview(meshes, labels, colors, path, title, below=False):
    """Top and oblique views; with below=True (pads), also the view from under
    the bed, where the pads are."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    views = [(90, -90), (25, -60)] + ([(-90, -90)] if below else [])
    names = ("top (print bed = page)", "oblique", "from below the bed")
    imgs = splat_views(meshes, colors, views)
    fig, axs = plt.subplots(1, len(views), figsize=(6.5 * len(views), 5.2), dpi=110)
    for ax, img, lab in zip(axs, imgs, names):
        ax.imshow(img)
        ax.set_title(lab, fontsize=10)
        ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               loc="lower center", ncol=min(len(labels), 6), frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(str(path))
    plt.close(fig)


def srgb_to_linear(c):
    """One sRGB channel in 0-1 as the linear value glTF colours are read as."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def export_glb(meshes, labels, colors, path):
    """One matte material per part, in the PNG preview's colours.

    glTF reads a material's baseColorFactor, like vertex colours, as LINEAR
    values, and a primitive with no material gets the specification's default,
    which is fully metallic.  Writing the sRGB colours as vertex colours on
    bare primitives therefore showed the parts as tinted metal, paler than the
    PNG.  Each part now carries a non-metallic material whose colour is the
    sRGB colour converted to linear, set exactly on the written tree (trimesh
    keeps material colours as 8-bit values), and vertex normals, so viewers
    shade the surface smoothly as the PNG does."""
    import trimesh                          # already loaded by _import_mesh_libs
    scene = trimesh.Scene()
    exact = {}
    for (V, F), lab, c in zip(meshes, labels, colors):
        tm = trimesh.Trimesh(vertices=np.asarray(V, dtype=np.float64), faces=F, process=False)
        linear = [srgb_to_linear(float(x)) for x in c[:3]] + [1.0]
        exact[lab] = linear
        tm.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=lab, baseColorFactor=linear, metallicFactor=0.0, roughnessFactor=0.8))
        scene.add_geometry(tm, node_name=lab, geom_name=lab)

    def exact_colors(tree):
        for material in tree.get("materials", []):
            if material.get("name") in exact:
                material.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = exact[material["name"]]

    scene.export(str(path), file_type="glb", include_normals=True, tree_postprocessor=exact_colors)


def pct(x):
    return f"{100 * x:+.4f} %"


# ================================================================== pipeline
def nearest_first(levels, guess, check):
    """Blob mode's level scan: check(L) -> record for the levels nearest the
    guess first, stopping at the first distance where one is accepted, since
    choose() takes the accepted level nearest the guess.  Returns (records in
    level order, how many levels were left unchecked)."""
    order = sorted(levels, key=lambda x: (round(abs(x - guess), 9), x))
    recs = []
    for n_done, L in enumerate(order):
        if any(r["accepted"] for r in recs) and \
                round(abs(L - guess), 9) > round(abs(recs[-1]["level"] - guess), 9):
            return sorted(recs, key=lambda r: r["level"]), len(order) - n_done
        recs.append(check(L))
    return sorted(recs, key=lambda r: r["level"]), 0


def choose(records, guess):
    ok = [r for r in records if r.get("accepted")]
    if not ok:
        return None
    return sorted(ok, key=lambda r: (round(abs(r["level"] - guess), 9),
                                     r.get("pinch_total", 0), r["level"]))[0]


def scan_table(records, N, expected_whole, blobs=False):
    if not records:
        return "  (no candidate levels)"
    own = [f"B{i}" for i in range(1, N)] if blobs else [f"S{i}" for i in range(1, N + 1)]
    peeling = [] if blobs else [f"H{k}" for k in range(2, N)]
    heads = ["level", "whole"] + own + peeling + ["parts", "pinch", "sum", "verdict"]
    rows = []
    for r in records:
        row = [f"{r['level']:.4f}", fmt_mesh(r["whole"], expected_whole)]
        for lab in own:
            s = r["fields"].get(lab)
            row.append(fmt_mesh(s, s.get("expected_bodies")) if s else "-")
        for lab in peeling:
            s = r["fields"].get(lab)
            row.append(fmt_mesh(s) if s else "-")
        if "parts" in r:
            row += ["/".join(str(p["bodies"]) for p in r["parts"]), str(r["pinch_total"]),
                    f"{100 * r['sum_err']:+.4f}%"]
        else:
            row += ["-", "-", "-"]
        row.append("ACCEPT" if r["accepted"] else "reject")
        rows.append(row)
    w = [max([len(h)] + [len(x[i]) for x in rows]) for i, h in enumerate(heads)]
    out = ["  " + "  ".join(h.ljust(w[i]) for i, h in enumerate(heads))]
    out += ["  " + "  ".join(c.ljust(w[i]) for i, c in enumerate(row)) for row in rows]
    return "\n".join(out)


def no_level_hint(records, selections=False):
    reasons = " ".join(x for r in records for x in r["reasons"])
    tips = []
    if re.search(r"part \d+: empty", reasons):
        tips.append("a smaller --dust (a part is so small that the whole loses it)")
    if re.search(r"\b(sum|void|overlap)\b|part \d+: \d+ pieces", reasons):
        tips.append("a finer grid (--grid 0.25, slower): at fine molmap resolutions the colour "
                    "interface needs more voxels")
    if "whole:" in reasons:
        tips.append("--level-guess near a clean row, or a finer --level-step 0.001 (the whole "
                    "must have one piece per separate molecule)")
    if re.search(r"[SB]\d+: \d+pc", reasons):
        tips.append("--allow-multi-shell if a part is genuinely in several pieces")
    tips.append("a different part order (the order of the --part values)" if selections
                else "a different part order (--parts)")
    return "no contour level passed every check.  Try " + "; or ".join(tips) + "."


def software_versions():
    """Python's and the mesh libraries' versions: the same STLs are only
    promised for the same ones (and the same ChimeraX)."""
    from importlib import metadata
    found = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "trimesh", "manifold3d"):
        try:
            found[name] = metadata.version(name)
        except Exception:
            found[name] = getattr(sys.modules.get(name), "__version__", "?")
    return found


def _tool_logdir(d):
    return d.is_dir() and any(d.glob("params_*.json")) and any(d.glob("chimerax_job_*.py"))


def previous_outputs(out, tag, pdb, names=()):
    """This tool's earlier outputs for this tag in `out` -- nothing else: the
    files listed by the previous report, the exact output-name patterns, the
    `names` this run is about to write (a part named by --part has no fixed
    pattern), this tag's log folders, and (v1.1 layout) a work/ folder
    holding this tool's jobs for the same structure."""
    listed = set()
    rep = out / f"{tag}_report.json"
    if rep.is_file():
        try:
            listed = {Path(f).name for f in json.loads(rep.read_text()).get("files", [])
                      if Path(f).parent == out}
        except Exception:
            listed = set()
    listed |= set(names)
    pat = re.compile(rf"^{re.escape(tag)}_(p\d+_chains?[^_/]+\.stl|whole\.stl|pads\.stl|"
                     rf"preview\.(png|glb)|report\.(txt|json))$")
    items = [p for p in sorted(out.iterdir()) if p.is_file() and (p.name in listed or pat.match(p.name))]
    items += [out / d for d in (f"{tag}_work", f"{tag}_work_failed") if _tool_logdir(out / d)]
    for d in ("work", "work_failed"):
        q = out / d
        if _tool_logdir(q):
            try:
                if any(json.loads(f.read_text()).get("pdb") == str(pdb) for f in q.glob("params_*.json")):
                    items.append(q)
            except Exception:
                pass
    return items


def aside_name(out, stamp):
    dest, k = out / f"_previous_{stamp}", 1
    while dest.exists():
        dest, k = out / f"_previous_{stamp}_{k}", k + 1
    return dest


def save_work(work, dest, keep_scan, stamp):
    """Copy the ChimeraX jobs/params/logs, re-pointed at their new home so a
    job can be re-run from there.  Only a folder this tool made is replaced."""
    if dest.exists():
        if _tool_logdir(dest):
            shutil.rmtree(dest)
        else:
            dest = dest.with_name(f"{dest.name}_{stamp}")
    dest.mkdir(parents=True, exist_ok=True)
    for f in work.glob("*"):
        if f.is_file():
            if f.suffix in (".py", ".json"):
                (dest / f.name).write_text(f.read_text().replace(str(work), str(dest)))
            else:
                shutil.copy2(f, dest / f.name)
        elif keep_scan and f.is_dir():
            shutil.copytree(f, dest / f.name, dirs_exist_ok=True)
    return dest


LAST_LOG_DIR = None


def pipeline(a):
    global LAST_LOG_DIR
    t_start = time.time()
    _import_mesh_libs()
    given = Path(a.structure).expanduser().absolute()      # names follow the path as given
    pdb = given.resolve()
    if not pdb.exists():
        raise SplitError(f"structure file not found: {given}")
    exclude_solvent = not a.keep_solvent
    info = read_structure(pdb, exclude_solvent)
    all_ids = [c["id"] for c in info["chains"]]
    if not all_ids:
        raise SplitError(f"no atoms found in {pdb.name}")
    available = [c for c in all_ids if c.strip()]
    notes = []
    selections = None
    if getattr(a, "part", None):
        if a.parts or a.chains:
            raise SplitError("give the parts either as chains (--parts / --chains) or as atom "
                             "selections (--part), not both")
        selections = parse_selection_parts(a.part, getattr(a, "selection_syntax", "chimerax"))
        parts = [[f"P{i}"] for i in range(1, len(selections) + 1)]   # one id per part
    elif a.parts:
        parts = parse_parts(a.parts, available)
    elif a.chains:
        parts = parse_parts([c for c in re.split(r"[,\s]+", a.chains) if c], available)
    else:
        if len(available) < 2:
            raise SplitError("need at least two chains with an ID to split"
                             + (" (atoms with a blank chain ID cannot be selected)"
                                if len(available) < len(all_ids) else ""))
        parts = parse_parts(available, available)
    if selections is None:
        blank_atoms = sum(c["atoms"] for c in info["chains"] if not c["id"].strip())
        if blank_atoms:
            notes.append(f"{blank_atoms} atom(s) with a BLANK chain ID are left out "
                         f"(ChimeraX cannot select a blank chain)")
        used = {c for p in parts for c in p}
        left = [c for c in available if c not in used]
        if left:
            notes.append(f"chain(s) {' '.join(left)} are in no part and are LEFT OUT of the print")
    N = len(parts)
    pads = bool(getattr(a, "pads", False))
    if pads and not getattr(a, "blobs", False):
        raise SplitError("--pads goes with --blobs: the pads go under blob parts")
    sticks = bool(getattr(a, "sticks", False))
    if sticks and not getattr(a, "blobs", False):
        raise SplitError("--sticks goes with --blobs: the sticks go into blob parts")
    if sticks and selections is None:
        raise SplitError("--sticks follows the bonds between atom-selection parts: give the parts "
                         "with --part")
    by_chain = bool(getattr(a, "rest_by_chain", False))
    if by_chain and not getattr(a, "blobs", False):
        raise SplitError("--rest-by-chain goes with --blobs: it divides the part around the blobs")
    division = None                         # how the last part is divided between its chains
    if by_chain and selections is None:
        if len(parts[-1]) > 1:
            division = dict(chains=list(parts[-1]), labels=[part_label([c]) for c in parts[-1]],
                            job=dict(parts=[[c] for c in parts[-1]], others=[c for p in parts[:-1] for c in p]))
        else:
            notes.append(f"--rest-by-chain: the last part, P{N}, is one chain ({parts[-1][0]}): nothing to divide")
    if not (by_chain and selections):       # (a selection's chains are known once ChimeraX has read it)
        notes += filament_note(N - 1 + len(division["chains"]) if division else N, pads)
    tag = safe_tag(a.tag) if a.tag else default_tag(given, a.resolution)
    out = Path(a.out).expanduser().resolve() if a.out else Path.cwd() / tag
    try:                                    # a set made before 1.7.0 kept the PDB frame by default
        prev_rep = json.loads((out / f"{tag}_report.json").read_text())
        if a.lay_flat and prev_rep.get("lay_flat") is False:
            notes.append(f"the earlier {tag} set here is in the PDB frame; this one is laid flat "
                         f"(the default since 1.7.0) -- add --no-lay-flat to rebuild it as it was")
    except (OSError, ValueError, AttributeError):
        pass
    if out.exists() and not out.is_dir():
        raise SplitError(f"output path {out} exists and is not a folder")
    exe = find_chimerax(a.chimerax)
    chimera_exe = (find_chimera(getattr(a, "chimera", None))
                   if selections and selections[0]["syntax"] == "chimera" else None)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SplitError(f"cannot create the output folder {out}: {e}")
    res, grid, dust = float(a.resolution), float(a.grid), float(a.dust)
    strict = not a.allow_multi_shell
    try:                                    # the preview colours; the STLs carry none
        palette = check_palette(getattr(a, "palette", None))
    except ValueError as e:
        raise SplitError(str(e))
    pal = part_colors(palette)
    doc_point = abs(res - DOC_RESOLUTION) < 1e-9 and abs(grid - DOC_GRID) < 1e-9
    k0 = DOC_K * (res / DOC_RESOLUTION) * (DOC_GRID / grid)
    k_list = parse_k_list(a.k_list) if a.k_list else None
    blobs = bool(getattr(a, "blobs", False))
    if getattr(a, "blob_skin", None) is not None and not blobs:
        notes.append("--blob-skin is used only with --blobs")
    a.blob_skin = DEFAULT_BLOB_SKIN if getattr(a, "blob_skin", None) is None else float(a.blob_skin)
    if pads and a.blob_skin == 0:
        notes.append("--pads with --blob-skin 0: the last part's film covers most of the blobs' outward "
                     "faces, so few blob faces count as touching the support and few pads are made -- keep "
                     "the default skin for pads")
    if not pads and (getattr(a, "support_angle", None) is not None or
                     getattr(a, "pad_thickness", None) is not None):
        notes.append("--support-angle and --pad-thickness are used only with --pads")
    a.support_angle = DEFAULT_SUPPORT_ANGLE if getattr(a, "support_angle", None) is None \
        else float(a.support_angle)
    a.pad_thickness = DEFAULT_PAD_THICKNESS if getattr(a, "pad_thickness", None) is None \
        else float(a.pad_thickness)
    if not sticks and any(getattr(a, x, None) is not None
                          for x in ("stick_diameter", "stick_ball", "stick_wall")):
        notes.append("--stick-diameter, --stick-ball and --stick-wall are used only with --sticks")
    a.stick_diameter = DEFAULT_STICK_DIAMETER if getattr(a, "stick_diameter", None) is None \
        else float(a.stick_diameter)
    a.stick_ball = DEFAULT_STICK_BALL if getattr(a, "stick_ball", None) is None else float(a.stick_ball)
    a.stick_wall = DEFAULT_STICK_WALL if getattr(a, "stick_wall", None) is None else float(a.stick_wall)
    if sticks and 0 < a.stick_ball <= a.stick_diameter:
        raise SplitError(f"--stick-ball {a.stick_ball:g} must be larger than --stick-diameter "
                         f"{a.stick_diameter:g}, or 0 for sticks without balls")
    # the K of the boundary between the last part's chains: as given, or K0 and,
    # where that gives no clean shapes, the K scan's other values, nearest first
    k_rest = [float(a.k)] if a.k is not None else \
        [round(k0 * f, 2) for f in sorted(K_SCAN_FACTORS, key=lambda f: (abs(f - 1.0), f))]
    if blobs:                               # blob parts are their own molmaps: no K
        k_mode, ks = "none", []
        if by_chain and (a.k_scan or k_list):
            notes.append("--k-scan and --k-list are not used with --blobs; --k sets the K of --rest-by-chain")
        elif not by_chain and (a.k is not None or a.k_scan or k_list):
            notes.append("--k, --k-scan and --k-list are not used with --blobs: blob parts need no K")
    elif a.k is not None:
        k_mode, ks = "given", [float(a.k)]
    elif a.k_scan or k_list or not doc_point:
        k_mode, ks = "scanned", (k_list or sorted({round(k0 * f, 2) for f in K_SCAN_FACTORS}))
    else:
        k_mode, ks = "documented", [DOC_K]
    # selection mode learns its atoms from ChimeraX first; _pipeline analyses them
    mol = analyse_molecules(info, parts, res, dust) if selections is None else None
    n_mol = mol["n"] if mol else None
    clusters = mol["clusters"] if mol else [1] * N
    closest = mol["closest"] if mol else None
    gone = collections.OrderedDict()
    for chs, n_at in (mol["removed"] if mol else []):
        g = gone.setdefault("+".join(chs), [0, 0])
        g[0] += 1
        g[1] += n_at
    for chs, (n_m, n_at) in gone.items():
        notes.append(f"{n_m} separate molecule(s) of chain(s) {chs} ({n_at} heavy atoms) "
                     f"{'is' if n_m == 1 else 'are'} smaller than the dust size and will not print")
    dusted_chains = {c for chs, _ in (mol["removed"] if mol else []) for c in chs}
    shown_parts, shown_clusters = parts, clusters
    if division:                            # each chain's own part, in the last part's place
        shown_parts = parts[:-1] + division["job"]["parts"]
        shown_clusters = analyse_molecules(info, shown_parts, res, dust)["clusters"]
        division["clusters"] = shown_clusters[N - 1:]
    for i, (p, cl) in enumerate(zip(shown_parts, shown_clusters), 1):
        if cl > 1:
            notes.append(f"P{i} ({'+'.join(p)}) has {cl} separate atom clusters (a chain break?) -- "
                         f"it may print as up to {cl} pieces")
    sliver = SLIVER_VOXELS * grid ** 3
    for d in (f"{tag}_work", f"{tag}_work_failed"):
        if (out / d).exists() and not _tool_logdir(out / d):
            raise SplitError(f"{out / d} exists and was not made by this tool -- rename it, or use "
                             f"another --tag / --out")
    if (out / f".{tag}_incoming").exists() and not (out / f".{tag}_incoming").is_dir():
        raise SplitError(f"remove the file {out / f'.{tag}_incoming'} (the tool stages its outputs there)")
    try:
        with tempfile.NamedTemporaryFile(dir=out):
            pass
    except OSError as e:
        raise SplitError(f"cannot write into the output folder {out}: {e}")

    log(f"multicolor_split {__version__}")
    log(f"structure  {given}" + (f"  (-> {pdb})" if pdb != given else ""))
    log(f"           {info['fmt']}, {info['n_models']} model(s); chains "
        + ", ".join(f"{c['id'] if c['id'].strip() else repr(c['id'])} ({c['atoms']} atoms, "
                    f"{c['residues']} res)" for c in info["chains"]))
    if selections is None:
        log(f"parts      " + "  ".join(f"P{i}={'+'.join(p)} ({pal[(i - 1) % len(pal)][0]})"
                                     for i, p in enumerate(shown_parts, 1)))
        if division:
            log(f"           {last_names(N, len(division['chains']))}: the last part, {'+'.join(parts[-1])}, "
                f"divided between its chains")
    else:
        log("parts      " + "  ".join(f"P{i}={s['label']} ({pal[(i - 1) % len(pal)][0]})"
                                     for i, s in enumerate(selections, 1)))
        for i, s in enumerate(selections, 1):
            log(f"           P{i} = {s['spec']}")
        log(f"selections {'Chimera' if chimera_exe else 'ChimeraX'} convention"
            + (f", read by Chimera ({chimera_exe})" if chimera_exe else "")
            + ("; atoms two parts share go to the earlier part"
               if getattr(a, "overlap", "first") == "first" else "; atoms shared by two parts are an error"))
    if palette != "default":
        log(f"palette    {palette}")
    if n_mol:
        log(f"molecules  {n_mol} separate piece(s) expected (heavy atoms within {CONTACT_CUTOFF:g} A "
            f"form one)" + (f"; closest approach between separate molecules {closest:.2f} A"
                            if closest else ""))
    for n_ in notes:
        log(f"note       {n_}")
    log(f"tag        {tag}")
    log(f"output     {out}")
    log(f"chimerax   {exe}")
    log(f"molmap     resolution {res:g} A, gridSpacing {grid:g} A, dust {dust:g} A, "
        f"surfaces at voxel step 1")
    if grid > DOC_GRID + 1e-9:
        log(f"WARNING    gridSpacing {grid:g} > {DOC_GRID:g} A: the colour interface cannot "
            f"be resolved finer than one voxel")

    base = dict(pdb=str(pdb), parts=parts, resolution=res, grid=grid, dust=dust,
                exclude_solvent=exclude_solvent, exclude_hydrogens=bool(a.no_hydrogens),
                level_guess=a.level_guess, span=float(a.span), step=float(a.step),
                levels=None, ks=None, export_ref=True, guess_only=False,
                blobs=blobs, blob_skin=a.blob_skin)
    work = Path(tempfile.mkdtemp(prefix="multicolor_"))
    state = dict(retired=False, stamp=time.strftime("%Y%m%d-%H%M%S"), stage=None)
    ctx = dict(pdb=pdb, given=given, info=info, parts=parts, N=N, tag=tag, out=out, exe=exe,
               res=res, grid=grid, dust=dust, strict=strict, work=work, base=base,
               k_mode=k_mode, ks=ks, k0=k0, notes=notes, t_start=t_start, state=state,
               n_mol=n_mol, mol=mol, clusters=clusters, closest=closest, sliver=sliver,
               dusted_chains=dusted_chains, palette=palette, pal=pal,
               selections=selections, chimera_exe=chimera_exe, blobs=blobs, sticks=sticks,
               pads=pads, by_chain=by_chain, division=division, k_rest=k_rest)
    try:
        return _pipeline(a, ctx)
    finally:
        if state["stage"] is not None:              # unfinished: never leave half a set
            shutil.rmtree(state["stage"], ignore_errors=True)
        try:
            LAST_LOG_DIR = save_work(work, out / (f"{tag}_work" if state["retired"]
                                                  else f"{tag}_work_failed"),
                                     a.keep_scan, state["stamp"])
        except Exception as e:                            # never mask the real outcome
            log(f"(could not save the logs: {e})")
        shutil.rmtree(work, ignore_errors=True)


def resolve_selections(a, c):
    """Selection mode: fix every part's atoms once, before any map is made.
    Chimera evaluates Chimera-convention specs; ChimeraX evaluates its own and
    applies the rules shared by both -- solvent and hydrogens excluded as
    asked, an atom two parts select given to the earlier part, rest filling
    in -- and reports each part's atom indices, which every later ChimeraX
    job maps exactly.  The molecule analysis then runs on those atoms."""
    sels, work, notes = c["selections"], c["work"], c["notes"]
    first_note = len(notes)                 # the notes before this step are already logged
    chimera = c.get("chimera_exe")
    log(f"\n[0] selecting each part's atoms ({'Chimera' if chimera else 'ChimeraX'} convention)")
    payload = [dict(label=s["label"], spec=s["spec"], kind=s["kind"], syntax=s["syntax"],
                    hint=convention_hint(s["spec"], s["syntax"]) if s["kind"] == "spec" else "")
               for s in sels]
    if chimera:
        cman = run_chimera(chimera, c["pdb"], [s["spec"] for s in sels if s["kind"] == "spec"], work,
                           [f"P{k} ({s['label']})" for k, s in enumerate(sels, 1) if s["kind"] == "spec"])
        found = iter(cman["keys"])
        for p in payload:
            if p["kind"] == "spec":
                p["keys"] = next(found)
        c["chimera_version"] = cman.get("chimera_version")
    man = run_chimerax(c["exe"], dict(c["base"], mode="select", selections=payload,
                                      overlap=getattr(a, "overlap", "first"),
                                      **({"bonds": True} if c.get("sticks") else {}),
                                      **({"rest_by_chain": True} if c.get("by_chain") else {})), work, "select")
    sel = man["selection"]
    if c.get("sticks"):
        c["bonds"] = sel.get("bonds") or dict(part=[], blob_atom=[], rest_atom=[], blob_xyz=[],
                                              rest_xyz=[], between_blobs=0)
    for k, (s, r) in enumerate(zip(sels, sel["parts"]), 1):
        s.update(n_selected=r["selected"], n_atoms=r["n_atoms"], lost=r["lost"],
                 not_found=r["not_found"])
        log(f"    P{k} {s['label']:10s} {r['n_atoms']:7d} atoms" +
            (f"  ({r['selected']} selected; " + ", ".join(
                f"{n} kept by P{int(j) + 1}" for j, n in sorted(r["lost"].items(), key=lambda t: int(t[0])))
             + ")" if r["lost"] else ""))
    for sh in sel["shared"]:
        notes.append(f"P{sh['earlier'] + 1} ({sels[sh['earlier']]['label']}) and P{sh['later'] + 1} "
                     f"({sels[sh['later']]['label']}) both select {sh['count']} atom(s), e.g. "
                     f"{', '.join(sh['examples'][:3])}: the earlier part, P{sh['earlier'] + 1}, keeps them")
    for k, s in enumerate(sels, 1):
        if s.get("not_found"):
            notes.append(f"P{k} ({s['label']}): {s['not_found']} atom(s) Chimera selected are not in "
                         f"the structure ChimeraX read and are left out")
    if chimera and sel.get("names_twice"):
        notes.append(f"{sel['names_twice']} chain:residue@atom name(s) occur more than once in the "
                     f"structure, e.g. {', '.join(sel['names_twice_examples'][:3])}: a part whose "
                     f"Chimera selection names one takes every atom of that name")
    if sel["unassigned"]:
        notes.append(f"{sel['unassigned']} atom(s) are in no part and are LEFT OUT of the print, e.g. "
                     f"{', '.join(sel['unassigned_examples'][:3])} -- add a rest part to take them")
    c["base"] = dict(c["base"], part_atoms=[r["indices"] for r in sel["parts"]],
                     part_fingerprints=[r["fingerprint"] for r in sel["parts"]])
    at = sel["atoms"]
    owner = np.asarray(at["part"], dtype=np.int64)
    xyz = np.asarray(at["coords"], dtype=np.float64).reshape(-1, 3)
    is_h = np.asarray(at["is_h"], dtype=bool)
    ids = [f"P{k}" for k in range(1, len(sels) + 1)]
    info = dict(chains=[dict(id=ids[k], atoms=int((owner == k).sum()), xyz=xyz[owner == k],
                             is_h=is_h[owner == k]) for k in range(len(sels))])
    mol = analyse_molecules(info, c["parts"], c["res"], c["dust"])
    division, shown = None, [(sels[k]["label"], cl) for k, cl in enumerate(mol["clusters"])] if mol else []
    if c.get("by_chain"):                   # the last part's chains, now that its atoms are known
        last, groups = len(sels) - 1, sel["last_chains"]["groups"]
        chains = [g["chain"] for g in groups]
        if len(chains) > 1:
            chain_of = np.asarray(at["chain"])
            cids = [f"C{j}" for j in range(1, len(chains) + 1)]
            mol2 = analyse_molecules(dict(chains=info["chains"][:last] + [
                dict(id=i, atoms=g["n_last"], xyz=xyz[(owner == last) & (chain_of == g["chain"])],
                     is_h=is_h[(owner == last) & (chain_of == g["chain"])]) for i, g in zip(cids, groups)]),
                c["parts"][:last] + [[i] for i in cids], c["res"], c["dust"])
            division = dict(chains=chains, labels=chain_part_labels(sels[last]["label"], chains),
                            n_atoms=[g["n_last"] for g in groups],
                            clusters=mol2["clusters"][last:] if mol2 else [1] * len(chains),
                            job=dict(parts=[[i] for i in cids], part_atoms=[g["indices"] for g in groups],
                                     part_fingerprints=[g["fingerprint"] for g in groups],
                                     others=sel["last_chains"]["others"]))
            shown = shown[:last] + list(zip(division["labels"], division["clusters"]))
            log(f"    P{last + 1} {sels[last]['label']} is divided between its chains: " + ", ".join(
                f"P{last + j} {lab} ({n} atoms, {c['pal'][(last + j - 1) % len(c['pal'])][0]})"
                for j, (lab, n) in enumerate(zip(division["labels"], division["n_atoms"]), 1)))
        else:
            notes.append(f"--rest-by-chain: the last part, P{last + 1} ({sels[last]['label']}), is all of one chain "
                         f"({chains[0] or 'with a blank ID'}): nothing to divide")
        notes += filament_note(last + max(1, len(chains)), c.get("pads"))
    c.update(division=division, mol=mol, n_mol=mol["n"] if mol else None, clusters=mol["clusters"] if mol else [1] * len(sels),
             closest=mol["closest"] if mol else None,
             dusted_chains={x for chs, _ in (mol["removed"] if mol else []) for x in chs})
    gone = collections.OrderedDict()
    for chs, n_at in (mol["removed"] if mol else []):
        g = gone.setdefault("+".join(chs), [0, 0])
        g[0] += 1
        g[1] += n_at
    for chs, (n_m, n_at) in gone.items():
        notes.append(f"{n_m} separate molecule(s) of part(s) {chs} ({n_at} heavy atoms) "
                     f"{'is' if n_m == 1 else 'are'} smaller than the dust size and will not print")
    for k, (lab, cl) in enumerate(shown, 1):
        if cl > 1:
            notes.append(f"P{k} ({lab}) has {cl} separate atom clusters -- "
                         f"it may print as up to {cl} pieces")
    if c["n_mol"]:
        log(f"molecules  {c['n_mol']} separate piece(s) expected (heavy atoms within "
            f"{CONTACT_CUTOFF:g} A form one)" + (f"; closest approach between separate molecules "
                                                 f"{c['closest']:.2f} A" if c["closest"] else ""))
    for n_ in notes[first_note:]:
        log(f"note       {n_}")


def _pipeline(a, c):
    if c.get("selections"):
        resolve_selections(a, c)
    pdb, info, parts, N, tag, out, exe = (c[k] for k in ("pdb", "info", "parts", "N", "tag", "out", "exe"))
    res, grid, dust, strict, work, base = (c[k] for k in ("res", "grid", "dust", "strict", "work", "base"))
    k_mode, ks, k0, notes, t_start, state = (c[k] for k in ("k_mode", "ks", "k0", "notes", "t_start", "state"))
    n_mol, mol, clusters, closest, sliver = (c[k] for k in ("n_mol", "mol", "clusters", "closest", "sliver"))
    palette, pal = c["palette"], c["pal"]
    guess = a.level_guess
    k_records = []
    cx_version = None

    # ---- phase 1 (only when K has to be found): fields at the guess level only
    blobs = c.get("blobs")
    pads = bool(blobs) and bool(getattr(a, "pads", False))   # (checked in pipeline())
    sticks = bool(blobs) and bool(getattr(a, "sticks", False))
    division = c.get("division") if blobs else None          # --rest-by-chain
    n_last = len(division["chains"]) if division else 1
    LAST = last_names(N, n_last)            # the last part in the texts: P3, or P3-P4 once divided
    by_chain_ = ", divided between its chains" if division else ""
    if blobs:
        K = None
        log(f"\n[1] blob parts: {blob_names(N, n_last)} the whole minus "
            f"{'it' if N == 2 else 'them'}{by_chain_} -- no K" + (f"; a skin of {LAST} estimated thinner than "
                                                        f"{a.blob_skin:g} A over a blob goes to the "
                                                        f"blob where its density exceeds the other "
                                                        f"atoms' together" if a.blob_skin > 0 else ""))
    elif k_mode == "scanned":
        log(f"\n[1] K scan at the level guess: K = {', '.join(f'{k:g}' for k in ks)}"
            f"   (K0 = {k0:.3g}, the per-voxel equivalent of K=16 @ res 4 / grid 0.5)")
        lv = [a.level] if a.level is not None else None
        man = run_chimerax(exe, dict(base, levels=lv, guess_only=True, ks=ks), work, "kscan")
        cx_version = man.get("chimerax_version")
        if a.level is not None and a.level >= man["T_max"]:
            raise SplitError(f"pinned level {a.level:.10g} is above the map maximum "
                             f"({man['T_max']:.4g}): there is no surface.  Drop --level to scan.")
        guess = man["guess"] if a.level is None else a.level
        Lk = man["levels"][0]
        for K in ks:
            r = evaluate(man["files"], Lk, K, N, strict, None, clusters, sliver, construct=False)
            r["field_reasons"] = [x for x in r["reasons"] if not x.startswith("whole")]
            k_records.append(r)
            whole_bad = len(r["field_reasons"]) < len(r["reasons"])
            log(f"    K={K:<6g} fields: " + ("clean" if not r["field_reasons"]
                                              else "; ".join(r["field_reasons"]))
                + ("   (the whole itself is not clean at this level)" if whole_bad else ""))
        good = [r["k"] for r in k_records if not r["field_reasons"]]
        if good:
            # K0 is the per-voxel equivalent of the validated K = 16; take it
            # if its fields are clean, else the nearest clean candidate (lower
            # wins a tie: tearing is the high-K failure).  Every extra unit of
            # K only widens the clearance the complement inherits.
            K = min(good, key=lambda k: (abs(k - k0), k))
            log(f"    -> K = {K:g} (clean candidate nearest K0 = {k0:.3g})")
        else:
            K = round(k0, 2)
            log(f"    -> no K gave clean fields at this level; using K0 = {K:g} and "
                f"letting the level scan decide")
    else:
        K = ks[0]
        log(f"\n[1] K = {K:g} ({'given' if k_mode == 'given' else 'documented value for res 4 / grid 0.5'})")
    k_text = "blob parts" if K is None else f"K = {K:g}"

    # ---- phase 2: level scan (or the pinned level)
    pinned = a.level is not None
    if pinned:
        log(f"\n[2] pinned level {a.level:.10g} -- checking it")
        man = run_chimerax(exe, dict(base, levels=[a.level], ks=[K]), work, "level")
        guess = a.level
    else:
        g = f"{guess:.4f}" if guess is not None else "molmap auto level"
        log(f"\n[2] level scan: {g} +/- {a.span:g} in {a.step:g} steps, {k_text}")
        man = run_chimerax(exe, dict(base, level_guess=guess, ks=[K]), work, "level")
        guess = man["guess"]
    cx_version = man.get("chimerax_version") or cx_version
    auto_level = man["auto_level"]
    steps = "/".join("x".join(map(str, s)) for s in man.get("export_steps", [])) or "?"
    log(f"    molmap auto level {auto_level:.5f}; additivity |sum(parts) - whole| max "
        f"{man['additivity_max_abs']:.1e}; every surface exported at step {steps}")
    files, vox = man["files"], dict(man["voxel_counts"])
    levels = list(man["levels"])
    protected = list(man.get("dust_protected", []))
    for p_ in protected:
        what, at = p_.rsplit("@", 1)
        if "part piece" in what:
            log(f"    note: at {float(at):.4f} dust would have removed a piece of the whole that "
                f"carries a part -- kept")

    held = {}                               # the best candidate's built objects so far

    def scan(levels):
        counts = whole_counts(files, levels)
        n_whole, basis = expected_pieces(counts, guess, n_mol, pinned)
        def check(L):
            r = evaluate(files, L, K, N, strict, n_whole, clusters, sliver, force=pinned)
            built = r.pop("_built", None)
            if built is not None and (r["accepted"] or pinned):
                rank = (round(abs(L - guess), 9), r.get("pinch_total", 0), L)   # = choose()
                if "rank" not in held or rank < held["rank"]:
                    held.update(rank=rank, level=L, built=built)
            log(f"    level {L:.4f}: " + ("ACCEPT" if r["accepted"] else "reject")
                + ("" if r["accepted"] else "  (" + "; ".join(r["reasons"]) + ")")
                + (f"  [{r['pinch_total']} pinch edges after welding]" if "parts" in r else ""))
            return r

        if blobs:                           # nearest the guess first: the nearest clean level wins
            recs, skipped = nearest_first(levels, guess, check)
            if skipped:
                log(f"    ({skipped} level(s) further from the guess not checked: the nearest clean "
                    f"level wins)")
        else:
            recs = [check(L) for L in levels]
        return recs, n_whole, basis

    records, n_whole, basis = scan(levels)
    log(f"    the whole must be {n_whole} piece(s): {basis}" if n_whole else
        "    the whole is not clean at any level")
    best = choose(records, guess)
    if best is None and not pinned and not a.no_widen:
        n2 = int(math.floor(2 * a.span / a.step + 1e-9))
        tried = {round(L, 6) for L in levels}
        more = [round(guess + i * a.step, 6) for i in range(-n2, n2 + 1)]
        more = [L for L in more if L > 0 and round(L, 6) not in tried]
        if more:
            log(f"\n[2b] nothing accepted; widening the scan to +/- {2 * a.span:g} "
                f"({len(more)} more level(s))")
            man2 = run_chimerax(exe, dict(base, levels=more, ks=[K]), work, "widen")
            files["ref"].update(man2["files"]["ref"])
            files["fields"][field_key(K)].update(man2["files"]["fields"][field_key(K)])
            vox.update(man2["voxel_counts"])
            protected += man2.get("dust_protected", [])
            levels = sorted(levels + list(man2["levels"]))
            log("    re-checking the levels against the wider scan, nearest the guess first:"
                if blobs else "    re-checking every level against the wider scan:")
            records, n_whole, basis = scan(levels)
            best = choose(records, guess)
    pinned_fail = False
    if best is None:
        if pinned:
            r = records[0]
            if r.get("parts"):
                best, pinned_fail = r, True
                log("\n    the pinned level does NOT pass every check -- exporting anyway, "
                    "flagged FAIL in the report")
            elif r["whole"]["faces"] == 0:
                raise SplitError(f"pinned level {a.level:.10g} is above the map maximum "
                                 f"({man['T_max']:.4g}): there is no surface.  Drop --level to scan.")
            else:
                raise SplitError(f"pinned level {a.level:.10g} cannot be built "
                                 f"({'; '.join(r['reasons'])}).  Drop --level to let the tool "
                                 f"scan for a clean level.")
        else:
            log("\n" + scan_table(records, N, n_whole, blobs=bool(blobs)))
            raise SplitError(no_level_hint(records, selections=bool(c.get("selections"))))
    L = best["level"]
    log(f"\n    -> level {L:.4f}" + ("  (pinned)" if pinned else
                                    f"  (nearest clean level to the guess {guess:.4f})"))

    # ---- phase 3: build, validate and write everything to a staging folder;
    # it replaces the previous set only once the report is complete
    log("\n[3] building the parts at the chosen level")
    ref, (refV, refF, ref_deg), S, parts_m, pinfo = build_final(
        files, L, K, N, sliver, built=held.get("built") if held.get("level") == L else None)
    held.clear()
    Vw = ref.volume()
    pieces = whole_solids(ref)
    stick_info, shown_before, shown_after, parts_plain = None, None, None, None
    if sticks:
        bonds = c.get("bonds") or {}
        nb_ = len(bonds.get("part", []))
        log(f"    sticks: {nb_} bond(s) from the blobs to P{N}" + (": " + ", ".join(
            f"{n_} {pair}" for pair, n_ in sorted(collections.Counter(
                "%s-%s" % (x.split("@")[-1], y.split("@")[-1])
                for x, y in zip(bonds["blob_atom"], bonds["rest_atom"])).items())) if nb_ else ""))
        shown_before = [area_on_surface(*arrays(P), (refV, refF)) for P in parts_m]
        parts_plain = parts_m                   # the pads are made on these: sticks are an add-on
        parts_m, new_infos, stick_info = make_sticks(parts_m, ref, bonds, N - 1, a.stick_diameter,
                                                     a.stick_ball, a.stick_wall, sliver, log=log,
                                                     necks=bool(getattr(a, "stick_cut_necks", True)))
        shown_after = [area_on_surface(*arrays(P), (refV, refF)) for P in parts_m]
        if stick_info.get("parted"):
            # measured again on the finished parts: sticks that parted merged groups
            # left every group whole -- no piece without an atom, no group in two pieces
            gp_ = np.asarray(bonds["groups"]["part"], dtype=np.int64)
            gg_ = np.asarray(bonds["groups"]["group"], dtype=np.int64)
            gx_ = np.asarray(bonds["groups"]["xyz"], dtype=np.float64).reshape(-1, 3)
            stick_info["group_splits"] = [
                dict(part=k + 1, before=group_splits(parts_plain[k], gx_[gp_ == k], gg_[gp_ == k], sliver),
                     after=group_splits(parts_m[k], gx_[gp_ == k], gg_[gp_ == k], sliver))
                for k in range(N - 1) if stick_info["parts"][k]["parted"]]
        for old, new_ in zip(pinfo, new_infos or []):   # the second pass's fragments add to the first's
            old.update(bodies=new_["bodies"], cavities=new_["cavities"])
            for key in ("slivers", "sliver_volume", "received", "received_volume", "dropped_volume"):
                old[key] += new_[key]
    sels = c.get("selections")
    plabels = [x["label"] for x in sels] if sels else [part_label(p) for p in parts]
    expected = [x["expected_bodies"] for x in best["parts"]]      # the pieces each part may have
    vc = vox.get(f"{L:.6f}")
    vox_share = [v / sum(vc) for v in vc] if vc and sum(vc) else [None] * N   # where each part's density leads
    n_blobs, div_info, sticks_cut_blobs = N - 1, None, parts_plain is not None and parts_plain is not parts_m
    if division:
        # the last part, sticks and all, cut where a split by chains would part them: an add-on after
        # everything else, so the blobs, the pads and the whole are those of the same set without it
        t_div = time.time()
        log(f"    rest by chain: P{N} {plabels[-1]} is cut into " + ", ".join(
            f"P{n_blobs + j} {lab}" for j, lab in enumerate(division["labels"], 1)))
        fields_, k_div, dman = chain_fields(exe, base, division["job"], L, c["k_rest"], work)
        undivided = parts_m[-1]
        if parts_plain is None:
            parts_plain = parts_m
        cut, cinfos = divide_last(undivided, fields_, sliver)
        parts_m, pinfo = parts_m[:-1] + cut, pinfo[:-1] + cinfos
        N = len(parts_m)
        plabels = plabels[:-1] + division["labels"]
        expected = expected[:-1] + division["clusters"]
        vox_share = vox_share[:n_blobs] + [None] * n_last
        div_info = dict(chains=division["chains"], labels=division["labels"], k=k_div,
                        n_atoms=division.get("n_atoms") or dman["n_atoms_parts"], clusters=division["clusters"],
                        volumes=[P.volume() for P in cut], undivided_volume=undivided.volume(),
                        boundary_area=(sum(P.surface_area() for P in cut) -
                                       mf.Manifold.batch_boolean(cut, mf.OpType.Add).surface_area()) / 2.0,
                        fragments=sum(x["slivers"] for x in cinfos),
                        fragment_volume=sum(x["sliver_volume"] for x in cinfos),
                        dropped_volume=sum(x["dropped_volume"] for x in cinfos),
                        films=sum(x["films"] for x in cinfos),
                        same_map=dman.get("whole_crc") == man.get("whole_crc"),
                        sticks=sticks_by_chain(cut, division["chains"], c["bonds"], stick_info["records"])
                        if sticks and stick_info["made"] else None)
        div_info["seconds"] = time.time() - t_div
        log("    rest by chain: " + ", ".join(f"{lab} {v:,.1f} A^3" for lab, v in
                                             zip(division["labels"], div_info["volumes"]))
            + f"; K {k_div:g}, {div_info['fragments']} fragment(s) to the neighbouring part, in "
              f"{div_info['seconds']:.0f} s")
    labels = [f"P{i}_{lab}" for i, lab in enumerate(plabels, 1)]
    colors = [pal[i % len(pal)][1] for i in range(N)]
    A = placement(refV, a.lay_flat, float(a.scale))
    try:                                    # 1.7.0 fixed the axes' signs of a laid-flat set
        prev_rep = json.loads((out / f"{tag}_report.json").read_text())
        R0 = np.asarray(prev_rep.get("transform"), dtype=np.float64)[:3, :3] / float(prev_rep.get("scale", 1.0))
        if a.lay_flat and prev_rep.get("lay_flat") and not np.allclose(R0, A[:3, :3] / float(a.scale), atol=1e-6):
            notes.append(f"the earlier {tag} set here was laid flat facing another way (1.7.0 fixed the "
                         f"axes' signs): this one is turned against it")
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        pass
    names = [f"{tag}_p{i}_{lab}.stl" for i, lab in enumerate(plabels, 1)]
    whole_name = f"{tag}_whole.stl"
    stage = out / f".{tag}_incoming"
    if stage.exists():
        shutil.rmtree(stage)                    # this tool's own leftover staging folder
    stage.mkdir()
    state["stage"] = stage

    pvol = [P.volume() for P in parts_m]
    empty = [v < sliver for v in pvol]
    part_arrays = [arrays(P) for P in parts_m]
    ex_meshes, ex_deg, written, separated = [], [], [], []
    for (V, F), nm, is_empty in zip(part_arrays, names, empty):
        Vt = apply(A, V)
        if not getattr(a, "keep_pinch_edges", False):
            # vertex copies at one point stay apart in the file, so a slicer
            # that welds equal coordinates finds no non-manifold edge
            Vt, moved, step, _left = unpinch(Vt, F)
            separated.append((moved, step))
        else:
            separated.append((0, 0.0))
        Vx, Fx, nd = weld(Vt, F)
        ex_meshes.append((Vx, Fx))
        ex_deg.append(nd)
        if not is_empty:
            export_stl(Vx, Fx, stage / nm)
            written.append(nm)
    Wx, WFx, wd = weld(apply(A, refV), refF)
    export_stl(Wx, WFx, stage / whole_name)
    # pads under the blob faces the slicer will support, in this (the printed) orientation
    pads_name = f"{tag}_pads.stl"
    pad_mesh, pad_info, pad_stats, pad_moved, pad_gap_sticks = None, None, None, (0, 0.0), None
    pad_gap_unmeasured = False
    if pads:
        log(f"    pads: under blob faces sloping less than {min(a.support_angle + 1, 89):g} deg from "
            f"horizontal over 1 A (support threshold {a.support_angle:g}, +1 as Bambu Studio), "
            f"flat-bottomed, at least {a.pad_thickness:g} A thick, at least {PAD_GAP:g} A from the other parts and blobs")
        pad_src = ex_meshes
        if parts_plain is not None and parts_plain is not parts_m:
            # the sticks are an add-on inside the blobs, and dividing the last part one
            # inside it: the pads are those of the same set without either, made on its
            # parts exported the same way
            pad_src = []
            for V, F in (arrays(P) for P in parts_plain):
                Vt = apply(A, V)
                if not getattr(a, "keep_pinch_edges", False):
                    Vt = unpinch(Vt, F)[0]
                pad_src.append(weld(Vt, F)[:2])
        pV, pF, pad_info = make_pads(pad_src, (Wx, WFx), n_blobs, a.support_angle,
                                     a.pad_thickness * a.scale, PAD_GAP * a.scale, float(Wx[:, 2].min()),
                                     2 * LAYER_H, PAD_MIN_AREA, layer=LAYER_H, unit=float(a.scale), log=log)
        if len(pF):
            pV0 = pV
            if not getattr(a, "keep_pinch_edges", False):
                pV, moved_p, step_p, _ = unpinch(pV, pF)
                pad_moved = (moved_p, step_p)
            pVx, pFx, _ = weld(pV, pF)
            export_stl(pVx, pFx, stage / pads_name)
            pad_mesh = (pVx, pFx)
            pad_stats = mesh_stats(*read_stl(stage / pads_name))
            if pad_src is not ex_meshes:        # and against the last part as written, with its sticks
                Mp = to_manifold_or_none(*pad_mesh)
                # should manifold3d reject a file as written (pinch edges, say),
                # measure the meshes as made, before welding
                if Mp is None:
                    Mp = to_manifold_or_none(pV0, pF)
                for i in range(n_blobs, N):     # (one part, or one for each chain)
                    if empty[i]:
                        continue
                    Mr = to_manifold_or_none(*ex_meshes[i])
                    if Mr is None:
                        Mr = parts_m[i].transform(A[:3, :])
                        Mr = Mr if Mr.status() == mf.Error.NoError else None
                    if Mp is not None and Mr is not None:
                        gap_ = float(Mp.min_gap(Mr, 2 * PAD_GAP * a.scale))
                        pad_gap_sticks = gap_ if pad_gap_sticks is None else min(pad_gap_sticks, gap_)
                    else:
                        pad_gap_unmeasured = True
                if pad_gap_unmeasured:
                    pad_gap_sticks = None
                    log(f"    pads: their gap to {LAST} {'with its sticks ' if sticks_cut_blobs else ''}could not be "
                        f"measured (no manifold)")

    # re-read what was written: the files, not the objects, are what gets printed
    reread = [mesh_stats(*read_stl(stage / nm)) if not e else mesh_stats(np.zeros((0, 3)), np.zeros((0, 3), int))
              for nm, e in zip(names, empty)]
    reread_whole = mesh_stats(*read_stl(stage / whole_name))

    # field-built solids (each part from its own field): the two-material /
    # flexible-workflow numbers, and the void a naive field split would leave
    if S is not None:
        S_union = mf.Manifold.batch_boolean(S, mf.OpType.Add)
        S_sum = sum(x.volume() for x in S)
        S_ov = max((max(0.0, (S[i] ^ S[j]).volume()) for i in range(N) for j in range(i + 1, N)),
                   default=0.0)
        gap_vol = max(0.0, Vw - S_union.volume())
    iface, shown = [], []
    for V, F in part_arrays:
        if len(F) == 0:
            iface.append(0.0)
            shown.append(0.0)
            continue
        on = surface_is_on(V, refV)[F].all(axis=1)
        areas = tri_areas(V, F)
        iface.append(float(areas[~on].sum()))
        shown.append(float(areas[on].sum()))
    iface_total = sum(iface) / 2.0
    gap_t = gap_vol / iface_total if (S is not None and iface_total > 1.0) else 0.0

    union = mf.Manifold.batch_boolean(parts_m, mf.OpType.Add)
    void = max(0.0, (ref - union).volume())
    # an empty boolean can report -0.0 / -1e-13: clamp numerical zeros
    overlaps = {f"P{i + 1}&P{j + 1}": max(0.0, (parts_m[i] ^ parts_m[j]).volume())
                for i in range(N) for j in range(i + 1, N)}
    sum_err = (sum(pvol) - Vw) / Vw
    part_pieces = [[j + 1 for j, B in enumerate(pieces) if len(pieces) > 1 and
                    (P ^ B).volume() > 1e-6 * B.volume()] for P in parts_m]
    necks = [i for i in range(N) if len(pieces) == 1 and not empty[i] and iface[i] < 2.0]

    ext_pdb = refV.max(0) - refV.min(0)
    ext_out = Wx.max(0) - Wx.min(0)
    flat_h = float(np.ptp(apply(placement(refV, True, float(a.scale)), refV)[:, 2]))

    preview_png, glb = f"{tag}_preview.png", f"{tag}_preview.glb"
    if not a.no_preview:
        pmeshes, plabels_, pcolors = ex_meshes, labels, colors
        if pad_mesh is not None:
            pmeshes, plabels_, pcolors = ex_meshes + [pad_mesh], labels + ["pads"], colors + [PAD_COLOR]
        try:
            render_preview(pmeshes, plabels_, pcolors, stage / preview_png,
                           f"{tag}  --  molmap {res:g} A, level {L:.4f}, "
                           + ("blob parts" if K is None else f"K {K:g}")
                           + (", pads" if pad_mesh is not None else ""), below=pad_mesh is not None)
        except Exception as e:
            log(f"    (preview PNG skipped: {e})")
        try:
            export_glb(pmeshes, plabels_, pcolors, stage / glb)
        except Exception as e:
            log(f"    (preview GLB skipped: {e})")

    # ---- verdicts
    checks = []

    def check(name, ok, detail, soft=False):
        checks.append(dict(name=name, status="PASS" if ok else ("WARN" if soft else "FAIL"),
                           detail=detail))

    check("parts sum to the whole", abs(sum_err) <= TOL_REL, pct(sum_err))
    check("no overlap between parts", max(overlaps.values(), default=0) <= TOL_REL * Vw,
          f"max {max(overlaps.values(), default=0):.4f} A^3")
    check("no void between parts", void <= TOL_REL * Vw, f"{void:.4f} A^3")
    for i, (P, rr) in enumerate(zip(parts_m, reread), 1):
        fi = pinfo[i - 1]
        exp = expected[i - 1]
        if empty[i - 1]:
            check(f"P{i} is not empty", False, f"volume {pvol[i - 1]:.3g} A^3 -- no STL written")
            continue
        detail = f"{fi['bodies']} piece(s)" + (f", {fi['cavities']} cavity(ies)" if fi["cavities"] else "") \
            + (f", genus {P.genus()}" if fi["bodies"] == 1 and not fi["cavities"] else "")
        frag = []
        if fi["received"]:
            frag.append(f"took {fi['received']} fragment(s) ({fi['received_volume']:.2g} A^3) from neighbours")
        if fi["slivers"]:
            frag.append(f"{fi['slivers']} of its own handed on")
        if fi["dropped_volume"]:
            frag.append(f"{fi['dropped_volume']:.2g} A^3 dropped (touched nothing" +
                        (", or a film of no volume after the sticks)" if sticks else ")"))
        if not strict and fi["bodies"] != exp:  # the count is only reported, not required
            detail += (f"; its atoms form {exp} cluster(s), and --allow-multi-shell allows "
                       f"any number of pieces")
        check(f"P{i} boolean result: manifold" + (f", {exp} piece(s)" if strict else ""),
              P.status() == mf.Error.NoError and (fi["bodies"] == exp or not strict),
              detail + ("; " + "; ".join(frag) if frag else ""))
        check(f"P{i} file: no open edges", rr["open_edges"] == 0, f"{rr['open_edges']} open edges")
        moved, step = separated[i - 1]
        check(f"P{i} file: pinch edges",
              rr["pinch_edges"] <= max(PINCH_WARN, PINCH_WARN_REL * rr["faces"]),
              f"{rr['pinch_edges']} after welding" +
              (f" ({moved} vertex copies at pinch points each moved {step:.2g} mm into its own "
               f"solid, up to {2 * step:.2g} mm apart, before writing)" if moved else "") +
              (" -- slicers such as Bambu Studio report these as non-manifold edges; "
               "leave out --keep-pinch-edges to separate them" if rr["pinch_edges"] else ""),
              soft=True)
    check("whole file clean", reread_whole["clean"] and
          (n_whole is None or reread_whole["outer"] == n_whole),
          f"{reread_whole['outer']} piece(s)" + (f", {reread_whole['cavities']} cavity(ies)"
                                                  if reread_whole["cavities"] else "")
          + f", {reread_whole['pinch_edges']} NM edges, {ref_deg + wd} zero-area triangle(s) dropped")
    sc3 = float(a.scale) ** 3
    # what the pads were made on, and what they were measured against again, in the texts
    pads_made_on = "without sticks" if not division else \
        "before the last one was divided" + (", without sticks" if sticks_cut_blobs else "")
    with_sticks = "" if not sticks_cut_blobs else " with its sticks" if not division else " with their sticks"
    if pads and pad_mesh is None:
        need = sum(r["bodies_support"] for r in pad_info["parts"])
        if need:
            check("pads", False, f"{need} blob(s) touch the support but no pad fits (within {PAD_GAP:g} A of "
                  f"a neighbour, over its own blob, or under {PAD_MIN_AREA:g} mm^2) -- no pads written", soft=True)
        else:
            check("pads", True, "no blob face needs the support here -- no pads written")
    elif pads:
        check("pads file: closed", pad_stats["open_edges"] == 0 and pad_stats["pinch_edges"] == 0,
              f"{pad_stats['outer']} pad(s), {pad_stats['open_edges']} open edges, "
              f"{pad_stats['pinch_edges']} NM edges after welding")
        check(f"pads keep {PAD_GAP:g} A from other parts/blobs",
              pad_info["min_gap"] is not None and pad_info["min_gap"] >= PAD_GAP * a.scale * (1 - 1e-6)
              and (pad_gap_sticks is None or pad_gap_sticks >= PAD_GAP * a.scale * (1 - 1e-6)),
              ("at least " if pad_info["min_gap_is_bound"] else "")
              + f"{pad_info['min_gap'] / a.scale:.3f} A to another part or another blob"
              + (f" (made on the parts {pads_made_on}); " + (
                  "at least " if pad_gap_sticks >= 2 * PAD_GAP * a.scale * (1 - 1e-9) else "")
                 + f"{pad_gap_sticks / a.scale:.3f} A to {LAST}{with_sticks}" if pad_gap_sticks is not None else
                 f" (made on the parts {pads_made_on}); not measured to {LAST}{with_sticks}"
                 if pad_gap_unmeasured else ""))
        check("pads lie outside the model",
              pad_info["overlap_whole"] / sc3 <= TOL_REL * Vw and pad_info["overlap_blob"] / sc3 <= TOL_REL * Vw,
              f"{pad_info['overlap_whole'] / sc3:.2g} A^3 inside the whole, "
              f"{pad_info['overlap_blob'] / sc3:.2g} A^3 inside their blobs (they only touch them)")
        t_mm, g_mm = a.pad_thickness * a.scale, PAD_GAP * a.scale
        if t_mm < 2 * LAYER_H - 1e-9:
            check("pads are two layers thick", False,
                  f"{t_mm:.2f} mm is under two {LAYER_H:g} mm layers -- raise --pad-thickness to at least "
                  f"{2 * LAYER_H / a.scale:.2g} A at this --scale", soft=True)
        if g_mm < 0.4 - 1e-9:
            check("pads clear their neighbours by a line", False,
                  f"{g_mm:.2f} mm is narrower than a 0.4 mm line: a pad may fuse to its neighbour", soft=True)
    if sticks:
        si = stick_info
        if not si["bonds"]:
            check("sticks", False, f"no bond joins a blob part to {LAST}: no sticks made", soft=True)
        else:
            check("sticks made", si["made"] > 0,
                  f"{si['made']} of {si['bonds']} bond(s), {si['with_ball']} with a ball"
                  + (f"; {si['skipped']} skipped (" + "; ".join(f"{n_}: {w_}" for w_, n_ in
                                                             si["skip_reasons"].items()) + ")"
                     if si["skipped"] else ""), soft=True)
            fw = si["final_min_wall"]
            if si["made"]:              # measured again on the finished parts, from the sticks' holes
                check(f"sticks keep {a.stick_wall:g} A of blob",
                      fw is None or fw >= a.stick_wall - STICK_SAMPLE / 4,
                      ("more than " + f"{2 * a.stick_wall:g}" if fw is None else f"{fw:.3f}")
                      + " A of blob between a stick and the blob-coloured surface, in the finished parts")
            pieces_ = ", ".join(f"P{r['part']} {r['bodies_before']} -> {r['bodies_after']} piece(s)"
                                for r in si["parts"])
            if si.get("cut_necks"):
                gs_ = si.get("group_splits") or []
                same_ = all(r["bodies_after"] == r["bodies_before"] for r in si["parts"] if not r["parted"])
                check("sticks cut no group apart",
                      same_ and all(x["after"][0] <= x["before"][0] and x["after"][1] <= x["before"][1]
                                    for x in gs_),
                      pieces_ + (f"; {si['parted']} stick(s) parted groups the map had merged, every piece "
                                 f"a whole group of bonded atoms" if si["parted"] else ""))
            else:
                check("sticks split no blob", all(r["bodies_after"] == r["bodies_before"] for r in si["parts"]),
                      pieces_)
            check("sticks leave the surface as it was",
                  all(abs(x - y) <= 1e-6 * max(1.0, y) for x, y in zip(shown_after, shown_before)),
                  "area on the whole's surface " + ", ".join(
                      f"{f'P{i}' if i <= n_blobs else LAST} {y:,.1f} -> {x:,.1f} A^2"
                      for i, (x, y) in enumerate(zip(shown_after, shown_before), 1)))
            d_mm = a.stick_diameter * a.scale
            if d_mm < 0.4 - 1e-9:
                check("sticks are a line across", False,
                      f"{d_mm:.2f} mm at this --scale is narrower than a 0.4 mm line: the slicer may "
                      f"leave them out", soft=True)
    if division:
        err_ = sum(div_info["volumes"]) - div_info["undivided_volume"]
        check(f"{LAST} fill the last part", abs(err_) <= TOL_REL * Vw and
              div_info["dropped_volume"] <= TOL_REL * Vw,
              f"{err_:+.4f} A^3 of its {div_info['undivided_volume']:,.1f} A^3")
        if div_info["sticks"]:
            check("sticks are their own chain's", all(x == y for x, y in div_info["sticks"]),
                  ", ".join(f"{x} of {y} in P{n_blobs + j}" for j, (x, y) in enumerate(div_info["sticks"], 1)),
                  soft=True)
        if not div_info["same_map"]:
            check("the chains' boundary is from the same map", False,
                  "the map made for it differs from the whole's -- was the structure file changed during "
                  "the run?", soft=True)
    if len(pieces) > 1:
        check("the whole is one piece", False,
              f"{len(pieces)} separate pieces: they print as {len(pieces)} loose (or "
              f"interlocked) objects", soft=True)
    if n_mol and len(pieces) != n_mol:
        check("one piece per molecule", False,
              f"{n_mol} separate molecule(s) but the whole is {len(pieces)} piece(s) at this level "
              f"-- " + ("molecules are joined by the molmap" if len(pieces) < n_mol
                        else "a molecule is split by the contour"), soft=True)
    if vc and sum(vc) and not blobs:        # (never divided: --rest-by-chain needs blob parts)
        for i in range(N):
            share, dens = 100 * pvol[i] / Vw, 100 * vc[i] / sum(vc)
            # (a part that owns molecules dust removes cannot be compared: its
            # density share counts them)
            if not empty[i] and abs(share - dens) > max(2.0, 0.1 * dens) and \
                    not (set(parts[i]) & c["dusted_chains"]):
                check(f"P{i + 1} volume matches its density share", False,
                      f"{share:.2f} % of the whole vs {dens:.2f} % density-dominant voxels -- look at "
                      f"the preview: territory may have gone to another part", soft=True)
    for i in necks:
        check(f"P{i + 1} is well attached", False,
              f"it touches the rest over only {iface[i]:.2f} A^2 -- it will likely come apart",
              soft=True)
    check("molmap additivity", man["additivity_max_abs"] < 1e-4 * man["T_max"],
          f"{man['additivity_max_abs']:.1e}")
    if pinned_fail:
        check("pinned level passes the scan criteria", False, "; ".join(best["reasons"]))
    n_fail = sum(x["status"] == "FAIL" for x in checks)
    n_warn = sum(x["status"] == "WARN" for x in checks)

    prev_items = previous_outputs(out, tag, pdb, names)
    prev = aside_name(out, state["stamp"]) if prev_items else None

    # ---- report
    if sels:                                    # selection mode: the parts as given
        how = [f"--part={selection_part_arg(x)}" for x in sels]
        if c.get("chimera_exe"):
            how += ["--selection-syntax=chimera", f"--chimera={c['chimera_exe']}"]
        if getattr(a, "overlap", "first") != "first":
            how.append(f"--overlap={a.overlap}")
    else:
        how = ["--parts"] + [",".join(p) for p in parts]
    repro = self_command() + [str(c["given"])] + how + \
            [f"--resolution={res:.12g}", f"--grid={grid:.12g}"] + \
            (["--blobs", f"--blob-skin={a.blob_skin:.12g}"] if blobs else [f"--k={K:.12g}"]) + \
            (["--rest-by-chain", f"--k={div_info['k']:.12g}"] if division else []) + \
            [f"--level={L:.12g}", f"--dust={dust:.12g}", f"--out={out}", f"--tag={tag}",
             f"--chimerax={exe}"]
    if a.scale != 1.0:
        repro.append(f"--scale={a.scale:.12g}")
    if pads:
        repro += ["--pads", f"--support-angle={a.support_angle:.12g}",
                  f"--pad-thickness={a.pad_thickness:.12g}"]
    if sticks:
        repro += ["--sticks", f"--stick-diameter={a.stick_diameter:.12g}",
                  f"--stick-ball={a.stick_ball:.12g}", f"--stick-wall={a.stick_wall:.12g}",
                  "--stick-cut-necks" if getattr(a, "stick_cut_necks", True) else "--no-stick-cut-necks"]
    for flag in ("allow_multi_shell", "keep_solvent", "keep_pinch_edges"):
        if getattr(a, flag):
            repro.append("--" + flag.replace("_", "-"))
    # spelled out either way, so a change of default can never change a rebuild
    repro.append("--lay-flat" if a.lay_flat else "--no-lay-flat")
    repro.append("--no-hydrogens" if a.no_hydrogens else "--keep-hydrogens")
    if palette != "default":                    # a default run's report stays as it was
        repro.append(palette_option(palette))
    R = []
    P_ = R.append
    P_(f"multicolor_split {__version__} -- {tag}")
    P_("=" * max(40, len(tag) + 28))
    P_(f"structure   {c['given']}" + (f"  (-> {pdb})" if pdb != c["given"] else ""))
    P_(f"chains      " + ", ".join(f"{x['id'] if x['id'].strip() else repr(x['id'])}: {x['atoms']} "
                                  f"atoms, {x['residues']} residues {x['first']}-{x['last']}"
                                  for x in info["chains"]))
    if sels:
        P_(f"parts       atom selections, {'Chimera' if c.get('chimera_exe') else 'ChimeraX'} "
           f"convention" + (f" (Chimera {c['chimera_version']})" if c.get("chimera_version") else "")
           + ("; atoms two parts select go to the earlier part"
              if getattr(a, "overlap", "first") == "first" else "; shared atoms refused"))
        for i, x in enumerate(sels, 1):
            whole_ = i <= n_blobs or not division       # (the last part's chains follow, one line each)
            P_((f"            P{i} = {x['label']}" if whole_ else f"            {LAST} = {x['label']}")
               + (f": {x['spec']}" if x["spec"] != x["label"] else "")
               + f"   ({man['n_atoms_parts'][i - 1]} atoms, "
               + (f"{pal[(i - 1) % len(pal)][0]})" if whole_ else "divided between its chains)") +
               (f"; {x['n_selected'] - x['n_atoms']} of its {x['n_selected']} selected atoms kept "
                f"by an earlier part" if x.get("lost") else ""))
    else:
        P_(f"parts       " + "   ".join(f"P{i} = {'+'.join(p)} ({n_} atoms, "
                                        f"{pal[(i - 1) % len(pal)][0]})"
                                        for i, (p, n_) in enumerate(
                                            zip(parts, man["n_atoms_parts"]) if not division else
                                            list(zip(parts[:n_blobs], man["n_atoms_parts"])) +
                                            [([x_], n_) for x_, n_ in zip(div_info["chains"], div_info["n_atoms"])], 1)))
    if division and sels:
        for j, (ch_, lab, n_) in enumerate(zip(div_info["chains"], div_info["labels"], div_info["n_atoms"]), 1):
            P_(f"                 P{n_blobs + j} = {lab}: chain {ch_ or '(blank)'}'s atoms of it   ({n_} atoms, "
               f"{pal[(n_blobs + j - 1) % len(pal)][0]})")
    if blobs:
        P_(f"            blob parts: {blob_names(n_blobs + 1, n_last)} the whole minus "
           f"{'it' if n_blobs == 1 else 'them'}{by_chain_}; "
           f"a blob is its atoms' density alone at the contour level, clipped to the whole and "
           f"to the blobs before it")
    else:
        P_(f"            P1 is peeled first; each boundary's field-built face belongs to "
           f"the earlier part")
    if n_mol:
        P_(f"molecules   {n_mol} (heavy atoms within {CONTACT_CUTOFF:g} A form one)"
           + (f"; closest approach between separate molecules {closest:.2f} A" if closest else "")
           + (f"; atom clusters per part {'/'.join(map(str, expected))}" if max(expected) > 1 else ""))
    for n_ in notes:
        P_(f"note        {n_}")
    P_("")
    P_("PARAMETERS")
    P_(f"  molmap resolution   {res:g} A")
    P_(f"  gridSpacing         {grid:g} A      (grid {' x '.join(map(str, man['grid']['size']))}; "
       f"surfaces at voxel step {steps} = every grid point, verified)")
    if blobs:
        P_("  blob parts          no K; " + (f"a skin of {LAST} estimated thinner than {a.blob_skin:g} A "
                                             f"over a blob goes to the blob where its density "
                                             f"exceeds the other atoms' together" if a.blob_skin > 0 else
                                             "blob skin 0: each blob is exactly its own molmap "
                                             "surface"))
        if division:
            P_(f"  rest by chain       the last part divided between its chains {', '.join(x or '(blank)' for x in div_info['chains'])}, "
               f"where a split by chains would part them: K {div_info['k']:g}")
        if pads:
            P_(f"  pads                under blob faces sloping less than {min(a.support_angle + 1, 89):g} deg "
               f"from horizontal over 1 A (support threshold {a.support_angle:g}, +1 as Bambu Studio), "
               f"flat-bottomed, at least {a.pad_thickness:g} A thick, at least {PAD_GAP:g} A from the other "
               f"parts and blobs")
        if sticks:
            P_(f"  sticks              {a.stick_diameter:g} A across, along every bond from a blob atom to a {LAST} "
               f"atom, from where its line leaves the blob to the atom"
               + (f", capped there with a ball {a.stick_ball:g} A across" if a.stick_ball > 0 else "")
               + f"; at least {a.stick_wall:g} A of blob between them and the blob-coloured surface"
               + ("; may part groups of bonded atoms that the map merged" if getattr(a, "stick_cut_necks", True)
                  else "; may not cut a blob in two"))
    else:
        P_(f"  K (penalty slope)   {K:g}          ({k_mode}"
           + (f"; K0 = {k0:.3g}" if k_mode == 'scanned' else "") + ")")
    P_(f"  contour level       {L:.6g}      ({'pinned' if pinned else 'scanned'}; "
       f"molmap auto {auto_level:.5f}, guess {guess:.4f})")
    P_(f"  whole must be       {n_whole} piece(s)  ({basis})")
    spared = sum(1 for p_ in protected if "part piece" in p_ and abs(float(p_.rsplit("@", 1)[1]) - L) < 1e-9)
    P_(f"  surface dust        {dust:g} A      (removes specks / fills small cavities; never removes the "
       f"whole's largest piece, one carrying a part's main piece, or a piece of a part's field"
       + (f"; spared {spared} part piece(s) here" if spared else "") + ")")
    P_(f"  solvent / H         {'kept' if a.keep_solvent else 'excluded'} / "
       f"{'excluded' if a.no_hydrogens else 'as in the file'}")
    P_(f"  export              scale {a.scale:g} (1 A -> {a.scale:g} mm), "
       + ("laid flat (PCA; longest axis along X)" if a.lay_flat else "PDB frame"))
    if palette != "default":
        P_(f"  palette             {palette}   (the part colours of the previews and the colour "
           f"names above; the STLs carry no colour)")
    P_(f"  ChimeraX            {exe}" + (f"  ({cx_version})" if cx_version else ""))
    software = software_versions()
    P_(f"  python              {software['python']}  (" + ", ".join(
        f"{name} {software[name]}" for name in ("numpy", "scipy", "trimesh", "manifold3d")) + ")")
    if k_records:
        P_("")
        P_("K SCAN (part fields at the level guess)")
        for r in k_records:
            P_(f"  K {r['k']:<7g} " + ("clean" if not r["field_reasons"]
                                       else "; ".join(r["field_reasons"])))
    P_("")
    P_("LEVEL SCAN  (" + ("B_i = part i's blob, its own molmap" if blobs else
                          "S_i = part i's own field-built solid, H_k = peeling field")
       + "; cells: ok / Nopen / NNM = non-manifold edges / Npc = unexpected number of pieces)")
    P_(scan_table(records, n_blobs + 1, n_whole, blobs=bool(blobs)))      # (the parts before any division)
    P_("")
    P_(f"VALIDATION at level {L:.6g}, " + ("blob parts" if blobs else f"K {K:g}")
       + "   (volumes in A^3 = mm^3 at 1:1)")
    P_(f"  whole molmap            {Vw:12,.1f}" + (f"   ({len(pieces)} separate pieces)"
                                                    if len(pieces) > 1 else ""))
    for i, (P, lab) in enumerate(zip(parts_m, labels), 1):
        share, exp = pvol[i - 1] / Vw, vox_share[i - 1]
        P_(f"  {lab:24s}{pvol[i - 1]:12,.1f}   {100 * share:5.2f} %"
           + (f"  (density-dominant voxel share before dust {100 * exp:5.2f} %)" if exp is not None else "")
           + f"   triangles {P.num_tri():,}"
           + (f"   on piece(s) {','.join(map(str, part_pieces[i - 1]))}" if len(pieces) > 1 else ""))
    P_(f"  sum of parts vs whole   {pct(sum_err)}")
    for kx, v in overlaps.items():
        P_(f"  real overlap {kx:10s} {v:.4f}")
    P_(f"  void (whole - parts)    {void:.4f}")
    P_("")
    for x in checks:
        P_(f"  {x['status']:4s}  {x['name']:40s} {x['detail']}")
    P_("")
    P_("COLOUR BOUNDARY")
    if iface_total <= 1.0 and len(pieces) > 1:
        P_("  n/a -- the parts do not touch (separate pieces)")
    else:
        P_(f"  interface area          {iface_total:,.1f} A^2")
        if blobs:
            P_("  on the whole's surface  " + "   ".join(f"P{i} {x:,.1f} A^2" for i, x in
                                                        enumerate(shown, 1)))
            if a.blob_skin == 0:
                P_(f"  (skin 0: where {LAST}'s film is thinner than 0.0001 A both its faces count, and so "
                   f"does the blob under it, so these can add up to more than the whole's surface)")
            P_(f"  -> each blob's face inside the model is its own molmap surface; {LAST} "
               f"{'fill' if division else 'fills'} around it")
        elif S is None:
            P_("  field-built statistics  n/a (a part's own field solid is not a valid manifold)")
        else:
            P_(f"  field-built solids      sum {pct((S_sum - Vw) / Vw)} vs whole, max pairwise "
               f"interference {S_ov:.3f} A^3  (the separate-print / flexible pair)")
            P_(f"  void they would leave   {gap_vol:,.1f} A^3 = {gap_t:.3f} A mean clearance")
            P_(f"  -> the complement fills it; the colour boundaries sit on average ~{gap_t / 2:.2f} A "
               f"(estimate; typically 0.1-0.2 A = {gap_t / 2 * a.scale:.2f} mm printed) off the "
               f"mid-surface, into the earlier part")
    if division:
        P_("")
        P_(f"REST BY CHAIN  ({LAST}: the last part, {(sels[n_blobs]['label'] if sels else '+'.join(parts[n_blobs]))}, "
           f"divided between its chains)")
        P_(f"  rule                    cut where a split by chains (--parts {' '.join(x or '(blank)' for x in div_info['chains'])}) "
           f"would part them, by the density of each whole chain, K {div_info['k']:g}: each boundary's field-built "
           f"face belongs to the earlier chain, and the other is its exact complement")
        for j, (ch_, lab) in enumerate(zip(div_info["chains"], div_info["labels"]), 1):
            P_(f"  {f'P{n_blobs + j}_{lab}':23s} chain {ch_ or '(blank)'}: {div_info['volumes'][j - 1]:,.1f} of "
               f"{div_info['undivided_volume']:,.1f} A^3")
        P_(f"  boundary                {div_info['boundary_area']:,.1f} A^2 between them"
           + (f"; {div_info['fragments']} fragment(s) of the cut, {div_info['fragment_volume']:.2g} A^3 in all, "
              f"went to the neighbouring part" if div_info["fragments"] else ""))
        P_(f"  -> the blobs, {'the pads, ' if pads else ''}the whole and the model's outside are those of the same set "
           f"without it"
           + ("; each stick is in its own chain's part" if div_info["sticks"] and
              all(x == y for x, y in div_info["sticks"]) else ""))
    if sticks:
        si = stick_info
        P_("")
        P_(f"STICKS  (pegs of {LAST} pushed into the blobs along the bonds between them)")
        P_(f"  rule                    along each bond from a blob atom to a {LAST} atom, from where the bond's "
           f"line, followed back past the {LAST} atom, leaves the blob, to the blob's atom: a stick "
           f"{a.stick_diameter:g} A across"
           + (f", capped on the atom with a ball {a.stick_ball:g} A across" if a.stick_ball > 0 else "")
           + f"; at least {a.stick_wall:g} A of blob between them and the blob-coloured surface (else the stick "
             f"is tried without its ball, then left out); "
           + ("a stick may cut a blob in two only where it joins groups of atoms not bonded to each other, "
              "so each piece is a whole group, never one group apart" if si.get("cut_necks") else
              "a stick may not cut its blob in two")
           + "; only the blob that holds the atom is cut")
        P_(f"  bonds                   {si['bonds']}" + (": " + ", ".join(
            f"{n_} {pair}" for pair, n_ in si["pairs"].items()) + (
            f" ({si['bond_length'][0]:.2f}-{si['bond_length'][1]:.2f} A)" if si["bond_length"] else "")
            if si["bonds"] else f" -- no bond joins a blob part to {LAST}")
           + (f"; {si['between_blobs']} bond(s) join two blob parts (no sticks there)"
              if si["between_blobs"] else ""))
        for r in si["parts"]:
            if not r["bonds"]:
                continue
            made_ = r["with_ball"] + r["without_ball"]
            P_(f"  {labels[r['part'] - 1]:23s} {made_} of {r['bonds']} stick(s) made"
               + (f" ({r['with_ball']} with a ball)" if a.stick_ball > 0 else "")
               + f"; {r['moved_volume']:,.1f} A^3 of the blob is now {LAST}'s"
               + (f"; {r['parted']} parted groups the map had merged ({r['bodies_before']} -> "
                  f"{r['bodies_after']} pieces)" if r.get("parted") else ""))
        if si["skipped"]:
            P_("  skipped                 " + "; ".join(f"{n_}: {w_}" for w_, n_ in si["skip_reasons"].items()))
        if si["made"]:
            P_(f"  depth                   {si['depth'][0]:.2f}-{si['depth'][2]:.2f} A into the blob (median "
               f"{si['depth'][1]:.2f}), from where the bond's line leaves the blob to the atom")
            P_(f"  thinnest blob over one  " + ("at least " if si["min_wall_is_bound"] else "")
               + f"{si['min_wall']:.3f} A (between a stick or ball and the blob-coloured surface)"
               + (f"; {si['final_min_wall']:.3f} A measured again in the finished parts"
                  if si["final_min_wall"] is not None else ""))
        P_(f"  -> each blob is keyed into {LAST}: the sticks are part of {LAST}'s STL{'s' if division else ''}, "
           f"inside the blobs, and do not show in the files' outside or the previews")
    if pads:
        P_("")
        P_("PADS  (under the blob faces the slicer will support, in this orientation and size)")
        t_mm, g_mm = a.pad_thickness * a.scale, PAD_GAP * a.scale
        P_(f"  rule                    faces whose surface, averaged over 1 A, slopes less than "
           f"{a.support_angle:g} deg from horizontal (Bambu adds 1: < {min(a.support_angle + 1, 89):g})")
        P_(f"  pads                    flat-bottomed, {a.pad_thickness:g} A = {t_mm:.2f} mm = {t_mm / LAYER_H:.1f} layers "
           f"of {LAYER_H:g} mm below their blob faces' lowest point, down to the print's lowest point when within "
           f"{2 * LAYER_H:g} mm of it; at least "
           f"{PAD_GAP:g} A = {g_mm:.2f} mm from the other parts and blobs; under {PAD_MIN_AREA:g} mm^2 dropped")
        if pad_mesh is not None and pad_info["lift"] > 1e-9:
            P_(f"  below the model         the lowest pads reach {pad_info['lift']:.2f} mm below the parts: imported "
               f"together, the print stands that much taller")
        sc2 = float(a.scale) ** 2
        for r in pad_info["parts"]:
            sa, pa = r["support_area"] / sc2, r["padded_area"] / sc2
            P_(f"  {labels[r['part'] - 1]:23s} {r['bodies_support']} blob(s) touch the support ({sa:,.1f} A^2); "
               f"{r['bodies_padded']} padded by {r['pads']} pad(s), {pa:,.1f} A^2"
               + (f" ({100 * pa / sa:.0f} %)" if sa > 0 else "")
               + (f"; {r['bodies_support'] - r['bodies_padded']} left bare (too close to a neighbour, or "
                  f"the pad too small)" if r["bodies_support"] > r["bodies_padded"] else ""))
        if pad_mesh is not None:
            P_(f"  closest approach        " + ("at least " if pad_info["min_gap_is_bound"] else "")
               + f"{pad_info['min_gap'] / a.scale:.3f} A to another part or another blob")
            if pad_gap_sticks is not None or pad_gap_unmeasured:
                P_(("  with sticks             made on the parts as they are without sticks, so these are the "
                    "pads of the same set without them; " if not division else
                    f"  made on                 the parts {pads_made_on}, so these are the pads of the same set "
                    f"without {'either' if sticks_cut_blobs else 'the division'}; ") + (
                       f"their gap to {LAST}{with_sticks} could not be measured (no manifold could be "
                       f"made of the meshes)" if pad_gap_sticks is None else (
                           "at least " if pad_gap_sticks >= 2 * PAD_GAP * a.scale * (1 - 1e-9) else "")
                       + f"{pad_gap_sticks / a.scale:.3f} A to {LAST}{with_sticks}"))
            P_(f"  layers                  pads in {pad_info['layers']} of {pad_info['layers_total']} layers "
               f"(a filament change in each, if the pads get their own filament)")
        P_(f"  -> the support meets the pads, not the blobs, wherever a pad fits; where a face that needs "
           f"support is within {PAD_GAP:g} A of a neighbour, over its own blob, or its pad would be under "
           f"{PAD_MIN_AREA:g} mm^2, the support still meets the blob")
    P_("")
    P_("PRINTING")
    P_(f"  model size (PDB frame)  {ext_pdb[0]:.1f} x {ext_pdb[1]:.1f} x {ext_pdb[2]:.1f} A")
    P_(f"  exported size           {ext_out[0]:.1f} x {ext_out[1]:.1f} x {ext_out[2]:.1f} mm   "
       f"height {ext_out[2]:.1f} mm = ~{int(math.ceil(ext_out[2] / LAYER_H))} layers at {LAYER_H} mm")
    if pad_mesh is not None and pad_info["lift"] > 1e-9:
        h_p = ext_out[2] + pad_info["lift"]
        P_(f"  with the pads           height {h_p:.1f} mm = ~{int(math.ceil(h_p / LAYER_H - 1e-9))} layers "
           f"(the pads reach {pad_info['lift']:.2f} mm below the parts)")
    if not a.lay_flat and flat_h < 0.8 * ext_out[2]:
        P_(f"  laid flat it would be   {flat_h:.1f} mm tall (~{int(math.ceil(flat_h / LAYER_H))} layers) "
           f"-- purge scales with layer count: re-run without --no-lay-flat"
           + (" (rotating the object in the slicer would misplace the pads)" if pad_mesh is not None
              else " or rotate the WHOLE object"))
    n_fil = N + (1 if pad_mesh is not None else 0)
    P_(f"  filaments               {n_fil}" + (" (the parts, and the pads' own)" if pad_mesh is not None else "")
       + (f"  (more than one {AMS_SLOTS}-slot AMS)" if n_fil > AMS_SLOTS else ""))
    P_("  slicer: import all part STLs at once (one object, one sub-model per part, already")
    P_("  registered -- never move them apart); assign one filament per part; check 'First")
    P_("  layer filament sequence'; enable flush into infill/support.")
    if pad_mesh is not None:
        P_(f"  pads: {pads_name} is one more part, all pads in one: import it with the parts")
        P_("  and give it a filament the parts can be freed from -- PVA or BVOH, which dissolve")
        P_("  in water, or, with PLA parts, PETG, which breaks away; in the parts' own filament")
        P_("  a pad fuses to its blob. Keep the up direction: turning the object about Z,")
        P_("  moving it or scaling it uniformly is fine, but tilting or flipping it misplaces")
        P_("  the pads. Scaled in the slicer, every size of the pads scales with it, the")
        P_(f"  {PAD_MIN_AREA:g} mm^2 smallest pad and the {2 * LAYER_H:g} mm reach to the lowest pad included: the mm,")
        P_("  layers and warnings above are for the exported size (--scale makes them the")
        P_("  print's).")
    if sticks and stick_info["made"]:
        d_mm = a.stick_diameter * a.scale
        P_(f"  sticks: inside the blobs, part of {LAST} and printed in "
           f"{'its filament' if not division else 'their filaments'}: {d_mm:.2f} mm")
        P_("  across" + (f", {a.stick_ball * a.scale:.2f} mm balls," if a.stick_ball > 0 else "")
           + " at this size (half that at 50 % in the slicer); the slicer's sliced")
        P_("  preview shows them as dots of that colour inside the blobs.")
    if len(pieces) > 1:
        P_(f"  The whole is {len(pieces)} separate pieces: they come off the bed as "
           f"{len(pieces)} loose (or interlocked) objects.")
    elif necks:
        P_("  Some parts are attached only through a tiny contact -- see the WARN lines.")
    else:
        P_("  The parts fuse into one solid -- nothing comes apart.")
    P_("")
    P_("FILES  (only these belong to this run" + (f"; the earlier set was moved to {prev.name}/ "
                                                  f"when this one was published" if prev else "") + ")")
    for nm, e in zip(names, empty):
        P_(f"  {nm}" + ("   (EMPTY -- not written)" if e else ""))
    if pad_mesh is not None:
        P_(f"  {pads_name}   (pads under the blobs: print with the parts)")
    P_(f"  {whole_name}   (reference -- do not print together with the parts)")
    if not a.no_preview:
        P_(f"  {preview_png}, {glb}   (local previews)")
    P_(f"  {tag}_work/   ChimeraX jobs, parameters and logs of this run")
    P_("")
    P_("REPRODUCE (everything pinned)")
    P_("  " + " ".join(shlex.quote(x) for x in repro))
    P_("  (paste into a terminal to rebuild this set: the same STLs with the same ChimeraX and "
       "libraries; the files now here move into _previous_<timestamp>/ once the new set is "
       "complete)")
    P_("")
    verdict = "ALL CHECKS PASS" if not n_fail and not n_warn else \
        (f"{n_fail} FAIL, {n_warn} WARN" if n_fail else f"PASS with {n_warn} warning(s)")
    P_(f"VERDICT: {verdict}   ({time.time() - t_start:.0f} s)")
    text = "\n".join(R)
    (stage / f"{tag}_report.txt").write_text(text + "\n")
    rep = dict(version=__version__, structure=str(c["given"]), structure_resolved=str(pdb),
               tag=tag, parts=parts, labels=labels,
               selections=[dict(label=x["label"], spec=x["spec"], kind=x["kind"], syntax=x["syntax"],
                                selected=x.get("n_selected"), atoms=x.get("n_atoms"),
                                kept_by_earlier={f"P{int(j) + 1}": n for j, n in (x.get("lost") or {}).items()},
                                not_found=x.get("not_found"))
                           for x in sels] if sels else None,
               overlap=getattr(a, "overlap", "first") if sels else None,
               chimera=c.get("chimera_exe"), chimera_version=c.get("chimera_version"),
               colors={l: pal[i % len(pal)][0] for i, l in enumerate(labels)},
               resolution=res, grid=grid, k=K, k_mode=k_mode, level=L, blobs=bool(blobs),
               blob_skin=float(a.blob_skin) if blobs else None, part_surface_shown=shown,
               level_mode="pinned" if pinned else "scanned", auto_level=auto_level,
               guess=guess, dust=dust, dust_protected=protected, scale=a.scale,
               lay_flat=bool(a.lay_flat), no_hydrogens=bool(a.no_hydrogens), transform=A.tolist(),
               whole_volume=Vw,
               pads=dict(support_angle=a.support_angle, thickness=a.pad_thickness, gap=PAD_GAP,
                         min_area_mm2=PAD_MIN_AREA, file=str(out / pads_name) if pad_mesh is not None
                         else None, file_stats_mm=pad_stats, vertices_separated=pad_moved[0],
                         made_on_parts_without_sticks=sticks_cut_blobs,
                         min_gap_to_last_with_sticks=None if pad_gap_sticks is None else pad_gap_sticks / a.scale,
                         **pads_in_angstrom(pad_info, a.scale)) if pads else None,
               sticks=dict(stick_info, surface_before=shown_before, surface_after=shown_after) if sticks else None,
               whole_pieces=len(pieces), expected_pieces=n_whole, expected_basis=basis,
               molecules=n_mol, molecules_all=mol["n_all"] if mol else None,
               molecules_removed=mol["removed"] if mol else None, part_clusters=expected,
               closest_molecule_approach=closest,
               part_volumes=pvol,
               part_pieces=part_pieces, part_interface_area=iface, part_info=pinfo,
               sum_err=sum_err, overlaps=overlaps, void=void, interface_area=iface_total,
               field_gap_volume=gap_vol if S is not None else None,
               field_gap_thickness=gap_t if S is not None else None,
               boundary_offset=gap_t / 2 if S is not None else None,
               checks=checks, verdict=verdict, scan=records, kscan=k_records,
               files=[str(out / nm) for nm in written] + ([str(out / pads_name)] if pad_mesh is not None else [])
               + [str(out / whole_name)],
               zero_area_dropped=dict(whole=ref_deg + wd, parts=ex_deg),
               pinch_vertices_separated=[m for m, _step in separated],
               keep_pinch_edges=bool(getattr(a, "keep_pinch_edges", False)),
               reread=reread, reread_whole=reread_whole, reproduce=repro, notes=notes,
               chimerax=exe, chimerax_version=cx_version, software=software, grid_info=man["grid"],
               export_steps=man.get("export_steps"), additivity=man["additivity_max_abs"],
               n_atoms_parts=man["n_atoms_parts"])
    if palette != "default":
        rep["palette"] = palette
    if division:                                # (a run without it leaves the report as it was)
        rep["rest_by_chain"] = div_info
    (stage / f"{tag}_report.json").write_text(json.dumps(rep, indent=1, default=float))

    # ---- publish: retire the previous set, then move the new one in
    if prev_items:
        prev.mkdir()
        for p in prev_items:
            shutil.move(str(p), str(prev / p.name))
        log(f"    an earlier run's files were moved to {prev.name}/")
    for f in sorted(stage.iterdir()):
        shutil.move(str(f), str(out / f.name))
    stage.rmdir()
    state["stage"] = None
    state["retired"] = True
    log("\n" + text)
    return EXIT_FAIL if n_fail else EXIT_OK


# ============================================================ GUI help text
# key -> (title, prose, example or None).  Every round ? in the GUI opens
# one of these; a chip for a key that is missing here fails when it is built.
# The Convention ?'s table: what a selection selects, then how ChimeraX and
# how Chimera write it.  Each pair selects the same atoms; a test runs every
# one in both programs on the switchback666 duplex.
CONVENTION_EXAMPLES = (
    ("chain A", "/A", ":.A"),
    ("residues 12-20 of chain A", "/A:12-20", ":12-20.A"),
    ("atom P of residue 12 of A", "/A:12@P", ":12.A@P"),
    ("the P atoms of A and of C", "/A@P | /C@P", ":.A@P | :.C@P"),
    ("residues 12-20 of A and C", "/A,C:12-20", ":12-20.A | :12-20.C"),
    ("every DG residue", ":DG", ":DG"),
    ("all DNA and RNA", "nucleic", "nucleic acid"),
    ("all protein", "protein", "protein"),
    ("ligands", "ligand", "ligand"),
)
# ... and the rows too long for a table row: (meaning, ChimeraX's ways, Chimera's)
CONVENTION_BLOCKS = (
    ("chain A's DNA backbone, its sugar and phosphate atoms", ("/A & backbone",),
     ":.A" + CHIMERA_DNA_BACKBONE),
    ("chain A's bases, all but the backbone", ("/A & ~backbone", "/A & sideonly"),
     ":.A & ~" + CHIMERA_DNA_BACKBONE),
)


def _convention_table():
    """CONVENTION_EXAMPLES and CONVENTION_BLOCKS as the Convention ?'s
    example, the code marked for example_segments()."""
    rows = [f"{'What it selects':<28}{'ChimeraX':<14}Chimera"]
    rows += [f"{what:<28}`{cx}`{' ' * max(1, 14 - len(cx))}`{ch}`"
             for what, cx, ch in CONVENTION_EXAMPLES]
    for what, cxs, ch in CONVENTION_BLOCKS:
        rows += ["", what + ":", " ChimeraX " + "   or   ".join(f"`{cx}`" for cx in cxs),
                 f" Chimera  `{ch}`"]
    return "\n".join(rows)


HELP = {
    "structure": (
        "Structure file",
        "The PDB or mmCIF file of the structure you want to split into "
        "colours. This field is required.\n\n"
        "PDB files (.pdb, .ent) may be gzip-compressed (.pdb.gz, .ent.gz). "
        "mmCIF files (.cif, .mmcif) must not be compressed, because ChimeraX's "
        "mmCIF reader refuses compressed files. For a .cif.gz, Detect chains "
        "still lists the chains, but Run split stops with an error. Unzip it "
        "first.\n\n"
        "If the file holds several models, such as an NMR ensemble, only the "
        "first one is used.\n\n"
        "If Tag (file prefix) is blank, it is made from the file's name. For "
        "example, model.pdb at a Resolution of 4 Å gives the Tag model_molmap4_split. "
        "A symbolic link's own name is used, not its target's.\n\n"
        "Choosing a file with Browse… runs Detect chains for you. If you type "
        "a path instead, click Detect chains yourself. If you open the window "
        "from the command line with a structure, its chains are detected at "
        "once.\n\n"
        "Command line: the first argument, e.g. multicolor_split.py model.pdb "
        "--parts A C. A file name written last, after the --parts chains, is "
        "recognised too.",
        "model.pdb      PDB\n"
        "model.ent      PDB\n"
        "model.cif      mmCIF (also .mmcif)\n"
        "model.pdb.gz   gzip-compressed PDB (also .ent.gz)\n"
        "model.cif.gz   not accepted: gunzip it to model.cif first",
    ),
    "chains": (
        "Detect chains and the chain table",
        "Detect chains reads the structure's first model and lists its chains "
        "in file order. It also fills Parts with one part per chain, replacing "
        "what was there. Chains with a blank ID are skipped. Use it after "
        "typing a structure path.\n\n"
        "In the table, the atoms column includes hydrogens. Residue numbers are "
        "as written in the file. A chain ID that is a space shows as (blank). "
        "For mmCIF, the chain ID is the author chain ID (auth_asym_id), "
        "or label_asym_id if "
        "there is none.\n\n"
        "Waters are not listed unless Keep solvent is ticked. Click Detect "
        "chains again after changing that box.\n\n"
        "When Parts by is chains, a chain in no part is left out of the print. "
        "The log and the report name it. Atoms with a blank chain ID are left "
        "out too, because ChimeraX cannot select a blank chain ID. When Parts "
        "by is atom selections, these atoms go to the rest line, if Selections "
        "has one.\n\n"
        "Command line: no separate step. A run prints each chain's atom and "
        "residue counts as it starts.",
        "chain  atoms  residues  numbering  residue types\n"
        "A      342    18        8–25       DC×18\n"
        "C      396    18        9–26       DG×18\n"
        "2 chain(s), 1 model(s), pdb",
    ),
    "parts": (
        "Parts (colour order)",
        "Which chains go into which colour, used when Parts by is chains. Each "
        "part is one filament and one STL file, such as <tag>_p1_chainA.stl, "
        "where <tag> is the Tag (file prefix). "
        f"With more than {AMS_SLOTS} filaments (Pads add one), the log and the "
        f"report note that one {AMS_SLOTS}-slot AMS is not enough.\n\n"
        "Separate parts with spaces (or |). Join chains into one part with a "
        "comma (or +). Chain IDs must match the file exactly.\n\n"
        "A chain may be in only one part, and at least two parts are needed. "
        "Blank means every chain with an ID is its own part, in file order. "
        "Chains in no part are not printed.\n\n"
        "The order matters. Without Blob parts, the parts are cut out of the "
        "whole model's surface one at a time, P1 first. The last part gets what "
        "is left.\n\n"
        "Where two parts touch, the seam lies about 0.1–0.2 Å inside the "
        "earlier part. Reorder the parts to choose which side that is.\n\n"
        "With Blob parts ticked, each part except the last becomes a blob, a "
        "molmap surface of its own atoms. The last part fills the whole surface "
        "around the blobs.\n\n"
        "Command line: --parts A C. Quote a |, as in --parts 'A+B|C', or the "
        "shell reads it as a pipe. --chains A,C is a shorthand for one chain per "
        "part.",
        "`A C`        two colours: chain A, then chain C\n"
        "`A,B C`      chains A and B share one colour\n"
        "`A+B | C`    the same, written another way\n"
        "`C A`        C cut out first: the seam sits inside C",
    ),
    "parts_by": (
        "Parts by: chains or atom selections",
        "How you define the parts. With chains (the default), each part is one "
        "or more whole chains, typed in Parts. With atom selections, each part "
        "is an atom selection on its own line in Selections.\n\n"
        "Atom selections let a part be less than a chain, such as one strand's "
        "backbone. They also let one chain's atoms go to several parts.\n\n"
        "The split itself works the same either way. The window shows only the "
        "fields for the chosen way, and only those are used. Switching keeps "
        "the text in the hidden fields.\n\n"
        "Sticks (short rods that join the last part to the blobs) need atom "
        "selections, because they follow bonds. With chains, the Sticks box is "
        "unticked and greyed out. Switching to atom selections with Blob parts "
        "ticked makes it available and ticks it (see Sticks).\n\n"
        "Command line: --parts A C for chains. For atom selections, give --part "
        "once per part, e.g. --part 'bbA=/A & backbone' --part rest. --part "
        "cannot be used together with --parts or --chains.",
        "Parts by chains, typed in Parts:\n"
        "  `A C`\n"
        "  P1 = chain A, P2 = chain C\n"
        "\n"
        "Parts by atom selections, typed in Selections:\n"
        "  `bbA = /A & backbone`\n"
        "  `bbC = /C & backbone`\n"
        "  `rest`\n"
        "  P1 = chain A's backbone, P2 = chain C's backbone,\n"
        "  P3 = every other atom: the bases of both strands",
    ),
    "part": (
        "Selections (one part per line)",
        "Type one part per line, in colour order, starting with P1. A line is "
        "either an atom selection in the chosen Convention, or the word rest. "
        "The ? beside Convention shows the syntax.\n\n"
        "A line may start with a name, as in bbA = /A & backbone. The name goes "
        "into the STL file name, <tag>_p1_bbA.stl, where <tag> is the Tag (file "
        "prefix). Without a name, the part /A & backbone is named "
        "A_backbone.\n\n"
        "A name must start with a letter. It may contain only letters, digits "
        "and the characters _ (underscore), + and -.\n\n"
        "The word rest takes every atom that no other line takes. It may be "
        "named too (bases = rest). Give it at most once, anywhere in the order. "
        "At least two lines are needed, and none may contain a semicolon.\n\n"
        "The order matters. Without Blob parts, P1 is cut out of the model's "
        "surface first, then P2, and so on. With Blob parts, every part but the "
        "last becomes a blob (its own molmap surface). "
        "The last line's part gets what is left, even if it "
        "is not rest.\n\n"
        "A line that selects no atoms stops the run. An "
        "atom two lines select goes to the earlier part (see Shared atoms). "
        "Without a rest line, atoms no line selects are not printed, and "
        "the log says how many.\n\n"
        "For the bases of a nucleic acid alone, write sideonly or ~backbone, "
        "not sidechain (see Shared atoms).\n\n"
        "Command line: one --part per line, in order, e.g. --part "
        "'bbA=/A & backbone' --part rest. Quote each value, with double quotes "
        "if it has a prime (C1').",
        "Typed in Selections, ChimeraX convention:\n"
        "  `bbA = /A & backbone`\n"
        "  `bbC = /C & backbone`\n"
        "  `rest`\n"
        "The parts, on a duplex of 18-nt strands A and C:\n"
        "  P1 bbA   chain A's backbone              198 atoms\n"
        "  P2 bbC   chain C's backbone              198 atoms\n"
        "  P3 rest  everything else (the bases)     342 atoms\n"
        "\n"
        "The same parts in Chimera's convention. The list names\n"
        "only the standard backbone heavy atoms. That is enough\n"
        "for this duplex, which has no hydrogens. Backbone per\n"
        "chain writes the full list.\n"
        f"  `bbA = :.A{CHIMERA_DNA_BACKBONE}`\n"
        f"  `bbC = :.C{CHIMERA_DNA_BACKBONE}`\n"
        "  `rest`\n"
        "\n"
        "In a line, `bbA` is the part's name, `=` joins it to the\n"
        "selection, and `/A & backbone` is the selection.\n"
        "`rest` is this tool's word, not a selection.",
    ),
    "selection_syntax": (
        "Convention (selection syntax)",
        "Which program's rules the Selections are written in. With ChimeraX (the "
        "default), ChimeraX reads them. With Chimera, UCSF Chimera 1.x reads "
        "them in the background before the surfaces are made. No Chimera window "
        "opens.\n\n"
        "Choose Chimera if your selections are already in Chimera's syntax. "
        "Chimera must then be installed. Its path goes in the Chimera field, "
        "shown for this convention.\n\n"
        "Both conventions name atoms with @ (@P) and list them with a comma "
        "(@P,OP1). Both combine selections with & (and), | (or) and ~ (not). "
        "The table below shows how they differ.\n\n"
        "In Chimera, a comma cannot add another chain after a chain ID. "
        "So :12-20.A,C does not add chain C.\n\n"
        "Chimera only finds which atoms each line selects. ChimeraX then builds "
        "the surfaces from exactly those atoms. The same atoms give identical "
        "STLs in either convention.\n\n"
        "If Chimera selects an atom that ChimeraX "
        "cannot find, that atom is left out and the log says so. If the file "
        "has two atoms with the same chain, residue and atom name, a part whose "
        "Chimera selection names one of them takes both. The log and the report "
        "note this.\n\n"
        "Command line: --selection-syntax chimera (default chimerax).",
        _convention_table(),
    ),
    "overlap": (
        "Shared atoms",
        "What happens to an atom that two Selections lines both select.\n\n"
        "With \"earlier part keeps them\" (the default), a shared atom goes to "
        "the part listed first. The log and the report say how many atoms each "
        "pair of parts shares.\n\n"
        "With the default, put the narrow part first and a broad one after it. "
        "For example, "
        "put bbA = /A & backbone first and A = /A second. P1 gets "
        "chain A's backbone. P2 gets the rest of chain A.\n\n"
        "With \"refuse the run\", the run stops before any surface is made and "
        "names the parts that share atoms. Choose it to catch overlaps you did "
        "not intend.\n\n"
        "The rest line never shares, because it takes only atoms that no other "
        "line takes. A part whose atoms all go to earlier parts stops the "
        "run.\n\n"
        "For nucleic acids, ChimeraX's sidechain keyword includes the sugar "
        "ring atoms C1', C2', C3', C4' and O4'. The backbone keyword includes "
        "them too. So /A & backbone and /A & sidechain share five atoms per "
        "nucleotide. For the bases alone, write sideonly.\n\n"
        "Command line: --overlap error (default first).",
        "Typed in Selections:\n"
        "  `bbA = /A & backbone`\n"
        "  `scA = /A & sidechain`\n"
        "  `rest`\n"
        "What each part gets, on a duplex of 18-nt strands A and C:\n"
        "  P1 bbA   chain A's backbone                  198 atoms\n"
        "  P2 scA   chain A's sidechain (bases and sugar\n"
        "           rings), less the 90 sugar atoms P1\n"
        "           keeps                               144 atoms\n"
        "  P3 rest  everything else: chain C            396 atoms\n"
        "The note in the log and the report:\n"
        "  P1 (bbA) and P2 (scA) both select 90 atom(s), e.g.\n"
        "  A:8@C4', A:8@O4', A:8@C3': the earlier part, P1, keeps them",
    ),
    "fill_backbone": (
        "Backbone per chain",
        "This button fills Selections with one line per chain, selecting that "
        "chain's "
        "backbone. A rest line follows for everything else (bases, side chains, "
        "ligands). The backbone lines are named bb plus the chain ID (bbA), in "
        "file order. The button also sets Parts by to atom selections.\n\n"
        "Use it to print each strand's backbone in its own colour and all the "
        "bases in one more colour. Then edit the lines as needed. You are asked "
        "before other lines in Selections are replaced.\n\n"
        "The button uses the chains Detect chains last listed. After typing a "
        "new structure path, click Detect chains first. A chain with a blank ID, "
        "or with no nucleotide or amino-acid residue, gets no line. Its atoms go "
        "to the rest line.\n\n"
        "Chimera has no backbone keyword, so in the Chimera convention each "
        "line lists the backbone atom names instead (see the example). With standard "
        "atom names, both conventions select the same atoms. A hydrogen with an "
        "unusual name may be selected by one program only. This matters only "
        "when Exclude hydrogens is unticked.\n\n"
        "Command line: give each line as a --part value. The Show command button "
        "prints the whole command, with these --part values.",
        "For a DNA duplex with chains A and C, the button writes,\n"
        "in ChimeraX's convention:\n"
        "  `bbA = /A & backbone`\n"
        "  `bbC = /C & backbone`\n"
        "  `rest`\n"
        "and in Chimera's convention (a long line wraps here):\n"
        f"  `bbA = :.A@{','.join(NA_BACKBONE_NAMES)}`\n"
        f"  `bbC = :.C@{','.join(NA_BACKBONE_NAMES)}`\n"
        "  `rest`",
    ),
    "palette": (
        "Palette (part colours)",
        "Chooses the colours of the parts in the previews (PNG and GLB) and "
        "in the swatches beside this menu. Pick the palette closest to the "
        "filaments you will load. The previews then look like the print.\n\n"
        "The STLs carry no colour and are the same with any palette. You "
        "choose the filaments in the slicer. Part 1 (P1) takes the first "
        "colour, part 2 (P2) the second, and so on.\n\n"
        "The default is this tool's own colours. Their order is blue, orange, "
        "green, red, purple, teal, yellow, brown, then again from blue.\n\n"
        "DiLiuLab holds the nine colours the lab uses in its figures, stored "
        "in assets/diliulab_colors.json. Their order is red, blue, magenta, "
        "cyan, orange, purple, green, yellow, mint green, then again from "
        "red.\n\n"
        "DiLiuLab T100 is the full colour. T80, T60, T40 and T20 are lighter "
        "tints, mixed toward white. A smaller number is lighter. T40 and T20 "
        "are hard to see on the preview's white background.\n\n"
        "The report names each part's colour and records any palette other "
        "than the default.\n\n"
        "Command line: --palette DiLiuLab, or --palette DiLiuLab-T80 for a "
        "tint.",
        "default          P1 blue, P2 orange, P3 green ...\n"
        "DiLiuLab T100    P1 red, P2 blue, P3 magenta ...\n"
        "DiLiuLab T80     the same colours, one step lighter\n"
        "a report's parts line with --palette DiLiuLab:\n"
        "  parts       P1 = A (342 atoms, red)   P2 = C (396 atoms, blue)",
    ),
    "out": (
        "Output folder",
        "The folder where the run writes the STLs, the report, the previews "
        "and the logs. Fill it in to put the files somewhere other than the "
        "default folder. A folder that does not exist yet is created.\n\n"
        "Blank means a folder named after the tag, inside the "
        "current folder. The current folder is the one this window was "
        "started in. A relative path (one that does not start with / or ~) "
        "also starts from there.\n\n"
        "Curve It starts this window in the loaded structure's folder. With no "
        "structure loaded, the window starts in the folder Curve It was "
        "started from. If that folder cannot be written to, the window starts "
        "in your home folder.\n\n"
        "The grey line under Tag shows the folder and file names the run will "
        "use.\n\n"
        "Several runs can share one folder if their tags differ. A new run "
        "with the same tag moves that tag's earlier files into a _previous_ "
        "folder (see Run split). Other files are never touched.\n\n"
        "Command line: --out FOLDER.",
        "blank, window started in ~/prints, structure duplex.pdb:\n"
        "  ~/prints/duplex_molmap4_split/\n"
        "    duplex_molmap4_split_p1_chainA.stl\n"
        "    duplex_molmap4_split_p2_chainC.stl\n"
        "    duplex_molmap4_split_whole.stl\n"
        "    duplex_molmap4_split_report.txt, .json\n"
        "    duplex_molmap4_split_preview.png, .glb\n"
        "    duplex_molmap4_split_work/\n"
        "`~/prints/run2`   ->  ~/prints/run2/duplex_molmap4_split_...",
    ),
    "tag": (
        "Tag (file prefix)",
        "The name every output file starts with. With Output folder blank, "
        "the tag also names the folder. Give a tag to keep two runs of one "
        "structure side by side, for example at two contour levels.\n\n"
        "Blank means <structure stem>_molmap<resolution>_split. The "
        "stem is the file name without .gz and without its extension. The "
        "resolution is written without trailing zeros. A Resolution of 4.0 Å "
        "gives molmap4, and 3.7 Å gives molmap3.7.\n\n"
        "The letters A–Z and a–z, the digits 0–9 and the four marks . _ + - "
        "are kept. Any other character, such as a space or a slash, becomes _. "
        "Several such characters in a row become a single _. Any _ at the "
        "start or the end is dropped. If no characters are left, the tag "
        "becomes model.\n\n"
        "A new run with the same tag in the same folder replaces the files of "
        "that tag. The earlier ones move into a _previous_ folder (see Run "
        "split).\n\n"
        "Command line: --tag NAME.",
        "duplex.pdb, Resolution 4, Tag blank:\n"
        "  duplex_molmap4_split_p1_chainA.stl\n"
        "  duplex_molmap4_split_p2_chainC.stl\n"
        "  duplex_molmap4_split_whole.stl\n"
        "1abc.pdb.gz, Resolution 3.7, Tag blank:  1abc_molmap3.7_split\n"
        "`my run`   ->  my_run_p1_chainA.stl",
    ),
    "chimerax": (
        "ChimeraX",
        "Where the UCSF ChimeraX program is on this computer. The tool runs "
        "ChimeraX in the background to build the molmaps and their surfaces. "
        "The window usually fills this in for you. Change it only if ChimeraX "
        "is not found, or to use another version.\n\n"
        "Give the program file, or on macOS the ChimeraX .app. For an .app, "
        "the tool runs the program inside it, <app>/Contents/MacOS/ChimeraX.\n\n"
        "When the window opens, it first tries the path from your last run, "
        "if that path still works. Next it tries $CHIMERAX, a path that can be "
        "set in the terminal before starting the tool (export CHIMERAX=...). "
        "If $CHIMERAX is not set, the window searches /Applications, "
        "~/Applications, the folders on your PATH (where the terminal looks "
        "for programs), /usr/bin, /usr/local/bin, and C:\\Program Files on "
        "Windows.\n\n"
        "A path in this field, or in $CHIMERAX, must lead to an installed "
        "ChimeraX. If it does not, the run stops with an error and does not "
        "search. To make the run search again, clear the field and fix or "
        "unset a wrong $CHIMERAX.\n\n"
        "Command line: --chimerax PATH.",
        "`/Applications/ChimeraX.app`   the app; the program inside it is run\n"
        "`/Applications/ChimeraX.app/Contents/MacOS/ChimeraX`   the same program\n"
        "`/usr/bin/chimerax`   Linux",
    ),
    "chimera": (
        "Chimera",
        "Where UCSF Chimera 1.x is on this computer. Chimera is the older "
        "program, not ChimeraX. The tool uses Chimera only to interpret "
        "Selections written in Chimera's syntax, for example :12-20.A instead "
        "of ChimeraX's /A:12-20. ChimeraX still builds every map. This row "
        "appears only when Parts by is atom selections and Convention is "
        "Chimera.\n\n"
        "Give the program file, or on macOS the Chimera .app. For an .app, "
        "the tool runs the program inside it, <app>/Contents/MacOS/chimera. A "
        "ChimeraX path is refused.\n\n"
        "When the window opens, it fills in this field the same way as the "
        "ChimeraX field, with $CHIMERA in place of $CHIMERAX. The search looks "
        "in /Applications, ~/Applications, the folders on your PATH, "
        "/usr/local/bin, /opt/UCSF, and C:\\Program Files on Windows.\n\n"
        "When a run needs Chimera, a path in this field or in $CHIMERA must "
        "lead to an installed Chimera. If it does not, the run stops with an "
        "error and does not search. If Chimera is not found, install it from "
        "https://www.cgl.ucsf.edu/chimera/download.html. Or write the "
        "Selections in ChimeraX's syntax and set Convention to ChimeraX.\n\n"
        "Command line: --chimera PATH, used with --selection-syntax chimera.",
        "`/Applications/Chimera.app`   the app; the program inside it is run\n"
        "`/Applications/Chimera.app/Contents/MacOS/chimera`   the same program\n"
        "`/opt/UCSF/Chimera64-1.19/bin/chimera`   Linux",
    ),
    "resolution": (
        "Resolution (Å)",
        "How much the atoms are blurred before the surface is drawn. It is the "
        "resolution of ChimeraX's molmap command.\n\n"
        "A smaller value follows the atoms more closely and shows more detail. It "
        "also opens more holes and tunnels through the surface. A larger value gives "
        "a smoother, rounder model. For more detail, try 3.7 Å. It usually still "
        "gives a surface with few holes.\n\n"
        "With K penalty slope blank, Resolution also sets K. K shapes the boundary "
        f"between two colours (see K penalty slope). At {DOC_RESOLUTION:g} Å with Grid spacing "
        f"{DOC_GRID:g} Å, a blank K is the tested value {DOC_K:g}. No K scan runs "
        "then unless you ask for one.\n\n"
        "At any other resolution, a blank K is rescaled, and a K scan checks it. "
        "The scan adds one ChimeraX pass. K is not used when Blob parts is "
        "ticked.\n\n"
        "With Tag blank, the resolution goes into the file names (molmap4, "
        "molmap3.7). Runs at different resolutions then keep separate files.\n\n"
        f"Blank means {DOC_RESOLUTION:g} Å. The value must be above 0.\n\n"
        "Command line: --resolution 3.7.",
        f"`{DOC_RESOLUTION:g}`     default: K = {DOC_K:g}, no K scan\n"
        "`3.7`   more detail; the K scan tries 7.4 to 22.2\n"
        "`3`     still more detail and more holes; the K scan tries 6 to 18",
    ),
    "grid": (
        "Grid spacing (Å)",
        "The spacing of the grid that every density map is computed on. It is the "
        "gridSpacing option of ChimeraX's molmap command. The spacing sets the finest "
        "detail the colour boundaries can show.\n\n"
        "Left to its own default, molmap uses one third of the resolution, "
        f"{DOC_RESOLUTION / 3:.2f} Å at {DOC_RESOLUTION:g} Å. Such a grid places a "
        "colour boundary only to about 1.3 mm at Scale 1. The default "
        f"{DOC_GRID:g} Å places it much more finely. A spacing above {DOC_GRID:g} Å "
        "gets a warning in the log.\n\n"
        "A finer grid such as 0.25 Å has 8 times the grid points. The run is slower "
        "and the STLs have more triangles. The run checks the parts at several "
        "contour levels (the densities at which surfaces are drawn). Sometimes no "
        "level is accepted, because parts break into extra pieces or do not add up "
        "to the whole model. The run may then suggest 0.25 Å.\n\n"
        "As with Resolution, any other spacing rescales a blank K and adds a K scan "
        "(see K penalty slope). K is not used when Blob parts is ticked.\n\n"
        f"Blank means {DOC_GRID:g} Å. The value must be above 0.\n\n"
        "Command line: --grid 0.25.",
        f"`{DOC_GRID:g}`    default; K = {DOC_K:g} at Resolution {DOC_RESOLUTION:g}\n"
        "`0.25`   8 times the grid points, slower; the K scan tries 16 to 48",
    ),
    "dust": (
        "Dust size (Å)",
        "Clears small loose bits off the surfaces and fills small sealed hollows. "
        "Loose pieces up to this size across are removed. Sealed cavities up to this "
        "size are filled. Lower Dust size to keep small pieces such as ions. Raise it "
        "to clear more specks.\n\n"
        "Loose bits are judged on the whole model (all colours together). A part "
        "loses a bit only when the whole loses it. A part's tail after "
        "a chain break therefore keeps its colour while the whole keeps it.\n\n"
        "Dust never removes the whole model's largest piece, or the piece holding "
        "each part's largest molecule. A small separate molecule, such as a ligand, "
        "therefore survives as a part of its own. If it shares a part with a larger "
        "molecule, it is removed like any speck. To keep several ions that share one "
        "part, lower Dust size.\n\n"
        "At the start of a run, a log note lists the molecules that will not print, "
        "by chain (by part with atom selections). If a part comes out empty at every "
        "contour level tried, the run suggests a smaller Dust size.\n\n"
        f"Blank means {DEFAULT_DUST:g} Å. The value must be 0 or more. 0 removes and "
        "fills nothing.\n\n"
        "Command line: --dust 10.",
        f"`{DEFAULT_DUST:g}`   loose pieces up to {DEFAULT_DUST:g} Å across are removed,\n"
        f"     sealed cavities up to {DEFAULT_DUST:g} Å across are filled\n"
        "`0`    nothing is removed, no cavity is filled",
    ),
    "k": (
        "K penalty slope",
        "K sets how closely the boundary between two colours follows the halfway "
        "surface. There, both parts' atoms give equal molmap density. A part is "
        "penalised for reaching past that surface, and K is the slope of the "
        "penalty. A higher K keeps the boundary closer to the halfway "
        "surface.\n\n"
        "K moves the boundary by only hundredths of a mm, so you can usually "
        f"leave this field blank. At the default Resolution ({DOC_RESOLUTION:g} Å) and "
        f"Grid spacing ({DOC_GRID:g} Å), blank means K = {DOC_K:g}, the tested "
        "value. At other settings, or with K candidates or Force a K scan, blank "
        "runs a K scan instead.\n\n"
        f"A K scan tries K0 × {K_SCAN_FACTORS[0]:g} to K0 × {K_SCAN_FACTORS[-1]:g} "
        f"(or your K candidates), where K0 = {DOC_K:g} × (resolution/{DOC_RESOLUTION:g}) × "
        f"({DOC_GRID:g}/grid). It keeps the value nearest K0 that gives clean "
        "part shapes (each part a closed solid, not broken into extra "
        "pieces).\n\n"
        "A number typed here is used as it is, with no K scan, even with K "
        "candidates or Force a K scan. It must be above 0. With Blob parts ticked, "
        "K is used only by Divide the rest by chain. Blank then means K0, or the "
        "nearest value that gives clean shapes.\n\n"
        f"On the model used to choose K = {DOC_K:g}, K below about 12, or 20 and "
        "above, gave flawed part shapes. Other models can differ. The switchback666 "
        "duplex gives clean shapes for every K from 8 to 24.\n\n"
        "Command line: --k 16.",
        f"blank, Resolution {DOC_RESOLUTION:g} Å, Grid {DOC_GRID:g} Å\n"
        f"        K = {DOC_K:g}, no scan (unless K candidates or Force a K scan)\n"
        f"blank, Resolution 3.7 Å, Grid {DOC_GRID:g} Å\n"
        "        K scan "
        f"{', '.join(f'{round(DOC_K * 3.7 / DOC_RESOLUTION * x, 2):g}' for x in K_SCAN_FACTORS)}\n"
        f"        keeps {round(DOC_K * 3.7 / DOC_RESOLUTION, 2):g} if K = "
        f"{round(DOC_K * 3.7 / DOC_RESOLUTION, 2):g} gives clean shapes\n"
        "`14`    K = 14, no scan",
    ),
    "k_list": (
        "K candidates",
        "Your own K values to try in a K scan, separated by commas or spaces. K "
        "sets how closely the boundary between two colours follows the halfway "
        "surface (see K penalty slope). Use this field to test values the "
        "automatic scan would not try.\n\n"
        "A list runs a K scan, even at the default Resolution and Grid spacing. "
        "Each value is tested at Level scan centre, or at Contour level if that "
        "field is filled in.\n\n"
        "The scan keeps the value nearest K0, the automatic K, that gives clean "
        "part shapes (each part a closed solid, not broken into extra pieces). "
        "If none of your values is clean, K0 is used, even if it is not in your "
        "list.\n\n"
        "Blank means no list. A K scan, when one runs, then tries its own values "
        "around K0. The list "
        "is ignored when K penalty slope is filled in or Blob parts is ticked. It "
        "must still be a valid list of numbers above 0, or the run does not "
        "start.\n\n"
        "Command line: --k-list 12,16,20.",
        f"`12,16,20`   at Resolution {DOC_RESOLUTION:g} Å, Grid {DOC_GRID:g} Å, "
        f"K0 = {DOC_K:g}.\n"
        "             When all three give clean part shapes, the log shows:\n"
        "    K=12     fields: clean\n"
        "    K=16     fields: clean\n"
        "    K=20     fields: clean\n"
        f"    -> K = {DOC_K:g} (clean candidate nearest K0 = {DOC_K:g})",
    ),
    "level": (
        "Contour level",
        "Fixes the contour level instead of searching for one. The contour level "
        "is the density at which the surface is drawn, as in ChimeraX's Volume "
        "Viewer. A lower level gives a fuller model.\n\n"
        "Fill it in to repeat an earlier run. Copy the level and K from the "
        "REPRODUCE line in that run's report, or paste the whole line into a "
        "terminal. With Blob parts, the line gives the blob skin instead of "
        "K.\n\n"
        "Blank means a level scan. The scan picks the accepted level nearest "
        "Level scan centre.\n\n"
        "A fixed level gets the same checks as a scanned one, but the whole "
        "model (all colours together) need not have one piece per separate "
        "molecule. If the contour joins or splits molecules, the report only "
        "warns.\n\n"
        "If a fixed level fails a check but the parts can be built, they are "
        "written anyway. The report then has a FAIL line, and the run ends with "
        f"exit code {EXIT_FAIL}. If the parts cannot be built, or the level is at "
        "or above the map's highest density, the run stops with an error. The "
        "level must be above 0.\n\n"
        "Command line: --level 0.112.",
        "blank     scan around Level scan centre\n"
        "`0.112`   use 0.112 as it is, with no level scan",
    ),
    "level_guess": (
        "Level scan centre",
        "The contour level the level scan is centred on. Lower it for a fuller "
        "model, or raise it for a thinner one. The scan tries levels on both "
        "sides and uses the accepted level nearest the centre. A K scan, when "
        "one runs, is also done at this level.\n\n"
        "Blank means molmap's own automatic level, rounded to 3 decimals. "
        "ChimeraX uses this level when it first shows a molmap. A surface at "
        "this level encloses 95 % of the map's density. The log calls it the "
        "molmap auto level.\n\n"
        "A level is accepted only if, among other checks, the whole model (all "
        "colours together) has one piece per separate molecule. Heavy atoms closer "
        f"than {CONTACT_CUTOFF:g} Å belong to one molecule. If no level gives that "
        "count, the program settles for another count. The report names the "
        "count it used.\n\n"
        "If no level is accepted because the whole model fails a check, the run "
        "suggests moving the centre. The centre must be above 0. It is ignored "
        "when Contour level is filled in.\n\n"
        "Command line: --level-guess 0.12.",
        "blank     auto level 0.11203, so the centre is 0.112\n"
        "`0.104`   with the default span and step, tries\n"
        "          0.096 to 0.112 in steps of 0.002",
    ),
    "span": (
        "Level scan span (±)",
        "How far the level scan reaches on each side of Level scan centre, in "
        "contour level units. A wider span tries more levels. Widen it if no "
        "level is accepted. Narrow it to make the run faster.\n\n"
        f"Blank means {DEFAULT_SPAN:g}. With the default step of "
        f"{DEFAULT_STEP:g}, the scan tries "
        f"{2 * round(DEFAULT_SPAN / DEFAULT_STEP) + 1} levels. These are the "
        f"centre and {round(DEFAULT_SPAN / DEFAULT_STEP)} on each side.\n\n"
        "If no level is accepted, the program tries once more with the span "
        "doubled. To skip that second try, tick Do not widen a failed level "
        "scan.\n\n"
        "Each extra level adds run time. At every level, the program builds the "
        "surface of the whole model and of each part. The span must be above 0 "
        "and at least the step. The span is not used when Contour level is "
        "filled in.\n\n"
        "Command line: --level-span 0.008.",
        "with step 0.002 and centre 0.112:\n"
        "`0.008`   tries 0.104, 0.106 ... 0.120 (9 levels);\n"
        "          widened: 0.096 ... 0.128 (8 more)\n"
        "`0.004`   tries 5 levels; widened: ± 0.008 (4 more)",
    ),
    "step": (
        "Level scan step",
        "The gap between neighbouring levels in the level scan, in contour level "
        "units. A smaller step tries more levels within the same span.\n\n"
        "A smaller step takes longer, but it can find an accepted level between "
        "two rejected ones. Sometimes no level is accepted because the whole model "
        "(all colours together) fails a check, such as its piece count. The run "
        "then suggests a step of 0.001, or moving Level scan centre.\n\n"
        "This is not ChimeraX's surface step (the voxel step). The program always "
        "draws every surface at full detail.\n\n"
        f"Blank means {DEFAULT_STEP:g}. The step must be above 0 and no larger "
        "than the span, or the run does not start. The step is not used when "
        "Contour level is filled in.\n\n"
        "Command line: --level-step 0.001.",
        "with span 0.008:\n"
        "`0.002`   9 levels\n"
        "`0.001`   17 levels, over the same range",
    ),
    "scale": (
        "Scale (mm per Å)",
        "How many millimetres one ångström becomes in the exported files. Slicers "
        "read STL units as millimetres, so the default 1 prints 1 Å as 1 mm.\n\n"
        "Raise it for a bigger print, lower it for a smaller one. Set the print size "
        "here, not in the slicer. The report's sizes, layer counts and warnings then "
        "match the real print.\n\n"
        "Scale only resizes the written files, such as the STLs and the GLB preview. "
        "The split itself is computed in Å. The report's volumes stay in Å³.\n\n"
        "Pads (slabs under the blobs) are the exception. Two of their rules are in mm "
        f"at the exported size. A pad under {PAD_MIN_AREA:g} mm² is dropped. A pad "
        f"that would end less than {2 * LAYER_H:g} mm above the bed goes down to the "
        "bed. Pads made at different scales can therefore differ in more than size.\n\n"
        "At a small scale, the report warns when pads or sticks get too thin to "
        "print. It also warns when pads come too close to other parts.\n\n"
        "Blank means 1. The value must be above 0.\n\n"
        "Command line: --scale 2.",
        "from a report's PRINTING section (sizes rounded), Lay flat unticked:\n"
        "`1`    24.9 x 67.2 x 24.7 Å  ->  24.9 x 67.2 x 24.7 mm\n"
        "`2`    24.9 x 67.2 x 24.7 Å  ->  49.8 x 134.5 x 49.3 mm",
    ),
    "lay_flat": (
        "Lay flat for printing",
        "Turns the model to lie flat for printing. Its long axis (the direction it "
        "spreads most) runs along X. Its short axis (where it is thinnest) points "
        "up. The model is centred in X and Y, with its lowest point at Z = 0.\n\n"
        "Every part, the whole model (all colours together) and the "
        "previews turn together. The parts therefore still fit together exactly. Ticked "
        "by default. Untick it to keep the structure file's own coordinates (the PDB "
        "frame), for example to match other files in that frame.\n\n"
        "A lower model needs fewer layers. On a multi-material printer, fewer layers "
        "mean less purge waste. With Lay flat unticked, the report's PRINTING section "
        "says when lying flat would cut the height by more than 20 %.\n\n"
        "You can also turn the model in the slicer, if all the parts turn together "
        "as one object. With Pads ticked, do not tilt or flip it there. The pads are "
        "built for the exported up direction (see Pads).\n\n"
        "Command line: on by default; --no-lay-flat keeps the PDB frame.",
        "a triplex at Scale 1, from the report's PRINTING section:\n"
        f"off   67.1 mm tall, ~336 layers at {LAYER_H:g} mm\n"
        "on    27.4 mm tall, ~138 layers",
    ),
    "k_scan": (
        "Force a K scan",
        "Runs a K scan even at the default Resolution "
        f"({DOC_RESOLUTION:g} Å) and Grid spacing ({DOC_GRID:g} Å). Off (the "
        f"default), K = {DOC_K:g} is used there without a scan. K sets how "
        "closely the boundary between two colours follows the halfway surface "
        "(see K penalty slope).\n\n"
        "The scan tries "
        f"{', '.join(f'{DOC_K * x:g}' for x in K_SCAN_FACTORS)}, or your K "
        "candidates if given. It keeps the value nearest "
        f"{DOC_K:g} that gives clean part shapes (each part a closed solid, not "
        f"broken into extra pieces). If no value is clean, K = {DOC_K:g} is used "
        "anyway.\n\n"
        f"Tick this box for an unusual model. The scan then confirms K = {DOC_K:g}, "
        f"or finds a working value near {DOC_K:g} when {DOC_K:g} fails. The scan "
        "adds one more ChimeraX pass, so the split takes longer. K moves the "
        "boundary by only hundredths of a mm, so the default is usually "
        "fine.\n\n"
        "This box is ignored when K penalty slope is filled in or Blob parts is "
        "ticked.\n\n"
        "Command line: --k-scan.",
        f"at Resolution {DOC_RESOLUTION:g} Å, Grid {DOC_GRID:g} Å, the scan tries "
        f"{', '.join(f'{DOC_K * x:g}' for x in K_SCAN_FACTORS)}\n"
        f"and keeps {DOC_K:g} whenever K = {DOC_K:g} gives clean shapes",
    ),
    "allow_multi_shell": (
        "Allow parts with several shells",
        "Lets a part come out in any number of shells (separate closed pieces). "
        "Tick it when an intact part gets a FAIL for its piece count. Tick it also "
        "when no contour level is accepted and the run suggests this box.\n\n"
        "Off (the default), the run compares each part's piece count with its "
        f"molecules. Heavy atoms within {CONTACT_CUTOFF:g} Å of each other, directly or "
        "through other atoms, belong to one molecule. A chain is normally one "
        "molecule, and a chain with a break is two.\n\n"
        "The run will not use a contour level at which a part has more pieces than "
        "molecules. The report also wants exactly as many pieces as molecules. A part with "
        "fewer gets a FAIL line (exit code 3). A broken chain in one piece does this, "
        "and so do merged blobs of one part.\n\n"
        "Ticked, the run no longer flags a part cut into loose islands by its "
        "neighbours. The whole model's piece count and all other checks still "
        "apply.\n\n"
        "Command line: --allow-multi-shell.",
        None,
    ),
    "blobs": (
        "Blob parts",
        "Ticked, every part except the last becomes a blob. A blob is the molmap "
        "surface of that part's atoms alone, at the run's contour level. Each blob is "
        "trimmed to fit inside the whole model. The last part is the whole model minus "
        "the blobs, so the blobs sit in sockets in it. A blob also takes over a "
        "hair-thin skin of the last part that would cover it (see Blob skin).\n\n"
        "Use blobs for small separate lumps, such as each chain's phosphate groups. "
        "Where two blobs overlap, the earlier part keeps the shared space.\n\n"
        "Off (the default), each part is where its own atoms' density beats the other "
        "parts'. The boundaries then lie midway between neighbouring atoms. A "
        "blob is rounder. It reaches into its neighbours as far as its own molmap "
        "surface does. Example: switchback666 duplex, Resolution 3.7 Å, Blob skin "
        "0.2 Å, no sticks. Chain A's phosphate blobs take up 1,474 Å³, and 1,274 Å³ "
        "the default way.\n\n"
        "List last the part that should fill in around the blobs, usually rest (every "
        "atom not in another part). It is one colour, unless you tick Divide the rest by "
        "chain. K candidates and Force a K scan are not used, and K penalty slope only "
        "by Divide the rest by chain.\n\n"
        "Ticking Blob parts makes Blob skin, Divide the rest by chain and Pads available, "
        "and ticks Pads. When Parts by is atom selections, Sticks also becomes available "
        "and is ticked. Unticking Blob parts unticks these boxes and greys them out.\n\n"
        "If blobs of one part merge, the report shows a FAIL for that part's piece "
        "count. Tick Allow parts with several shells to accept it.\n\n"
        "Command line: --blobs (--pads and --sticks stay off unless given).",
        "Parts by atom selections, Blob parts ticked:\n"
        "  `phosA = /A@P,OP1,OP2,OP3,O5',O3'`\n"
        "  `phosC = /C@P,OP1,OP2,OP3,O5',O3'`\n"
        "  `rest`\n"
        "phosA, phosC = the blobs of each chain's phosphate groups\n"
        "rest = the whole model minus the blobs",
    ),
    "rest_by_chain": (
        "Divide the rest by chain",
        "Gives each chain its own part of the rest. The rest is the last part, the one "
        "around the blobs. It is one colour, even when it holds atoms of several chains, "
        "such as the sugars and bases of both strands of a duplex.\n\n"
        "Ticked, the last part is divided between its chains, with one STL file and one "
        "filament for each. The new parts are named after the last part and the chain: "
        "rest becomes restA and restB. The boundary runs where a split by chains would "
        "put it, where the two chains give equal molmap density. In a duplex, that is "
        "between the two bases of each pair. The parts still fit together without a "
        "gap.\n\n"
        "Nothing else changes. The blobs, the pads and the model's outside are the same "
        "as without this box. With Sticks, each stick goes to its own chain's part. If "
        "the last part holds one chain only, it stays whole and the log says so.\n\n"
        "For one colour per strand, give a strand's blobs and its part of the rest the "
        "same filament in the slicer. With more colours, a print takes longer and uses "
        "more filament for purging.\n\n"
        "The box is greyed out, and not used, unless Blob parts is ticked. Off by "
        "default. K penalty slope sets how closely the boundary follows the halfway "
        "surface. Blank is usually fine.\n\n"
        "Command line: --rest-by-chain, with --blobs.",
        "231 bp DNA knot, chains A and B, Resolution 3.7 Å,\n"
        "parts by atom selections, Blob parts ticked:\n"
        "  `phosA = /A@P,OP1,OP2,OP3,O5',O3'`\n"
        "  `phosB = /B@P,OP1,OP2,OP3,O5',O3'`\n"
        "  `rest`\n"
        "unticked   3 parts: phosA, phosB, rest (84,968 Å³)\n"
        "ticked     4 parts: phosA, phosB,\n"
        "           restA (41,726 Å³) and restB (43,242 Å³)",
    ),
    "blob_skin": (
        "Blob skin (Å)",
        "Lets a blob show its own colour where it faces out. There the last part "
        "(around the blobs) would cover the blob with a hair-thin skin. The blob takes "
        "the skin wherever the skin is thinner than this value and the blob's atoms "
        "give most of the density.\n\n"
        "Use 0 only when each blob must be exactly its own molmap surface. Avoid 0 with "
        "Pads. At 0, the skin covers most outward blob faces, so few get pads.\n\n"
        "At 0 and Scale 1, about half the skin is under 10 µm thick. A slicer should "
        "drop that half (not tested). The previews still show the blobs in the last "
        "part's colour. Near a blob's edge, on near-flat tops or at a large Scale, the "
        "skin can print in patches. The last part's STL also grows by about 70 %.\n\n"
        "At 0.2 Å, skins up to about 0.3 Å thick go to the blob. Larger values change "
        "little.\n\n"
        "The field is greyed out, and not used, unless Blob parts is ticked. Blank "
        f"means {DEFAULT_BLOB_SKIN:g} Å. The value must be from 0 to "
        f"{MAX_BLOB_SKIN:g} Å.\n\n"
        f"Command line: --blob-skin {DEFAULT_BLOB_SKIN:g}.",
        "switchback666 at Resolution 3.7 Å, chain A's phosphate\n"
        "blobs, no sticks:\n"
        "`0.2`   blobs 1,474 Å³ in all; 954 Å² of their surface\n"
        "        is on the outside\n"
        "`0`     blobs 1,437 Å³; the last part's skin covers 96 % of\n"
        "        their outside and seals one blob in completely",
    ),
    "pads": (
        "Pads under blobs that touch the support",
        "Adds pads under the blobs where the slicer's support would touch them. A pad "
        "is a thin slab of its own filament between a blob and the support. Without a "
        "pad, pulling the support off can tear a small blob out.\n\n"
        "A blob face gets a pad when it faces down on the model's outside, at a slope "
        "the slicer will support (see Support angle). Each patch of such faces gets "
        "one pad. The pad hangs straight down to a flat bottom (see Pad "
        "thickness).\n\n"
        f"Each pad keeps a gap of at least {PAD_GAP:g} Å to other parts and blobs. No pad "
        "is made where the same blob continues underneath. Pads under "
        f"{PAD_MIN_AREA:g} mm² are dropped.\n\n"
        "All the pads go into one extra file ending in _pads.stl. Import it with the "
        "part STLs. Give it a filament that comes off the parts. "
        "PVA and BVOH dissolve in water, and PETG breaks away from PLA.\n\n"
        "The pads are built for the exported up direction. In the slicer, do "
        "not tilt or flip the object. Moving, turning about the vertical axis or "
        "scaling evenly is fine. The pads and their gap scale with the object. Set "
        "the print size with Scale, so that the report and the pads' mm rules "
        "match the print. The report warns when the gap "
        "prints under a 0.4 mm line. A pad may then fuse to its neighbour.\n\n"
        "Ticking Blob parts makes this box available and ticks it. Unticking Blob "
        "parts unticks it and greys it out.\n\n"
        "Command line: --pads (with --blobs; off unless given).",
        "210 bp supercoil at Resolution 3.7 Å, phosphate blobs,\n"
        "laid flat, Support angle 45°; P1, P2 = the two blob parts:\n"
        "P1  192 blobs (1,522 Å² in all) would touch the support\n"
        "P2  191 blobs (1,492 Å² in all)\n"
        "about 70 % of them get pads; the others are too\n"
        "close to a neighbour, or too small for a pad",
    ),
    "support_angle": (
        "Support angle (°)",
        "Tells the tool which blob faces the slicer will support, so it can put pads "
        "under them. Downward blob faces that slope less than about this angle from "
        "horizontal get pads.\n\n"
        "Give the support threshold angle set in the slicer (in Bambu Studio, Support > "
        "Threshold angle), or a larger one. A larger angle also pads steeper faces. "
        "That costs only some extra pad filament. A smaller angle leaves some supported "
        "faces without pads. Bambu Studio supports faces that slope less than its "
        "threshold angle plus 1°. This tool adds the same 1°.\n\n"
        "The field is greyed out, and not used, unless Pads is ticked. Blank means "
        f"{DEFAULT_SUPPORT_ANGLE:g}°. The value must be above 0° and below 90°.\n\n"
        f"Command line: --support-angle {DEFAULT_SUPPORT_ANGLE:g}.",
        "`45`   faces sloping less than 46° from horizontal\n"
        "       get pads\n"
        "`35`   only the flatter ones, up to 36°",
    ),
    "pad_thickness": (
        "Pad thickness (Å)",
        "Sets the minimum thickness of each pad. Each pad has a flat bottom at least "
        "this far below the lowest point of the blob faces it covers. A thicker pad "
        "keeps the support farther from the blob. It also uses more pad filament.\n\n"
        "To get mm, multiply the value by Scale and by any scaling you set in the "
        f"slicer. At Scale 1, {DEFAULT_PAD_THICKNESS:g} Å is {DEFAULT_PAD_THICKNESS:g} "
        f"mm, four {LAYER_H:g} mm layers. If you shrink the print to 50 % in the "
        f"slicer, enter {2 * DEFAULT_PAD_THICKNESS:g} Å to keep "
        f"{DEFAULT_PAD_THICKNESS:g} mm.\n\n"
        f"A pad that would end less than {2 * LAYER_H:g} mm above the bed goes down to "
        "the bed and is then thicker. Pads may reach below the model, so the print can "
        "stand up to this much taller. The report warns when this value times Scale is "
        f"under two {LAYER_H:g} mm layers.\n\n"
        "The field is greyed out, and not used, unless Pads is ticked. Blank means "
        f"{DEFAULT_PAD_THICKNESS:g} Å. The value must be above 0 and at most "
        f"{MAX_PAD_THICKNESS:g} Å.\n\n"
        f"Command line: --pad-thickness {DEFAULT_PAD_THICKNESS:g}.",
        "`0.8`   at Scale 1: 0.8 mm, four 0.2 mm layers\n"
        "`0.8`   at Scale 0.5, or at Scale 1 printed at 50 %:\n"
        "        0.4 mm, two layers\n"
        "`1.6`   either way at half size: 0.8 mm again",
    ),
    "sticks": (
        "Sticks from the rest into the blobs",
        "Adds short sticks, like dowels, from the last part into each blob. The "
        "last part is the one listed last, often rest (every atom not in "
        "another part). The other parts are the blobs. Without sticks, a blob "
        "is held only where its surface touches the last part.\n\n"
        "Sticks needs Blob parts ticked and Parts by set to atom selections, "
        "because sticks follow bonds. Once both are set, this box becomes "
        "available and is ticked. Unticking Blob parts, or switching to chains, "
        "unticks it and greys it out.\n\n"
        "Each bond between a blob atom and a last-part atom can get one stick. "
        "Bonds to hydrogens never do. A phosphate blob that holds O5′ and O3′ "
        "gets sticks along O5′-C5′ and O3′-C3′. A phosphate blob without O5′ "
        "and O3′ uses P-O5′ and P-O3′. A base blob uses N9-C1′ or N1-C1′. Each "
        "stick runs along its bond, from just inside the last part to the "
        "blob's atom.\n\n"
        "A stick is left out if it would come within Stick wall of the blob's "
        "outside, or cut one group of bonded atoms apart (see Sticks may cut "
        "necks between unbonded groups). So is a stick whose bond leaves the "
        "blob into air, another blob, or a closed pocket inside the blob. The "
        "report's STICKS section says why any were left out.\n\n"
        "The sticks are in the last part's STL and print in its filament (with "
        "Divide the rest by chain, in their own chain's). They "
        "change nothing on the model's outside, in the previews or in the "
        "pads. The slicer's sliced preview shows them as dots inside the "
        "blobs. In print they thin the blob around them (see Stick "
        "diameter).\n\n"
        "Command line: --sticks, with --blobs and --part.",
        "Measured on a minimized 210 bp DNA ring, Resolution 4.1 Å,\n"
        "phosphate blobs (P, OP1, OP2, OP3, O5′, O3′),\n"
        "1.5 Å sticks, no ball, Stick wall 0.6 Å:\n"
        "840 bonds, 420 O5′-C5′ and 420 O3′-C3′\n"
        "840 sticks made; 2 of them part phosphate groups\n"
        "whose blobs had merged (Sticks may cut necks)\n"
        "sticks reach 1.77–2.16 Å into the blob\n"
        "thinnest blob wall over a stick 0.898 Å",
    ),
    "stick_cut_necks": (
        "Sticks may cut necks between unbonded groups",
        "Lets a stick cut through a thin neck of blob between two groups of "
        "atoms that are not bonded to each other. A group is a set of the "
        "part's atoms joined by bonds, such as one phosphate group or one "
        "base.\n\n"
        "At a coarser Resolution, the blobs of neighbouring groups can merge "
        "through a thin neck, although the groups are not bonded. A stick next "
        "to that neck can cut it. The blob then falls into two pieces, each a "
        "whole group, as it would be at a finer Resolution.\n\n"
        "Ticked, such a stick is kept. A stick is still left out if it would "
        "cut one group apart, or cut off a lump of blob that holds none of the "
        "part's atoms. Unticked, every stick that would split a blob into "
        "pieces is left out, as before version 1.11.0.\n\n"
        "The box is greyed out, and not used, unless Sticks is ticked. Ticked "
        "by default.\n\n"
        "Command line: on by default with --sticks; --no-stick-cut-necks turns "
        "it off.",
        "minimized 210 bp DNA ellipse, Resolution 4.1 Å,\n"
        "phosphate blobs, 1.5 Å sticks, no ball:\n"
        "ticked     840 of 840 sticks made; 4 of them part two\n"
        "           phosphate groups whose blobs had merged,\n"
        "           so the blob parts have 4 more pieces\n"
        "unticked  836 made; those 4 are left out",
    ),
    "stick_diameter": (
        "Stick diameter (Å)",
        "How thick each stick is, in Å. At the default Scale of 1, each Å "
        "prints as 1 mm, before any scaling in the slicer.\n\n"
        "A thicker stick needs more room, with a wall of blob at least Stick "
        "wall thick around it. Fewer blobs have that room, and more sticks are left out. "
        "A thicker stick also leaves more of the blob in thin walls.\n\n"
        "In a test, a minimized 210 bp DNA ring at Resolution 4.1 Å was sliced at 50 % in "
        "0.2 mm layers. The test summed the blobs' area narrower than a 0.4 mm "
        "line over the layers. It was 389, 260 and 208 mm² with 1.5, 1.2 and "
        "1.0 Å sticks, all without balls. Without sticks it was 41 mm².\n\n"
        "A stick narrower than one printed line (about 0.4 mm) may be dropped "
        "by the slicer. The report warns about this at the Scale you set. Set "
        "Scale to your print's scale for the warning to match.\n\n"
        "The field is greyed out, and not used, unless Sticks is ticked. Blank means "
        f"{DEFAULT_STICK_DIAMETER:g} Å. The value must be above 0 and at most "
        f"{MAX_STICK_DIAMETER:g} Å.\n\n"
        f"Command line: --stick-diameter {DEFAULT_STICK_DIAMETER:g}.",
        f"`{DEFAULT_STICK_DIAMETER:g}`   at Scale 1: {DEFAULT_STICK_DIAMETER:g} mm; "
        f"printed at 50 %: {DEFAULT_STICK_DIAMETER / 2:g} mm\n"
        "`1.2`   thinner, for blobs with little room",
    ),
    "stick_ball": (
        "Stick ball (Å)",
        "Adds a ball, like a knob, at the inner end of each stick. The value "
        "is the ball's diameter, in Å. The ball is centred on the blob's atom, "
        "where the stick ends.\n\n"
        "A ball takes more room and leaves a thinner wall of blob over the "
        "stick's end. A ball that would come within Stick wall of the blob's "
        "outside, or cut a group of bonded atoms apart, is dropped. The plain stick is then "
        "tried, and left out if it does not fit either. "
        "The report counts the sticks that kept their ball.\n\n"
        "In a slicing test (not a print), balls only made things worse. "
        "A minimized 210 bp DNA ring at Resolution 4.1 Å "
        "with 1.2 Å sticks was sliced at 50 % in 0.2 mm layers. Balls 1.6 Å "
        "wide added about 775 holes in the blobs' layers and about 750 small "
        "islands of the sticks' filament. The thinnest blob wall over a stick "
        "fell from 1.077 to 0.983 Å.\n\n"
        "The field is greyed out, and not used, unless Sticks is ticked. Blank "
        f"means {DEFAULT_STICK_BALL:g}, no ball. A ball must be wider than Stick "
        f"diameter and at most {MAX_STICK_BALL:g} Å. Any other size is refused "
        "with an error.\n\n"
        "Command line: --stick-ball 1.8 (leave it out for no ball).",
        "`0`     no ball (the default): plain sticks\n"
        f"`1.8`   a ball that stands {(1.8 - DEFAULT_STICK_DIAMETER) / 2:g} Å out from a\n"
        f"        {DEFAULT_STICK_DIAMETER:g} Å stick on every side\n"
        f"`{DEFAULT_STICK_DIAMETER:g}`   refused with a {DEFAULT_STICK_DIAMETER:g} Å "
        "stick: a ball must\n"
        "        be wider than the stick",
    ),
    "stick_wall": (
        "Stick wall (Å)",
        "Each stick sits inside a blob, under a wall of the blob's own colour. "
        "Stick wall sets how thin that wall may get, in Å. A stick that would "
        "leave a thinner wall anywhere is left out. A ball that would do so is "
        "dropped (see Stick ball).\n\n"
        "The wall keeps the stick's colour out of sight. A very thin wall "
        "prints poorly. A larger value keeps a thicker wall but leaves more "
        "sticks out. A smaller value lets more sticks in, under a thinner "
        "wall. The report's STICKS section gives the thinnest wall left.\n\n"
        "The wall is measured only to the blob's outside, where the blob's "
        "colour shows. The report calls this the blob-coloured surface. No "
        "wall is needed where the stick starts. There the stick joins the "
        "last part (around the blobs), which prints in the same filament.\n\n"
        "The field is greyed out, and not used, unless Sticks is ticked. Blank means "
        f"{DEFAULT_STICK_WALL:g} Å. The value must be from {MIN_STICK_WALL:g} "
        f"to {MAX_STICK_WALL:g} Å. The lower limit keeps the sticks clear of "
        "the pads.\n\n"
        f"Command line: --stick-wall {DEFAULT_STICK_WALL:g}.",
        f"`{DEFAULT_STICK_WALL:g}`   at least {DEFAULT_STICK_WALL:g} mm of blob over a "
        "stick at Scale 1;\n"
        f"        printed at 50 %: at least {DEFAULT_STICK_WALL / 2:g} mm, "
        "thinner than one\n"
        "        0.4 mm printed line\n"
        "`1.0`   at least 0.5 mm at 50 %: a thicker wall, but\n"
        "        sticks with less room are left out",
    ),
    "no_widen": (
        "Do not widen a failed level scan",
        "Stops after the first level scan when none of its levels is accepted. "
        "Off (the default), the program then tries once more with the span "
        "doubled.\n\n"
        "If the last scan finds no accepted level, the run stops with an error "
        f"(exit code {EXIT_ERROR}). The log shows the table of levels tried and "
        "suggests what to change.\n\n"
        "Tick this box to save the time of the second try. The cost is that "
        "levels outside the first span are never tried. A run that the second "
        "try would have saved fails instead.\n\n"
        "This box has no effect when Contour level is filled in. A fixed level "
        "is never widened.\n\n"
        "Command line: --no-widen.",
        None,
    ),
    "keep_solvent": (
        "Keep solvent (waters)",
        "Puts the model's waters into the maps (the density maps the surfaces "
        "are made from). Tick it when waters close to the molecule should be "
        "part of the print. Click Detect chains again after changing this "
        "box.\n\n"
        "Off (the default), what ChimeraX calls solvent is left out. The chain "
        "table and the molecule count (the pieces to expect) then skip waters "
        "too. These are residues named HOH, WAT, DOD, H2O, TIP, TIP3, SOL, T3P "
        "or SPC.\n\n"
        "Ticked, a water joins the part that holds its chain. When Parts by is "
        "atom selections, it joins the part that selects it, or else the rest "
        "line (every atom not in another part). Without a rest line, a water no "
        "part selects is left out, and a note says so.\n\n"
        "Waters with a chain ID of their own form an extra chain. With Parts "
        "blank, or filled by Detect chains, that chain gets its own colour. "
        "This is rarely wanted, so leave that chain out of Parts. If that chain "
        "is a part, one of its lone waters can print as a loose blob.\n\n"
        f"Waters more than {CONTACT_CUTOFF:g} Å from the molecule are removed "
        "by the default Dust size, and the log notes them. A smaller Dust size "
        "can keep them.\n\n"
        "Command line: --keep-solvent.",
        None,
    ),
    "no_hydrogens": (
        "Exclude hydrogens",
        "Leaves hydrogen atoms out of the maps. The surfaces then come from "
        "the heavy atoms only, as for a model without hydrogens. Ticked by "
        "default.\n\n"
        "Untick the box to put the file's hydrogens into the maps like any "
        "other atom. Hydrogens add density, so at the same contour level the "
        "surface lies a little further out. When Parts by is atom selections and "
        "this box is ticked, hydrogens are left out before the selections are "
        "made. A Selections line that selects only hydrogens then stops the "
        "run.\n\n"
        "The box does not change the chain table's atom counts, which include "
        "hydrogens. It does not change the molecule count either. That count "
        "never uses hydrogens. The report's parts line counts only the atoms "
        "in the maps. With the box ticked, that count leaves the hydrogens "
        "out. The report's \"solvent / H\" line says whether waters and "
        "hydrogens were used.\n\n"
        "Command line: hydrogens are left out by default. --keep-hydrogens "
        "puts them in.",
        None,
    ),
    "keep_scan": (
        "Keep scan STLs",
        "To choose a contour level, the program makes trial surfaces at many "
        "levels. These searches are the scans. This box keeps every trial "
        "surface as an STL. Open them, for example in ChimeraX, to see why a "
        "level was rejected.\n\n"
        "Off (the default), the work folder <tag>_work/ keeps only the "
        "ChimeraX jobs, settings and logs. Here <tag> is the Tag (file "
        "prefix). Ticked, the work folder also keeps scan_level/. "
        "It also gets scan_kscan/ when a K scan ran, "
        "and scan_widen/ when the level scan was widened. A run that stops or "
        "ends with an error uses <tag>_work_failed/ instead.\n\n"
        "Each file name gives the surface, its K and its contour level (L). "
        "ref is the whole model. S1, S2 ... are each part's own trial surface. "
        "H2, H3 ... are in-between surfaces used to separate 3 or more parts "
        "one at a time. With Blob parts there are no S or H files. Each blob's "
        "surface is B1, B2 ..., with no K.\n\n"
        "Each file is a full-size STL, and the folder grows with every level "
        "and K tried. Leave this off for normal runs.\n\n"
        "Command line: --keep-scan.",
        "<tag>_work/scan_level/ref_L0.112000.stl     the whole model\n"
        "<tag>_work/scan_level/S1_K16_L0.112000.stl  part 1, K 16\n"
        "<tag>_work/scan_kscan/S2_K12_L0.112000.stl  K scan, part 2\n"
        "<tag>_work/scan_level/B1_L0.112000.stl      blob of part 1\n"
        "(L0.112000 = contour level 0.112)",
    ),
    "no_preview": (
        "Skip preview PNG/GLB",
        "Skips the two preview files. Tick it to save the time they take to "
        "draw.\n\n"
        "Off (the default), a run writes <tag>_preview.png and "
        "<tag>_preview.glb. Here <tag> is the Tag (file prefix). "
        "The PNG shows the parts in their colours, looking straight down on "
        "the print bed and from a slant. With Pads it adds a view from below "
        "the bed. The GLB holds the parts as coloured meshes for a 3D "
        "viewer.\n\n"
        "After a run that writes its files (exit code 0 or 3), the window opens "
        "the new PNG. With this box ticked, nothing opens. A "
        "preview that cannot be made, for example when the matplotlib package "
        "is not installed, is skipped with a line in the log. That is not an "
        "error.\n\n"
        "Command line: --no-preview.",
        None,
    ),
    "voxel_step": (
        "Voxel step 1 (fixed)",
        "Every surface is computed from the map's value at every grid point. In "
        "ChimeraX terms, this is volume step 1. It is fixed and cannot be "
        "changed.\n\n"
        "A coarser voxel step would skip grid points. That has the same effect as a "
        "coarser grid. Colour boundaries would be placed less finely. To trade "
        "detail for speed, raise Grid spacing instead. With K blank, K adjusts to "
        "the new spacing.\n\n"
        "Level scan step is a different setting. It is a step in contour level, not "
        "in grid points.\n\n"
        "The log line \"every surface exported at step 1x1x1\" and the report's "
        "PARAMETERS section confirm this for each run.\n\n"
        "Command line: none; there is no option for it.",
        None,
    ),
    "run": (
        "Run split, Stop and the other buttons",
        "Run split checks the fields, then runs exactly the terminal command "
        "that Show command puts in the log and on the clipboard. Greyed-out "
        "fields are left out of that command. The status line at the right "
        "shows how the run ended.\n\n"
        "A run writes one STL per part, and <tag>_pads.stl when pads are made. "
        "Here <tag> is the Tag (file prefix). "
        "It also writes the report (.txt and .json), the logs in <tag>_work/, "
        "and two previews unless Skip preview PNG/GLB is ticked. "
        "<tag>_whole.stl is the whole model, for reference only. Do not print "
        "it with the parts.\n\n"
        "Once the new files are ready, the earlier files with the same tag "
        "move into a folder named _previous_ plus the date and time.\n\n"
        "A run can end with some checks FAILED (exit code 3), for example "
        "when a part comes out empty and gets no STL. Such a run still "
        "replaces the earlier files. Read its report before printing.\n\n"
        "Stop ends the run and ChimeraX. A stopped run, or one that ends with "
        "an error, leaves the earlier files as they were. Its logs, if any, go "
        "to <tag>_work_failed/.\n\n"
        "Open output folder and Show preview use the folder and tag of the "
        "last run. Before any run, they follow the Output folder and Tag "
        "fields. After exit code 0 or 3, the new preview PNG opens by itself "
        "if one was made.\n\n"
        "Command line: the command from Show command runs the same split in a "
        "terminal. With Output folder blank, it writes to ./<tag> in the "
        "terminal's folder. A relative structure path is read from there "
        "too.",
        "exit  status line\n"
        "0     done — all checks pass\n"
        "3     done — some checks FAILED (see the report)\n"
        "1     FAILED (exit 1) — read the log\n"
        "2     not run — invalid options (see the log)\n"
        "130   stopped\n"
        "0 and 3 write the files; a 0 run may still list warnings\n"
        "re-run, same tag: old set -> _previous_20260925-231500/",
    ),
}


def example_segments(text):
    """A HELP example as (piece, is_code) runs.  `...` marks what is typed,
    a selection, a Parts entry, which the popup shows apart from the words
    saying what it does."""
    pieces = text.split("`")
    if len(pieces) % 2 == 0:
        raise ValueError(f"unbalanced ` in a help example: {text[:40]!r}")
    return [(piece, bool(i % 2)) for i, piece in enumerate(pieces) if piece]


# ======================================================================= GUI
GUI_PREFS = Path.home() / ".multicolor_split_gui.json"   # remembers the ChimeraX and Chimera paths
# Parts by atom selections: the menus' labels for the options' values
SYNTAX_LABELS = {"chimerax": "ChimeraX", "chimera": "Chimera"}
OVERLAP_LABELS = {"first": "earlier part keeps them", "error": "refuse the run"}

# The numeric fields: key, label, default, hint
GUI_NUMBERS = [
    ("resolution", "Resolution (Å)", f"{DOC_RESOLUTION:g}",
     f"blank = {DOC_RESOLUTION:g}; how blurred the atoms are; 3.7 = more detail"),
    ("grid", "Grid spacing (Å)", f"{DOC_GRID:g}",
     f"blank = {DOC_GRID:g}; map grid spacing; smaller = finer, slower"),
    ("dust", "Dust size (Å)", f"{DEFAULT_DUST:g}",
     f"blank = {DEFAULT_DUST:g}; removes bits, fills hollows this small; 0 = off"),
    ("k", "K penalty slope", "", f"blank = auto ({DOC_K:g} at the defaults); a number = no K scan"),
    ("k_list", "K candidates", "", "blank = none; e.g. 8,12,16 = the K values to scan"),
    ("level", "Contour level", "", "blank = scan for a level; a number = use it, no scan"),
    ("level_guess", "Level scan centre", "", "blank = molmap's auto level; the scan centres here"),
    ("span", "Level scan span (±)", f"{DEFAULT_SPAN:g}",
     f"blank = {DEFAULT_SPAN:g}; contour units each side of the centre"),
    ("step", "Level scan step", f"{DEFAULT_STEP:g}",
     f"blank = {DEFAULT_STEP:g}; gap between levels, not the voxel step"),
    ("scale", "Scale (mm per Å)", "1", "blank = 1; mm per Å: 1 = 1 Å → 1 mm"),
    ("blob_skin", "Blob skin (Å)", "",
     f"blank = {DEFAULT_BLOB_SKIN:g}; skins thinner than this join the blob"),
    ("support_angle", "Support angle (°)", "",
     f"blank = {DEFAULT_SUPPORT_ANGLE:g}; the slicer's support threshold angle"),
    ("pad_thickness", "Pad thickness (Å)", "",
     f"blank = {DEFAULT_PAD_THICKNESS:g}; minimum pad thickness (× Scale = mm)"),
    ("stick_diameter", "Stick diameter (Å)", "",
     f"blank = {DEFAULT_STICK_DIAMETER:g}; how thick each stick is"),
    ("stick_ball", "Stick ball (Å)", "",
     f"blank = {DEFAULT_STICK_BALL:g} (no ball); a ball must be wider than the stick"),
    ("stick_wall", "Stick wall (Å)", "", f"blank = {DEFAULT_STICK_WALL:g}; thinnest blob wall over a stick"),
]
# A number field used only when this checkbox is ticked
GUI_NUMBER_NEEDS = {"blob_skin": "blobs", "support_angle": "pads", "pad_thickness": "pads",
                    "stick_diameter": "sticks", "stick_ball": "sticks", "stick_wall": "sticks"}
# The CLI flag of a GUI_NUMBERS key when listed here; otherwise it is
# "--" + key.replace("_", "-").
GUI_FLAG_NAMES = {"span": "--level-span", "step": "--level-step", "level_guess": "--level-guess",
                  "k_list": "--k-list"}
# The checkboxes: key, label, default.  The CLI flag is "--" + key.replace("_", "-");
# a box ticked by default writes its GUI_OFF_FLAGS flag when unticked.
GUI_OPTIONS = [
    ("lay_flat", "Lay flat for printing (fewer layers → less purge)", True),
    ("k_scan", "Force a K scan", False),
    ("allow_multi_shell", "Allow parts with several shells", False),
    ("blobs", "Blob parts (each but the last is its own molmap)", False),
    ("rest_by_chain", "Divide the rest by chain", False),
    ("pads", "Pads under blobs that touch the support", False),
    ("sticks", "Sticks from the rest into the blobs", False),
    ("stick_cut_necks", "Sticks may cut necks between unbonded groups", True),
    ("no_widen", "Do not widen a failed level scan", False),
    ("keep_solvent", "Keep solvent (waters)", False),
    ("no_hydrogens", "Exclude hydrogens", True),
    ("keep_scan", "Keep scan STLs (<tag>_work/)", False),
    ("no_preview", "Skip preview PNG/GLB", False),
]
GUI_OFF_FLAGS = {"lay_flat": "--no-lay-flat", "no_hydrogens": "--keep-hydrogens",
                 "stick_cut_necks": "--no-stick-cut-necks"}
# A checkbox usable only when this other box is ticked (Sticks also needs the
# parts given as atom selections)
GUI_BOX_NEEDS = {"rest_by_chain": "blobs", "pads": "blobs", "sticks": "blobs", "stick_cut_necks": "sticks"}
# Boxes ticked whenever they become usable: once there are blob parts, pads and
# sticks are on unless unticked (dividing the rest by chain is not: it costs a
# filament for each chain)
GUI_ON_WHEN_USABLE = ("pads", "sticks", "stick_cut_necks")


def gui_usable(ticked, parts_by):
    """The window's checkboxes and number fields that take effect, given the
    ticked boxes (GUI_OPTIONS keys) and Parts by ("chains" or "selections"):
    a box in GUI_BOX_NEEDS needs its box ticked, Sticks also needs atom
    selections, and a field in GUI_NUMBER_NEEDS needs its box usable and
    ticked.  Every other box and field is always usable."""
    ticked = set(ticked)
    off = {"sticks"} if parts_by != "selections" else set()
    for _ in range(2):          # a box's own box may be off in turn (the necks box needs Sticks)
        off |= {key for key, box in GUI_BOX_NEEDS.items() if box in off or box not in ticked}
    off |= {key for key, box in GUI_NUMBER_NEEDS.items() if box in off or box not in ticked}
    return ({k for k, _, _, _ in GUI_NUMBERS} | {k for k, _, _ in GUI_OPTIONS}) - off


def gui_settle(ticked, parts_by, was=None):
    """(ticked, usable) after a change in the window: a box that is not usable
    is unticked, and a GUI_ON_WHEN_USABLE box that has just become usable is
    ticked.  was: the usable set before the change; None when the window
    opens, which keeps the boxes as given (from the command line) rather than
    ticking them."""
    ticked = set(ticked)
    while True:
        usable = gui_usable(ticked, parts_by)
        off = {k for k in ticked if k in GUI_BOX_NEEDS and k not in usable}
        on = set() if was is None else {k for k in GUI_ON_WHEN_USABLE
                                        if k in usable and k not in was and k not in ticked}
        if not off and not on:
            return ticked, usable
        ticked = (ticked - off) | on


def run_gui(initial_file=None, prefill=None, selftest=None):
    """The window.  prefill: option name -> value, as main() collects them;
    initial_file becomes the structure unless prefill already names one.
    selftest ("build", "fill", "run" or "help") keeps the window hidden,
    prints what it checked and closes it ("fill" clicks Backbone per chain
    first).  Returns the exit code: with selftest "run" the
    split's own (2 when the fields give no command), with "help" 1 when a
    popup failed, otherwise 0."""
    import queue
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    try:
        from curve_it_lib import azbmost_ui as ui
    except ImportError:
        import azbmost_ui as ui
    C = ui.C

    prefill = dict(prefill or {})
    if initial_file and not prefill.get("structure"):
        prefill["structure"] = str(initial_file)

    # ---- "?" help chips ---------------------------------------------------
    open_help = {"win": None}
    chip_keys = []              # the key of every chip built, in build order
    chip_widgets = {}           # key -> its first chip (the self test opens popups there)

    def show_help(key, near):
        title, prose, example = HELP[key]
        if open_help["win"] is not None:
            try:
                open_help["win"].destroy()
            except Exception:               # noqa: BLE001
                pass
        top = tk.Toplevel(root)
        top.withdraw()                  # placed first, then shown: no flash at 0,0
        open_help["win"] = top
        top.title(title)
        top.transient(root)
        top.configure(bg=C.BG)
        frm = tk.Frame(top, bg=C.BG, padx=20, pady=16)
        frm.pack(fill="both", expand=True)
        tk.Label(frm, text=title, font="AzbTitle",
                 bg=C.BG, fg=C.TEXT, anchor="w",
                 justify="left").pack(fill="x", pady=(0, 8))
        text = tk.Label(frm, text=prose, wraplength=470, justify="left",
                        bg=C.BG, fg=C.TEXT, font="AzbBody",
                        anchor="w")
        text.pack(fill="x")
        if example:
            segments = example_segments(example)
            plain = "".join(piece for piece, _ in segments)
            head = tk.Frame(frm, bg=C.BG)
            head.pack(fill="x", pady=(12, 4))
            tk.Label(head, text="Example", font="AzbSmallBold",
                     bg=C.BG, fg=C.TEXT_2).pack(side="left")
            if any(code for _, code in segments):
                tk.Label(head, text="    bold on white: what you type;  the rest says what it does",
                         font="AzbSmall", bg=C.BG, fg=C.MUTED).pack(side="left")
            # Height counted in DISPLAY rows, not in newlines: a line
            # longer than the box wraps, and a height counted in newlines
            # then clips the tail of the block off the bottom.
            width = 62
            rows = sum(max(1, -(-len(line) // width))
                       for line in plain.split("\n"))
            # The box a shade darker than the other tools' example boxes, so
            # that what you type stands out on white within it.
            box = tk.Text(frm, font="AzbMono", height=rows,
                          width=width, bg=C.TROUGH, fg=C.TEXT, relief="flat",
                          padx=10, pady=8, highlightthickness=1,
                          highlightbackground=C.BORDER, highlightcolor=C.BORDER)
            mono = box.tk.call("font", "actual", "AzbMono", "-family")
            size = box.tk.call("font", "actual", "AzbMono", "-size")
            box.tag_configure("code", font=(mono, size, "bold"), background="#ffffff",
                              foreground="#0b3d66")
            for piece, code in segments:
                box.insert(tk.END, piece, ("code",) if code else ())
            box.configure(state="disabled")
            box.pack(fill="x")
        ttk.Button(frm, text="Close", command=top.destroy).pack(anchor="e", pady=(14, 0))
        top.bind("<Escape>", lambda e: top.destroy())
        # Beside the chip, but kept on the screen: the lowest chips sit far
        # down the window and carry the longest texts, whose Close button
        # would otherwise land below the screen's bottom edge.  Tk measures
        # only the main display, so a chip on another display (a window moved
        # to an external monitor) keeps the plain beside-the-chip placement
        # rather than having its popup pulled back onto the main one.
        try:
            top.update_idletasks()
            sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
            cx, cy = near.winfo_rootx(), near.winfo_rooty()
            x, y = cx + 26, cy - 10
            if 0 <= cx < sw and 0 <= cy < sh:
                if top.winfo_reqheight() > sh - 130:    # a short screen: go wider
                    text.configure(wraplength=max(470, min(760, sw - 120)))
                    top.update_idletasks()
                w, h = top.winfo_reqwidth(), top.winfo_reqheight()
                x = max(min(x, sw - w - 8), 0)
                y = max(min(y, sh - h - 100), 0)        # title bar and Dock
            top.geometry("+%d+%d" % (x, y))
        except Exception:                   # noqa: BLE001
            pass
        if not selftest:                    # the self test lays it out unseen
            top.deiconify()
        top.focus_set()

    def chip(parent, key):
        """The theme's round '?' that opens the explanation for `key`.

        A key with no HELP entry fails here, when the window is built, not
        later when someone clicks it.
        """
        if key not in HELP:
            raise KeyError(f"no HELP entry for the ? chip {key!r}")
        c = ui.HelpButton(parent)
        c.configure(command=lambda k=key, w=c: show_help(k, w))
        chip_keys.append(key)
        chip_widgets.setdefault(key, c)
        return c

    class App:
        GEOMETRY = (1060, 900)          # default window size; at most this tall, grown to fit the width
        MINSIZE = (880, 660)
        LOG_LINES = 12                  # the log's natural height; it fills any extra
        LOG_MIN_LINES = 4               # the log shrinks to this many lines first, then the settings scroll

        def __init__(self, root):
            self.root = root
            self.proc = None
            self.q = queue.Queue()
            self.chains = []
            self.last_out = None
            self.last_tag = None
            self.run_started = 0.0
            self.stopped = False
            self.size = self.GEOMETRY
            root.title(f"{TOOL_NAME} v{__version__} — molmap chains → multicolour STLs")
            root.geometry("%dx%d" % self.GEOMETRY)
            root.minsize(*self.MINSIZE)
            root.protocol("WM_DELETE_WINDOW", self.on_close)
            # The run buttons and the status sit in the footer, at the bottom
            # right of the window; packed first, they keep their place in a
            # window too short for everything.
            self.status = tk.StringVar(value="ready")
            footer = ui.Footer(root, textvariable=self.status)
            footer.pack(side=tk.BOTTOM, fill=tk.X)
            ui.hairline(root).pack(side=tk.BOTTOM, fill=tk.X)
            self.outer = outer = ttk.Frame(root, padding=(20, 14, 20, 14))
            outer.pack(fill=tk.BOTH, expand=True)
            outer.columnconfigure(0, weight=1)
            outer.rowconfigure(1, weight=1)
            # The settings, in cards, get the height they ask for while the
            # log keeps LOG_MIN_LINES lines, and scroll in a window too short
            # for that (share_height).
            self.form = ui.ScrollFrame(outer)
            self.form.grid(row=0, column=0, sticky=tk.NSEW)
            body = self.form.body
            body.configure(padding=(0, 0, 10, 0))      # room beside the cards for the scrollbar
            self.v = {}
            self.rows = {}              # key -> the widgets of its rows, to show or hide them
            self.greyable = {}          # key -> the widgets greyed out while it is not usable
            self.usable = None          # gui_usable() as last applied; None until the window is filled
            self.settling = False
            self.chain_rows = []        # read_structure()'s chains, for Backbone per chain
            field_labels = []           # every card's label column is as wide as the widest label
            cards = []
            card_row = {}

            def card(title):
                frame = ttk.LabelFrame(body, text=title)
                frame.pack(fill=tk.X, pady=(0, 12))
                frame.columnconfigure(1, weight=1)
                cards.append(frame)
                card_row[frame] = 0
                return frame

            def field_label(parent, text, row, sticky=tk.W):
                label = ttk.Label(parent, text=text, style="Field.TLabel")
                label.grid(row=row, column=0, sticky=sticky, pady=3)
                field_labels.append(label)
                return label

            # columns: 0 label, 1 entry, 2 Browse…, 3 the ? chip
            def row_entry(parent, label, key, browse=None, width=70):
                r = card_row[parent]
                ws = [field_label(parent, label, r)]
                var = tk.StringVar()
                self.v[key] = var
                ws.append(ttk.Entry(parent, textvariable=var, width=width))
                ws[-1].grid(row=r, column=1, sticky=tk.EW, pady=3, padx=(12, 0))
                if browse:
                    ws.append(ttk.Button(parent, text="Browse…", command=browse))
                    ws[-1].grid(row=r, column=2, sticky=tk.W, padx=(8, 0), pady=3)
                ws.append(chip(parent, key))
                ws[-1].grid(row=r, column=3, sticky=tk.W, padx=(8, 0), pady=3)
                self.rows[key] = ws
                card_row[parent] = r + 1
                return var

            # the structure and its chains
            sc = card("Structure")
            row_entry(sc, "Structure (PDB / mmCIF)", "structure", self.browse_pdb)
            r = card_row[sc]
            bf = ttk.Frame(sc)
            bf.grid(row=r, column=1, columnspan=3, sticky=tk.W, padx=(12, 0), pady=3)
            ttk.Button(bf, text="Detect chains", command=self.detect).pack(side=tk.LEFT)
            chip(bf, "chains").pack(side=tk.LEFT, padx=(8, 0))
            self.chain_info = tk.StringVar(value="")
            ttk.Label(bf, textvariable=self.chain_info, style="Hint.TLabel").pack(side=tk.LEFT, padx=10)
            r += 1
            tf = ttk.Frame(sc)
            tf.grid(row=r, column=0, columnspan=4, sticky=tk.EW, pady=(6, 0))
            self.tree = ttk.Treeview(tf, columns=("atoms", "res", "range", "types"),
                                     height=4, show="tree headings")
            for col, t, w in (("#0", "chain", 70), ("atoms", "atoms", 70), ("res", "residues", 80),
                              ("range", "numbering", 100), ("types", "residue types", 440)):
                self.tree.heading(col, text=t)
                self.tree.column(col, width=w, anchor=tk.W)
            tsb = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=self.tree.yview)
            self.tree.configure(yscrollcommand=tsb.set)
            self.tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
            tsb.pack(side=tk.LEFT, fill=tk.Y)
            card_row[sc] = r + 1
            # the parts: whole chains, or atom selections (one of the two rows below)
            pc = card("Parts")
            r = card_row[pc]
            field_label(pc, "Parts by", r)
            mf = ttk.Frame(pc)
            mf.grid(row=r, column=1, columnspan=2, sticky=tk.W, padx=(12, 0), pady=3)
            self.v["parts_by"] = tk.StringVar(value="chains")
            for value, text in (("chains", "chains"),
                                ("selections", "atom selections (ChimeraX or Chimera convention)")):
                ttk.Radiobutton(mf, text=text, value=value, variable=self.v["parts_by"]).pack(
                    side=tk.LEFT, padx=(0, 16))
            chip(pc, "parts_by").grid(row=r, column=3, sticky=tk.W, padx=(8, 0), pady=3)
            card_row[pc] = r + 1
            row_entry(pc, "Parts (colour order)", "parts")
            r = card_row[pc]
            hint = ttk.Label(pc, text="one token per colour, space-separated; join chains with ','   "
                                      "e.g.  A C   or   A,B C", style="Hint.TLabel")
            hint.grid(row=r, column=1, sticky=tk.W, padx=(12, 0))
            self.rows["parts"].append(hint)
            r += 1
            # one selection per line, then its convention, the rule for atoms
            # two parts share, and a fill for the usual case
            ws = [field_label(pc, "Selections\n(colour order)", r, sticky=tk.NW)]
            sf = ttk.Frame(pc)
            sf.grid(row=r, column=1, columnspan=2, sticky=tk.EW, padx=(12, 0), pady=3)
            ws.append(sf)
            self.sel_text = tk.Text(sf, height=4, width=70, wrap=tk.NONE, undo=True,
                                    font="AzbMono", relief="flat", highlightthickness=1,
                                    highlightbackground=C.BORDER_INPUT, highlightcolor=C.ACCENT,
                                    padx=6, pady=4)
            ssb = ttk.Scrollbar(sf, orient=tk.VERTICAL, command=self.sel_text.yview)
            self.sel_text.configure(yscrollcommand=ssb.set)
            self.sel_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
            ssb.pack(side=tk.LEFT, fill=tk.Y)
            self.sel_text.bind("<<Modified>>", self.on_selections_edited)
            ws.append(chip(pc, "part"))
            ws[-1].grid(row=r, column=3, sticky=tk.NW, padx=(8, 0), pady=3)
            r += 1
            of = ttk.Frame(pc)
            of.grid(row=r, column=1, columnspan=3, sticky=tk.W, padx=(12, 0), pady=(3, 3))
            ws.append(of)
            ttk.Label(of, text="Convention", style="Field.TLabel").pack(side=tk.LEFT)
            self.v["selection_syntax"] = tk.StringVar(value=SYNTAX_LABELS["chimerax"])
            ttk.Combobox(of, textvariable=self.v["selection_syntax"],
                         values=list(SYNTAX_LABELS.values()), state="readonly",
                         width=9).pack(side=tk.LEFT, padx=(8, 0))
            chip(of, "selection_syntax").pack(side=tk.LEFT, padx=(8, 16))
            ttk.Label(of, text="Shared atoms", style="Field.TLabel").pack(side=tk.LEFT)
            self.v["overlap"] = tk.StringVar(value=OVERLAP_LABELS["first"])
            ttk.Combobox(of, textvariable=self.v["overlap"], values=list(OVERLAP_LABELS.values()),
                         state="readonly", width=21).pack(side=tk.LEFT, padx=(8, 0))
            chip(of, "overlap").pack(side=tk.LEFT, padx=(8, 16))
            ttk.Button(of, text="Backbone per chain", command=self.fill_backbone).pack(side=tk.LEFT)
            chip(of, "fill_backbone").pack(side=tk.LEFT, padx=(8, 0))
            r += 1
            ws.append(ttk.Label(pc, text="one part per line, P1 first:   NAME = selection   or   "
                                         "rest      e.g.  bbA = /A & backbone", style="Hint.TLabel"))
            ws[-1].grid(row=r, column=1, columnspan=2, sticky=tk.W, padx=(12, 0))
            self.rows["part"] = ws
            r += 1
            # the part colours: a menu, then one swatch per part in its colour
            field_label(pc, "Palette", r)
            pf = ttk.Frame(pc)
            pf.grid(row=r, column=1, columnspan=2, sticky=tk.W, padx=(12, 0), pady=3)
            self.v["palette"] = tk.StringVar(value="default")
            ttk.Combobox(pf, textvariable=self.v["palette"], values=palette_choices(),
                         state="readonly", width=14).pack(side=tk.LEFT)
            self.swatch_box = ttk.Frame(pf)
            self.swatch_box.pack(side=tk.LEFT, padx=(10, 0))
            self.swatches = []          # ("P1 A red", #rrggbb) per swatch, for the self test
            chip(pc, "palette").grid(row=r, column=3, sticky=tk.W, padx=(8, 0), pady=3)
            card_row[pc] = r + 1
            # where the files go
            oc = card("Output")
            row_entry(oc, "Output folder", "out", self.browse_out)
            row_entry(oc, "Tag (file prefix)", "tag", width=40)
            self.auto_name = tk.StringVar(value="")
            # A long output path wraps within its cell instead of widening the
            # window: the label asks for a fixed 40 characters of width and
            # wraps at whatever width its cell is given.
            names = ttk.Label(oc, textvariable=self.auto_name, style="Hint.TLabel",
                              width=40, wraplength=600)
            names.grid(row=card_row[oc], column=1, columnspan=2, sticky=tk.EW, padx=(12, 0))
            names.bind("<Configure>", lambda e, w=names: w.configure(wraplength=max(200, e.width)))
            card_row[oc] += 1

            box = ttk.Frame(body)
            box.pack(fill=tk.X, pady=(0, 12))
            num = ttk.LabelFrame(box, text="molmap & split parameters")
            num.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            # columns: 0 label, 1 entry, 2 the ? chip, 3 hint
            for i, (key, label, default, hint) in enumerate(GUI_NUMBERS):
                lab = ttk.Label(num, text=label, style="Field.TLabel")
                lab.grid(row=i, column=0, sticky=tk.W, pady=2)
                var = tk.StringVar(value=default)
                self.v[key] = var
                ent = ttk.Entry(num, textvariable=var, width=10)
                ent.grid(row=i, column=1, sticky=tk.W, padx=(12, 0), pady=2)
                if key in GUI_NUMBER_NEEDS:
                    self.greyable[key] = (lab, ent)
                chip(num, key).grid(row=i, column=2, sticky=tk.W, padx=(8, 8), pady=2)
                ttk.Label(num, text=hint, style="Hint.TLabel").grid(row=i, column=3, sticky=tk.W,
                                                                    pady=2)
            vf = ttk.Frame(num)
            vf.grid(row=len(GUI_NUMBERS), column=0, columnspan=4, sticky=tk.W, pady=(8, 0))
            ttk.Label(vf, text="molmap surfaces are always computed at voxel step 1 (every grid "
                               "point) -- not adjustable", foreground="#2a6").pack(side=tk.LEFT)
            chip(vf, "voxel_step").pack(side=tk.LEFT, padx=(8, 0))
            opt = ttk.LabelFrame(box, text="options")
            opt.pack(side=tk.LEFT, fill=tk.BOTH, padx=(12, 0))
            # columns: 0 the checkbox, 1 its ? chip
            for i, (key, label, default) in enumerate(GUI_OPTIONS):
                var = tk.BooleanVar(value=default)
                self.v[key] = var
                cbox = ttk.Checkbutton(opt, text=label, variable=var)
                cbox.grid(row=i, column=0, sticky=tk.W, pady=1)
                if key in GUI_BOX_NEEDS:
                    self.greyable[key] = (cbox,)
                chip(opt, key).grid(row=i, column=1, sticky=tk.W, padx=(8, 0), pady=1)

            # the programs that run the job
            prc = card("Programs")
            row_entry(prc, "ChimeraX", "chimerax", self.browse_cx)
            row_entry(prc, "Chimera", "chimera", self.browse_chimera)   # the Chimera convention only
            prc.pack_configure(pady=(0, 0))
            label_width = max(label.winfo_reqwidth() for label in field_labels)
            for frame in cards:
                frame.columnconfigure(0, minsize=label_width)

            # the run buttons, right to left from Run split, and the status (left)
            ttk.Button(footer.buttons, text="Show command", command=self.show_cmd,
                       style="Footer.TButton").pack(side=tk.LEFT, padx=(8, 0))
            ttk.Button(footer.buttons, text="Open output folder", command=self.open_out,
                       style="Footer.TButton").pack(side=tk.LEFT, padx=(8, 0))
            ttk.Button(footer.buttons, text="Show preview", command=self.show_preview,
                       style="Footer.TButton").pack(side=tk.LEFT, padx=(8, 0))
            chip(footer.buttons, "run").pack(side=tk.LEFT, padx=(16, 0))
            self.stop_btn = ttk.Button(footer.buttons, text="Stop", command=self.stop, state=tk.DISABLED,
                                       style="Footer.TButton")
            self.stop_btn.pack(side=tk.LEFT, padx=(8, 0))
            self.run_btn = ttk.Button(footer.buttons, text="Run split", command=self.run,
                                      style="Accent.TButton")
            self.run_btn.pack(side=tk.LEFT, padx=(8, 0))

            logview = ui.LogView(outer, wrap=tk.NONE, height=self.LOG_LINES)
            logview.grid(row=1, column=0, sticky=tk.NSEW, pady=(12, 0))
            self.log = logview.text
            self.log.configure(state=tk.DISABLED)
            outer.bind("<Configure>", self.share_height, add="+")
            body.bind("<Configure>", self.share_height, add="+")

            if not selftest:            # a self test must not depend on / touch ~/ prefs
                self.load_prefs()
            for k, val in prefill.items():
                if k in self.v and val not in (None, ""):
                    if isinstance(self.v[k], tk.BooleanVar):
                        self.v[k].set(bool(val))
                    else:
                        self.v[k].set(f"{val:.12g}" if isinstance(val, float) else str(val))
            if prefill.get("part"):
                self.set_selections(str(prefill["part"]).splitlines())
            for key, labels in (("selection_syntax", SYNTAX_LABELS), ("overlap", OVERLAP_LABELS)):
                given = self.v[key].get().strip()        # an option's value -> its label
                self.v[key].set(labels.get(given.lower(), given))
            if not self.v["chimerax"].get():
                try:
                    self.v["chimerax"].set(find_chimerax())
                except SplitError:
                    pass
            if not self.v["chimera"].get():
                try:
                    self.v["chimera"].set(find_chimera())
                except SplitError:
                    pass
            for key in ("structure", "resolution", "tag", "out"):
                self.v[key].trace_add("write", lambda *_: self.update_names())
            for key in ("parts", "palette"):
                self.v[key].trace_add("write", lambda *_: self.update_swatches())
            for key in ("parts_by", "selection_syntax"):
                self.v[key].trace_add("write", lambda *_: self.show_parts_mode())
            self.update_usable()
            for key in set(GUI_BOX_NEEDS) | set(GUI_BOX_NEEDS.values()) | {"parts_by"}:
                self.v[key].trace_add("write", lambda *_: self.update_usable())
            self.v["rest_by_chain"].trace_add("write", lambda *_: self.update_swatches())
            if self.v["structure"].get():
                self.detect(fill_parts=not self.v["parts"].get())
            self.update_names()
            self.show_parts_mode(fit=False)
            self.say("Click any  ?  for an explanation and examples.\n")
            self.fit_window()
            root.after(120, self.poll)

        # ---------------------------------------------------------- helpers
        def fit_window(self, initial=True):
            """Let the settings area ask for all its cards and, when the
            window is first built, open the window as wide as the widgets
            ask and as tall as they ask but at most GEOMETRY's 900 points,
            never larger than the screen.  Called again after Detect chains,
            whose table grows with the number of chains, and when the rows
            for the parts change; share_height then divides the height."""
            root = self.root
            root.update_idletasks()
            body = self.form.body
            self.form.canvas.configure(width=body.winfo_reqwidth(), height=body.winfo_reqheight())
            root.update_idletasks()
            sw = root.winfo_screenwidth() - 40
            sh = root.winfo_screenheight() - 90         # menu bar, title bar, Dock
            rw, rh = root.winfo_reqwidth(), root.winfo_reqheight()
            # never narrower than the widgets ask, so nothing is clipped at the side
            root.minsize(min(max(self.MINSIZE[0], rw), sw), min(self.MINSIZE[1], sh))
            if initial:
                gw = min(max(self.GEOMETRY[0], rw), sw)
                gh = min(rh, self.GEOMETRY[1], sh)
                root.geometry(f"{gw}x{gh}")
                self.size = (gw, gh)
            self.share_height()

        def share_height(self, _event=None):
            """Divide the window's height between the settings and the log:
            the settings get what they ask for as long as the log keeps
            LOG_MIN_LINES lines, and scroll beyond that; the log takes the
            rest, and any extra."""
            outer, body = self.outer, self.form.body
            if outer.winfo_height() <= 1:
                return                  # not laid out yet (or a hidden self-test window)
            line = int(self.log.tk.call("font", "metrics", "AzbMono", "-linespace")) + 2
            log_min = self.LOG_MIN_LINES * line + 18 + 12      # its padding and border, and the gap above
            room = outer.winfo_height() - 28 - log_min        # the frame's own padding
            height = max(60, min(body.winfo_reqheight(), room))
            if int(float(self.form.canvas.cget("height"))) != height:
                self.form.canvas.configure(height=height)

        def error(self, msg):
            if selftest:
                print("[selftest] error:", msg, flush=True)
            else:
                messagebox.showerror(TOOL_NAME, msg)

        def say(self, text):
            self.log.configure(state=tk.NORMAL)
            self.log.insert(tk.END, text)
            self.log.see(tk.END)
            self.log.configure(state=tk.DISABLED)

        def load_prefs(self):
            """The remembered ChimeraX and Chimera paths, if they still work.
            One that no longer does (the program moved or was updated) is
            left out, so the field is filled by $CHIMERAX / $CHIMERA or the
            search instead, not with a path every run would fail on."""
            try:
                d = json.loads(GUI_PREFS.read_text())
            except Exception:
                return
            if not isinstance(d, dict):
                return
            for key, name, works in (
                    ("chimerax", "ChimeraX", lambda q: _exe_ok(_normalise_exe(q))),
                    ("chimera", "Chimera", lambda q: _exe_ok(_chimera_exe(q)) and not _is_chimerax(
                        _chimera_exe(q)))):
                p = d.get(key)
                if not p or not isinstance(p, str):
                    continue
                if works(p):
                    self.v[key].set(p)
                else:
                    self.say(f"(the remembered {name} path {p} no longer works; "
                             f"searching for {name} instead)\n")

        def save_prefs(self):
            try:
                GUI_PREFS.write_text(json.dumps({"chimerax": self.v["chimerax"].get(),
                                                 "chimera": self.v["chimera"].get()}))
            except Exception:
                pass

        def browse_pdb(self):
            p = filedialog.askopenfilename(
                title="Structure", filetypes=[("PDB / mmCIF", "*.pdb *.ent *.cif *.mmcif *.gz"),
                                              ("all files", "*")])
            if p:
                self.v["structure"].set(p)
                self.detect(fill_parts=True)

        def browse_out(self):
            p = filedialog.askdirectory(title="Output folder")
            if p:
                self.v["out"].set(p)

        def browse_cx(self):
            p = filedialog.askopenfilename(title="ChimeraX (the .app or its Contents/MacOS/ChimeraX)")
            if p:
                self.v["chimerax"].set(_normalise_exe(p))

        def browse_chimera(self):
            p = filedialog.askopenfilename(title="UCSF Chimera (the .app or its Contents/MacOS/chimera)")
            if p:
                self.v["chimera"].set(_chimera_exe(p))

        def detect(self, fill_parts=True):
            p = self.v["structure"].get().strip()
            if not p:
                return
            p = str(Path(p).expanduser())
            if p != self.v["structure"].get():
                self.v["structure"].set(p)
            try:
                info = read_structure(p, not self.v["keep_solvent"].get())
            except Exception as e:
                self.error(f"Could not read {p}:\n{e}")
                return
            self.chains = [c["id"] for c in info["chains"]]
            self.chain_rows = info["chains"]
            self.tree.delete(*self.tree.get_children())
            for c in info["chains"]:
                types = ", ".join(f"{k}×{n}" for k, n in sorted(c["resnames"].items()))
                self.tree.insert("", tk.END, text=c["id"] if c["id"].strip() else "(blank)",
                                 values=(c["atoms"], c["residues"], f"{c['first']}–{c['last']}",
                                         types))
            self.tree.configure(height=min(max(len(self.chains), 3), 10))
            self.chain_info.set(f"{len(self.chains)} chain(s), {info['n_models']} model(s), "
                                f"{info['fmt']}")
            if fill_parts:
                self.v["parts"].set(" ".join(c for c in self.chains if c.strip()))
            self.update_names()
            self.fit_window(initial=False)

        def resolved_names(self):
            """(tag, out) the CLI will use: blank fields follow the naming
            convention <stem>_molmap<res>_split in the current folder."""
            st = self.v["structure"].get().strip()
            try:
                res = float(self.v["resolution"].get())
            except ValueError:
                res = None
            tag = self.v["tag"].get().strip()
            tag = safe_tag(tag) if tag else (default_tag(st, res) if st and res else "")
            out = self.v["out"].get().strip()
            out = str(Path(out).expanduser()) if out else (str(Path.cwd() / tag) if tag else "")
            return tag, out

        def update_names(self):
            tag, out = self.resolved_names()
            blank = not (self.v["tag"].get().strip() and self.v["out"].get().strip())
            self.auto_name.set((f"{'blank = default:  ' if blank else ''}{out}/{tag}_p1_… .stl"
                                if tag else "blank tag / folder = <stem>_molmap<res>_split"))

        def update_swatches(self):
            """One swatch per part (the Parts field, or the detected chains
            while it is blank; each line of Selections when the parts are
            atom selections) in the colour the previews give it."""
            for w in self.swatch_box.winfo_children():
                w.destroy()
            self.swatches = []
            try:
                pal = part_colors(self.v["palette"].get())
            except ValueError:
                pal = PALETTE
            if self.v["parts_by"].get() == "selections":
                tokens = [selection_line_label(x) for x in self.selection_lines()]
            else:
                text = re.sub(r"\s*([,+])\s*", r"\1", self.v["parts"].get().replace("|", " "))
                tokens = text.split() or [c for c in self.chains if c.strip()]
            if self.v["blobs"].get() and self.v["rest_by_chain"].get() and len(tokens) > 1:
                # one swatch for each chain of the last part.  A selection's chains are known only
                # once it runs: every chain of the structure is shown, which is right for rest
                if self.v["parts_by"].get() == "selections":
                    chains = [c.strip() for c in self.chains if c.strip()]
                    tokens = tokens[:-1] + (chain_part_labels(tokens[-1], chains) if len(chains) > 1 else tokens[-1:])
                else:
                    tokens = tokens[:-1] + re.split(r"[,+]", tokens[-1])
            if not tokens:
                ttk.Label(self.swatch_box, text="each part's colour in the previews "
                                                "(the STLs carry none)",
                          style="Hint.TLabel").pack(side=tk.LEFT)
                return
            for i, tok in enumerate(tokens[:SWATCH_MAX], 1):
                name, rgb = pal[(i - 1) % len(pal)]
                code = "#%02x%02x%02x" % tuple(int(255 * x) for x in rgb)
                dark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.55
                label = f"P{i} {tok if len(tok) <= 8 else tok[:7] + '…'}"
                tk.Label(self.swatch_box, text=label, bg=code, fg="#fff" if dark else "#000",
                         relief="solid", borderwidth=1, padx=5, pady=1,
                         font="AzbSmall").pack(side=tk.LEFT, padx=(0, 4))
                self.swatches.append((f"{label} {name}", code))
            if len(tokens) > SWATCH_MAX:
                ttk.Label(self.swatch_box, text=f"+{len(tokens) - SWATCH_MAX} more",
                          style="Hint.TLabel").pack(side=tk.LEFT)

        def build_args(self):
            g = {k: v.get() for k, v in self.v.items()}
            g = {k: (x.strip() if isinstance(x, str) else x) for k, x in g.items()}
            if not g["structure"]:
                raise ValueError("choose a structure file first")
            nums = {}
            for key, _, _, _ in GUI_NUMBERS:
                if key == "k_list" or g[key] == "":
                    continue
                try:
                    nums[key] = float(g[key])
                except ValueError:
                    raise ValueError(f"'{g[key]}' is not a number ({key})")
            if g["k_list"]:
                parse_k_list(g["k_list"])
            errs = check_numbers(nums)
            if errs:
                raise ValueError("\n".join(errs))
            args = [str(Path(g["structure"]).expanduser())]
            if g["parts_by"] == "selections":
                lines = self.selection_lines()
                try:
                    parse_selection_parts(lines, self.syntax())
                except SplitError as e:
                    raise ValueError(f"Selections: {e}")
                args += [f"--part={x}" for x in lines]
                if self.syntax() != "chimerax":
                    args.append(f"--selection-syntax={self.syntax()}")
                    if g["chimera"]:
                        args.append(f"--chimera={g['chimera']}")
                if self.overlap() != "first":
                    args.append(f"--overlap={self.overlap()}")
            elif g["parts"]:
                args += ["--parts"] + g["parts"].replace("|", " ").split()
            # --flag=VALUE so a value that starts with '-' still parses
            for key, flag in (("out", "--out"), ("tag", "--tag"), ("chimerax", "--chimerax")):
                if g[key]:
                    args.append(f"{flag}={g[key]}")
            if g["pads"] and not g["blobs"]:
                raise ValueError("Pads go under blob parts: tick Blob parts too")
            if g["rest_by_chain"] and not g["blobs"]:
                raise ValueError("Divide the rest by chain divides the part around the blobs: tick Blob "
                                 "parts too")
            if g["sticks"] and not g["blobs"]:
                raise ValueError("Sticks go into blob parts: tick Blob parts too")
            if g["sticks"] and g["parts_by"] != "selections":
                raise ValueError("Sticks follow the bonds between atom selections: give the parts "
                                 "as atom selections")
            usable = gui_usable({k for k, _, _ in GUI_OPTIONS if g[k]}, g["parts_by"])
            for key, _, _, _ in GUI_NUMBERS:
                if g[key] != "" and key in usable:
                    args.append(f"{GUI_FLAG_NAMES.get(key, '--' + key.replace('_', '-'))}={g[key]}")
            for key, _, default in GUI_OPTIONS:
                if key not in usable:
                    continue
                if g[key] and not default:
                    args.append("--" + key.replace("_", "-"))
                elif not g[key] and default:
                    args.append(GUI_OFF_FLAGS[key])
            if check_palette(g["palette"]) != "default":     # a menu, not a number field
                args.append(palette_option(g["palette"]))
            return args

        # ------------------------------------------------ atom-selection parts
        def syntax(self):
            s = self.v["selection_syntax"].get().strip().lower()
            return s if s in SELECTION_SYNTAXES else "chimerax"

        def overlap(self):
            given = self.v["overlap"].get().strip()
            return next((k for k, text in OVERLAP_LABELS.items() if given in (k, text)), "first")

        def selection_lines(self):
            return [x.strip() for x in self.sel_text.get("1.0", tk.END).splitlines() if x.strip()]

        def set_selections(self, lines):
            self.sel_text.delete("1.0", tk.END)
            self.sel_text.insert("1.0", "\n".join(lines))
            self.update_swatches()

        def on_selections_edited(self, _event=None):
            if self.sel_text.edit_modified():
                self.sel_text.edit_modified(False)
                self.update_swatches()

        def update_usable(self):
            """Grey out the boxes and fields the ticked boxes leave unused and
            untick a box that cannot be used; tick Pads and Sticks when they
            become usable (gui_settle)."""
            if self.settling:
                return
            self.settling = True
            try:
                ticked = {k for k, _, _ in GUI_OPTIONS if self.v[k].get()}
                ticked, usable = gui_settle(ticked, self.v["parts_by"].get(), self.usable)
                for k, _, _ in GUI_OPTIONS:
                    if bool(self.v[k].get()) != (k in ticked):
                        self.v[k].set(k in ticked)
                for k, widgets in self.greyable.items():
                    for w in widgets:
                        w.state(["!disabled"] if k in usable else ["disabled"])
                self.usable = usable
            finally:
                self.settling = False

        def show_parts_mode(self, fit=True):
            """Show the Parts row for chains, the Selections rows for atom
            selections, and the Chimera row for the Chimera convention."""
            selections = self.v["parts_by"].get() == "selections"
            shown = {"parts": not selections, "part": selections,
                     "chimera": selections and self.syntax() == "chimera"}
            for key, show in shown.items():
                for w in self.rows[key]:
                    if show:
                        w.grid()
                    else:
                        w.grid_remove()
            self.update_swatches()
            if fit:
                self.fit_window(initial=False)

        def fill_backbone(self):
            """Selections: each chain's backbone, bb<chain>, then rest."""
            if not self.chain_rows and self.v["structure"].get().strip():
                self.detect(fill_parts=not self.v["parts"].get())
            if not self.chain_rows:
                self.error("Choose a structure first: Backbone per chain takes its chains.")
                return
            lines = backbone_parts(self.chain_rows, self.syntax())
            if not lines:
                self.error("No chain with an ID has a nucleotide or amino-acid residue, so there "
                           "is no backbone to select.")
                return
            old = self.selection_lines()
            if old and old != lines and not selftest and not messagebox.askyesno(
                    TOOL_NAME, "Replace the selections with each chain's backbone, then rest?"):
                return
            self.set_selections(lines)
            self.v["parts_by"].set("selections")

        def show_cmd(self):
            try:
                args = self.build_args()
            except ValueError as e:
                self.error(str(e))
                return
            cmd = " ".join(shlex.quote(x) for x in self_command() + args)
            self.say("\n$ " + cmd + "\n")
            self.root.clipboard_clear()
            self.root.clipboard_append(cmd)
            self.status.set("command copied to the clipboard")

        # ---------------------------------------------------------- running
        def run(self):
            if self.proc is not None:
                return
            try:
                args = self.build_args()
            except ValueError as e:
                self.error(str(e))
                return
            if not selftest:
                self.save_prefs()
            cmd = self_command(unbuffered=True) + args
            # echo the command as Show command gives it (without -u)
            self.say("\n$ " + " ".join(shlex.quote(x) for x in self_command() + args) + "\n")
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            try:
                self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, bufsize=1, env=env,
                                             start_new_session=True)
            except Exception as e:
                self.say(f"[failed to start: {e}]\n")
                self.proc = None
                return
            self.last_out = self.resolved_names()[1] or None
            self.last_tag = None
            self.run_started = time.time()
            self.stopped = False
            self.run_btn.configure(state=tk.DISABLED)
            self.stop_btn.configure(state=tk.NORMAL)
            self.status.set("running …")
            threading.Thread(target=self.pump, args=(self.proc,), daemon=True).start()

        def pump(self, p):              # worker thread: only touches the queue
            for line in p.stdout:
                self.q.put(("line", line))
            p.wait()
            self.q.put(("done", p.returncode))

        def poll(self):
            try:
                while True:
                    kind, payload = self.q.get_nowait()
                    if kind == "line":
                        self.say(payload)
                        m = re.match(r"(output|tag)\s+(.*)$", payload.strip())
                        if m and m.group(1) == "output":
                            self.last_out = m.group(2).strip()
                        elif m:
                            self.last_tag = m.group(2).strip()
                    else:
                        self.proc = None
                        self.run_btn.configure(state=tk.NORMAL)
                        self.stop_btn.configure(state=tk.DISABLED)
                        self.say(f"[exit code {payload}]\n")
                        if self.stopped or payload in (EXIT_STOPPED, -2, -15, 143):
                            msg = "stopped"
                        else:
                            msg = {EXIT_OK: "done — all checks pass",
                                   EXIT_FAIL: "done — some checks FAILED (see the report)",
                                   EXIT_USAGE: "not run — invalid options (see the log)"}.get(
                                payload, f"FAILED (exit {payload}) — read the log")
                        self.status.set(msg)
                        self.on_done(payload)
            except queue.Empty:
                pass
            self.root.after(120, self.poll)

        def on_done(self, rc):
            if rc in (EXIT_OK, EXIT_FAIL) and not self.stopped and \
                    not self.v["no_preview"].get() and not selftest:
                self.show_preview(fresh_only=True)

        def stop(self):
            if self.proc is not None:
                self.stopped = True
                try:                    # SIGINT: the pipeline cleans up and keeps its logs
                    os.killpg(self.proc.pid, signal.SIGINT)
                except Exception:
                    self.proc.send_signal(signal.SIGINT)
                self.say("[stopping …]\n")

        def on_close(self):
            if self.proc is not None:
                if not messagebox.askyesno(TOOL_NAME,
                                           "A split is running. Stop it and quit?"):
                    return
                self.stop()
                try:
                    self.proc.wait(timeout=15)
                except Exception:
                    pass
            self.root.destroy()

        def out_dir(self):
            return Path(self.last_out or self.resolved_names()[1] or ".")

        def open_out(self):
            d = self.out_dir()
            if d.exists():
                opener = "open" if sys.platform == "darwin" else (
                    "explorer" if os.name == "nt" else "xdg-open")
                subprocess.Popen([opener, str(d)])
            else:
                self.status.set(f"{d} does not exist yet")

        def show_preview(self, fresh_only=False):
            tag = self.last_tag or self.resolved_names()[0]
            png = self.out_dir() / f"{tag}_preview.png"
            if not png.exists() or (fresh_only and png.stat().st_mtime < self.run_started):
                self.status.set("no preview for this run")
                return
            top = tk.Toplevel(self.root)
            top.title(png.name)
            img = tk.PhotoImage(file=str(png))
            f = max(1, math.ceil(img.width() / (self.root.winfo_screenwidth() * 0.9)))
            if f > 1:
                img = img.subsample(f)
            lab = ttk.Label(top, image=img)
            lab.image = img
            lab.pack()

    root = tk.Tk()
    set_optional_window_icon(root, tk, ["multicolor_split_icon.png", "icon.png"],
                             "_multicolor_split_icon_image")
    if selftest:
        root.withdraw()                 # before anything can pop up
    ui.tool_window(root, TOOL_NAME, tool="multicolor_split", version=f"v{__version__}")
    app = App(root)
    res = {"rc": 0}
    if selftest:
        root.update_idletasks()
        print("[selftest] chips: " + " ".join(sorted(set(chip_keys))), flush=True)
        print("[selftest] palette: %s; swatches: %s"
              % (app.v["palette"].get(),
                 " | ".join(f"{t} {c}" for t, c in app.swatches) or "none"), flush=True)
        print("[selftest] parts by: %s; convention %s; shared atoms %s; rows shown: %s"
              % (app.v["parts_by"].get(), app.syntax(), app.overlap(),
                 " ".join(k for k in ("parts", "part", "chimera") if app.rows[k][0].winfo_manager())),
              flush=True)
        m = re.match(r"(\d+)x(\d+)", root.geometry())
        gw, gh = (int(m.group(1)), int(m.group(2))) if m else app.size
        print("[selftest] greyed out: " + (" ".join(sorted(set(app.greyable) - app.usable)) or "none"),
              flush=True)
        print("[selftest] window: %dx%d geometry %dx%d"
              % (root.winfo_reqwidth(), root.winfo_reqheight(), gw, gh), flush=True)

        def help_popups():
            n, key = 0, None
            try:
                for key in HELP:
                    show_help(key, chip_widgets.get(key, root))
                    open_help["win"].withdraw()     # built and laid out, never shown
                    root.update_idletasks()
                    open_help["win"].destroy()
                    open_help["win"] = None
                    n += 1
            except Exception as e:
                print(f"[selftest] help popup {key!r} failed: {type(e).__name__}: {e}", flush=True)
                res["rc"] = 1
            else:
                print(f"[selftest] help popups: {n} ok", flush=True)
            root.destroy()

        def go():
            if selftest == "help":
                help_popups()
                return
            if selftest == "by_chain":          # as a click on Divide the rest by chain
                app.v["rest_by_chain"].set(not app.v["rest_by_chain"].get())
                print("[selftest] after Divide the rest by chain: swatches %s"
                      % (" | ".join(f"{t} {c}" for t, c in app.swatches) or "none"), flush=True)
            if selftest == "blobs":             # as a click on Blob parts
                app.v["blobs"].set(not app.v["blobs"].get())
                print("[selftest] after Blob parts: ticked %s; greyed out %s"
                      % (" ".join(k for k, _, _ in GUI_OPTIONS if app.v[k].get()) or "none",
                         " ".join(sorted(set(app.greyable) - app.usable)) or "none"), flush=True)
            if selftest == "fill":
                app.fill_backbone()
                print("[selftest] selections: " + " | ".join(app.selection_lines()), flush=True)
                print("[selftest] swatches: " + (" | ".join(f"{t} {c}" for t, c in app.swatches)
                                                 or "none"), flush=True)
            try:
                args = app.build_args()
                print("[selftest] args:", " ".join(shlex.quote(x) for x in args), flush=True)
            except Exception as e:
                print("[selftest] build_args failed:", e, flush=True)
                if selftest == "run":           # nothing was run: invalid options
                    res["rc"] = EXIT_USAGE
                root.destroy()
                return
            if selftest == "run":
                app.run()
                wait()
            else:
                root.destroy()

        def wait():
            if app.proc is None and app.run_btn.instate(["!disabled"]):
                text = app.log.get("1.0", tk.END)
                m = re.findall(r"\[exit code (-?\d+)\]", text)
                rc = int(m[-1]) if m else None
                print("[selftest] log tail:\n" + "\n".join(text.strip().splitlines()[-12:]), flush=True)
                print(f"[selftest] status: {app.status.get()}", flush=True)
                print(f"[selftest] exit code {rc}", flush=True)
                # no exit code: it never started; a negative one: a signal
                res["rc"] = EXIT_ERROR if rc is None else (EXIT_STOPPED if rc < 0 else rc)
                root.destroy()
            else:
                root.after(500, wait)

        root.after(300, go)
    root.mainloop()
    return res["rc"]


# ======================================================================= CLI
def build_parser():
    ap = argparse.ArgumentParser(
        prog="multicolor_split.py",
        description="Split a structure's chains into molmap solids that tile the whole "
                    "molmap surface exactly, for multicolour 3D printing.  Run with no "
                    "arguments (or --gui) for the GUI.",
        epilog="Exit codes: 0 pass, 3 exported but a check FAILED, 1 error, 2 usage error, "
               "130 stopped.  Method, defaults and validation: see the top of this file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("structure", nargs="?",
                    help="PDB or mmCIF file (a PDB may be gzipped; an mmCIF may not)")
    ap.add_argument("--gui", action="store_true", help="open the GUI (pre-filled from the other options)")
    g = ap.add_argument_group("what to split")
    g.add_argument("--parts", nargs="+", metavar="CHAINS",
                   help="one token per colour part, in peeling order; join chains with ',' "
                        "(e.g. --parts A C, --parts A,B C).  Default: every chain its own part")
    g.add_argument("--chains", help="shorthand: comma-separated chains, one part each")
    g.add_argument("--part", action="append", metavar="SPEC", default=None,
                   help="one part as an atom selection instead of whole chains, given once per "
                        "colour in peeling order: an atom specification in ChimeraX's convention "
                        "(or Chimera's, with --selection-syntax chimera), optionally named as "
                        "NAME=SPEC for the file name, or rest for every atom no other part takes; "
                        "e.g. --part 'bbA=/A & backbone' --part 'bbB=/B & backbone' --part rest")
    g.add_argument("--selection-syntax", choices=SELECTION_SYNTAXES, default="chimerax",
                   help="the convention --part is written in: chimerax (/A:12@P, read by "
                        "ChimeraX) or chimera (:12.A@P, read by UCSF Chimera, which must be "
                        "installed)")
    g.add_argument("--overlap", choices=OVERLAP_RULES, default="first",
                   help="atoms two --part selections share: first gives each to the earlier part "
                        "and says so in the log and report; error refuses the run")
    g.add_argument("--keep-solvent", action="store_true", help="include waters in the maps")
    g.add_argument("--no-hydrogens", dest="no_hydrogens", action="store_true", default=True,
                   help="leave hydrogens out of the maps (the default)")
    g.add_argument("--keep-hydrogens", dest="no_hydrogens", action="store_false", default=argparse.SUPPRESS,
                   help="put the file's hydrogens into the maps")
    g = ap.add_argument_group("molmap")
    g.add_argument("--resolution", type=float, default=DOC_RESOLUTION, help="molmap resolution, A")
    g.add_argument("--grid", type=float, default=DOC_GRID, help="molmap gridSpacing, A")
    g.add_argument("--dust", type=float, default=DEFAULT_DUST,
                   help="'surface dust' size, A: removes specks and fills enclosed cavities smaller "
                        "than this; never removes the whole's largest piece, a piece carrying a "
                        "part's main piece, or a piece of a part's field")
    g = ap.add_argument_group("split")
    g.add_argument("--k", type=float, default=None,
                   help="penalty slope K (default 16 at res 4 / grid 0.5; otherwise "
                        "K0 = 16*(res/4)*(0.5/grid), checked by a scan)")
    g.add_argument("--k-scan", action="store_true", help="scan K even at the documented point")
    g.add_argument("--k-list", default=None, help="comma-separated K candidates (implies --k-scan)")
    g.add_argument("--level", type=float, default=None, help="pin the contour level (no scan)")
    g.add_argument("--level-guess", type=float, default=None,
                   help="centre of the level scan (default: molmap auto level, 3 decimals)")
    g.add_argument("--level-span", dest="span", type=float, default=DEFAULT_SPAN,
                   help="half-width of the contour-level scan (contour units)")
    g.add_argument("--level-step", dest="step", type=float, default=DEFAULT_STEP,
                   help="contour-level scan increment (NOT the voxel step: surfaces are "
                        "always computed at voxel step 1)")
    g.add_argument("--span", dest="span", type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    g.add_argument("--step", dest="step", type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    g.add_argument("--no-widen", action="store_true", help="do not widen a failed scan")
    g.add_argument("--allow-multi-shell", action="store_true",
                   help="accept parts made of several separate pieces")
    g.add_argument("--blobs", action="store_true",
                   help="blob parts: every part but the last is its own molmap surface at the "
                        "contour level (its atoms' density alone), clipped to the whole, and the "
                        "last part is the whole minus them -- for parts that are separate blobs, "
                        "such as phosphate groups.  No K is used (--k, --k-scan and --k-list are "
                        "ignored, but for --k with --rest-by-chain)")
    g.add_argument("--blob-skin", type=float, default=None,
                   help="with --blobs: where the last part would cover a blob with a skin estimated "
                        "thinner than this (A) and the blob's own density exceeds that of all the other atoms together, "
                        "the blob takes the skin, so it reaches the surface instead of lying a hair beneath it; 0 "
                        "keeps each blob exactly its own molmap surface (0 to 1; default "
                        f"{DEFAULT_BLOB_SKIN:g})")
    g.add_argument("--rest-by-chain", action="store_true",
                   help="with --blobs: divide the last part between its chains, one part for each "
                        "(rest -> restA, restB), along the boundary a split by chains would give, so each "
                        "strand of a duplex keeps its own colour between its blobs; the blobs, the pads and "
                        "the whole stay as they are, and each of the --sticks goes to its own chain's part. "
                        "--k sets the boundary's K (default 16*(res/4)*(0.5/grid), or the nearest value that "
                        "gives clean shapes)")
    g.add_argument("--pads", action="store_true",
                   help="with --blobs: write <tag>_pads.stl, one part holding a pad under each "
                        "blob face the slicer will support (its surface, over 1 A, sloping less than "
                        "--support-angle + 1 from horizontal) where a pad fits, flat-bottomed, "
                        f"--pad-thickness below its faces' lowest point and at least {PAD_GAP:g} A "
                        "from the other parts and "
                        "blobs (other faces stay bare), so the support touches the pads, not the "
                        "blobs; a pad may reach below the model, so the print stands up to "
                        "--pad-thickness taller; made for the exported up direction: do not tilt "
                        "or flip the object in the slicer (turning it about Z, moving it or scaling it "
                        "uniformly is fine)")
    g.add_argument("--support-angle", type=float, default=None,
                   help="with --pads: the slicer's support threshold angle, degrees, as set in "
                        "the slicer or larger, which pads steeper faces too; Bambu Studio supports "
                        "a face sloping less than this + 1 from horizontal, and so does the tool "
                        f"(default {DEFAULT_SUPPORT_ANGLE:g})")
    g.add_argument("--pad-thickness", type=float, default=None,
                   help=f"with --pads: how far each pad's flat bottom lies below the lowest point "
                        f"of its blob faces, the pad's least thickness, A (default "
                        f"{DEFAULT_PAD_THICKNESS:g}; x --scale in mm)")
    g.add_argument("--sticks", action="store_true",
                   help="with --blobs and --part: push a stick of the last part into the blobs along "
                        "every bond between a blob atom and a last-part atom (the bonds as ChimeraX "
                        "reads them, so they follow the selections: O5'-C5' and O3'-C3' when the "
                        "phosphate parts take O5' and O3', P-O5' and P-O3' when they do not), from "
                        "where the bond's line, followed back past the last-part atom, leaves the blob, "
                        "to the blob's atom, where it ends flat (or with a --stick-ball), "
                        "keeping --stick-wall of the blob between it and the blob-coloured "
                        "surface (the blob's faces on the outside of the model); the blobs are keyed into "
                        "the last part")
    g.add_argument("--stick-diameter", type=float, default=None,
                   help=f"with --sticks: stick diameter, A (default {DEFAULT_STICK_DIAMETER:g}; "
                        "x --scale in mm)")
    g.add_argument("--stick-ball", type=float, default=None,
                   help=f"with --sticks: diameter of the ball capping each stick on the blob's atom, A "
                        f"(default {DEFAULT_STICK_BALL:g}, no ball; a ball must be larger than the stick)")
    g.add_argument("--stick-cut-necks", dest="stick_cut_necks", action="store_true", default=True,
                   help="with --sticks (the default): a stick may cut a blob piece in two where the "
                        "piece only joins groups of atoms that are not bonded to each other (blobs the "
                        "map merged through a neck, such as two neighbouring phosphate groups at 4.1 A), "
                        "so each piece is a whole group; it is still left out if it would cut one bonded "
                        "group apart")
    g.add_argument("--no-stick-cut-necks", dest="stick_cut_necks", action="store_false",
                   default=argparse.SUPPRESS,
                   help="with --sticks: leave out every stick that would cut a blob piece in two, as "
                        "before v1.11.0")
    g.add_argument("--stick-wall", type=float, default=None,
                   help=f"with --sticks: the least blob, A, between a stick or its ball and the "
                        f"blob-coloured surface (the blob's faces on the outside of the model); a stick "
                        f"that would come closer is tried without its ball, then left out (default "
                        f"{DEFAULT_STICK_WALL:g}; {MIN_STICK_WALL:g} to {MAX_STICK_WALL:g})")
    g = ap.add_argument_group("output")
    g.add_argument("-o", "--out", default=None,
                   help="output folder (default ./<tag>, i.e. ./<stem>_molmap<res>_split)")
    g.add_argument("--tag", default=None,
                   help="file prefix (default <structure stem>_molmap<resolution>_split)")
    g.add_argument("--scale", type=float, default=1.0, help="mm per Angstrom in the STLs")
    g.add_argument("--lay-flat", dest="lay_flat", action="store_true", default=True,
                   help="rotate everything so the shortest principal axis is vertical, lowest "
                        "point at Z = 0 (the default)")
    g.add_argument("--no-lay-flat", dest="lay_flat", action="store_false", default=argparse.SUPPRESS,
                   help="keep the PDB frame")
    g.add_argument("--keep-scan", action="store_true",
                   help="keep every candidate STL in <tag>_work/ (or <tag>_work_failed/)")
    g.add_argument("--no-preview", action="store_true", help="skip the preview PNG / GLB")
    g.add_argument("--keep-pinch-edges", action="store_true",
                   help="write the vertex copies at pinch points as one point, as v1.4.1 did, so "
                        "an earlier set is rebuilt byte for byte; slicers that weld equal "
                        "coordinates, Bambu Studio among them, then report non-manifold edges")
    g.add_argument("--palette", type=palette_arg, default="default",
                   help="part colours of the preview PNG / GLB, named in the log and report "
                        "(the STLs carry no colour): default (this tool's own: blue, orange, "
                        "green, red, purple, teal, yellow, brown) or DiLiuLab, the lab's nine "
                        "figure colours from gr_colors (red, blue, magenta, cyan, orange, "
                        "purple, green, yellow, mint green, repeating after nine; the neutral "
                        "is not used), optionally at a lighter tint: DiLiuLab-T80, -T60, -T40 "
                        "or -T20 (default tint T100; T40 and T20 are pale on white). Read from "
                        "assets/diliulab_colors.json")
    g.add_argument("--chimerax", default=None, help="path to the ChimeraX executable (or its .app)")
    g.add_argument("--chimera", default=None,
                   help="path to UCSF Chimera (or its .app), for --selection-syntax chimera")
    ap.add_argument("--gui-selftest", choices=("build", "fill", "run", "help", "blobs", "by_chain"),
                    help=argparse.SUPPRESS)
    ap.add_argument("--version", action="version", version=__version__)
    return ap


def run_cli(args):
    """Run the split for parsed options (from build_parser); returns the exit
    code.  SIGTERM is handled like Ctrl-C: a clean shutdown that removes the
    staging folder and keeps the logs."""
    def _stop(signum, frame):           # SIGTERM -> clean shutdown (temp dir, logs)
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _stop)
    except (ValueError, OSError):
        pass
    try:
        return pipeline(args)
    except SplitError as e:
        log(f"\nERROR: {e}")
        return EXIT_ERROR
    except OSError as e:
        log(f"\nERROR: {e}")
        return EXIT_ERROR
    except KeyboardInterrupt:
        log(f"\nstopped -- nothing half-written was left; logs are in "
            f"{LAST_LOG_DIR or '<output>/<tag>_work_failed/'}")
        return EXIT_STOPPED


def main(argv=None):
    """Command-line entry point; returns the exit code.  No arguments, --gui
    or --gui-selftest open the GUI, pre-filled from the other options."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    a = ap.parse_args(argv)
    # the common slip `--parts A C model.pdb`: argparse puts the file into --parts
    if a.structure is None and a.parts and \
            (Path(a.parts[-1]).expanduser().is_file() or
             re.search(r"\.(pdb|ent|cif|mmcif)(\.gz)?$", a.parts[-1], re.I)):
        a.structure = a.parts.pop()
        if not a.parts:
            a.parts = None
    nums = {k: getattr(a, k) for k in ("resolution", "grid", "dust", "k", "level",
                                       "level_guess", "span", "step", "scale", "blob_skin",
                                       "support_angle", "pad_thickness", "stick_diameter",
                                       "stick_ball", "stick_wall")}
    errs = check_numbers(nums)
    if a.k_list:
        try:
            parse_k_list(a.k_list)
        except ValueError as e:
            errs.append(f"--k-list: {e}")
    if errs:
        ap.error("; ".join(errs))
    if not argv or a.gui or a.gui_selftest:
        pre = {k: getattr(a, k) for k in ("structure", "out", "tag", "resolution", "grid",
                                          "dust", "k", "k_list", "level", "level_guess", "span",
                                          "step", "scale", "chimerax", "lay_flat", "k_scan",
                                          "allow_multi_shell", "no_widen", "keep_solvent",
                                          "no_hydrogens", "keep_scan", "no_preview", "palette",
                                          "selection_syntax", "overlap", "chimera", "blobs",
                                          "blob_skin", "pads", "support_angle", "pad_thickness",
                                          "sticks", "stick_diameter", "stick_ball", "stick_wall",
                                          "stick_cut_necks", "rest_by_chain")}
        if a.part:
            pre["part"] = "\n".join(a.part)
            pre["parts_by"] = "selections"
        if a.parts:
            pre["parts"] = " ".join(a.parts)
        elif a.chains:
            pre["parts"] = " ".join(c for c in re.split(r"[,\s]+", a.chains) if c)
        return run_gui(prefill=pre, selftest=a.gui_selftest)
    if not a.structure:
        ap.error("a structure file is required (or run with no arguments for the GUI)")
    if a.pads and not a.blobs:
        ap.error("--pads goes with --blobs: the pads go under blob parts")
    if a.rest_by_chain and not a.blobs:
        ap.error("--rest-by-chain goes with --blobs: it divides the part around the blobs")
    if a.sticks and not a.blobs:
        ap.error("--sticks goes with --blobs: the sticks go into blob parts")
    if a.sticks and not a.part:
        ap.error("--sticks follows the bonds between atom-selection parts: give the parts with --part")
    return run_cli(a)


if __name__ == "__main__":
    sys.exit(main())
