"""Infant Brain 3D Visualizer - Streamlit + stpyvista version.

Run with:   streamlit run infant_brain_viewer_streamlit.py

Design notes
------------
* stpyvista ships the scene to the browser as a *static* export, so every
  control change rebuilds a fresh pv.Plotter and re-exports it.  Everything
  expensive (meshes, templates, tracts, LORETA, connectivity, parcellation
  overlays) therefore lives in st.cache_resource / st.cache_data and is built
  lazily on first use, never on every rerun.
* Cached objects are shared by all sessions: they are treated as read-only
  (meshes are shallow-copied before any array is attached to them).
"""
import html
import base64
import difflib
import importlib
import io
import json
import os
import re
import sys
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pooch
import pyvista as pv
import mne
import mne.io.constants
import streamlit as st
from scipy.spatial import cKDTree
from stpyvista import stpyvista

import multiprocessing

# stpyvista needs "fork"; Python 3.14 defaults to "forkserver" on Linux
multiprocessing.set_start_method("fork", force=True)

st.set_page_config(page_title="Infant Brain 3D Visualizer", page_icon="🧠",layout="wide")


def _sibling(name):
    """Import a sibling module whether the app runs as a script or a package."""
    if __package__:
        return importlib.import_module(f".{name}", __package__)
    return importlib.import_module(name)


compute_effective_connectivity = _sibling("effconn").compute_effective_connectivity
BundleAnimationMixin = _sibling("bundle_animation").BundleAnimationMixin
ParcellationStore = _sibling("parcellation").ParcellationStore
_ts = _sibling("tract_selector")
ALL_TRACTS, read_tract_groups, tract_options, tract_label = (
    _ts.ALL_TRACTS, _ts.read_tract_groups, _ts.tract_options, _ts.tract_label)

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "atlas.json"
TRACT_DIR = ROOT / "tract_atlases"
DEFAULT_EDF_FILE = ROOT / "ID01_epoch1.edf"

DISPLAY_MAX_AGE_MONTHS = 72
MNE_SUBJECTS_DIR = ROOT / "mne_templates"

INFANT_SCALP_TEMPLATES = {
    "0mo": 0, "3mo": 3, "6mo": 6, "9mo": 9,
    "12mo": 12, "18mo": 18, "2yr": 24,
}
SUBJECT_DIR_NAMES = {
    "0mo": "ANTS0-0Months3T", "3mo": "ANTS3-0Months3T",
    "6mo": "ANTS6-0Months3T", "9mo": "ANTS9-0Months3T",
    "12mo": "ANTS12-0Months3T", "18mo": "ANTS18-0Months3T",
    "2yr": "ANTS2-0Years3T",
}
TEMPLATE_URL = (
    "https://github.com/christian-oreilly/infant_template_paper/"
    "releases/download/v0.1-alpha/{subject}.zip"
)

SCALP_ZIP_CANDIDATES = (
    "bem/outer_skin.surf", "bem/outer_skin_large.surf", "bem/head.surf",
)
SKULL_ZIP_CANDIDATES = (
    "bem/inner_skull.surf", "bem/inner_skull_large.surf",
    "bem/outer_skull.surf", "bem/outer_skull_large.surf",
)
MONTAGE_FIF_CANDIDATES = ("montages/10-20-montage.fif",)
MONTAGE_SURF_CANDIDATES = ("surf/10-20-montage.surf",)
MONTAGE_ALL_CANDIDATES = MONTAGE_FIF_CANDIDATES + MONTAGE_SURF_CANDIDATES

SURFACE_TYPES = {
    "Outer surface": "outer" 
}




def load_surface(relative_path):
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Mesh not found:\n{path}")
    mesh = pv.read(str(path))
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    if mesh.n_points == 0 or mesh.n_cells == 0:
        raise ValueError(f"Empty surface mesh:\n{path}")
    return mesh


def _find_zip_entry(zf, suffix):
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        if name == suffix or name.endswith("/" + suffix):
            return name
    return None


def fetch_scalp_and_montage(template_name, subjects_dir):
    subject = SUBJECT_DIR_NAMES[template_name]
    subject_dir = Path(subjects_dir) / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    has_scalp = any((subject_dir / s).is_file() for s in SCALP_ZIP_CANDIDATES)
    has_montage = any((subject_dir / s).is_file() for s in MONTAGE_ALL_CANDIDATES)
    has_inner = any((subject_dir / s).is_file() for s in SKULL_ZIP_CANDIDATES if "inner" in s)
    has_outer = any((subject_dir / s).is_file() for s in SKULL_ZIP_CANDIDATES if "outer" in s and "skin" not in s)

    if has_scalp and has_montage and has_inner and has_outer:
        return subject_dir

    zip_path = Path(subjects_dir) / f"{subject}.zip"
    if not zip_path.is_file():
        print(f"[{template_name}] downloading {subject}.zip ...")
        pooch.retrieve(
            url=TEMPLATE_URL.format(subject=subject),
            known_hash=None, fname=zip_path.name,
            path=str(subjects_dir), progressbar=True,
        )

    print(f"[{template_name}] extracting scalp, skulls, + montage ...")
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for suffix in SCALP_ZIP_CANDIDATES + SKULL_ZIP_CANDIDATES + MONTAGE_ALL_CANDIDATES:
            entry = _find_zip_entry(zf, suffix)
            if entry is None:
                continue
            dest = subject_dir / suffix
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(entry) as src, open(dest, "wb") as dst:
                dst.write(src.read())
            extracted.append(suffix)

    for base in ["inner_skull", "outer_skull", "outer_skin"]:
        large = subject_dir / "bem" / f"{base}_large.surf"
        standard = subject_dir / "bem" / f"{base}.surf"
        if large.is_file() and not standard.is_file():
            large.rename(standard)

    if not any((subject_dir / s).is_file() for s in SCALP_ZIP_CANDIDATES):
        raise FileNotFoundError(f"No scalp surface in {zip_path.name}")
    if not any((subject_dir / s).is_file() for s in MONTAGE_ALL_CANDIDATES):
        raise FileNotFoundError(f"No 10-20 montage in {zip_path.name}")

    zip_path.unlink()
    print(f"[{template_name}] kept {extracted}; removed zip.")
    return subject_dir


def load_mne_infant_scalp(template_name):
    subject_dir = fetch_scalp_and_montage(template_name, MNE_SUBJECTS_DIR)

    scalp_path = next(
        (subject_dir / s for s in SCALP_ZIP_CANDIDATES
         if (subject_dir / s).is_file()), None,
    )
    if scalp_path is None:
        raise FileNotFoundError(f"No scalp surface in {subject_dir}")

    vertices, faces = mne.read_surface(str(scalp_path))
    faces_pv = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    scalp = pv.PolyData(vertices, faces_pv)

    names = "Fz Cz Pz Oz Fp1 Fp2 F3 F4 F7 F8 C3 C4 T7 T8 P3 P4 P7 P8 O1 O2".split()

    fif_path = next(
        (subject_dir / s for s in MONTAGE_FIF_CANDIDATES
         if (subject_dir / s).is_file()), None,
    )
    surf_path = next(
        (subject_dir / s for s in MONTAGE_SURF_CANDIDATES
         if (subject_dir / s).is_file()), None,
    )

    if fif_path is not None:
        montage = mne.channels.read_dig_fif(str(fif_path), verbose="error")
        montage.rename_channels(
            {f"EEG{i:03d}": name for i, name in enumerate(names, start=1)}
        )
        positions = montage.get_positions()["ch_pos"]
        raw_positions = {
            name: np.asarray(positions[name], dtype=float) * 1000.0
            for name in names if name in positions
        }
    elif surf_path is not None:
        verts, _ = mne.read_surface(str(surf_path))
        if len(verts) < len(names):
            raise ValueError(f"{surf_path} has {len(verts)} vertices")
        raw_positions = {
            name: np.asarray(verts[i], dtype=float)
            for i, name in enumerate(names)
        }
    else:
        raise FileNotFoundError(f"No montage in {subject_dir}")

    electrode_positions = {}
    for name, p_mm in raw_positions.items():
        idx = scalp.find_closest_point(p_mm)
        electrode_positions[name] = np.asarray(scalp.points[idx], dtype=float)

    fiducials = {}
    fid_path = subject_dir / "surf" / "fiducials.surf"
    if fid_path.is_file():
        try:
            fid_verts, _ = mne.read_surface(str(fid_path))
            if len(fid_verts) >= 3:
                fiducials = {
                    'lpa': fid_verts[0] / 1000.0,
                    'nasion': fid_verts[1] / 1000.0,
                    'rpa': fid_verts[2] / 1000.0,
                }
        except Exception:
            pass

    if not fiducials:
        fiducials = {
            'nasion': scalp.points[np.argmax(scalp.points[:, 1])] / 1000.0,
            'lpa': scalp.points[np.argmin(scalp.points[:, 0])] / 1000.0,
            'rpa': scalp.points[np.argmax(scalp.points[:, 0])] / 1000.0,
        }

    return scalp, electrode_positions, montage if fif_path else None, fiducials


def fit_template_to_brain(scalp, electrode_positions, reference_mesh,
                          margin=(1.12, 1.10), clearance=0.03):
    scalp = scalp.copy()
    E = np.vstack(list(electrode_positions.values()))
    e_lo, e_hi = E.min(axis=0), E.max(axis=0)
    b = np.asarray(reference_mesh.bounds)
    b_lo, b_hi = b[[0, 2, 4]], b[[1, 3, 5]]

    ex = max(e_hi[0] - e_lo[0], 1e-6)
    ey = max(e_hi[1] - e_lo[1], 1e-6)

    sx = margin[0] * (b_hi[0] - b_lo[0]) / ex
    sy = margin[1] * (b_hi[1] - b_lo[1]) / ey
    scale = np.array([sx, sy, 0.5 * (sx + sy)])

    src = np.array([(e_lo[0] + e_hi[0]) / 2, (e_lo[1] + e_hi[1]) / 2, e_hi[2]])
    dst = np.array([
        (b_lo[0] + b_hi[0]) / 2,
        (b_lo[1] + b_hi[1]) / 2,
        b_hi[2] + clearance * (b_hi[2] - b_lo[2]),
    ])

    def f(p):
        return (np.asarray(p, dtype=float) - src) * scale + dst

    scalp.points = f(scalp.points)
    return scalp, {name: f(pos) for name, pos in electrode_positions.items()}


def fit_tracts_to_brain(tracts, reference_mesh, margin=0.95, source_bounds=None):
    tracts = tracts.copy()

    b = np.asarray(reference_mesh.bounds)
    b_lo, b_hi = b[[0, 2, 4]], b[[1, 3, 5]]
    b_size = b_hi - b_lo
    b_center = (b_lo + b_hi) / 2

    # Whole-atlas bounds keep a single tract at its true size and position.
    t = np.asarray(tracts.bounds if source_bounds is None else source_bounds)
    t_lo, t_hi = t[[0, 2, 4]], t[[1, 3, 5]]
    t_size = np.maximum(t_hi - t_lo, 1e-6)
    t_center = (t_lo + t_hi) / 2

    scale = (b_size / t_size) * margin

    tracts.points = (tracts.points - t_center) * scale + b_center
    return tracts

def add_direction_colors(tracts):
    """Per-point RGB from the local fiber direction (standard DTI convention).

    Red   = left-right (x), green = anterior-posterior (y), blue = superior-inferior (z).
    """
    n_pts = tracts.n_points
    pts = np.asarray(tracts.points, dtype=float)
    tang = np.zeros((n_pts, 3), dtype=float)

    for cid in range(tracts.n_cells):
        ids = np.asarray(tracts.get_cell(cid).point_ids, dtype=np.int64)
        n = len(ids)
        if n < 2:
            continue
        p = pts[ids]
        t = np.empty_like(p)
        t[1:-1] = p[2:] - p[:-2]
        t[0] = p[1] - p[0]
        t[-1] = p[-1] - p[-2]
        tang[ids] = t

    norm = np.linalg.norm(tang, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0
    rgb = np.abs(tang / norm)
    tracts["direction_rgb"] = (rgb * 255).astype(np.uint8)
    return tracts



# =============================================================================
#  Streamlit layer
# =============================================================================
S = st.session_state

PARC_MODES = ["Off", "Infant AAL boundaries", "Infant AAL filled"]   # 0 / 1 / 2
MONTAGE_NAMES = "Fz Cz Pz Oz Fp1 Fp2 F3 F4 F7 F8 C3 C4 T7 T8 P3 P4 P7 P8 O1 O2".split()
NO_ROI = ""          # selectbox key for "no region"; otherwise "left:12" / "right:7"


def parse_roi(key):
    """"left:12" -> ("left", 12);  "" -> ("", 0)."""
    if not key:
        return ("", 0)
    hemi, label = key.split(":")
    return (hemi, int(label))

# stpyvista exports the whole scene to the browser on every rerun, so the
# default sends a lighter copy of the cortex.  "Full detail" = original meshes.
DETAIL_LEVELS = {
    "Full detail": 0.0,
    "Balanced (50% fewer faces)": 0.5,
    "Light (75% fewer faces)": 0.75,
}
DEFAULT_DETAIL = "Balanced (50% fewer faces)"
VIEW_SIZE = (1200, 720)
PLOT_BG = "#202833"


@st.cache_resource
def _init_rendering():
    """Headless rendering setup (runs once per server process)."""
    pv.OFF_SCREEN = True
    if (sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
            and hasattr(pv, "start_xvfb")):
        try:
            pv.start_xvfb()
        except Exception:
            pass
    return True


def flash(kind, text):
    """Message shown at the top of the next run (after st.rerun)."""
    S.setdefault("_flash", []).append((kind, text))


# ------------------------------------------------- Allen Human ISH gene query
def allen_rma_json(criteria, timeout=25, include=None, num_rows="all"):
    """Fetch JSON from the Allen RMA SectionDataSet endpoint."""
    base = "https://api.brain-map.org/api/v2/data/SectionDataSet/query.json"
    params = {"criteria": criteria, "num_rows": str(num_rows)}
    if include:
        params["include"] = include
    request = urllib.request.Request(
        base + "?" + urllib.parse.urlencode(params),
        headers={"User-Agent": "InfantBrainViewer/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if payload.get("success") is False:
        raise RuntimeError(str(payload.get("msg", "Allen Atlas API query failed")))
    return payload.get("msg", [])


def normalise_region_text(value):
    value = str(value or "").lower()
    value = re.sub(r"\b(left|right|lh|rh|hemisphere)\b", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


_REGION_ALIASES = {
    "middle frontal gyrus": "frontal mid",
    "superior frontal gyrus": "frontal sup",
    "inferior frontal gyrus": "frontal inf",
    "middle temporal gyrus": "temporal mid",
    "superior temporal gyrus": "temporal sup",
    "inferior temporal gyrus": "temporal inf",
    "superior parietal lobule": "parietal sup",
    "inferior parietal lobule": "parietal inf",
    "precentral gyrus": "precentral",
    "postcentral gyrus": "postcentral",
    "parahippocampal gyrus": "parahippocampal",
    "cingulate gyrus": "cingulum",
    "calcarine cortex": "calcarine",
    "lingual gyrus": "lingual",
    "fusiform gyrus": "fusiform",
    "angular gyrus": "angular",
    "supramarginal gyrus": "supramarginal",
}


def region_match_score(allen_name, infant_name, allen_acronym="", infant_acronym=""):
    """Conservative name/acronym similarity for cross-atlas ROI matching."""
    aa, ia = normalise_region_text(allen_acronym), normalise_region_text(infant_acronym)
    if aa and ia and aa == ia:
        return 1.0
    a, b = normalise_region_text(allen_name), normalise_region_text(infant_name)
    for phrase, replacement in _REGION_ALIASES.items():
        a = a.replace(phrase, replacement)
        b = b.replace(phrase, replacement)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    a_tokens, b_tokens = set(a.split()), set(b.split())
    overlap = len(a_tokens & b_tokens) / max(1, min(len(a_tokens), len(b_tokens)))
    return max(difflib.SequenceMatcher(None, a, b).ratio(), 0.72 * overlap)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def query_allen_human_ish(gene):
    """Human ISH experiments for a gene, as [{name, acronym, value, dataset_id}]."""
    safe_gene = re.sub(r"[^A-Za-z0-9_.-]", "", gene).upper()
    if not safe_gene:
        return []
    include = "genes,products,specimen(structure,donor(organism))"
    datasets = allen_rma_json(
        f"[failed$eqfalse],genes[acronym$eq'{safe_gene}']", include=include)
    if not datasets:
        datasets = allen_rma_json(
            f"[failed$eqfalse],genes[name$il'%{safe_gene}%']", include=include)

    mapped = []
    for dataset in datasets if isinstance(datasets, list) else []:
        products = dataset.get("products") or []
        product_text = " ".join(
            str(v) for product in products if isinstance(product, dict)
            for v in (product.get("name", ""), product.get("abbreviation", ""))
        ).lower()
        specimen = dataset.get("specimen") or {}
        donor = specimen.get("donor") or {}
        organism = donor.get("organism") or {}
        donor_text = " ".join(
            str(donor.get(k, "")) for k in ("name", "age", "age_name")
        ).lower() + " " + " ".join(
            str(organism.get(k, "")) for k in ("name", "scientific_name")
        ).lower()
        human = ("human" in product_text or "homo sapiens" in donor_text
                 or "human" in str(dataset.get("name", "")).lower())
        if not human and (products or donor):
            continue
        structure = specimen.get("structure") or {}
        location = (specimen.get("tissue_location") or structure.get("name")
                    or structure.get("acronym") or "")
        if location:
            mapped.append({"name": str(location), "acronym": "", "value": 1.0,
                           "dataset_id": dataset.get("id")})
    return mapped


def project_ish_regions_to_infant_aal(allen_regions, age, parcellation):
    """Map Allen anatomical names to Infant-AAL labels -> {(hemi, label): value}."""
    if not parcellation.available:
        raise RuntimeError("Infant AAL data are unavailable. Prepare the parcellation first.")
    catalog = {}
    for hemi in ("left", "right"):
        mesh = get_mesh(age, hemi, "outer")
        if mesh is None:
            continue
        labels = parcellation.get_labels(age, hemi, mesh.n_points)
        if labels is None:
            continue
        for label in np.unique(labels):
            if int(label) <= 0:
                continue
            info = parcellation.get_region_info(int(label))
            if info:
                catalog[(hemi, int(label))] = info
    if not catalog:
        raise RuntimeError("No Infant AAL ROI labels are available for this age.")

    by_region = {}
    for item in allen_regions:
        by_region.setdefault((item["name"], item.get("acronym", "")), []).append(
            float(item["value"]))

    projected = {}
    for (name, acronym), values in by_region.items():
        value = float(np.mean(values))
        side = (name + " " + acronym).lower()
        if re.search(r"\b(left|lh)\b", side):
            hemis = ("left",)
        elif re.search(r"\b(right|rh)\b", side):
            hemis = ("right",)
        else:
            hemis = ("left", "right")
        for hemi in hemis:
            best_key, best_score = None, 0.0
            for key, info in catalog.items():
                if key[0] != hemi:
                    continue
                score = region_match_score(name, info.get("full_name", ""),
                                           acronym, info.get("acronym", ""))
                if score > best_score:
                    best_key, best_score = key, score
            if best_key is not None and best_score >= 0.45:   # reject weak matches
                projected.setdefault(best_key, []).append(value)
    return {k: float(np.mean(v)) for k, v in projected.items()}


# ----------------------------------------------------------------- cached data
@st.cache_resource(show_spinner="Preparing cortical atlas ...")
def get_atlas():
    #ensure_atlas_ready = _sibling("atlas_setup").ensure_atlas_ready
    #if not ensure_atlas_ready():
    #    raise RuntimeError("Atlas setup was not completed.")
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found:\n{MANIFEST}")
    with MANIFEST.open("r", encoding="utf-8") as f:
        atlas = json.load(f)
    ages = sorted(
        int(age) for age, entry in atlas.items()
        if any(entry.get(h, {}).get("outer") for h in ("left", "right"))
    )
    if not ages:
        raise RuntimeError("No usable outer surfaces found in atlas.json.")
    return atlas, ages


@st.cache_resource
def get_parcellation():
    return ParcellationStore(ROOT / "parcellation")


@st.cache_resource(show_spinner="Loading cortical surface ...", max_entries=24)
def get_mesh(age, hemisphere, surface_type):
    atlas, _ = get_atlas()
    relative_path = atlas.get(str(age), {}).get(hemisphere, {}).get(surface_type)
    if not relative_path:
        return None
    mesh = load_surface(relative_path)
    try:
        # Normals are computed once here so add_mesh never has to touch the
        # shared (cached) mesh again.
        mesh.compute_normals(cell_normals=False, inplace=True)
    except Exception:
        pass
    return mesh


@st.cache_resource(show_spinner="Simplifying surface for the browser ...", max_entries=24)
def get_display_mesh(age, hemisphere, surface_type, reduction):
    mesh = get_mesh(age, hemisphere, surface_type)
    if mesh is None or reduction <= 0:
        return mesh
    try:
        tri = mesh if mesh.is_all_triangles else mesh.triangulate()
        simple = tri.decimate(reduction, volume_preservation=True)
        if simple.n_points == 0 or simple.n_cells == 0:
            return mesh
        simple.compute_normals(cell_normals=False, inplace=True)
        return simple
    except Exception:
        return mesh


@st.cache_resource(show_spinner=False, max_entries=24)
def get_wireframe_mesh(age, hemisphere, surface_type):
    mesh = get_mesh(age, hemisphere, surface_type)
    try:
        simplified = mesh.decimate(0.99, volume_preservation=True)
        if simplified.n_points == 0 or simplified.n_cells == 0:
            simplified = mesh
    except Exception:
        simplified = mesh
    return simplified


@st.cache_data(show_spinner=False, max_entries=16)
def reference_bounds(age):
    """Bounding box of the outer cortex (all the fitting code only needs bounds)."""
    parts = [get_mesh(age, h, "outer") for h in ("left", "right")]
    parts = [m for m in parts if m is not None]
    if not parts:
        return None
    b = np.array([m.bounds for m in parts], dtype=float)
    return (float(b[:, 0].min()), float(b[:, 1].max()),
            float(b[:, 2].min()), float(b[:, 3].max()),
            float(b[:, 4].min()), float(b[:, 5].max()))


@st.cache_resource(show_spinner="Fetching scalp / electrode template (first use) ...")
def load_template(name):
    return load_mne_infant_scalp(name)


def pick_scalp_template(requested_age):
    errors = S.setdefault("template_errors", {})
    candidates = sorted(
        INFANT_SCALP_TEMPLATES.items(), key=lambda kv: abs(kv[1] - requested_age)
    )
    for name, _ in candidates:
        if name in errors:
            continue
        try:
            load_template(name)
            return name
        except Exception as exc:
            errors[name] = str(exc)
            print(f"Overlay template {name!r} unavailable: {exc}")
    return None


@st.cache_resource(show_spinner="Loading tractography (first use) ...")
def load_tracts():
    #ensure_tract_atlas_ready = _sibling("tract_setup").ensure_tract_atlas_ready
    #if not ensure_tract_atlas_ready(None):
        #raise RuntimeError("Tractography atlas setup was not completed.")

    files = sorted(TRACT_DIR.glob("cluster_*.vtp"))
    if not files:
        raise FileNotFoundError("no cluster files")

    MAX_FIBERS_PER_CLUSTER = 100
    parts, bounds = {}, []
    for i, path in enumerate(files):
        try:
            m = pv.read(str(path))
            if m.n_points > 0:
                bounds.append(m.bounds)
                m.cell_data["cluster_id"] = np.full(m.n_cells, i, dtype=np.int32)
                if m.n_cells > MAX_FIBERS_PER_CLUSTER:
                    keep = np.linspace(0, m.n_cells - 1, MAX_FIBERS_PER_CLUSTER).astype(int)
                    m = m.extract_cells(keep)
                parts[path.name.lower()] = m
        except Exception:
            pass
    if not parts:
        raise ValueError("all reads failed")

    groups = {code: sorted(names & parts.keys())
              for code, names in read_tract_groups(TRACT_DIR).items()
              if names & parts.keys()}
    if not groups:
        print(f"No usable T_*.mrml files in {TRACT_DIR}; only 'All tracts' offered.")
    bb = np.asarray(bounds)
    full = np.empty(6)
    full[0::2] = bb[:, 0::2].min(axis=0)
    full[1::2] = bb[:, 1::2].max(axis=0)
    return {"parts": parts, "groups": groups, "bounds": full}


@st.cache_resource(show_spinner=False, max_entries=64)
def get_tract_mesh(code):
    """Merged, subsampled fibers of one anatomical tract (or all of them)."""
    atlas = load_tracts()
    names = sorted(atlas["parts"]) if code == ALL_TRACTS else atlas["groups"][code]
    parts = [atlas["parts"][n] for n in names]
    merged = parts[0]
    for i in range(1, len(parts), 100):
        merged = pv.merge([merged] + parts[i:i + 100], merge_points=False)
    TARGET_FIBERS = 2000
    stride = max(1, merged.n_cells // TARGET_FIBERS)
    return merged.extract_cells(np.arange(0, merged.n_cells, stride))


@st.cache_resource(show_spinner=False, max_entries=8)
def get_tract_display(age, code=ALL_TRACTS):
    merged = get_tract_mesh(code)
    bounds = reference_bounds(age)
    if bounds is not None:
        display = fit_tracts_to_brain(
            merged, pv.Box(bounds=bounds), margin=0.95,
            source_bounds=load_tracts()["bounds"])
    else:
        display = merged.copy()
    return add_direction_colors(display)


@st.cache_resource(show_spinner=False, max_entries=8)
def get_snap_tree(age, surface_type, reduction):
    pts = []
    for h in ("left", "right"):
        m = get_display_mesh(age, h, surface_type, reduction)
        if m is not None:
            pts.append(np.asarray(m.points, dtype=float))
    if not pts:
        return None, None
    pts = np.vstack(pts)
    return pts, cKDTree(pts)


@st.cache_resource(show_spinner="Computing Infant AAL overlay ...", max_entries=16)
def parcellation_overlay(age, hemi, surface_type, mode):
    store = get_parcellation()
    mesh = get_mesh(age, hemi, surface_type)
    fill = store.filled_mesh(mesh, age, hemi) if mode == 2 else None
    edges = store.boundary_mesh(mesh, age, hemi)
    note = f"Infant AAL ({store.source_volume(age)} labels)" if edges is not None else ""
    err = store.last_error if edges is None else None
    return fill, edges, note, err


@st.cache_data(show_spinner=False, max_entries=16)
def roi_options(age, hemi, surface_type):
    """(label, acronym, full name) for every region present on this surface."""
    store = get_parcellation()
    mesh = get_mesh(age, hemi, surface_type)
    if mesh is None or not store.available:
        return []
    labels = store.get_labels(age, hemi, mesh.n_points)
    if labels is None:
        return []
    out = []
    for lab in np.unique(labels):
        lab = int(lab)
        if lab <= 0:
            continue
        info = store.get_region_info(lab)
        if info is None:
            continue
        out.append((lab, str(info["acronym"]), str(info["full_name"])))
    out.sort(key=lambda t: t[1])
    return out


def roi_message(parcellation, sel):
    hemi, label = sel
    region = parcellation.get_region_info(label)
    if region is None:
        return None
    hemi_name = "Left" if hemi == "left" else "Right"
    return (
        f"{region['acronym']} — {region['full_name']} ({hemi_name} hemisphere)  |  "
        f"Infant AAL ROI {label}"
    )


# ------------------------------------------------------- EEG helpers / LORETA
def rename_to_montage(raw):
    lookup = {n.lower(): n for n in MONTAGE_NAMES}
    lookup.update({"t3": "T7", "t4": "T8", "t5": "P7", "t6": "P8"})
    new_ch_names = {}
    for ch in raw.ch_names:
        clean = re.sub(r"^EEG[\s_-]*", "", ch, flags=re.IGNORECASE)
        clean = re.sub(r"[-_\s]*(REF|LE|AV|A1|A2)$", "", clean, flags=re.IGNORECASE)
        target = lookup.get(clean.strip().lower())
        if target and target not in new_ch_names.values():
            new_ch_names[ch] = target
    raw.rename_channels(new_ch_names)


def apply_static_inverse(raw, inv, start=0, stop=None):
    """dSPM on raw[start:stop] (sample indices); falls back to MNE."""
    try:
        return mne.minimum_norm.apply_inverse_raw(
            raw, inv, lambda2=0.1, method="dSPM",
            start=start, stop=stop, verbose=False,
        )
    except Exception as e:
        print(f"dSPM failed: {e}. Using MNE with high regularization.")
        return mne.minimum_norm.apply_inverse_raw(
            raw, inv, lambda2=10.0, method="MNE",
            start=start, stop=stop, verbose=False,
        )


def source_power(stc):
    stc.data = np.nan_to_num(stc.data, nan=0.0, posinf=0.0, neginf=0.0)
    return stc.data.max(axis=1)


def channel_correlation(raw, start=0, stop=None):
    ch_data = raw.get_data(start=start, stop=stop)
    n_samples = ch_data.shape[1]
    std_dev = ch_data.std(axis=1, keepdims=True)
    std_dev[std_dev == 0] = 1e-12
    ch_data = (ch_data - ch_data.mean(axis=1, keepdims=True)) / std_dev
    ch_corr = np.dot(ch_data, ch_data.T) / max(n_samples, 1)
    return np.nan_to_num(ch_corr, nan=0.0, posinf=0.0, neginf=0.0)


@st.cache_resource(show_spinner=False, max_entries=4)
def compute_loreta(age, template_name, _log=None):
    """Static LORETA on the project's fixed EDF.  Cached per (age, template)."""
    log = _log or (lambda *_: None)
    file_path = DEFAULT_EDF_FILE
    if not file_path.is_file():
        raise FileNotFoundError(f"Required EDF file was not found:\n{file_path}")

    with np.errstate(divide="ignore", invalid="ignore"):
        log("Reading EDF ...")
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose="ERROR")

        if raw.n_times < 2:
            raise ValueError("The EDF file contains too few time samples.")
        if raw.times[-1] > 60:
            raw.crop(tmax=60.0)
        rename_to_montage(raw)

        scalp, electrode_positions, _, fiducials = load_template(template_name)

        channels_to_keep = [ch for ch in raw.ch_names if ch in electrode_positions]
        if len(channels_to_keep) < 4:
            raise ValueError(
                f"Only {len(channels_to_keep)} EDF channels match the 10-20 montage "
                f"(need at least 4). EDF channels: {raw.ch_names}"
            )
        raw.pick(channels_to_keep)

        raw_pts = np.array(
            [np.asarray(electrode_positions[ch], dtype=float) for ch in channels_to_keep]
        )
        center = np.asarray(scalp.center, dtype=float)
        rel = raw_pts - center
        mean_r = float(np.linalg.norm(rel, axis=1).mean())
        if not np.isfinite(mean_r) or mean_r <= 0:
            raise ValueError("Electrode positions are degenerate (all at one point).")

        HEAD_RADIUS_M = 0.07
        rel_m = rel * (HEAD_RADIUS_M / mean_r)
        ch_pos_m = {ch: rel_m[i] for i, ch in enumerate(channels_to_keep)}

        dig_montage = mne.channels.make_dig_montage(ch_pos=ch_pos_m, coord_frame="head")
        raw.set_montage(dig_montage, match_case=False, on_missing="raise", verbose=False)

        raw.set_eeg_reference("average", projection=True, verbose=False)
        raw.apply_proj(verbose=False)

        log("Computing forward solution ...")
        radius = HEAD_RADIUS_M
        bem = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=radius, verbose=False)

        src_radius = radius * 0.75
        step = 0.007
        g = np.arange(-src_radius, src_radius + 1e-9, step)
        xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
        rr = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        rr = rr[np.linalg.norm(rr, axis=1) <= src_radius]
        nn = np.zeros_like(rr)
        nn[:, 2] = 1.0

        src = mne.setup_volume_source_space(pos=dict(rr=rr, nn=nn), verbose=False)
        print(f"Source space: {src[0]['nuse']} sources")

        fwd = mne.make_forward_solution(
            raw.info, trans=None, src=src, bem=bem,
            meg=False, eeg=True, mindist=3.0, verbose=False,
        )

        cov = mne.make_ad_hoc_cov(raw.info, verbose=False)
        cov_data = cov["data"].copy()
        if cov_data.ndim == 1:
            cov_data = np.maximum(cov_data, 1e-10)
        else:
            cov_data = cov_data + np.eye(cov_data.shape[0]) * 1e-10
        cov["data"] = cov_data

        log("Computing inverse solution ...")
        inv = mne.minimum_norm.make_inverse_operator(
            raw.info, fwd, cov, loose=1.0, depth=0.8, verbose=False
        )
        stc = apply_static_inverse(raw, inv)
        power = source_power(stc)

        bounds = reference_bounds(age)
        if bounds is None:
            raise ValueError("No brain surface available to align the sources to.")
        reference = pv.Box(bounds=bounds)

        src_points = src[0]["rr"][stc.vertices[0]] * 1000.0
        s_lo, s_hi = src_points.min(axis=0), src_points.max(axis=0)
        s_size = np.maximum(s_hi - s_lo, 1e-6)
        s_center = (s_lo + s_hi) / 2.0

        b = np.asarray(reference.bounds)
        b_lo, b_hi = b[[0, 2, 4]], b[[1, 3, 5]]
        b_size = b_hi - b_lo
        b_center = (b_lo + b_hi) / 2.0

        src_points = (src_points - s_center) * (b_size / s_size) * 0.95 + b_center

        tree = cKDTree(src_points)
        max_p_val = float(power.max())
        if max_p_val == 0 or np.isnan(max_p_val):
            max_p_val = 1e-12

        loreta = {"tree": tree, "power": power, "max_power": max_p_val}

        log("Computing connectivity ...")
        ch_corr = channel_correlation(raw)
        _, electrodes_fit = fit_template_to_brain(scalp, electrode_positions, reference)
        nodes_3d = np.array([electrodes_fit[ch] for ch in raw.ch_names])

    return {
        "raw": raw, "inv": inv, "tree": tree, "nodes": nodes_3d,
        "loreta": loreta,
        "connectome": {"ch_corr": ch_corr, "nodes": nodes_3d},
        "file": str(file_path),
    }


def refine_loreta(t_start, t_end):
    """Recompute the static LORETA map on a user-selected time span."""
    ctx = S.get("loreta_ctx")
    raw = ctx["raw"] if ctx else None
    if ctx is None or raw is None:
        st.info("Run Static LORETA first.")
        return False
    if S.get("eeg_raw") is not raw:
        st.info(
            "The trace panel is showing a different recording than the one "
            "used for Static LORETA. Run Static LORETA on this file first."
        )
        return False
    start = max(0, int(round(t_start * raw.info["sfreq"])))
    stop = min(raw.n_times, int(round(t_end * raw.info["sfreq"])))
    if stop - start < 2:
        st.warning("The selected time range is too short.")
        return False
    try:
        with st.spinner(f"Computing LORETA for {t_start:.2f}–{t_end:.2f} s ..."):
            with np.errstate(divide="ignore", invalid="ignore"):
                stc = apply_static_inverse(raw, ctx["inv"], start, stop)
                power = source_power(stc)
                max_p = float(power.max())
                if not np.isfinite(max_p) or max_p == 0:
                    max_p = 1e-12
                S["loreta_data"] = {"tree": ctx["tree"], "power": power, "max_power": max_p}
                S["connectome_data"] = {
                    "ch_corr": channel_correlation(raw, start, stop),
                    "nodes": ctx["nodes"],
                }
        S["applied_window"] = (start / raw.info["sfreq"], stop / raw.info["sfreq"])
        flash("success", f"LORETA refined on {t_start:.2f}–{t_end:.2f} s")
        return True
    except Exception as exc:
        traceback.print_exc()
        st.error(f"LORETA Error: {type(exc).__name__}: {exc}")
        return False


def reset_loreta():
    """Go back to the LORETA map computed on the full recording."""
    ctx = S.get("loreta_ctx")
    if ctx is None:
        st.info("Run Static LORETA first.")
        return False
    S["loreta_data"] = ctx["loreta"]
    S["connectome_data"] = ctx["connectome"]
    S["applied_window"] = None
    flash("success", "LORETA: full recording")
    return True


# ------------------------------------------------- effective connectivity (EDF)
@st.cache_resource(show_spinner=False, max_entries=4)
def prep_effconn_raw(age, template_name):
    file_path = DEFAULT_EDF_FILE
    if not file_path.is_file():
        raise FileNotFoundError(f"Required EDF file was not found:\n{file_path}")
    raw = mne.io.read_raw_edf(str(file_path), preload=True, verbose="ERROR")
    if raw.n_times < 2:
        raise ValueError("The EDF file contains too few time samples.")
    if raw.times[-1] > 60:
        raw.crop(tmax=60.0)
    rename_to_montage(raw)

    scalp, electrode_positions, _, _ = load_template(template_name)
    channels_to_keep = [ch for ch in raw.ch_names if ch in electrode_positions]
    if len(channels_to_keep) < 4:
        raise ValueError(
            f"Only {len(channels_to_keep)} EDF channels match the 10-20 montage "
            f"(need at least 4). EDF channels: {raw.ch_names}"
        )
    raw.pick(channels_to_keep)
    raw.set_eeg_reference("average", projection=True, verbose=False)
    raw.apply_proj(verbose=False)
    return raw


@st.cache_resource(show_spinner=False, max_entries=8)
def compute_effconn(age, template_name, method):
    raw = prep_effconn_raw(age, template_name)
    data = raw.get_data().T
    if data.shape[0] < 10 or data.shape[1] < 2:
        raise ValueError("Too few samples or channels for causality analysis.")
    if method == "granger":
        matrix = compute_effective_connectivity(data, method="granger", lag=5)
    else:
        matrix = compute_effective_connectivity(
            data, method="transfer_entropy", bins=4, lag=1
        )
    return np.asarray(matrix)


def show_eeg_panel(raw, file_path=None):
    """Show `raw` in the EEG trace panel to the left of the 3D view."""
    if raw is None:
        return
    S["eeg_raw"] = raw
    name = Path(file_path).name if file_path else ""
    S["eeg_title"] = f"EEG time series — {name}" if name else "EEG time series"


# --------------------------------------------------------------- 3D text labels
def text_labels_3d(points, normals, names, height):
    """Electrode names as 3D geometry, facing outward.

    The static export used by stpyvista drops 2D label actors, so the
    point-label overlay of the desktop app is rebuilt from Text3D meshes.
    """
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.array([0.0, 1.0, 0.0])
    parts = []
    for p, n, name in zip(points, normals, names):
        n = np.asarray(n, dtype=float)
        n = n / max(np.linalg.norm(n), 1e-12)
        up = z_axis if abs(float(n @ z_axis)) < 0.95 else y_axis
        x_ax = np.cross(up, n)
        x_ax /= max(np.linalg.norm(x_ax), 1e-12)
        y_ax = np.cross(n, x_ax)
        rot = np.column_stack((x_ax, y_ax, n))

        t = pv.Text3D(str(name), depth=0.15)
        b = np.asarray(t.bounds)
        c = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
        scale = height / max(b[3] - b[2], 1e-9)
        pts = (np.asarray(t.points) - c) * scale
        t.points = pts @ rot.T + np.asarray(p, dtype=float)
        parts.append(t)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else pv.merge(parts, merge_points=False)


# ------------------------------------------------------------------- the viewer
class _NullSignal:
    def connect(self, *a, **k):
        pass


# ---------------------------------------------------- interactive glow (WebGL)
# stpyvista sends the browser one static scene, so a Python timer cannot animate
# it. For "Animate glow" the scene is exported as data instead and drawn in the
# browser with three.js: it can be rotated while the bundles glow. The bundle
# selection rules are the ones from bundle_animation.py.
_ba = _sibling("bundle_animation")
THREE_CDN = "https://cdn.jsdelivr.net/npm/three@0.160.0"
GLOW_REDUCTION = 0.75        # cortex decimation for the glow view (lighter page)
GLOW_HEIGHT = VIEW_SIZE[1]


def _b64(arr, dtype):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode("ascii")


def polyline_ids(mesh):
    """Point-id arrays, one per polyline cell of a PolyData."""
    # extract_cells() returns an UnstructuredGrid (.cells); a PolyData has .lines.
    lines = np.asarray(mesh.lines if isinstance(mesh, pv.PolyData) else mesh.cells)
    out, i = [], 0
    while i < len(lines):
        n = int(lines[i])
        if n >= 2:
            out.append(lines[i + 1:i + 1 + n])
        i += n + 1
    return out


def glow_bundle_defs(tract, electrodes, seed=0):
    """One candidate bundle per sensor: coherent fibers passing near it."""
    rng = np.random.default_rng(seed)
    pts_all = np.asarray(tract.points, dtype=float)
    fibers = [pts_all[ids] for ids in polyline_ids(tract) if len(ids) >= 3]
    if not fibers or not electrodes:
        return []
    all_pts = np.vstack(fibers)
    cell_of_pt = np.concatenate([np.full(len(p), i, dtype=np.int64) for i, p in enumerate(fibers)])
    pt_in_cell = np.concatenate([np.arange(len(p), dtype=np.int64) for p in fibers])

    defs = []
    for name, pos in electrodes.items():
        order = np.argsort(np.linalg.norm(all_pts - np.asarray(pos, dtype=float), axis=1))
        seen, cand = set(), []
        for pi in order:
            ci = int(cell_of_pt[pi])
            if ci in seen:
                continue
            seen.add(ci)
            cand.append((ci, int(pt_in_cell[pi])))
            if len(cand) >= _ba.CANDIDATES:
                break
        tangents = []
        for ci, k in cand:
            p = fibers[ci]
            t = p[min(k + 1, len(p) - 1)] - p[max(k - 1, 0)]
            n = np.linalg.norm(t)
            tangents.append(t / n if n > 1e-12 else np.zeros(3))
        lead = next((t for t in tangents if np.linalg.norm(t) > 0), None)
        if lead is None:
            continue
        paths = []
        for (ci, k), t in zip(cand, tangents):
            c = float(np.dot(t, lead))
            if abs(c) < _ba.DIRECTION_COHERENCE:
                continue
            p = fibers[ci]
            path = p[k:] if c > 0 else p[:k + 1][::-1]
            if len(path) < 3:
                continue
            L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            if L <= 1e-9:
                continue
            paths.append((path, L))
            if len(paths) >= _ba.FIBERS_PER_BUNDLE:
                break
        if len(paths) < 5:
            continue
        lengths = np.array([L for _, L in paths])
        med = float(np.median(lengths))
        trail = 0.20 * med
        defs.append({
            "el": str(name),
            "speed": float(_ba.SPEED_FACTOR * med),
            "trail": float(trail),
            "cycle": float(lengths.max() + trail),
            "lens": [int(len(p)) for p, _ in paths],
            "offs": [float(rng.uniform(0.0, 0.04 * med)) for _ in paths],
            "pts": _b64(np.vstack([p for p, _ in paths]), np.float32),
        })
    return defs


def build_glow_payload(brains, tract, electrodes):
    """Everything the browser needs except the camera (that changes more often)."""
    ids = polyline_ids(tract)
    pts = np.asarray(tract.points, dtype=np.float32)
    colors = np.asarray(tract["direction_rgb"], dtype=np.uint8)
    order = np.concatenate(ids)
    cortex = []
    for mesh in brains:
        tri = mesh if mesh.is_all_triangles else mesh.triangulate()
        faces = np.asarray(tri.faces).reshape(-1, 4)[:, 1:]
        cortex.append({"p": _b64(tri.points, np.float32), "f": _b64(faces, np.uint32)})
    names = list(electrodes.keys())
    return {
        "cortex": cortex,
        "tract": {"p": _b64(pts[order], np.float32), "c": _b64(colors[order], np.uint8),
                  "lens": [int(len(i)) for i in ids]},
        "electrodes": {"names": names,
                       "p": _b64(np.vstack([electrodes[n] for n in names]), np.float32)
                       if names else ""},
        "bundles": glow_bundle_defs(tract, electrodes),
        "params": {"n_bundles": int(_ba.N_BUNDLES), "samples": int(_ba.TRAIL_SAMPLES)},
    }


GLOW_HTML = """<!doctype html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;background:#202833;overflow:hidden;font-family:sans-serif}
#v{width:100%;height:100%;display:block;touch-action:none}
#hud{position:absolute;left:10px;bottom:8px;color:#9fb0c3;font-size:12px;display:flex;gap:10px;align-items:center}
#msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#9fb0c3;font-size:14px}
button{padding:2px 10px;cursor:pointer}
#lbls{position:absolute;inset:0;overflow:hidden;pointer-events:none}
.lbl{position:absolute;transform:translate(-50%,-50%);background:rgba(32,40,51,.9);color:#fff;
font:12px sans-serif;padding:1px 6px;border-radius:6px;white-space:nowrap;will-change:left,top}
</style>
<script type="importmap">{"imports":{"three":"__CDN__/build/three.module.js","three/addons/":"__CDN__/examples/jsm/"}}</script>
</head><body>
<canvas id="v"></canvas><div id="lbls"></div><div id="msg">Loading 3D scene…</div>
<div id="hud"><button id="pp">Pause glow</button>
<span>drag: rotate · wheel: zoom · right-drag: pan</span></div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const P = __PAYLOAD__;
const bin = (b, T) => { if (!b) return new T(0); const s = atob(b), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };

const canvas = document.getElementById('v');
const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x202833);
const scene = new THREE.Scene();
scene.add(new THREE.AmbientLight(0xffffff, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(1, 1.5, 2); scene.add(sun);

const box = new THREE.Box3();
// cortex (translucent, so the fibers inside stay visible)
for (const c of P.cortex) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(bin(c.p, Float32Array), 3));
  g.setIndex(new THREE.BufferAttribute(bin(c.f, Uint32Array), 1));
  g.computeVertexNormals(); g.computeBoundingBox(); box.union(g.boundingBox);
  scene.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({color: 0x9DBBD2, roughness: 0.6,
    transparent: true, opacity: 0.30, depthWrite: false, side: THREE.DoubleSide})));
}
// resting fibers, coloured by direction (red L-R, green A-P, blue S-I)
{
  const pos = bin(P.tract.p, Float32Array), col = bin(P.tract.c, Uint8Array), idx = [];
  let o = 0;
  for (const n of P.tract.lens) { for (let k = 0; k < n - 1; k++) idx.push(o + k, o + k + 1); o += n; }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3, true));
  g.setIndex(idx);
  scene.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({vertexColors: true,
    transparent: true, opacity: 0.18, depthWrite: false})));
}
// sensors: markers pushed slightly outward of the head, with name tags
const labels = [];
if (P.electrodes.names.length) {
  const raw = bin(P.electrodes.p, Float32Array), n = P.electrodes.names.length;
  const ctr = new THREE.Vector3(); for (let i = 0; i < n; i++) ctr.add(new THREE.Vector3(raw[i*3], raw[i*3+1], raw[i*3+2]));
  ctr.divideScalar(n);
  const diag = box.getSize(new THREE.Vector3()).length() || 1, out = new Float32Array(n * 3);
  const host = document.getElementById('lbls');
  for (let i = 0; i < n; i++) {
    const p = new THREE.Vector3(raw[i*3], raw[i*3+1], raw[i*3+2]);
    const dir = p.clone().sub(ctr).normalize();
    const m = p.clone().addScaledVector(dir, 0.03 * diag);
    out[i*3] = m.x; out[i*3+1] = m.y; out[i*3+2] = m.z;
    const el = document.createElement('div'); el.className = 'lbl'; el.textContent = P.electrodes.names[i];
    host.appendChild(el);
    labels.push({el, pos: m.clone().addScaledVector(dir, 0.035 * diag), dir, ctr});
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(out, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({color: 0xFF4D00, size: 7, sizeAttenuation: false})));
}
const _v = new THREE.Vector3();
function placeLabels() {
  const w = window.innerWidth, h = window.innerHeight;
  for (const l of labels) {
    // hide tags on the far side of the head (the desktop view hides occluded ones too)
    const facing = _v.copy(cam.position).sub(l.ctr).dot(l.dir) > 0;
    _v.copy(l.pos).project(cam);
    const ok = facing && _v.z < 1 && Math.abs(_v.x) < 1.1 && Math.abs(_v.y) < 1.1;
    l.el.style.display = ok ? '' : 'none';
    if (ok) { l.el.style.left = ((_v.x + 1) / 2 * w) + 'px'; l.el.style.top = ((1 - _v.y) / 2 * h) + 'px'; }
  }
}

// ---- glow bundles --------------------------------------------------------
const S = P.params.samples, NB = Math.min(P.params.n_bundles, P.bundles.length);
const defs = P.bundles.map(d => {
  const pts = bin(d.pts, Float32Array), fibers = []; let o = 0;
  d.lens.forEach((n, i) => {
    const arc = new Float32Array(n);
    for (let k = 1; k < n; k++) {
      const a = (o + k) * 3, b = (o + k - 1) * 3;
      arc[k] = arc[k - 1] + Math.hypot(pts[a] - pts[b], pts[a + 1] - pts[b + 1], pts[a + 2] - pts[b + 2]);
    }
    fibers.push({o, n, arc, L: arc[n - 1], off: d.offs[i]}); o += n;
  });
  return {el: d.el, speed: d.speed, trail: d.trail, cycle: d.cycle, pts, fibers};
});
const maxFib = Math.max(1, ...defs.map(d => d.fibers.length)), maxPts = NB * maxFib * S;
function glowObjects(size, opacity, additive) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxPts * 3), 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(maxPts * 3), 3));
  g.setDrawRange(0, 0); return g;
}
const dot = (() => { const c = document.createElement('canvas'); c.width = c.height = 32;
  const x = c.getContext('2d'), r = x.createRadialGradient(16, 16, 0, 16, 16, 16);
  r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(1, 'rgba(255,255,255,0)');
  x.fillStyle = r; x.fillRect(0, 0, 32, 32); return new THREE.CanvasTexture(c); })();
const mk = (size, opacity) => new THREE.PointsMaterial({map: dot, size, sizeAttenuation: false,
  vertexColors: true, transparent: true, opacity, depthWrite: false, depthTest: false,
  blending: THREE.AdditiveBlending});
const trailG = glowObjects(), headG = glowObjects();
scene.add(new THREE.Points(trailG, mk(3.5, 0.7)));
scene.add(new THREE.Points(headG, mk(11, 0.35)));
const headG2 = glowObjects(); scene.add(new THREE.Points(headG2, mk(4.5, 1.0)));

let active = [];
function launch(slot, avoid) {
  const free = defs.filter(d => !avoid.has(d.el));
  const pool = free.length ? free : defs;
  return {def: pool[Math.floor(Math.random() * pool.length)], d: 0, slot};
}
function init() {
  active = [];
  for (let b = 0; b < NB; b++) {
    const a = launch(b, new Set(active.map(x => x.def.el)));
    a.d = -a.def.cycle * (b / Math.max(NB, 1)) * 0.6; active.push(a);
  }
}
const CY = [0.49, 0.92, 1.0], WH = [1.0, 0.96, 0.81];
function step(dt) {
  const tp = trailG.attributes.position.array, tc = trailG.attributes.color.array;
  const hp = headG.attributes.position.array, hc = headG.attributes.color.array;
  const h2 = headG2.attributes.position.array, h2c = headG2.attributes.color.array;
  let nt = 0, nh = 0;
  active.forEach((a, bi) => {
    a.d += a.def.speed * dt;
    if (a.d > a.def.cycle) {
      const others = new Set(active.filter((_, j) => j !== bi).map(x => x.def.el)); others.add(a.def.el);
      active[bi] = a = launch(a.slot, others);
    }
    if (a.d < 0) return;
    const df = a.def;
    for (const f of df.fibers) {
      let head = a.d + f.off; if (head <= 0) continue;
      head = Math.min(head, f.L); const tail = Math.max(0, head - df.trail);
      if (f.L - tail < 1e-9) continue;
      let j = 0;
      for (let s = 0; s < S; s++) {
        const dist = tail + (head - tail) * s / (S - 1);
        while (j < f.n - 2 && f.arc[j + 1] < dist) j++;
        const seg = f.arc[j + 1] - f.arc[j], t = seg > 1e-12 ? (dist - f.arc[j]) / seg : 0;
        const p0 = (f.o + j) * 3, p1 = (f.o + j + 1) * 3, br = (s + 1) / S;
        for (let k = 0; k < 3; k++) {
          tp[nt * 3 + k] = df.pts[p0 + k] + (df.pts[p1 + k] - df.pts[p0 + k]) * t;
          tc[nt * 3 + k] = CY[k] * br * br * br * 0.5;
        }
        if (s === S - 1 && head < f.L) for (let k = 0; k < 3; k++) {
          hp[nh * 3 + k] = tp[nt * 3 + k]; hc[nh * 3 + k] = CY[k] * 0.6;
          h2[nh * 3 + k] = tp[nt * 3 + k]; h2c[nh * 3 + k] = WH[k];
          if (k === 2) nh++;
        }
        nt++;
      }
    }
  });
  trailG.setDrawRange(0, nt); headG.setDrawRange(0, nh); headG2.setDrawRange(0, nh);
  for (const g of [trailG, headG, headG2]) { g.attributes.position.needsUpdate = true; g.attributes.color.needsUpdate = true; }
}
init();

// ---- camera --------------------------------------------------------------
if (box.isEmpty()) box.set(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
const radius = box.getSize(new THREE.Vector3()).length() / 2;
const cam = new THREE.PerspectiveCamera(P.camera.angle, 1, radius * 0.01, radius * 50);
cam.up.set(...P.camera.up); cam.position.set(...P.camera.pos);
const controls = new OrbitControls(cam, canvas);
controls.target.set(...P.camera.focal); controls.enableDamping = true; controls.update();
function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false); cam.aspect = w / Math.max(h, 1); cam.updateProjectionMatrix();
}
window.addEventListener('resize', resize); resize();

let playing = true, last = performance.now();
document.getElementById('pp').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause glow' : 'Play glow'; };
document.getElementById('msg').remove();
window.__glow = {frames: 0};
(function loop(now) {
  const dt = Math.min((now - last) / 1000, 0.05); last = now;
  if (playing && defs.length) step(dt);
  controls.update(); renderer.render(scene, cam); placeLabels(); window.__glow.frames++;
  requestAnimationFrame(loop);
})(performance.now());
</script></body></html>
"""


def glow_page_html(payload, camera):
    data = json.dumps({**payload, "camera": camera}, separators=(",", ":")).replace("</", "<\\/")
    return GLOW_HTML.replace("__CDN__", THREE_CDN).replace("__PAYLOAD__", data)


def show_html(html_text, height):
    """st.iframe replaces the deprecated st.components.v1.html."""
    if hasattr(st, "iframe"):
        st.iframe(html_text, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html_text, height=height)


class _NullTimer:
    """Stand-in for the QTimer the animation mixin expects (no event loop here)."""
    timeout = _NullSignal()

    def start(self, *a, **k):
        pass

    def stop(self):
        pass

    def setInterval(self, *a, **k):
        pass

    def isActive(self):
        return False


class InfantBrainViewer(BundleAnimationMixin):
    """Builds one pv.Plotter scene from the current widget state."""

    def __init__(self, available_ages, parcellation):
        self.available_ages = available_ages
        self.parcellation = parcellation
        self.plotter = pv.Plotter(off_screen=True, window_size=list(VIEW_SIZE))
        self.plotter.set_background(PLOT_BG)
        self.anim_timer = _NullTimer()
        self.anim_pulses = []
        self.glow_html = None
        self._glow_tract = None
        self.status_text = ""
        self._parc_note = ""

    def close(self):
        try:
            self.plotter.close()
        except Exception:
            pass

    # ---- helpers carried over from the desktop version
    def _nearest_age(self, requested_age):
        return min(self.available_ages, key=lambda a: abs(a - requested_age))

    def _configure_lighting(self):
        try:
            self.plotter.remove_all_lights()
        except (AttributeError, TypeError):
            pass
        self.plotter.add_light(pv.Light(
            position=(1.0, 1.5, 2.0), focal_point=(0.0, 0.0, 0.0),
            color="white", intensity=0.75,
        ))
        self.plotter.add_light(pv.Light(
            position=(-1.5, 0.5, 0.8), focal_point=(0.0, 0.0, 0.0),
            color=(0.78, 0.84, 1.0), intensity=0.30,
        ))

    def _add_parcellation(self, age, hemi, surface_type, mode):
        fill, edges, note, err = parcellation_overlay(age, hemi, surface_type, mode)
        if fill is not None:
            self.plotter.add_mesh(
                fill, scalars="aal_rgb", rgb=True, opacity=0.45,
                lighting=False, show_scalar_bar=False,
                reset_camera=False, name=f"aal_fill_{hemi}",
            )
        if edges is not None:
            self.plotter.add_mesh(
                edges, color="#111111", line_width=1.5, lighting=False,
                reset_camera=False, name=f"aal_edges_{hemi}",
            )
            self._parc_note = note
        elif err:
            print(f"Parcellation not drawn: {err}")

    def _highlight_selected_roi(self, mesh, labels, label):
        """Bright outline around the selected ROI (drawn over LORETA too)."""
        try:
            tri = mesh if mesh.is_all_triangles else mesh.triangulate()
            faces = np.asarray(tri.faces).reshape(-1, 4)[:, 1:]
            edges = np.concatenate((
                faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]
            ), axis=0)
            edges = np.sort(edges, axis=1)
            is_roi = labels[edges] == int(label)
            border = np.logical_xor(is_roi[:, 0], is_roi[:, 1])
            edges = np.unique(edges[border], axis=0)
            if not len(edges):
                return

            points = self.parcellation._offset_points(mesh, 0.0035)
            used, inverse = np.unique(edges.ravel(), return_inverse=True)
            segments = inverse.reshape(-1, 2)
            lines = np.column_stack((np.full(len(segments), 2), segments)).ravel()
            boundary = pv.PolyData(points[used], lines=lines)
            self.plotter.add_mesh(
                boundary, color="#00E5FF", line_width=4.0,
                render_lines_as_tubes=True, lighting=False,
                reset_camera=False, name="selected_roi_boundary",
            )
        except Exception as exc:
            print(f"ROI highlight failed: {type(exc).__name__}: {exc}")

    def _animation_electrodes(self):
        """Electrode positions in the brain-fitted frame used by the tracts."""
        age = self._nearest_age(S["age_slider"])
        name = pick_scalp_template(S["age_slider"])
        bounds = reference_bounds(age)
        if name is None or bounds is None:
            return {}
        scalp, electrodes, _, _ = load_template(name)
        return fit_template_to_brain(scalp, electrodes, pv.Box(bounds=bounds))[1]

    def _build_glow_html(self, hemispheres, surface_type, age):
        """Export the scene as data for the in-browser WebGL glow viewer."""
        sig = repr((age, tuple(hemispheres), surface_type, S.get("tract_sel")))
        cached = S.get("_glow_cache")
        if cached and cached[0] == sig:
            payload = cached[1]
        else:
            t0 = time.time()
            brains = [m for m in (get_display_mesh(age, h, surface_type, GLOW_REDUCTION)
                                  for h in hemispheres) if m is not None]
            payload = build_glow_payload(brains, self._glow_tract, self._animation_electrodes())
            S["_glow_cache"] = (sig, payload)
            print(f"[glow] scene exported in {time.time() - t0:.1f}s, "
                  f"{len(payload['bundles'])} sensor bundles", flush=True)
        cp = self.plotter.camera_position
        camera = {
            "pos": [float(v) for v in cp[0]], "focal": [float(v) for v in cp[1]],
            "up": [float(v) for v in cp[2]],
            "angle": float(self.plotter.camera.view_angle),
        }
        return glow_page_html(payload, camera)

    def _fit_effconn_nodes(self, age):
        raw = S.get("effconn_raw")
        if raw is None:
            return None
        template_name = pick_scalp_template(age)
        if template_name is None:
            raise ValueError("No scalp template available.")
        scalp, electrode_positions, _, _ = load_template(template_name)
        bounds = reference_bounds(age)
        if bounds is None:
            raise ValueError("No brain surface available.")
        _, electrodes_fit = fit_template_to_brain(
            scalp, electrode_positions, pv.Box(bounds=bounds)
        )
        nodes = []
        for ch in raw.ch_names:
            if ch not in electrodes_fit:
                raise ValueError(f"Channel {ch!r} missing from electrode fit.")
            nodes.append(electrodes_fit[ch])
        return np.array(nodes)

    def _render_effconn(self, age):
        """Thin directed arrows source -> target (dark outline + bright top pass)."""
        matrix = S.get("effconn_matrix")
        method = S.get("effconn_method")
        if matrix is None or S.get("effconn_raw") is None:
            return
        try:
            nodes = self._fit_effconn_nodes(age)
        except Exception as exc:
            print(f"Eff.Connectivity node fit failed: {exc}")
            return
        if nodes is None or len(nodes) == 0:
            return

        n_nodes = min(len(nodes), matrix.shape[0])
        threshold = 1.0 if method == "granger" else 0.0

        points, vectors, lengths = [], [], []
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i == j:
                    continue
                strength = float(matrix[i, j])
                if strength <= threshold:
                    continue
                vec = nodes[j] - nodes[i]
                dist = float(np.linalg.norm(vec))
                if dist < 1e-9:
                    continue
                points.append(nodes[i])
                vectors.append(vec / dist)
                lengths.append(dist)
        if not points:
            return

        poly = pv.PolyData(np.array(points))
        poly["vectors"] = np.array(vectors)
        poly["length"] = np.array(lengths)

        outline_geom = pv.Arrow(tip_length=0.22, tip_radius=0.045, shaft_radius=0.016)
        outline_arrows = poly.glyph(
            orient="vectors", scale="length", factor=1.0, geom=outline_geom
        )
        self.plotter.add_mesh(
            outline_arrows, color="#0A0A14", lighting=False, opacity=1.0,
            reset_camera=False, name="effconn_arrows_outline",
        )
        front_geom = pv.Arrow(tip_length=0.22, tip_radius=0.032, shaft_radius=0.010)
        front_arrows = poly.glyph(
            orient="vectors", scale="length", factor=1.0, geom=front_geom
        )
        self.plotter.add_mesh(
            front_arrows, color="#FFEB3B", lighting=False, opacity=1.0,
            reset_camera=False, name="effconn_arrows",
        )

    # ---- scene
    def update_view(self, view_request=None):
        requested_age = S["age_slider"]
        age = self._nearest_age(requested_age)

        surface_label = S["surface_combo"]
        surface_type = SURFACE_TYPES[surface_label]
        hemisphere_choice = S["hemisphere_combo"]
        hemispheres = (
            ["left", "right"] if hemisphere_choice == "Both"
            else [hemisphere_choice.lower()]
        )
        rendering = S["render_combo"]
        show_axes = S["axes_cb"]
        show_electrodes = S["electrodes_cb"]
        show_tracts = S["tracts_cb"]
        show_animate = S["animate_cb"]
        show_connectome = S["connectome_cb"]
        show_effconn = S["effconn_cb"]
        parc_mode = PARC_MODES.index(S["parc_radio"])
        tracts_ready = bool(S.get("_tracts_ready"))
        loreta_data = S.get("loreta_data")
        connectome_data = S.get("connectome_data")
        effconn_matrix = S.get("effconn_matrix")
        effconn_active = show_effconn and effconn_matrix is not None
        # Parcellation labels are per-vertex of the full mesh, so it needs it.
        reduction = 0.0 if parc_mode else DETAIL_LEVELS[S["detail_combo"]]
        sel = parse_roi(S.get("roi_sel"))

        self._parc_note = ""
        self._configure_lighting()

        with np.errstate(divide="ignore", invalid="ignore"):
            if effconn_active:
                loreta_opacity = 0.30
            elif show_tracts:
                loreta_opacity = 0.40
            else:
                loreta_opacity = 0.80

            if effconn_active:
                brain_opacity = 0.88
            elif show_tracts or loreta_data is not None:
                brain_opacity = 0.30
            else:
                brain_opacity = 1.0

            for hemi in hemispheres:
                mesh = get_display_mesh(age, hemi, surface_type, reduction)
                if mesh is None:
                    continue

                if loreta_data is not None and not effconn_active:
                    tree = loreta_data["tree"]
                    power = loreta_data["power"]
                    max_power = loreta_data["max_power"]

                    distances, indices = tree.query(mesh.points)
                    if max_power > 0:
                        power_vals = power[indices] / max_power
                    else:
                        power_vals = np.zeros_like(power[indices])

                    surf = mesh.copy(deep=False)       # never touch the cached mesh
                    surf["loreta_power"] = np.nan_to_num(
                        power_vals, nan=0.0, posinf=0.0, neginf=0.0
                    )
                    self.plotter.add_mesh(
                        surf,
                        scalars="loreta_power",
                        cmap="hot",
                        show_scalar_bar=True,
                        scalar_bar_args={
                            "title": "LORETA Power",
                            "color": "white",
                            "title_font_size": 16,
                            "label_font_size": 14,
                            "n_labels": 5,
                            "position_x": 0.02,
                            "position_y": 0.05,
                        },
                        opacity=loreta_opacity,
                        smooth_shading=True,
                        lighting=True,
                        ambient=0.2,
                        diffuse=0.8,
                        specular=0.2,
                        reset_camera=False,
                        name=f"loreta_{hemi}",
                    )
                else:
                    if rendering == "Wireframe":
                        wire = get_wireframe_mesh(age, hemi, surface_type)
                        self.plotter.add_mesh(
                            wire, style="wireframe", color="black",
                            line_width=1.0, lighting=False, reset_camera=False,
                        )
                    elif rendering == "Flat":
                        self.plotter.add_mesh(
                            mesh, color="#9DBBD2", smooth_shading=False,
                            opacity=brain_opacity,
                            lighting=True, ambient=0.22, diffuse=0.78,
                            specular=0.12, specular_power=18, reset_camera=False,
                        )
                    else:
                        self.plotter.add_mesh(
                            mesh, color="#9DBBD2", smooth_shading=True,
                            opacity=brain_opacity,
                            lighting=True, ambient=0.20, diffuse=0.78,
                            specular=0.24, specular_power=28, reset_camera=False,
                        )

                ish_map = S.get("ish_gene_map")
                if ish_map:
                    try:
                        full_mesh = get_mesh(age, hemi, surface_type)
                        gene_labels = self.parcellation.get_labels(
                            age, hemi, full_mesh.n_points)
                        if gene_labels is not None:
                            gene_values = np.full(full_mesh.n_points, np.nan, dtype=float)
                            for (m_hemi, roi_label), expr in ish_map.items():
                                if m_hemi == hemi:
                                    gene_values[gene_labels == int(roi_label)] = expr
                            if np.isfinite(gene_values).any():
                                gene_mesh = full_mesh.copy()     # never touch the cache
                                gene_mesh["allen_ish_expression"] = gene_values
                                lo = float(np.nanmin(gene_values))
                                hi = float(np.nanmax(gene_values))
                                self.plotter.add_mesh(
                                    gene_mesh, scalars="allen_ish_expression",
                                    cmap="plasma", clim=[lo, hi if hi > lo else lo + 1e-6],
                                    nan_opacity=0.0, opacity=0.92,
                                    show_scalar_bar=True,
                                    scalar_bar_args={
                                        "title": f"Allen ISH · {S.get('ish_gene_symbol')}",
                                        "color": "white", "title_font_size": 14,
                                        "label_font_size": 12, "n_labels": 4,
                                    },
                                    smooth_shading=True, lighting=False,
                                    reset_camera=False, name=f"allen_ish_{hemi}",
                                )
                    except Exception as exc:
                        print(f"ISH overlay failed: {type(exc).__name__}: {exc}")

                if parc_mode:
                    self._add_parcellation(age, hemi, surface_type, parc_mode)
                    if sel[0] == hemi:
                        labels = self.parcellation.get_labels(age, hemi, mesh.n_points)
                        if labels is not None:
                            self._highlight_selected_roi(mesh, labels, sel[1])

            if show_tracts and tracts_ready:
                try:
                    tract_display = get_tract_display(age, S.get("tract_sel", ALL_TRACTS))
                    self.plotter.add_mesh(
                        tract_display,
                        scalars="direction_rgb",
                        rgb=True,
                        show_scalar_bar=False,
                        line_width=2.5,
                        # Resting fibers are dimmed while the glow is on.
                        opacity=0.18 if show_animate else 0.9,
                        render_lines_as_tubes=False,
                        lighting=False,
                        reset_camera=False,
                        name="tracts",
                    )
                    if show_animate:
                        self._glow_tract = tract_display    # drawn live in the browser
                except Exception as exc:
                    print(f"Tract rendering failed: {exc}")

            summary = (
                f"Requested: {requested_age} mo  |  Displaying: {age} mo  |  "
                f"Hemisphere: {hemisphere_choice}  |  Surface: {surface_label}  |  "
                f"Render: {rendering}"
            )
            extras = []
            if show_electrodes:
                extras.append("scalp+electrodes")
            if S.get("ish_gene_map"):
                extras.append(f"Allen ISH {S.get('ish_gene_symbol')} "
                              f"({len(S['ish_gene_map'])} ROIs)")
            if show_tracts and tracts_ready:
                extras.append(f"tracts: {tract_label(S.get('tract_sel', ALL_TRACTS))}")
            if show_animate and show_tracts:
                extras.append("animation")
            if loreta_data is not None:
                extras.append("LORETA")
            if show_connectome and connectome_data is not None:
                extras.append("connectome")
            if effconn_active:
                extras.append(f"eff.conn({S.get('effconn_method')})")
            if self._parc_note:
                extras.append(self._parc_note)
            if show_axes:
                extras.append("axes")
            if extras:
                summary += "  |  Active: " + ", ".join(extras)
            self.status_text = summary

            if show_connectome and connectome_data is not None:
                try:
                    ch_corr = connectome_data["ch_corr"]
                    nodes_3d = connectome_data["nodes"]

                    snap_pts, snap_tree = get_snap_tree(age, surface_type, reduction)
                    if snap_tree is not None:
                        _, idx = snap_tree.query(nodes_3d)
                        nodes_3d = snap_pts[idx]

                    n_ch = len(ch_corr)
                    connections = []
                    for i in range(n_ch):
                        for j in range(i + 1, n_ch):
                            connections.append((i, j, ch_corr[i, j]))
                    connections.sort(key=lambda x: x[2], reverse=True)
                    connections = connections[:50]

                    lines = []
                    for i, j, strength in connections:
                        pt1, pt2 = nodes_3d[i], nodes_3d[j]
                        if np.linalg.norm(pt1 - pt2) > 1e-4:
                            lines.append(pv.Line(pt1, pt2, resolution=10))
                    if lines:
                        self.plotter.add_mesh(
                            pv.merge(lines),
                            color="#FFD700", line_width=4.0,
                            render_lines_as_tubes=False, opacity=0.9,
                            lighting=False, reset_camera=False, name="connectome",
                        )
                except Exception as exc:
                    print(f"Connectome rendering failed: {exc}")

            if effconn_active:
                try:
                    self._render_effconn(age)
                except Exception as exc:
                    print(f"Eff.Connectivity rendering failed: {exc}")

            if show_electrodes:
                overlay_template = pick_scalp_template(requested_age)
                bounds = reference_bounds(age)
                if overlay_template is not None and bounds is not None:
                    scalp_template, electrode_template, _, _ = load_template(overlay_template)
                    scalp_fit, electrodes_fit = fit_template_to_brain(
                        scalp_template, electrode_template, pv.Box(bounds=bounds)
                    )
                    self.plotter.add_mesh(
                        scalp_fit, color="#E8C9A8", opacity=0.3,
                        smooth_shading=True, lighting=True, reset_camera=False,
                    )
                    if electrodes_fit:
                        names = list(electrodes_fit.keys())
                        pts = np.vstack([electrodes_fit[n] for n in names])

                        center = np.asarray(scalp_fit.center, dtype=float)
                        radial = pts - center
                        rn = np.linalg.norm(radial, axis=1, keepdims=True)
                        rn[rn < 1e-12] = 1.0
                        sscale = float(np.linalg.norm(
                            np.asarray(scalp_fit.bounds)[[1, 3, 5]]
                            - np.asarray(scalp_fit.bounds)[[0, 2, 4]]
                        ))
                        pts = pts + 0.025 * sscale * radial / rn

                        marker_radius = max(sscale * 0.022, 0.004)
                        label_pts = pts + (radial / rn) * marker_radius * 2.4
                        spheres = [
                            pv.Sphere(
                                radius=marker_radius,
                                center=tuple(float(v) for v in point),
                                theta_resolution=16, phi_resolution=16,
                            )
                            for point in pts
                        ]
                        markers = spheres[0]
                        for sphere in spheres[1:]:
                            markers = markers.merge(sphere, merge_points=False)

                        self.plotter.add_mesh(
                            markers, color="#FF4D00",
                            ambient=1.0, diffuse=0.0, specular=0.0,
                            lighting=False, reset_camera=False,
                            name="electrode_markers",
                        )
                        try:
                            labels3d = text_labels_3d(
                                label_pts, radial / rn, names, marker_radius * 1.6
                            )
                            if labels3d is not None:
                                self.plotter.add_mesh(
                                    labels3d, color="#FFFFFF", lighting=False,
                                    reset_camera=False, name="electrode_labels",
                                )
                        except Exception as exc:
                            print(f"Electrode labels failed: {exc}")

            if show_axes:
                self.plotter.show_bounds(
                    grid="front", location="outer", all_edges=True,
                    xtitle="X", ytitle="Y", ztitle="Z",
                    fmt="%.3f", color="gray", font_size=10,
                )

            if view_request:
                if view_request == "axial":
                    self.plotter.view_xy()
                elif view_request == "coronal":
                    self.plotter.view_vector((0, 1, 0), viewup=(0, 0, 1))
                elif view_request == "sagittal":
                    self.plotter.view_yz()
                cp = self.plotter.camera_position
                S["saved_camera"] = [tuple(float(v) for v in cp[i]) for i in range(3)]
            elif S.get("saved_camera") is not None:
                try:
                    self.plotter.camera_position = S["saved_camera"]
                except Exception:
                    self.plotter.reset_camera()
            else:
                self.plotter.reset_camera()

            self.glow_html = None
            if show_animate and show_tracts and tracts_ready and self._glow_tract is not None:
                try:
                    self.glow_html = self._build_glow_html(hemispheres, surface_type, age)
                except Exception as exc:
                    traceback.print_exc()
                    print(f"Glow scene failed: {exc}")


# ------------------------------------------------------------- EEG trace panel
@st.fragment
def eeg_trace_panel():
    """EEG time series with a time window that can be applied to Static LORETA.

    This is a fragment: moving the slider only reruns this panel, not the
    (expensive) 3D scene.
    """
    raw = S.get("eeg_raw")
    if raw is None:
        return
    import matplotlib.pyplot as plt

    st.markdown(f"**{S.get('eeg_title', 'EEG time series')}**")
    t_max = float(raw.times[-1])
    t_start, t_end = st.slider(
        "Time window (s)", 0.0, t_max, (0.0, min(t_max, 10.0)),
        step=max(t_max / 1000.0, 0.01), key=f"eeg_window_{int(t_max * 100)}",
    )

    data = raw.get_data()
    times = raw.times
    stride = max(1, data.shape[1] // 3000)
    data, times = data[:, ::stride], times[::stride]
    sc = 3.0 * max(float(np.median(data.std(axis=1))), 1e-12)

    fig, ax = plt.subplots(figsize=(5, 6.2), facecolor=PLOT_BG)
    ax.set_facecolor(PLOT_BG)
    for i in range(data.shape[0]):
        ax.plot(times, (data[i] - data[i].mean()) / sc + i, lw=0.6, color="#DDDDDD")
    applied = S.get("applied_window")
    if applied:
        ax.axvspan(applied[0], applied[1], color="#43A047", alpha=0.25, lw=0)
    ax.axvspan(t_start, t_end, color="#FFB300", alpha=0.25, lw=0)
    ax.set_yticks(range(len(raw.ch_names)))
    ax.set_yticklabels(raw.ch_names, color="#DDDDDD", fontsize=7)
    ax.set_ylim(len(raw.ch_names) - 0.2, -1.0)
    ax.set_xlim(0, t_max)
    ax.set_xlabel("Time (s)", color="#DDDDDD")
    ax.tick_params(axis="x", colors="#DDDDDD")
    for spine in ax.spines.values():
        spine.set_color("#526273")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    b1, b2 = st.columns(2)
    if b1.button("Refine LORETA on selection", key="eeg_refine", width="stretch"):
        if refine_loreta(t_start, t_end):
            st.rerun()
    if b2.button("Reset to full recording", key="eeg_reset", width="stretch"):
        if reset_loreta():
            st.rerun()


@st.dialog("About")
def show_about():
    st.write("Software made by Alessandro Crimi, AGH University of Krakow, Poland.")
    st.write("License Apache v.2")


# =============================================================================
#  App
# =============================================================================
_init_rendering()

for _kind, _text in S.pop("_flash", []):
    getattr(st, _kind)(_text)

try:
    atlas, available_ages = get_atlas()
    parcellation = get_parcellation()
except Exception as exc:
    traceback.print_exc()
    st.error(f"{type(exc).__name__}: {exc}")
    st.stop()


def nearest_age(requested):
    return min(available_ages, key=lambda a: abs(a - requested))


initial_age = min(available_ages, key=lambda a: abs(a - 12))
for _k, _v in {
    "age_slider": initial_age, "hemisphere_combo": "Both",
    "surface_combo": next(iter(SURFACE_TYPES)), "render_combo": "Smooth",
    "detail_combo": DEFAULT_DETAIL,
    "axes_cb": False, "electrodes_cb": True, "tracts_cb": False,
    "animate_cb": False, "connectome_cb": False,
    "parc_radio": PARC_MODES[0],
    "effconn_combo": "Granger causality", "effconn_cb": False,
    "roi_sel": NO_ROI,
}.items():
    S.setdefault(_k, _v)

# ---- pre-pass: state that decides which widgets are enabled -------------------
if S.pop("_uncheck_effconn", False):
    S["effconn_cb"] = False

_ish_gene = S.pop("_ish_request", None)
if _ish_gene == "":                              # "Clear"
    S["ish_gene_map"], S["ish_gene_symbol"] = None, None
elif _ish_gene:
    # Like the desktop viewer, a new query replaces other overlays.
    S["ish_gene_map"], S["ish_gene_symbol"] = None, None
    S["loreta_data"] = S["connectome_data"] = None
    S["effconn_matrix"] = S["effconn_nodes"] = None
    S["effconn_cb"] = S["connectome_cb"] = S["tracts_cb"] = S["animate_cb"] = False
    try:
        with st.spinner(f"Querying Allen Human Brain Atlas ISH for {_ish_gene} ..."):
            _records = query_allen_human_ish(_ish_gene)
            if not _records:
                st.warning(f"No Human Brain Atlas ISH experiment found for “{_ish_gene}”.")
            else:
                _proj = project_ish_regions_to_infant_aal(
                    _records, nearest_age(S["age_slider"]), parcellation)
                if not _proj:
                    st.warning(
                        f"Allen returned {len(_records)} ISH region records for "
                        f"{_ish_gene}, but none matched Infant AAL with sufficient confidence.")
                else:
                    S["ish_gene_map"], S["ish_gene_symbol"] = _proj, _ish_gene.upper()
                    st.success(f"Allen Human ISH · {_ish_gene.upper()} · mapped to "
                               f"{len(_proj)} Infant AAL ROI(s)")
    except Exception as exc:
        traceback.print_exc()
        st.error(f"Could not retrieve or map Allen ISH data: {type(exc).__name__}: {exc}")
if not parcellation.available:
    S["parc_radio"] = PARC_MODES[0]

if S["tracts_cb"]:
    if not S.get("_tract_fail"):
        try:
            load_tracts()                       # cached; downloads/reads on first use only
            S["_tracts_ready"] = True
        except Exception as exc:
            traceback.print_exc()
            S["_tract_fail"] = True
            S["_tracts_ready"] = False
            st.error(
                "Tractography setup failed: could not download or prepare the "
                f"NABA-800FC tractography atlas.\n\n{type(exc).__name__}: {exc}\n\n"
                "Check your internet connection and enable Show tractography again."
            )
else:
    S["_tract_fail"] = False
    S["_tracts_ready"] = False
tracts_ready = bool(S.get("_tracts_ready")) and S["tracts_cb"]
if not tracts_ready:
    S["animate_cb"] = False
else:
    with st.sidebar:
        st.subheader("Tracts")
        _opts = tract_options(load_tracts()["groups"])
        _labels = dict(_opts)
        if S.get("tract_sel") not in _labels:
            S["tract_sel"] = ALL_TRACTS
        st.radio("Anatomical tract:", [c for c, _ in _opts], key="tract_sel",
                 format_func=_labels.get, label_visibility="collapsed")
if S.get("loreta_data") is None:
    S["connectome_cb"] = False

if S["effconn_cb"]:
    try:
        _age = nearest_age(S["age_slider"])
        first_enable = not S.get("_effconn_prev")
        if S.get("effconn_raw") is None:
            _tn = pick_scalp_template(_age)
            if _tn is None:
                raise ValueError("No overlay template available.")
            S["effconn_key"] = (_age, _tn)
            with st.spinner("Loading EDF for effective connectivity ..."):
                S["effconn_raw"] = prep_effconn_raw(*S["effconn_key"])
            S["effconn_matrix"] = None
            S["effconn_method"] = None
            first_enable = True
        if first_enable:
            show_eeg_panel(S["effconn_raw"], DEFAULT_EDF_FILE)
        _method = "granger" if S["effconn_combo"] == "Granger causality" else "transfer_entropy"
        if S.get("effconn_matrix") is None or S.get("effconn_method") != _method:
            with st.spinner(f"Computing {_method} ..."):
                S["effconn_matrix"] = compute_effconn(*S["effconn_key"], _method)
                S["effconn_method"] = _method
    except Exception as exc:
        traceback.print_exc()
        flash("error", f"Eff.Connectivity Error: {type(exc).__name__}: {exc}")
        S["_uncheck_effconn"] = True
        S["_effconn_prev"] = False
        st.rerun()
S["_effconn_prev"] = S["effconn_cb"]
S.pop("_shot_png", None)

st.info(
    "**This is the limited demo version of the infant-brain-viewer.** "
    "To use all functionalities, install the whole tool locally: "
    "[github.com/alecrimi/infantconnect](https://github.com/alecrimi/infantconnect)\n\n"
    "Paper: A. Crimi, P. Gryboś, "
    "[*InfantConnect: integrating developmental brain atlases and "
    "electrophysiological network analysis*](https://arxiv.org/abs/2611.26911), "
    "arXiv:2611.26911, 2026."
)

# ---- controls ---------------------------------------------------------------
age_min, age_max = min(available_ages), max(max(available_ages), DISPLAY_MAX_AGE_MONTHS)
c_age, c_age_lbl = st.columns([9, 1])
with c_age:
    st.slider("Age (months):", age_min, age_max, step=1, key="age_slider")
with c_age_lbl:
    st.markdown(
        f"<div style='text-align:right;font-weight:bold;color:#FFD700;"
        f"padding-top:2.1rem;white-space:nowrap'>{S['age_slider']} months</div>",
        unsafe_allow_html=True,
    )

r1 = st.columns(4)
r1[0].selectbox("Hemisphere:", ["Both", "Left", "Right"], key="hemisphere_combo")
r1[1].selectbox("Surface:", list(SURFACE_TYPES.keys()), key="surface_combo")
r1[2].selectbox("Rendering:", ["Smooth", "Flat", "Wireframe"], key="render_combo")
r1[3].selectbox(
    "Browser mesh detail:", list(DETAIL_LEVELS), key="detail_combo",
    help="stpyvista sends the whole scene to the browser on every change. Lighter "
         "surfaces make that much faster. Parcellation always uses full detail.",
)

r2 = st.columns([1, 1.3, 1.2, 1, 1, 1.2, 1.2])
r2[0].checkbox("Show 3D axes", key="axes_cb")
r2[1].checkbox("Show scalp + electrodes", key="electrodes_cb")
r2[2].checkbox("Show tractography", key="tracts_cb")
r2[3].checkbox(
    "Animate glow", key="animate_cb", disabled=not tracts_ready,
    help="Bundles of fibers glow from random EEG sensors, drawn live in the browser "
         "(rotatable). Shows cortex, tracts and sensors only.",
)
loreta_clicked = r2[4].button("Static LORETA", key="loreta_btn", width="stretch")
r2[5].checkbox("Show Connectome", key="connectome_cb",
               disabled=S.get("loreta_data") is None)
r2[6].button(
    "Dynamic LORETA", key="dyn_loreta_btn", width="stretch", disabled=True,
    help="Reconstruct time-varying sLORETA source estimates from an EDF and save "
         "them to HDF5 (no visualization)",
)

q = st.columns([1, 1, 4])
q[0].button(
    "Check EDF quality…", key="edf_quality_btn", width="stretch", disabled=True,
    help="Load an EDF recording and check its integrity and signal quality",
)
q[1].button(
    "Preprocess EDF…", key="edf_preprocess_btn", width="stretch", disabled=True,
    help="Filter, resample and re-reference an EDF recording and save a new EDF",
)

st.radio(
    "Parcellation:", PARC_MODES, key="parc_radio", horizontal=True,
    disabled=not parcellation.available,
    help=None if parcellation.available
    else "Run prepare_infant_aal.py first (no parcellation/ folder found)",
)

with st.form("ish_form", border=False):
    g = st.columns([1.2, 2, 1.2, 1, 3])
    g[0].markdown("**Allen ISH gene:**")
    _gene_text = g[1].text_input(
        "Gene", key="ish_gene_input", label_visibility="collapsed",
        placeholder="e.g. RELN, GAD1, SLC17A7",
        help="Search the Allen Human Brain Atlas ISH experiments by gene symbol or name",
    )
    _ish_go = g[2].form_submit_button("ISH Gene map", width="stretch")
    _ish_clear = g[3].form_submit_button(
        "Clear", width="stretch", disabled=not S.get("ish_gene_map"))
if _ish_go and _gene_text.strip():
    S["_ish_request"] = _gene_text.strip()
    st.rerun()
elif _ish_go:
    st.info("Enter a gene symbol or name.")
elif _ish_clear:
    S["_ish_request"] = ""
    st.rerun()

e = st.columns([1.4, 1, 1, 2.4, 1])
e[0].selectbox("Eff.Connectivity:", ["Granger causality", "Transfer entropy"],
               key="effconn_combo")
e[1].checkbox("Compute & show", key="effconn_cb")
e[2].button(
    "Change file…", key="effconn_change_btn", width="stretch", disabled=True,
    help="Effective connectivity uses ID01_epoch1.edf",
)
if S["effconn_cb"] and S.get("effconn_matrix") is not None:
    e[3].markdown(
        f"<span style='color:#AAAAAA'>{S['effconn_combo']} on "
        f"{DEFAULT_EDF_FILE.name}</span>",
        unsafe_allow_html=True,
    )
if e[4].button("About", key="about_btn", help="Show software information",
               width="stretch"):
    show_about()

# ---- Static LORETA (fixed EDF) -----------------------------------------------
if loreta_clicked:
    _age = nearest_age(S["age_slider"])
    _tn = pick_scalp_template(_age)
    _ctx = None
    try:
        if _tn is None:
            raise ValueError("No overlay template available.")
        with st.status("Running LORETA ...", expanded=True) as _status:
            _ctx = compute_loreta(_age, _tn) #_ctx = compute_loreta(_age, _tn, _log=_status.write)
            _status.update(label="LORETA complete", state="complete", expanded=False)
    except Exception as exc:
        traceback.print_exc()
        st.error(f"LORETA Error: {type(exc).__name__}: {exc}")
    if _ctx is not None:
        S["loreta_ctx"] = _ctx
        S["loreta_data"] = _ctx["loreta"]
        S["connectome_data"] = _ctx["connectome"]
        S["applied_window"] = None
        show_eeg_panel(_ctx["raw"], _ctx["file"])
        st.rerun()                              # refresh widget enablement + scene

# ---- layout: [EEG | 3D view], view buttons, ROI panel, status bar -----------
if S.get("eeg_raw") is not None:
    col_eeg, col_view = st.columns([35, 65])
    with col_eeg:
        eeg_trace_panel()
else:
    col_view = st.container()

vb = st.columns([1, 1, 1, 4, 1.5])
view_request = None
if vb[0].button("Axial view", key="axial_btn", width="stretch"):
    view_request = "axial"
if vb[1].button("Coronal view", key="coronal_btn", width="stretch"):
    view_request = "coronal"
if vb[2].button("Sagittal view", key="sagittal_btn", width="stretch"):
    view_request = "sagittal"
shot_clicked = vb[4].button("Save as screenshot", key="shot_btn", width="stretch")
shot_slot = vb[3].empty()

# ROI information panel (desktop version: click on the cortex; here: choose it)
parc_mode = PARC_MODES.index(S["parc_radio"])
roi_choices, roi_names = [NO_ROI], {}
if parc_mode and parcellation.available:
    _hemis = (["left", "right"] if S["hemisphere_combo"] == "Both"
              else [S["hemisphere_combo"].lower()])
    for _h in _hemis:
        for _lab, _acr, _full in roi_options(
                nearest_age(S["age_slider"]), _h, SURFACE_TYPES[S["surface_combo"]]):
            roi_choices.append(f"{_h}:{_lab}")
            roi_names[f"{_h}:{_lab}"] = (_acr, _full)
if S.get("roi_sel") not in roi_choices or not parc_mode:
    S["roi_sel"] = NO_ROI

if parc_mode and S["roi_sel"]:
    roi_text = roi_message(parcellation, parse_roi(S["roi_sel"])) or ""
elif parc_mode:
    roi_text = ("Select a cortical region to display its acronym, anatomical name "
                "and hemisphere.")
else:
    roi_text = ("Select Infant AAL boundaries or filled mode, then choose a "
                "cortical region.")
st.markdown(
    "<div style='background:#303B49;border:1px solid #526273;border-radius:7px;"
    "padding:9px 16px;min-height:94px'>"
    "<div style='color:#9FB3C8;font-size:10pt;font-weight:bold'>"
    "INFANT AAL · REGION INFORMATION</div>"
    f"<div style='color:#F2F2F2;font-size:15pt;font-weight:600;padding:1px 0'>"
    f"{html.escape(roi_text)}</div></div>",
    unsafe_allow_html=True,
)


def _fmt_roi(v):
    if v == NO_ROI:
        return "— none —"
    if v not in roi_names:
        return v                                # already formatted
    acr, full = roi_names[v]
    return f"{'L' if v.startswith('left') else 'R'} · {acr} — {full}"


st.selectbox(
    "Cortical region:", roi_choices, key="roi_sel", format_func=_fmt_roi,
    disabled=not parc_mode,
    help="Stands in for clicking on the cortex: stpyvista exports a static scene, "
         "so clicks cannot be sent back to Python.",
)
status_slot = st.empty()

# ---- build scene, export, show ---------------------------------------------
viewer = InfantBrainViewer(available_ages, parcellation)
try:
    with col_view:
        try:
            with st.spinner("Building 3D scene ..."):
                viewer.update_view(view_request)
                if shot_clicked:
                    from PIL import Image
                    buf = io.BytesIO()
                    Image.fromarray(viewer.plotter.screenshot(return_img=True)).save(
                        buf, format="PNG")
                    S["_shot_png"] = buf.getvalue()
                if viewer.glow_html:
                    show_html(viewer.glow_html, GLOW_HEIGHT)
                    st.caption(
                        "Live glow view: drag to rotate, scroll to zoom. It shows the "
                        "cortex, tracts and sensors; untick “Animate glow” for the "
                        "parcellation, gene map and other overlays."
                    )
                else:
                    stpyvista(viewer.plotter, key="infant_brain_view")
        except Exception as exc:
            traceback.print_exc()
            st.error(f"Display error: {exc}")
finally:
    viewer.close()

if S.get("_shot_png"):
    shot_slot.download_button(
        "Download screenshot", S["_shot_png"],
        file_name="infant_brain_screenshot.png", mime="image/png", key="shot_dl",
    )
status_slot.markdown(
    "<div style='color:#E0E0E0;background:#202833;padding:4px 10px;"
    "border-radius:4px;font-size:0.85rem'>"
    f"{html.escape(viewer.status_text or 'Ready.')}</div>",
    unsafe_allow_html=True,
)
