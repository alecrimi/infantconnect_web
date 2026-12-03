"""
Infant Brain 3D Visualizer — Streamlit edition.

Run from the folder containing atlas.json:
    pip install -r requirements-streamlit.txt
    streamlit run infant_brain_streamlit.py

This is a Streamlit-native replacement for the PySide6/pyvistaqt UI.
It deliberately does not import the companion Qt/helper modules from the
original project. The PyVista scene is rendered in the browser with stpyvista.
"""
from __future__ import annotations

import json
import zipfile
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Optional

# stpyvista creates a Trame subprocess whose target contains a local function.
# Python 3.14 uses forkserver by default on POSIX, which tries to pickle that
# function and fails. On Linux, use fork so the child inherits the renderer
# state without pickling it. This must be configured before stpyvista is used.
if sys.platform.startswith("linux"):
    try:
        mp.set_start_method("fork", force=True)
    except (RuntimeError, ValueError):
        pass

import numpy as np
import streamlit as st
import pyvista as pv

# MNE is only needed for the optional scalp/electrode overlay.
try:
    import mne
    MNE_AVAILABLE = True
except Exception:
    mne = None
    MNE_AVAILABLE = False

try:
    from stpyvista import stpyvista
    STPYVISTA_AVAILABLE = True
except Exception:
    stpyvista = None
    STPYVISTA_AVAILABLE = False


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "atlas.json"
TRACT_DIR = ROOT / "tract_atlases"
MNE_SUBJECTS_DIR = ROOT / "mne_templates"
DISPLAY_MAX_AGE_MONTHS = 72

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
SCALP_CANDIDATES = (
    "bem/outer_skin.surf", "bem/outer_skin_large.surf", "bem/head.surf",
)
MONTAGE_FIF_CANDIDATES = ("montages/10-20-montage.fif",)
MONTAGE_SURF_CANDIDATES = ("surf/10-20-montage.surf",)
SURFACE_TYPES = {"Outer cortex": "outer"}


def load_atlas() -> dict:
    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Cannot find {MANIFEST.name} in {ROOT}. "
            "Place atlas.json and the mesh files beside this app."
        )
    with MANIFEST.open("r", encoding="utf-8") as f:
        atlas = json.load(f)
    if not isinstance(atlas, dict):
        raise ValueError("atlas.json must contain a JSON object.")
    return atlas


@st.cache_data(show_spinner=False)
def available_ages_from_manifest(manifest_text: str) -> list[int]:
    atlas = json.loads(manifest_text)
    return sorted(
        int(age) for age, entry in atlas.items()
        if any(entry.get(h, {}).get("outer") for h in ("left", "right"))
    )


@st.cache_resource(show_spinner="Loading cortical mesh…")
def load_surface_cached(path_string: str):
    path = Path(path_string)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh not found: {path}")
    mesh = pv.read(str(path))
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    if mesh.n_points == 0 or mesh.n_cells == 0:
        raise ValueError(f"Empty surface mesh: {path}")
    return mesh


def nearest_age(ages: list[int], requested: int) -> int:
    return min(ages, key=lambda a: abs(a - requested))


def get_mesh(atlas: dict, age: int, hemi: str, surface_type: str):
    entry = atlas.get(str(age), {}).get(hemi, {})
    relative_path = entry.get(surface_type)
    if not relative_path:
        return None
    path = (ROOT / relative_path).resolve()
    # Protect against accidentally pointing outside the project directory.
    if ROOT.resolve() not in path.parents and path != ROOT.resolve():
        raise ValueError(f"Atlas mesh path escapes project directory: {relative_path}")
    return load_surface_cached(str(path))


def fit_template_to_brain(scalp, electrode_positions, reference_mesh,
                          margin=(1.12, 1.10), clearance=0.03):
    scalp = scalp.copy()
    if not electrode_positions:
        raise ValueError("No electrode coordinates were found in the template.")
    E = np.vstack(list(electrode_positions.values()))
    e_lo, e_hi = E.min(axis=0), E.max(axis=0)
    b = np.asarray(reference_mesh.bounds)
    b_lo, b_hi = b[[0, 2, 4]], b[[1, 3, 5]]
    ex = max(e_hi[0] - e_lo[0], 1e-6)
    ey = max(e_hi[1] - e_lo[1], 1e-6)
    sx = margin[0] * (b_hi[0] - b_lo[0]) / ex
    sy = margin[1] * (b_hi[1] - b_lo[1]) / ey
    scale = np.array([sx, sy, 0.5 * (sx + sy)])
    src = np.array([(e_lo[0] + e_hi[0]) / 2,
                    (e_lo[1] + e_hi[1]) / 2, e_hi[2]])
    dst = np.array([(b_lo[0] + b_hi[0]) / 2,
                    (b_lo[1] + b_hi[1]) / 2,
                    b_hi[2] + clearance * (b_hi[2] - b_lo[2])])
    transform = lambda p: (np.asarray(p, dtype=float) - src) * scale + dst
    scalp.points = transform(scalp.points)
    return scalp, {name: transform(pos) for name, pos in electrode_positions.items()}


def _find_zip_entry(zf, suffix):
    for name in zf.namelist():
        if not name.endswith("/") and (name == suffix or name.endswith("/" + suffix)):
            return name
    return None


@st.cache_resource(show_spinner="Downloading/loading infant scalp template…")
def load_infant_scalp(template_name: str, subjects_root: str):
    """Fetch only the scalp and 10-20 montage files needed for the overlay."""
    if not MNE_AVAILABLE:
        raise RuntimeError("MNE-Python is required for the scalp/electrode overlay.")
    subjects_root = Path(subjects_root)
    subject = SUBJECT_DIR_NAMES[template_name]
    subject_dir = subjects_root / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    scalp_path = next((subject_dir / s for s in SCALP_CANDIDATES
                       if (subject_dir / s).is_file()), None)
    fif_path = next((subject_dir / s for s in MONTAGE_FIF_CANDIDATES
                     if (subject_dir / s).is_file()), None)
    surf_path = next((subject_dir / s for s in MONTAGE_SURF_CANDIDATES
                      if (subject_dir / s).is_file()), None)

    if scalp_path is None or (fif_path is None and surf_path is None):
        import pooch
        zip_path = subjects_root / f"{subject}.zip"
        if not zip_path.is_file():
            pooch.retrieve(
                url=TEMPLATE_URL.format(subject=subject),
                known_hash=None, fname=zip_path.name, path=str(subjects_root),
                progressbar=True,
            )
        with zipfile.ZipFile(zip_path) as zf:
            for suffix in SCALP_CANDIDATES + MONTAGE_FIF_CANDIDATES + MONTAGE_SURF_CANDIDATES:
                entry = _find_zip_entry(zf, suffix)
                if entry:
                    dest = subject_dir / suffix
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(entry) as src, dest.open("wb") as dst:
                        dst.write(src.read())
        for base in ("outer_skin",):
            large = subject_dir / "bem" / f"{base}_large.surf"
            standard = subject_dir / "bem" / f"{base}.surf"
            if large.is_file() and not standard.is_file():
                large.rename(standard)
        scalp_path = next((subject_dir / s for s in SCALP_CANDIDATES
                           if (subject_dir / s).is_file()), None)
        fif_path = next((subject_dir / s for s in MONTAGE_FIF_CANDIDATES
                         if (subject_dir / s).is_file()), None)
        surf_path = next((subject_dir / s for s in MONTAGE_SURF_CANDIDATES
                          if (subject_dir / s).is_file()), None)

    if scalp_path is None:
        raise FileNotFoundError(f"No scalp surface in {subject_dir}")
    vertices, faces = mne.read_surface(str(scalp_path))
    faces_pv = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    scalp = pv.PolyData(vertices, faces_pv)

    names = "Fz Cz Pz Oz Fp1 Fp2 F3 F4 F7 F8 C3 C4 T7 T8 P3 P4 P7 P8 O1 O2".split()
    if fif_path:
        montage = mne.channels.read_dig_fif(str(fif_path), verbose="error")
        montage.rename_channels({f"EEG{i:03d}": name for i, name in enumerate(names, 1)})
        positions = montage.get_positions()["ch_pos"]
        raw_positions = {n: np.asarray(positions[n], float) * 1000
                         for n in names if n in positions}
    elif surf_path:
        verts, _ = mne.read_surface(str(surf_path))
        if len(verts) < len(names):
            raise ValueError(f"{surf_path} has only {len(verts)} vertices.")
        raw_positions = {n: np.asarray(verts[i], float) for i, n in enumerate(names)}
    else:
        raise FileNotFoundError(f"No 10-20 montage in {subject_dir}")

    electrode_positions = {
        name: np.asarray(scalp.points[scalp.find_closest_point(pos)], float)
        for name, pos in raw_positions.items()
    }
    return scalp, electrode_positions


def fit_tracts_to_brain(tracts, reference_mesh, margin=0.95):
    tracts = tracts.copy()
    b = np.asarray(reference_mesh.bounds)
    b_lo, b_hi = b[[0, 2, 4]], b[[1, 3, 5]]
    b_size, b_center = b_hi - b_lo, (b_lo + b_hi) / 2
    t = np.asarray(tracts.bounds)
    t_lo, t_hi = t[[0, 2, 4]], t[[1, 3, 5]]
    t_size = np.maximum(t_hi - t_lo, 1e-6)
    t_center = (t_lo + t_hi) / 2
    tracts.points = (tracts.points - t_center) * (b_size / t_size) * margin + b_center
    return tracts


def add_direction_colors(tracts):
    """RGB convention: red L-R, green A-P, blue S-I."""
    pts = np.asarray(tracts.points, dtype=float)
    tang = np.zeros_like(pts)
    for cid in range(tracts.n_cells):
        ids = np.asarray(tracts.get_cell(cid).point_ids, dtype=np.int64)
        if len(ids) < 2:
            continue
        p = pts[ids]
        t = np.empty_like(p)
        t[1:-1] = p[2:] - p[:-2]
        t[0], t[-1] = p[1] - p[0], p[-1] - p[-2]
        tang[ids] = t
    norm = np.linalg.norm(tang, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0
    tracts["direction_rgb"] = (np.abs(tang / norm) * 255).astype(np.uint8)
    return tracts


@st.cache_resource(show_spinner="Loading tractography atlas…")
def load_tracts_cached(directory: str, target_fibers: int = 2000):
    files = sorted(Path(directory).glob("cluster_*.vtp"))
    if not files:
        raise FileNotFoundError(
            f"No cluster_*.vtp files found in {directory}. "
            "Put the prepared tract atlas in tract_atlases/."
        )
    parts = []
    for i, path in enumerate(files):
        try:
            mesh = pv.read(str(path))
            if mesh.n_points:
                mesh.cell_data["cluster_id"] = np.full(mesh.n_cells, i, dtype=np.int32)
                parts.append(mesh)
        except Exception:
            continue
    if not parts:
        raise RuntimeError("All tractography cluster files failed to load.")
    merged = parts[0]
    for i in range(1, len(parts), 100):
        merged = pv.merge([merged] + parts[i:i + 100], merge_points=False)
    if merged.n_cells > target_fibers:
        stride = max(1, merged.n_cells // target_fibers)
        merged = merged.extract_cells(list(range(0, merged.n_cells, stride)))
    return merged


def build_scene(atlas, age, hemisphere, surface_label, rendering,
                show_axes, show_scalp, show_tracts, camera_view):
    surface_type = SURFACE_TYPES[surface_label]
    hemis = ["left", "right"] if hemisphere == "Both" else [hemisphere.lower()]
    plotter = pv.Plotter(
        off_screen=True, window_size=(1200, 850), lighting="light kit"
    )
    plotter.set_background("#202833")
    plotter.add_light(pv.Light(position=(1.0, 1.5, 2.0),
                               focal_point=(0, 0, 0), intensity=0.75))
    plotter.add_light(pv.Light(position=(-1.5, 0.5, 0.8),
                               focal_point=(0, 0, 0), color=(0.78, 0.84, 1.0),
                               intensity=0.30))

    displayed = []
    for hemi in hemis:
        mesh = get_mesh(atlas, age, hemi, surface_type)
        if mesh is None:
            continue
        mesh = mesh.copy()
        displayed.append(mesh)
        if rendering == "Wireframe":
            try:
                wire = mesh.decimate(0.99, volume_preservation=True)
                if not wire.n_points or not wire.n_cells:
                    wire = mesh
            except Exception:
                wire = mesh
            plotter.add_mesh(wire, style="wireframe", color="#C8D4DF",
                             line_width=1.0, lighting=False)
        elif rendering == "Flat":
            plotter.add_mesh(mesh, color="#9DBBD2", smooth_shading=False,
                             lighting=True, ambient=0.22, diffuse=0.78,
                             specular=0.12, specular_power=18)
        else:
            plotter.add_mesh(mesh, color="#9DBBD2", smooth_shading=True,
                             lighting=True, ambient=0.20, diffuse=0.78,
                             specular=0.24, specular_power=28)

    if not displayed:
        plotter.close()
        raise ValueError(f"No {surface_label.lower()} mesh is available for age {age}.")

    reference_parts = []
    for hemi in ("left", "right"):
        m = get_mesh(atlas, age, hemi, "outer")
        if m is not None:
            reference_parts.append(m)
    reference = (reference_parts[0] if len(reference_parts) == 1
                 else pv.merge(reference_parts)) if reference_parts else None

    overlay_note = []
    if show_tracts:
        tract_mesh = load_tracts_cached(str(TRACT_DIR))
        if reference is not None:
            tract_mesh = fit_tracts_to_brain(tract_mesh, reference)
        tract_mesh = add_direction_colors(tract_mesh)
        plotter.add_mesh(tract_mesh, scalars="direction_rgb", rgb=True,
                         show_scalar_bar=False, line_width=2.2, opacity=0.88,
                         render_lines_as_tubes=False, lighting=False)
        overlay_note.append("tractography")

    if show_scalp and reference is not None:
        template_name = min(INFANT_SCALP_TEMPLATES,
                            key=lambda k: abs(INFANT_SCALP_TEMPLATES[k] - age))
        scalp_template, electrode_template = load_infant_scalp(
            template_name, str(MNE_SUBJECTS_DIR)
        )
        scalp_fit, electrodes_fit = fit_template_to_brain(
            scalp_template, electrode_template, reference
        )
        plotter.add_mesh(scalp_fit, color="#E8C9A8", opacity=0.30,
                         smooth_shading=True, lighting=True)
        if electrodes_fit:
            names = list(electrodes_fit)
            pts = np.vstack([electrodes_fit[n] for n in names])
            center = np.asarray(scalp_fit.center, dtype=float)
            radial = pts - center
            rn = np.linalg.norm(radial, axis=1, keepdims=True)
            rn[rn < 1e-12] = 1.0
            scale = np.linalg.norm(np.asarray(scalp_fit.bounds)[[1, 3, 5]]
                                   - np.asarray(scalp_fit.bounds)[[0, 2, 4]])
            pts = pts + 0.025 * scale * radial / rn
            radius = max(scale * 0.022, 0.004)
            spheres = [pv.Sphere(radius=radius, center=tuple(p),
                                 theta_resolution=12, phi_resolution=12) for p in pts]
            markers = pv.merge(spheres)
            plotter.add_mesh(markers, color="#FF4D00", lighting=False)
            label_pts = pts + (radial / rn) * radius * 1.5
            plotter.add_point_labels(label_pts, names, font_size=12,
                                     text_color="white", shape="rounded_rect",
                                     fill_shape=True, shape_color="#202833",
                                     shape_opacity=0.9, show_points=False)
        overlay_note.append("scalp + 10–20 electrodes")
    elif show_scalp:
        overlay_note.append("scalp overlay unavailable: outer surfaces missing")

    if show_axes:
        plotter.show_bounds(grid="front", location="outer", all_edges=True,
                            xtitle="X", ytitle="Y", ztitle="Z",
                            fmt="%.3f", color="gray", font_size=10)

    if camera_view == "Axial":
        plotter.view_xy()
    elif camera_view == "Coronal":
        plotter.view_vector((0, 1, 0), viewup=(0, 0, 1))
    elif camera_view == "Sagittal":
        plotter.view_yz()
    plotter.reset_camera()
    return plotter, overlay_note


def main():
    st.set_page_config(page_title="Infant Brain 3D Visualizer",
                       page_icon="🧠", layout="wide")
    st.title("🧠 Infant Brain 3D Visualizer")
    st.caption("Interactive cortical surface viewer powered by PyVista.")

    if not STPYVISTA_AVAILABLE:
        st.error("The browser-based PyVista renderer is not installed.")
        st.code("pip install stpyvista")
        st.stop()

    try:
        atlas = load_atlas()
        manifest_text = MANIFEST.read_text(encoding="utf-8")
        ages = available_ages_from_manifest(manifest_text)
        if not ages:
            st.error("No usable outer cortical surfaces were found in atlas.json.")
            st.stop()
    except Exception as exc:
        st.error(f"Atlas initialization failed: {type(exc).__name__}: {exc}")
        st.info("The app expects atlas.json and the mesh paths referenced by it.")
        st.stop()

    initial_age = nearest_age(ages, 12)
    with st.sidebar:
        st.header("Display controls")
        requested_age = st.slider(
            "Age (months)", min_value=min(ages),
            max_value=max(max(ages), DISPLAY_MAX_AGE_MONTHS),
            value=initial_age, step=1,
        )
        age = nearest_age(ages, requested_age)
        if age != requested_age:
            st.caption(f"Showing nearest available atlas age: **{age} months**")
        hemisphere = st.selectbox("Hemisphere", ["Both", "Left", "Right"])
        # Only the outer cortical surface is supported/displayed.
        surface_label = "Outer cortex"
        st.caption("Surface: Outer cortex only")
        rendering = st.selectbox("Rendering", ["Smooth", "Flat", "Wireframe"])
        st.divider()
        show_axes = st.checkbox("Show 3D axes", value=False)
        show_scalp = st.checkbox("Show scalp + electrodes", value=True)
        show_tracts = st.checkbox("Show tractography", value=False)
        camera_view = st.radio("Camera", ["3D", "Axial", "Coronal", "Sagittal"],
                               horizontal=False)
        render_button = st.button("Update 3D view", type="primary", use_container_width=True)

    # Streamlit reruns the script when controls change; the button remains useful
    # for deployments where expensive mesh/tract loading should be user-triggered.
    signature = (requested_age, hemisphere, surface_label, rendering,
                 show_axes, show_scalp, show_tracts, camera_view)
    if render_button or st.session_state.get("scene_signature") != signature:
        st.session_state["scene_signature"] = signature
        try:
            with st.spinner("Preparing 3D scene…"):
                plotter, notes = build_scene(
                    atlas, age, hemisphere, surface_label, rendering,
                    show_axes, show_scalp, show_tracts, camera_view,
                )
                try:
                    stpyvista(plotter, key="infant-brain-view")
                finally:
                    plotter.close()
            st.caption(
                f"Requested age: {requested_age} mo · Displayed atlas age: {age} mo · "
                f"Hemisphere: {hemisphere} · Surface: {surface_label} · "
                f"Rendering: {rendering}"
                + (f" · Overlays: {', '.join(notes)}" if notes else "")
            )
        except Exception as exc:
            st.error(f"3D rendering failed: {type(exc).__name__}: {exc}")
            st.exception(exc)
    else:
        st.info("Change a control or press **Update 3D view** to render the brain.")

    with st.expander("Data and feature notes"):
        st.markdown(
            "- Cortical surfaces are read from the paths in `atlas.json`.\n"
            "- Smooth, flat and wireframe rendering are supported.\n"
            "- Optional scalp/electrode coordinates are loaded from the infant "
            "MNE templates and fitted to the selected brain geometry.\n"
            "- Optional tractography reads prepared `tract_atlases/cluster_*.vtp` "
            "files and colors fibers by local direction (RGB = X/Y/Z).\n"
            "- Qt-only dialogs, Qt timers, EEG trace widgets, and helper-module "
            "workflows have intentionally not been imported into this app."
        )


if __name__ == "__main__":
    main()
