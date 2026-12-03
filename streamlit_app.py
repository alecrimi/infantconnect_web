"""
Infant Brain 3D Visualizer — Streamlit + browser-native Plotly renderer.

Run from the folder containing atlas.json:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Only the Outer Cortex surfaces referenced by atlas.json are loaded.
The 3D scene is rendered in the user's browser by Plotly/WebGL. This app
does not use stpyvista, Trame, an off-screen VTK render window, or downloads.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import pyvista as pv


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "atlas.json"
DISPLAY_MAX_AGE_MONTHS = 72
SURFACE_KEY = "outer"
MAX_RENDER_FACES = 250_000
MAX_WIREFRAME_EDGES = 80_000


@st.cache_data(show_spinner=False)
def read_manifest(manifest_path: str, modified_time: float) -> tuple[str, list[int]]:
    """Read the local atlas manifest and return its text and usable ages."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot find {path.name} in {path.parent}. "
            "Place atlas.json and its referenced mesh files beside this app."
        )
    text = path.read_text(encoding="utf-8")
    atlas = json.loads(text)
    if not isinstance(atlas, dict):
        raise ValueError("atlas.json must contain a JSON object.")

    ages = []
    for age, entry in atlas.items():
        if not isinstance(entry, dict):
            continue
        hemispheres = [
            entry.get("left", {}).get(SURFACE_KEY),
            entry.get("right", {}).get(SURFACE_KEY),
        ]
        if any(hemispheres):
            try:
                ages.append(int(age))
            except (TypeError, ValueError):
                continue
    return text, sorted(set(ages))


@st.cache_resource(show_spinner="Loading Outer Cortex mesh…")
def load_surface_cached(path_string: str, modified_time: float):
    """Read mesh geometry only; no rendering window is created."""
    path = Path(path_string)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh not found: {path}")
    mesh = pv.read(str(path))
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    if mesh.n_points == 0 or mesh.n_cells == 0:
        raise ValueError(f"Empty surface mesh: {path}")
    return mesh.triangulate()


def get_mesh(atlas: dict, age: int, hemi: str):
    entry = atlas.get(str(age), {}).get(hemi, {})
    relative_path = entry.get(SURFACE_KEY)
    if not relative_path:
        return None

    path = (ROOT / relative_path).resolve()
    root = ROOT.resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Atlas mesh path escapes project directory: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(
            f"Mesh referenced by atlas.json was not found: {relative_path}"
        )
    return load_surface_cached(str(path), path.stat().st_mtime)


def nearest_age(ages: list[int], requested: int) -> int:
    return min(ages, key=lambda age: abs(age - requested))


def prepare_mesh(mesh):
    """Return points and triangle indices, reducing very large meshes if needed."""
    work = mesh
    if work.n_cells > MAX_RENDER_FACES:
        reduction = 1.0 - (MAX_RENDER_FACES / float(work.n_cells))
        try:
            work = work.decimate_pro(
                reduction,
                preserve_topology=True,
                boundary_vertex_deletion=False,
            )
        except Exception:
            # Keep the original geometry if this VTK build cannot decimate.
            work = mesh

    work = work.triangulate()
    points = np.asarray(work.points, dtype=np.float32)
    raw_faces = np.asarray(work.faces, dtype=np.int64)
    if raw_faces.size == 0:
        raise ValueError("The selected cortical mesh contains no polygon faces.")
    faces = raw_faces.reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise ValueError("Could not convert the cortical mesh to triangles.")
    return points, faces[:, 1:4]


def add_wireframe(fig, points: np.ndarray, triangles: np.ndarray, name: str):
    """Add a bounded number of unique triangle edges as browser-rendered lines."""
    edges = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]),
        axis=0,
    )
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    if len(edges) > MAX_WIREFRAME_EDGES:
        take = np.linspace(
            0, len(edges) - 1, MAX_WIREFRAME_EDGES, dtype=np.int64
        )
        edges = edges[take]

    # Plotly uses None separators to draw independent edge segments.
    x = np.empty(len(edges) * 3, dtype=np.float32)
    y = np.empty(len(edges) * 3, dtype=np.float32)
    z = np.empty(len(edges) * 3, dtype=np.float32)
    x[0::3], x[1::3], x[2::3] = points[edges[:, 0], 0], points[edges[:, 1], 0], np.nan
    y[0::3], y[1::3], y[2::3] = points[edges[:, 0], 1], points[edges[:, 1], 1], np.nan
    z[0::3], z[1::3], z[2::3] = points[edges[:, 0], 2], points[edges[:, 1], 2], np.nan

    fig.add_trace(
        go.Scatter3d(
            x=x, y=y, z=z,
            mode="lines",
            line=dict(color="#D5E0EA", width=1),
            name=f"{name} wireframe",
            hoverinfo="skip",
        )
    )


def add_cortex_trace(fig, mesh, name: str, rendering: str, color: str):
    points, triangles = prepare_mesh(mesh)

    fig.add_trace(
        go.Mesh3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            color=color,
            name=name,
            opacity=1.0,
            flatshading=(rendering == "Flat"),
            lighting=dict(
                ambient=0.35 if rendering == "Flat" else 0.25,
                diffuse=0.75,
                specular=0.18,
                roughness=0.65,
                fresnel=0.08,
            ),
            lightposition=dict(x=1000, y=1500, z=2000),
            hovertemplate=f"{name}<extra></extra>",
        )
    )
    if rendering == "Wireframe":
        add_wireframe(fig, points, triangles, name)


def camera_for_view(view: str) -> dict:
    cameras = {
        "3D": dict(eye=dict(x=1.6, y=1.6, z=1.25), up=dict(x=0, y=0, z=1)),
        "Axial": dict(eye=dict(x=0, y=0, z=2.5), up=dict(x=0, y=1, z=0)),
        "Coronal": dict(eye=dict(x=0, y=2.5, z=0), up=dict(x=0, y=0, z=1)),
        "Sagittal": dict(eye=dict(x=2.5, y=0, z=0), up=dict(x=0, y=0, z=1)),
    }
    return cameras[view]


def build_figure(
    atlas: dict,
    age: int,
    hemisphere: str,
    rendering: str,
    show_axes: bool,
    camera_view: str,
):
    hemis = ["left", "right"] if hemisphere == "Both" else [hemisphere.lower()]
    fig = go.Figure()
    loaded = []

    for hemi in hemis:
        mesh = get_mesh(atlas, age, hemi)
        if mesh is None:
            continue
        loaded.append(hemi)
        label = "Left cortex" if hemi == "left" else "Right cortex"
        add_cortex_trace(
            fig,
            mesh,
            label,
            rendering,
            "#9DBBD2" if hemi == "left" else "#B5C9D8",
        )

    if not loaded:
        raise ValueError(
            f"No Outer Cortex mesh is listed in atlas.json for age {age} "
            f"and hemisphere {hemisphere}."
        )

    axis_config = dict(
        title="",
        showbackground=show_axes,
        backgroundcolor="#202833",
        showgrid=show_axes,
        gridcolor="#536170",
        zeroline=show_axes,
        showticklabels=show_axes,
        visible=show_axes,
    )

    fig.update_layout(
        height=760,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="#202833",
        scene=dict(
            bgcolor="#202833",
            xaxis=dict(axis_config, title="X"),
            yaxis=dict(axis_config, title="Y"),
            zaxis=dict(axis_config, title="Z"),
            aspectmode="data",
            camera=camera_for_view(camera_view),
        ),
        legend=dict(
            font=dict(color="#E7EDF3"),
            bgcolor="rgba(32,40,51,0.65)",
        ),
        font=dict(color="#E7EDF3"),
    )
    return fig, loaded


def main():
    st.set_page_config(
        page_title="Infant Brain 3D Visualizer",
        page_icon="🧠",
        layout="wide",
    )
    st.title("🧠 Infant Brain 3D Visualizer")
    st.caption(
        "Interactive Outer Cortex viewer. The scene is rendered in your browser "
        "using WebGL; no Trame or server-side graphics window is used."
    )

    try:
        manifest_mtime = MANIFEST.stat().st_mtime if MANIFEST.exists() else 0.0
        manifest_text, ages = read_manifest(str(MANIFEST), manifest_mtime)
        atlas = json.loads(manifest_text)
        if not ages:
            st.error("No Outer Cortex surfaces were found in atlas.json.")
            st.stop()
    except Exception as exc:
        st.error(f"Atlas initialization failed: {type(exc).__name__}: {exc}")
        st.info(
            "The app expects atlas.json and the local mesh files referenced by it."
        )
        st.stop()

    initial_age = nearest_age(ages, 12)
    with st.sidebar:
        st.header("Display controls")
        slider_max = max(max(ages), DISPLAY_MAX_AGE_MONTHS)
        requested_age = st.slider(
            "Age (months)",
            min_value=min(ages),
            max_value=slider_max,
            value=initial_age,
            step=1,
        )
        age = nearest_age(ages, requested_age)
        if age != requested_age:
            st.caption(f"Showing nearest available atlas age: **{age} months**")

        hemisphere = st.selectbox("Hemisphere", ["Both", "Left", "Right"])
        st.caption("Surface: Outer Cortex only")
        rendering = st.selectbox("Rendering", ["Smooth", "Flat", "Wireframe"])
        st.divider()
        show_axes = st.checkbox("Show 3D axes", value=False)
        camera_view = st.radio(
            "Camera",
            ["3D", "Axial", "Coronal", "Sagittal"],
            index=0,
        )
        st.button(
            "Reset camera",
            use_container_width=True,
            on_click=lambda: st.session_state.update(
                {"camera_reset_token": st.session_state.get("camera_reset_token", 0) + 1}
            ),
        )

    signature = (
        requested_age,
        hemisphere,
        rendering,
        show_axes,
        camera_view,
        st.session_state.get("camera_reset_token", 0),
    )
    if st.session_state.get("scene_signature") != signature:
        st.session_state["scene_signature"] = signature
        try:
            with st.spinner("Preparing Outer Cortex geometry…"):
                figure, loaded = build_figure(
                    atlas, age, hemisphere, rendering, show_axes, camera_view
                )
            st.plotly_chart(
                figure,
                use_container_width=True,
                config={
                    "displaylogo": False,
                    "scrollZoom": True,
                    "responsive": True,
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": f"infant_outer_cortex_{age}mo",
                    },
                },
                key="infant-outer-cortex-view",
            )
            st.caption(
                f"Requested age: {requested_age} mo · Displayed atlas age: {age} mo · "
                f"Hemisphere: {hemisphere} · Surface: Outer Cortex · "
                f"Rendering: {rendering} · Loaded: {', '.join(loaded)}"
            )
        except Exception as exc:
            st.error(f"3D visualization failed: {type(exc).__name__}: {exc}")
            st.exception(exc)
    else:
        # Keep the chart visible on ordinary reruns when the controls did not change.
        try:
            figure, loaded = build_figure(
                atlas, age, hemisphere, rendering, show_axes, camera_view
            )
            st.plotly_chart(
                figure,
                use_container_width=True,
                config={"displaylogo": False, "scrollZoom": True, "responsive": True},
                key="infant-outer-cortex-view",
            )
        except Exception as exc:
            st.error(f"3D visualization failed: {type(exc).__name__}: {exc}")

    with st.expander("Data and rendering notes"):
        st.markdown(
            "- Only the `outer` mesh entry for the selected age and hemisphere "
            "is read from `atlas.json`.\n"
            "- Mesh paths are resolved relative to this app file and must already "
            "exist in the GitHub repository.\n"
            "- The app does not download atlas, scalp, electrode, or tractography data.\n"
            "- Plotly renders the geometry in the browser with WebGL; `stpyvista`, "
            "Trame, and off-screen VTK rendering are not used."
        )


if __name__ == "__main__":
    main()
