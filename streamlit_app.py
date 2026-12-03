"""
Infant Brain 3D Visualizer — Streamlit + Plotly WebGL.

The atlas.json in this project points to legacy VTK POLYDATA surface files
(.vtk). These are read with meshio, a pure-Python mesh reader. This app does
NOT import PyVista or VTK and does NOT create a server-side graphics window.

Run:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Only the "outer" entry for the selected age/hemisphere is loaded.
All mesh files are read from the existing repository; nothing is downloaded.
"""
from __future__ import annotations

import json
from pathlib import Path

import meshio
import numpy as np
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
ATLAS_FILE = ROOT / "atlas.json"
SURFACE_KEY = "outer"
MAX_RENDER_TRIANGLES = 250_000
MAX_WIREFRAME_EDGES = 90_000


def read_atlas() -> tuple[dict, list[int]]:
    if not ATLAS_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {ATLAS_FILE.name} beside this app. "
            "The atlas and referenced data files must be committed to GitHub."
        )
    atlas = json.loads(ATLAS_FILE.read_text(encoding="utf-8"))
    if not isinstance(atlas, dict):
        raise ValueError("atlas.json must contain a JSON object.")

    ages = []
    for age_key, entry in atlas.items():
        if not isinstance(entry, dict):
            continue
        if any(entry.get(hemi, {}).get(SURFACE_KEY) for hemi in ("left", "right")):
            try:
                ages.append(int(age_key))
            except (TypeError, ValueError):
                pass
    ages = sorted(set(ages))
    if not ages:
        raise ValueError('No "outer" cortical mesh paths were found in atlas.json.')
    return atlas, ages


def _triangulate_cell_block(cell_type: str, cells: np.ndarray) -> list[np.ndarray]:
    """Convert meshio polygon cell blocks to triangles."""
    result = []
    if cell_type == "triangle":
        return [np.asarray(cells, dtype=np.int64)]

    for cell in np.asarray(cells, dtype=np.int64):
        if cell_type == "triangle_strip":
            # Consecutive triples in a strip alternate winding direction.
            for i in range(len(cell) - 2):
                tri = cell[i:i + 3].copy()
                if i % 2:
                    tri[[0, 1]] = tri[[1, 0]]
                result.append(tri)
        elif len(cell) >= 3:
            # Fan triangulation works for convex polygon faces (including quads).
            for i in range(1, len(cell) - 1):
                result.append(np.asarray([cell[0], cell[i], cell[i + 1]],
                                         dtype=np.int64))
    return result


@st.cache_data(show_spinner="Reading Outer Cortex mesh…")
def load_surface(path_string: str, modified_time: float):
    """
    Read a local legacy VTK mesh without importing VTK.

    meshio supports legacy VTK files and handles ASCII and binary files.
    The returned values are plain NumPy arrays for Plotly.
    """
    path = Path(path_string)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file referenced by atlas.json is missing: {path}")

    mesh = meshio.read(str(path), file_format="vtk")
    points = np.asarray(mesh.points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3 or len(points) == 0:
        raise ValueError(f"No valid 3D points found in {path.name}.")
    points = np.ascontiguousarray(points[:, :3])

    triangle_blocks = []
    for block in mesh.cells:
        cell_type = getattr(block, "type", None)
        cell_data = np.asarray(getattr(block, "data", []), dtype=np.int64)
        if cell_data.size == 0:
            continue
        if cell_type in ("triangle", "quad", "polygon", "triangle_strip"):
            triangle_blocks.extend(_triangulate_cell_block(cell_type, cell_data))

    if not triangle_blocks:
        raise ValueError(
            f"No polygon surface faces found in {path.name}. "
            "Expected a legacy VTK POLYDATA mesh with polygons."
        )

    triangles = np.asarray(triangle_blocks, dtype=np.int32)
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(f"Could not convert faces in {path.name} to triangles.")

    # If a mesh is exceptionally dense, keep a deterministic subset for browser
    # rendering. Vertices remain in their original coordinates.
    if len(triangles) > MAX_RENDER_TRIANGLES:
        selected = np.linspace(
            0, len(triangles) - 1, MAX_RENDER_TRIANGLES, dtype=np.int64
        )
        triangles = triangles[selected]

    return points, np.ascontiguousarray(triangles)


def resolve_mesh_path(atlas: dict, age: int, hemisphere: str) -> Path:
    entry = atlas.get(str(age), {}).get(hemisphere, {})
    relative_path = entry.get(SURFACE_KEY)
    if not relative_path:
        raise FileNotFoundError(
            f"No Outer Cortex path for age {age}, hemisphere {hemisphere} "
            "in atlas.json."
        )

    path = (ROOT / relative_path).resolve()
    root = ROOT.resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Atlas path points outside the project folder: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(
            f"Outer Cortex file is not present in the repository: {relative_path}"
        )
    return path


def nearest_age(ages: list[int], requested: int) -> int:
    return min(ages, key=lambda value: abs(value - requested))


def add_mesh_trace(fig, points, triangles, label: str, color: str, style: str):
    fig.add_trace(
        go.Mesh3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            color=color,
            name=label,
            flatshading=(style == "Flat"),
            opacity=1.0,
            lighting=dict(
                ambient=0.32 if style == "Flat" else 0.24,
                diffuse=0.78,
                specular=0.20,
                roughness=0.62,
                fresnel=0.06,
            ),
            lightposition=dict(x=1000, y=1500, z=2000),
            hovertemplate=f"{label}<extra></extra>",
        )
    )

    if style == "Wireframe":
        edges = np.concatenate(
            (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]),
            axis=0,
        )
        edges.sort(axis=1)
        edges = np.unique(edges, axis=0)
        if len(edges) > MAX_WIREFRAME_EDGES:
            idx = np.linspace(0, len(edges) - 1, MAX_WIREFRAME_EDGES,
                              dtype=np.int64)
            edges = edges[idx]

        # Each line segment is separated by None in Plotly's line trace.
        x = np.empty((len(edges), 3), dtype=object)
        y = np.empty((len(edges), 3), dtype=object)
        z = np.empty((len(edges), 3), dtype=object)
        x[:, 0], x[:, 1], x[:, 2] = points[edges[:, 0], 0], points[edges[:, 1], 0], None
        y[:, 0], y[:, 1], y[:, 2] = points[edges[:, 0], 1], points[edges[:, 1], 1], None
        z[:, 0], z[:, 1], z[:, 2] = points[edges[:, 0], 2], points[edges[:, 1], 2], None
        fig.add_trace(
            go.Scatter3d(
                x=x.ravel(), y=y.ravel(), z=z.ravel(),
                mode="lines",
                line=dict(color="#D5E0EA", width=1),
                name=f"{label} wireframe",
                hoverinfo="skip",
            )
        )


def camera_for_view(view: str) -> dict:
    return {
        "3D": dict(eye=dict(x=1.6, y=1.6, z=1.25), up=dict(x=0, y=0, z=1)),
        "Axial": dict(eye=dict(x=0, y=0, z=2.5), up=dict(x=0, y=1, z=0)),
        "Coronal": dict(eye=dict(x=0, y=2.5, z=0), up=dict(x=0, y=0, z=1)),
        "Sagittal": dict(eye=dict(x=2.5, y=0, z=0), up=dict(x=0, y=0, z=1)),
    }[view]


def make_figure(atlas, age, hemisphere, style, show_axes, camera_view):
    hemispheres = ["left", "right"] if hemisphere == "Both" else [hemisphere.lower()]
    fig = go.Figure()
    loaded = []

    for hemi in hemispheres:
        path = resolve_mesh_path(atlas, age, hemi)
        points, triangles = load_surface(str(path), path.stat().st_mtime)
        label = "Left cortex" if hemi == "left" else "Right cortex"
        color = "#9DBBD2" if hemi == "left" else "#B5C9D8"
        add_mesh_trace(fig, points, triangles, label, color, style)
        loaded.append(hemi)

    axis = dict(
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
        font=dict(color="#E7EDF3"),
        legend=dict(font=dict(color="#E7EDF3"),
                    bgcolor="rgba(32,40,51,0.65)"),
        scene=dict(
            bgcolor="#202833",
            xaxis=dict(axis, title="X"),
            yaxis=dict(axis, title="Y"),
            zaxis=dict(axis, title="Z"),
            aspectmode="data",
            camera=camera_for_view(camera_view),
        ),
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
        "Outer Cortex only · browser-side WebGL · no PyVista, VTK, Trame, "
        "or runtime data downloads"
    )

    try:
        atlas, ages = read_atlas()
    except Exception as exc:
        st.error(f"Atlas initialization failed: {type(exc).__name__}: {exc}")
        st.stop()

    initial_age = nearest_age(ages, 12)
    with st.sidebar:
        st.header("Display controls")
        requested_age = st.slider(
            "Age (months)",
            min_value=min(ages),
            max_value=max(ages),
            value=initial_age,
            step=1,
        )
        age = nearest_age(ages, requested_age)
        if age != requested_age:
            st.caption(f"Nearest available atlas age: **{age} months**")

        hemisphere = st.selectbox("Hemisphere", ["Both", "Left", "Right"])
        st.caption("Surface: Outer Cortex only")
        style = st.selectbox("Rendering", ["Smooth", "Flat", "Wireframe"])
        show_axes = st.checkbox("Show 3D axes", value=False)
        camera_view = st.radio(
            "Camera",
            ["3D", "Axial", "Coronal", "Sagittal"],
            index=0,
        )

    try:
        with st.spinner("Loading Outer Cortex geometry…"):
            figure, loaded = make_figure(
                atlas, age, hemisphere, style, show_axes, camera_view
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
            f"Requested age: {requested_age} months · Displayed age: {age} months · "
            f"Hemisphere: {hemisphere} · Surface: Outer Cortex · "
            f"Loaded: {', '.join(loaded)}"
        )
    except Exception as exc:
        st.error(f"3D visualization failed: {type(exc).__name__}: {exc}")
        st.exception(exc)

    with st.expander("Data and rendering notes"):
        st.markdown(
            "- The app reads only the `outer` entry for the selected age and "
            "hemisphere from `atlas.json`.\n"
            "- Your atlas maps ages 1, 3, 6, 9, 12, 18, 24, 36, 48, 60 and "
            "72 months to `.vtk` surface files under `data/`.\n"
            "- `meshio` reads those files without importing VTK.\n"
            "- Plotly sends the resulting geometry to the browser for WebGL rendering.\n"
            "- No scalp, electrode, tractography, middle, inner, inflated, or sphere "
            "surfaces are loaded."
        )


if __name__ == "__main__":
    main()
