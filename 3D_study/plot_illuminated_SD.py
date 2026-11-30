import numpy as np
import pyvista as pv
from pathlib import Path


def get_columns(vtk_file, array_name):
    mesh = pv.read(vtk_file)

    rho = np.asarray(mesh.cell_data[array_name], dtype=float).ravel()

    ug = mesh.cast_to_unstructured_grid()
    pts = np.asarray(ug.points)
    conn = np.asarray(ug.cell_connectivity)
    offsets = ug.cell_offsets if hasattr(ug, "cell_offsets") else ug.offset
    offs = np.asarray(offsets)[:-1]  # start index of each cell's points

    cell_z = pts[conn, 2]
    zmin = np.minimum.reduceat(cell_z, offs)
    zmax = np.maximum.reduceat(cell_z, offs)
    centres = np.asarray(ug.cell_centers().points)
    xc = np.round(centres[:, 0], 6)
    yc = np.round(centres[:, 1], 6)
    thickness = zmax - zmin

    keep = np.isfinite(rho) # mask non-air cells
    xc, yc, zmin, zmax, thickness, rho = (
        a[keep] for a in (xc, yc, zmin, zmax, thickness, rho)
    )

    # --- sort: by x, then y, then top-to-bottom --------------------------
    depth_key = -zmax
    order = np.lexsort((depth_key, yc, xc))
    xc, yc, thickness, rho = xc[order], yc[order], thickness[order], rho[order]

    # --- split into columns -----------------------------------------------
    new_col = np.r_[True, (np.diff(xc) != 0) | (np.diff(yc) != 0)]
    starts = np.flatnonzero(new_col)
    ends = np.r_[starts[1:], len(xc)]

    # compile dict - xy pos: rho and thickness
    return {
        (float(xc[s]), float(yc[s])): (rho[s:e].copy(), thickness[s:e].copy())
        for s, e in zip(starts, ends)
    }


def cut_core_area(z_columns):
    # TODO: write method to isolate core central area 4km x 4km
    return


def skin_depths(z_columns):
    # TODO: write method to calculate skin depths of vertical columns
    return


def plot_skin_depth_illumination(skin_depths, vtk_file):
    # TODO: plotting code, add claculated skin depths to VTK mesh
    return 

data_file = Path(r"3D_study\data") / "137_real_mdl.vtr"
z_cols = get_columns(data_file, "resistivity_ohm_m")