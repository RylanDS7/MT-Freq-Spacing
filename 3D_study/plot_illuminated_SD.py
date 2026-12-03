import numpy as np
import math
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


def skin_depths(z_columns, freq):
    skin_depths = {}
    for pos in z_columns.keys():
        rho, thickness = z_columns[pos]
        A = 1
        depth = 0
        for r, t in zip(rho, thickness):
            if A <= 1 / math.e:
                break

            delta = 503 * np.sqrt(r / freq)
            A = A * np.exp(-t / delta)
            depth += t
        skin_depths[pos] = depth

    return skin_depths


def plot_skin_depth_mask(skin_depths, freq, vtk_file,
                                 array_name="resistivity_ohm_m",
                                 core_size=4000.0, save_path=None, show=True):
    """
    Map per-column skin depths back onto the mesh, flag 'illuminated' cells
    (cell top lies within one skin depth of the column's earth surface), and
    plot the central core_size x core_size area.
    """
    mesh = pv.read(vtk_file)
    ug = mesh.cast_to_unstructured_grid()

    rho = np.asarray(ug.cell_data[array_name], dtype=float).ravel()

    # --- per-cell geometry (same approach as get_columns) -----------------
    pts = np.asarray(ug.points)
    conn = np.asarray(ug.cell_connectivity)
    offsets = ug.cell_offsets if hasattr(ug, "cell_offsets") else ug.offset
    offs = np.asarray(offsets)[:-1]
    cell_z = pts[conn, 2]
    ztop = np.maximum.reduceat(cell_z, offs)
    zbot = np.minimum.reduceat(cell_z, offs)

    centres = np.asarray(ug.cell_centers().points)
    xc = np.round(centres[:, 0], 6)
    yc = np.round(centres[:, 1], 6)
    earth = np.isfinite(rho)

    # --- group cells into columns -----------------------------------------
    xy = np.column_stack((xc, yc))
    uniq_xy, inv = np.unique(xy, axis=0, return_inverse=True)
    inv = inv.ravel()

    # skin depth per column (NaN where no earth cells / not computed)
    col_sd = np.array([skin_depths.get((float(x), float(y)), np.nan)
                       for x, y in uniq_xy])

    # earth surface per column = highest top of a non-air cell
    col_surface = np.full(len(uniq_xy), -np.inf)
    np.maximum.at(col_surface, inv[earth], ztop[earth])
    col_surface[~np.isfinite(col_surface)] = np.nan

    # --- per-cell arrays --------------------------------------------------
    sd_cell = col_sd[inv]
    depth_below = col_surface[inv] - ztop          # depth of cell top below surface
    illuminated = earth & np.isfinite(sd_cell) & (depth_below < sd_cell)
    is_top = earth & np.isclose(ztop, col_surface[inv])

    ug.cell_data["skin_depth_m"] = sd_cell
    ug.cell_data["depth_below_surface_m"] = depth_below
    ug.cell_data["illuminated"] = illuminated.astype(np.uint8)
    ug.cell_data["log10_rho"] = np.log10(np.where(earth, rho, np.nan))

    # --- crop to central core area ----------------------------------------
    xmin, xmax, ymin, ymax, _, _ = mesh.bounds
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    h = 0.5 * core_size
    in_core = (np.abs(xc - cx) <= h) & (np.abs(yc - cy) <= h)

    core_earth = ug.extract_cells(np.flatnonzero(in_core & earth))
    core_lit = ug.extract_cells(np.flatnonzero(in_core & illuminated))
    core_top = ug.extract_cells(np.flatnonzero(in_core & is_top))

    # z floor for the illumination view = bottom of deepest illuminated cell
    lit_core = in_core & illuminated
    if lit_core.any():
        z_floor = zbot[lit_core].min()
    else:
        z_floor = zbot[in_core & earth].min()   # nothing lit: fall back to full depth
    core_view = ug.extract_cells(np.flatnonzero(in_core & earth & (ztop > z_floor)))

    if save_path is not None:
        ug.extract_cells(np.flatnonzero(in_core)).save(save_path)

    # --- plot ---------------------------------------------------------------
    p = pv.Plotter(shape=(1, 2), window_size=(1600, 750))

    # left: illuminated volume
    p.subplot(0, 0)
    p.add_text(f"Illuminated volume  (f = {freq:g} Hz)", font_size=11)
    p.add_mesh(core_view.outline(), color="black")
    if core_lit.n_cells:
        p.add_mesh(core_lit, scalars="log10_rho", cmap="turbo_r",
                   show_edges=False,
                   scalar_bar_args={"title": "log10 ρ (Ω·m)"})
    p.show_grid(xtitle="X (m)", ytitle="Y (m)", ztitle="Z (m)")
    p.view_isometric()

    # right: skin-depth map
    p.subplot(0, 1)
    finite_sd = col_sd[np.isfinite(col_sd)]
    p.add_text(f"Skin depth  (mean {np.nanmean(finite_sd):.0f} m)", font_size=11)
    p.add_mesh(core_top, scalars="skin_depth_m", cmap="viridis",
               show_edges=False,
               scalar_bar_args={"title": "Skin depth (m)"})
    p.show_grid(xtitle="X (m)", ytitle="Y (m)")
    p.view_xy()

    if show:
        p.show()
    return p, ug


data_file = Path(r"3D_study\data") / "137_real_mdl.vtr"
freq = 100

z_cols = get_columns(data_file, "resistivity_ohm_m")
sd = skin_depths(z_cols, freq)
plot_skin_depth_mask(sd, freq, data_file)