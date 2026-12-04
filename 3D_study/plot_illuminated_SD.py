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


# --- screenshot defaults -------------------------------------------------
SHOT_THETA    = 60.0     # polar angle from vertical (0 = straight down, 90 = horizon)
SHOT_PHI      = 225.0    # azimuth CCW from +x (east); 225 = camera to the SW, looking NE
SHOT_ZOOM     = 1.25     # >1 zooms in, <1 zooms out
SHOT_PARALLEL = False    # True = orthographic projection
SHOT_SHIFT_UP = 0.10     # fraction of image height to move the model up (negative = down)


def _set_shot_camera(p, bounds, theta=SHOT_THETA, phi=SHOT_PHI, zoom=SHOT_ZOOM,
                     parallel=SHOT_PARALLEL, shift_up=SHOT_SHIFT_UP):
    """Place the camera on a sphere around the model centre, then zoom and shift."""
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    focal = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2])
    diag = np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin])

    t, f = np.radians(theta), np.radians(phi)
    direction = np.array([np.sin(t) * np.cos(f),
                          np.sin(t) * np.sin(f),
                          np.cos(t)])

    if parallel:
        p.enable_parallel_projection()
    else:
        p.disable_parallel_projection()

    cam = p.camera
    cam.focal_point = focal
    cam.position = focal + 2.0 * diag * direction
    cam.up = (0.0, 0.0, 1.0)
    p.reset_camera(bounds=bounds)      # fit the model, keeping the view direction
    cam.zoom(zoom)

    # shift the model up/down in the image by moving camera + focal point together
    cam.OrthogonalizeViewUp()
    up = np.array(cam.up)
    if cam.parallel_projection:
        img_h = 2.0 * cam.parallel_scale
    else:
        dist = np.linalg.norm(np.array(cam.position) - np.array(cam.focal_point))
        img_h = 2.0 * dist * np.tan(np.radians(cam.view_angle) / 2.0)
    offset = -shift_up * img_h * up
    cam.position = np.array(cam.position) + offset
    cam.focal_point = np.array(cam.focal_point) + offset
    p.renderer.ResetCameraClippingRange()


TOP_BAR = dict(
    title="log10 ρ (Ω·m)",
    vertical=False,
    position_x=0.25,      # left edge, fraction of window width
    position_y=0.88,      # bottom edge, fraction of window height
    width=0.5,
    height=0.07,
    title_font_size=24,
    label_font_size=18,
    n_labels=5,
    fmt="%.1f",
)


def _add_illumination_actors(p, core_view, core_lit, freq, sigma_label="", clim=None):
    p.add_text(f"Illuminated volume  (f = {freq:g} Hz){sigma_label}",
               position="lower_left", font_size=18)
    p.add_mesh(core_view.outline(), color="black")
    if core_lit.n_cells:
        p.add_mesh(core_lit, scalars="log10_rho", cmap="turbo_r", clim=clim,
                   show_edges=False, scalar_bar_args=TOP_BAR)
    p.show_grid(xtitle="X (m)", ytitle="Y (m)", ztitle="Z (m)")


def plot_skin_depth_mask(skin_depths, freq, vtk_file,
                                 array_name="resistivity_ohm_m",
                                 core_size=4000.0, save_path=None, show=True,
                                 screenshot=None, shot_window_size=(1600, 1200),
                                 shot_theta=SHOT_THETA, shot_phi=SHOT_PHI,
                                 shot_zoom=SHOT_ZOOM, shot_parallel=SHOT_PARALLEL,
                                 shot_shift_up=SHOT_SHIFT_UP,
                                 sigma_threshold=None, 
                                 keep_above=True,
                                 clim=None,):
    """
    Map per-column skin depths back onto the mesh, flag 'illuminated' cells
    (cell top lies within one skin depth of the column's earth surface), and
    plot the central core_size x core_size area.

    screenshot : path, optional
        If given, save an off-screen render of the illumination view using
        the shot_* camera settings.
    """
    mesh = pv.read(vtk_file)
    ug = mesh.cast_to_unstructured_grid()

    rho = np.asarray(ug.cell_data[array_name], dtype=float).ravel()

    # --- per-cell geometry ------------------------------------------------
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

    col_sd = np.array([skin_depths.get((float(x), float(y)), np.nan)
                       for x, y in uniq_xy])

    col_surface = np.full(len(uniq_xy), -np.inf)
    np.maximum.at(col_surface, inv[earth], ztop[earth])
    col_surface[~np.isfinite(col_surface)] = np.nan

    # --- per-cell arrays --------------------------------------------------
    sd_cell = col_sd[inv]
    depth_below = col_surface[inv] - ztop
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

    # fixed colour limits (log10 Ω·m), independent of threshold and frequency
    if clim is None:
        log_rho_core = np.log10(rho[in_core & earth])
        clim = (np.nanmin(log_rho_core), np.nanmax(log_rho_core))

    # optional conductivity threshold (S/m) on the illuminated cells
    lit_mask = in_core & illuminated
    sigma_label = ""
    if sigma_threshold is not None:
        sigma = 1.0 / rho                      # NaN for air stays NaN
        if keep_above:
            lit_mask &= sigma >= sigma_threshold
            sigma_label = f"\nσ ≥ {sigma_threshold:g} S/m"
        else:
            lit_mask &= sigma <= sigma_threshold
            sigma_label = f"\nσ ≤ {sigma_threshold:g} S/m"
    core_lit = ug.extract_cells(np.flatnonzero(lit_mask))
    core_top = ug.extract_cells(np.flatnonzero(in_core & is_top))

    # z floor = bottom of deepest illuminated cell
    lit_core = in_core & illuminated
    if lit_core.any():
        z_floor = zbot[lit_core].min()
    else:
        z_floor = zbot[in_core & earth].min()
    core_view = ug.extract_cells(np.flatnonzero(in_core & earth & (ztop > z_floor)))

    if save_path is not None:
        ug.extract_cells(np.flatnonzero(in_core)).save(save_path)

    # --- screenshot ---------------------------------------------------------
    if screenshot is not None:
        ps = pv.Plotter(off_screen=True, window_size=shot_window_size)
        _add_illumination_actors(ps, core_view, core_lit, freq, sigma_label, clim)
        _set_shot_camera(ps, core_view.bounds, shot_theta, shot_phi,
                         shot_zoom, shot_parallel, shot_shift_up)
        ps.screenshot(str(screenshot))
        ps.close()

    # --- interactive plot ---------------------------------------------------
    p = pv.Plotter(shape=(1, 2), window_size=(1600, 750))

    p.subplot(0, 0)
    _add_illumination_actors(p, core_view, core_lit, freq, sigma_label, clim)
    p.view_isometric()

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
freqs = [8.0566, 23.439, 52.748, 99.634, 234.4, 433.64, 984.4099999999999]

fig_out_root = Path("3D_study/figs")

z_cols = get_columns(data_file, "resistivity_ohm_m")
for f in freqs:
    sd = skin_depths(z_cols, f)
    plot_skin_depth_mask(sd, f, data_file, 
                        screenshot=fig_out_root / Path(f"SDmasked_threshold_{f:.2f}Hz.png"), 
                        sigma_threshold=0.1, show=False)