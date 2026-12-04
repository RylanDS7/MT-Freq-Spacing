import numpy as np
import math
import pyvista as pv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable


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


def delta_sensitivity_weights(z_columns, freqs):
    n_freq = len(freqs)
    sd_by_freq = [skin_depths(z_columns, f) for f in freqs]   # once per frequency

    weight_dict = {}
    for pos, (rho, thickness) in z_columns.items():
        tops = np.r_[0.0, np.cumsum(thickness)[:-1]]          # depth to top of each cell
        weights = np.zeros(len(thickness), dtype=float)
        for sd in sd_by_freq:
            depth = sd[pos]
            seen = tops < depth - 1e-9 * max(depth, 1.0)      # cell top within skin depth
            weights += seen / (n_freq * seen.sum())
        weight_dict[pos] = weights
    return weight_dict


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


def _map_column_weights(xc, yc, ztop, earth, weight_dict):
    """Put each column's top-to-bottom weight array back onto its earth cells."""
    w = np.full(len(xc), np.nan)
    e_idx = np.flatnonzero(earth)
    xy = np.column_stack((xc[e_idx], yc[e_idx]))
    uniq_xy, inv = np.unique(xy, axis=0, return_inverse=True)
    inv = inv.ravel()

    order = np.lexsort((-ztop[e_idx], inv))        # by column, then top to bottom
    grp = inv[order]
    starts = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
    ends = np.r_[starts[1:], len(order)]

    n_mismatch = 0
    for s, e in zip(starts, ends):
        g = grp[s]
        wcol = weight_dict.get((float(uniq_xy[g, 0]), float(uniq_xy[g, 1])))
        if wcol is not None and len(wcol) == e - s:
            w[e_idx[order[s:e]]] = wcol
        else:
            n_mismatch += 1
    if n_mismatch:
        print(f"warning: {n_mismatch} columns had no matching weights")
    return w


def _add_weight_actors(p, core_view, core_w, title, scalars, clim, bar_title):
    p.add_text(title, position="lower_left", font_size=11)
    p.add_mesh(core_view.outline(), color="black")
    if core_w.n_cells:
        p.add_mesh(core_w, scalars=scalars, cmap="magma", clim=clim,
                   show_edges=False,
                   scalar_bar_args=dict(TOP_BAR, title=bar_title, fmt="%.2f"))
    p.show_grid(xtitle="X (m)", ytitle="Y (m)", ztitle="Z (m)")


def plot_sensitivity_weights(weight_dict, freqs, vtk_file,
                             array_name="resistivity_ohm_m",
                             core_size=4000.0, log_scale=True,
                             weight_threshold=None, clim=None,
                             save_path=None, show=True,
                             slices_pdf=None, slice_every=1, 
                             slices_per_page=(3, 3), xz_every=1, 
                             xz_per_page=(3, 1), xz_vex=1.0,):
    """
    Plot per-cell skin-depth sensitivity weights over the central core area.

    weight_threshold : float, optional
        Only show cells with weight >= this (linear weight, not log).
    clim : (min, max), optional
        Colour limits in the plotted units (log10 weight if log_scale).
        Default: range over all weighted core cells, independent of threshold.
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

    # --- weights onto cells -------------------------------------------------
    w = _map_column_weights(xc, yc, ztop, earth, weight_dict)
    ug.cell_data["weight"] = w
    ug.cell_data["log10_weight"] = np.log10(np.where(w > 0, w, np.nan))
    scalars = "log10_weight" if log_scale else "weight"
    bar_title = "log10 weight" if log_scale else "weight"
    vals = np.asarray(ug.cell_data[scalars])

    # --- core area ----------------------------------------------------------
    xmin, xmax, ymin, ymax, _, _ = mesh.bounds
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    h = 0.5 * core_size
    in_core = (np.abs(xc - cx) <= h) & (np.abs(yc - cy) <= h)
    weighted = in_core & earth & (w > 0)

    # z floor = bottom of deepest weighted cell (before threshold)
    z_floor = zbot[weighted].min() if weighted.any() else zbot[in_core & earth].min()
    core_view = ug.extract_cells(np.flatnonzero(in_core & earth & (ztop > z_floor)))

    # fixed colour limits, independent of threshold
    if clim is None:
        clim = (np.nanmin(vals[weighted]), np.nanmax(vals[weighted]))

    show_mask = weighted.copy()
    thr_label = ""
    if weight_threshold is not None:
        show_mask &= w >= weight_threshold
        thr_label = f"\nweight ≥ {weight_threshold:g}"
    core_w = ug.extract_cells(np.flatnonzero(show_mask))

    fmin, fmax = min(freqs), max(freqs)
    title = (f"Sensitivity weights  ({len(freqs)} freqs, "
             f"{fmin:g}–{fmax:g} Hz){thr_label}")

    if save_path is not None:
        ug.extract_cells(np.flatnonzero(in_core)).save(save_path)

    # --- xy slices to PDF ---------------------------------------------------
    if slices_pdf is not None:
        _weight_slices_pdf(mesh, w, earth, slices_pdf, core_size, z_floor, clim,
                           log_scale=log_scale, weight_threshold=weight_threshold,
                           slice_every=slice_every, per_page=slices_per_page,
                           xz_every=xz_every, xz_per_page=xz_per_page, xz_vex=xz_vex,
                           title=title.replace("\n", "  "))

    # --- interactive plot ---------------------------------------------------
    p = pv.Plotter(shape=(1, 2), window_size=(1600, 750))

    p.subplot(0, 0)
    _add_weight_actors(p, core_view, core_w, title, scalars, clim, bar_title)
    p.view_isometric()

    # right: x–z section through the core centre
    p.subplot(0, 1)
    core_ys = np.unique(yc[in_core])
    y0 = core_ys[np.argmin(np.abs(core_ys - cy))]
    sec = ug.extract_cells(np.flatnonzero(show_mask & (yc == y0)))
    p.add_text(f"X–Z section at y = {y0:.0f} m", position="lower_left", font_size=11)
    if sec.n_cells:
        p.add_mesh(sec, scalars=scalars, cmap="magma", clim=clim,
                   show_edges=True, edge_color="grey", line_width=0.3,
                   show_scalar_bar=False)
    p.show_grid(xtitle="X (m)", ztitle="Z (m)")
    p.view_xz()

    if show:
        p.show()
    return p, ug


def _panel_pages(pdf, panels, per_page, norm, cmap, earth_cmap, bar_label,
                 title, xlabel, ylabel, aspect="equal"):
    """Draw a list of 2D panels onto as many PDF pages as needed."""
    nr, nc = per_page
    n_per = nr * nc
    n_pages = -(-len(panels) // n_per)
    for p0 in range(0, len(panels), n_per):
        page_panels = panels[p0:p0 + n_per]
        fig, axes = plt.subplots(nr, nc, figsize=(8.5, 11), squeeze=False,
                                 sharex=True, sharey=True,
                                 constrained_layout=True)
        for ax, (he, ve, E2, V2, ptitle) in zip(axes.flat, page_panels):
            ax.set_facecolor("lightgrey")                                   # air
            ax.pcolormesh(he, ve, np.ma.masked_invalid(np.where(E2, 1.0, np.nan)),
                          cmap=earth_cmap, vmin=0, vmax=2)                  # unseen earth
            ax.pcolormesh(he, ve, np.ma.masked_invalid(V2), cmap=cmap, norm=norm)
            ax.set_aspect(aspect)
            ax.set_title(ptitle, fontsize=8)
            ax.tick_params(labelsize=6)
        for ax in axes.flat[len(page_panels):]:
            ax.set_visible(False)
        for ax in axes[-1, :]:
            ax.set_xlabel(xlabel, fontsize=7)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel, fontsize=7)

        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                     location="top", shrink=0.6, label=bar_label)
        fig.suptitle(f"{title}\npage {p0 // n_per + 1}/{n_pages}", fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)


def _weight_slices_pdf(mesh, w, earth, pdf_path, core_size, z_floor, clim,
                       log_scale=True, weight_threshold=None,
                       slice_every=1, per_page=(3, 3),
                       xz_every=1, xz_per_page=(5, 1), xz_vex=1.0,
                       title=""):
    """Write xy slices and xz sections of the weights to one multi-page PDF."""
    if not isinstance(mesh, pv.RectilinearGrid):
        raise TypeError("slices need a RectilinearGrid (.vtr) mesh")

    xe, ye, ze = (np.asarray(a, dtype=float) for a in (mesh.x, mesh.y, mesh.z))
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    W = np.asarray(w).reshape(nz, ny, nx)          # VTK order: x fastest, then y, then z
    E = np.asarray(earth).reshape(nz, ny, nx)

    # --- crop to core area -------------------------------------------------
    xcc, ycc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    cx, cy, h = 0.5 * (xe[0] + xe[-1]), 0.5 * (ye[0] + ye[-1]), 0.5 * core_size
    ix = np.flatnonzero(np.abs(np.round(xcc, 6) - cx) <= h)
    iy = np.flatnonzero(np.abs(np.round(ycc, 6) - cy) <= h)
    xs, ys = xe[ix[0]:ix[-1] + 2], ye[iy[0]:iy[-1] + 2]
    ycc_core = ycc[iy[0]:iy[-1] + 1]
    W = W[:, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
    E = E[:, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]

    # --- values to plot ----------------------------------------------------
    show = W > 0
    if weight_threshold is not None:
        show &= W >= weight_threshold
    V = np.where(show, np.log10(np.where(W > 0, W, 1.0)) if log_scale else W, np.nan)

    # --- depth range: top earth layer in core down to z_floor -------------
    zt, zb = ze[1:], ze[:-1]
    tol = 1e-6 * (abs(z_floor) + 1.0)
    k_lo = int(np.flatnonzero(zb >= z_floor - tol)[0])
    k_hi = int(np.flatnonzero(E.any(axis=(1, 2)))[-1])

    # --- shared styling ----------------------------------------------------
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(alpha=0)
    earth_cmap = ListedColormap(["white"])
    earth_cmap.set_bad(alpha=0)
    norm = Normalize(*clim)
    bar_label = "log10 weight" if log_scale else "weight"

    # --- xy slices (top first) ---------------------------------------------
    ks = [k for k in range(k_hi, k_lo - 1, -1) if (W[k] > 0).any()][::slice_every]
    xy_panels = [(xs, ys, E[k], V[k], f"layer {k}:  z = {zt[k]:.0f} to {zb[k]:.0f} m")
                 for k in ks]

    # --- xz sections (south to north) --------------------------------------
    zs = ze[k_lo:k_hi + 2]
    js = [j for j in range(W.shape[1]) if (W[k_lo:k_hi + 1, j, :] > 0).any()][::xz_every]
    xz_panels = [(xs, zs, E[k_lo:k_hi + 1, j, :], V[k_lo:k_hi + 1, j, :],
                  f"y = {ycc_core[j]:.0f} m") for j in js]

    if not xy_panels and not xz_panels:
        print("no weighted cells in core area; PDF not written")
        return None

    with PdfPages(pdf_path) as pdf:
        if xy_panels:
            _panel_pages(pdf, xy_panels, per_page, norm, cmap, earth_cmap, bar_label,
                         f"{title} — xy slices", "X (m)", "Y (m)")
        if xz_panels:
            vex_txt = f"  (VE {xz_vex:g}×)" if xz_vex != 1 else ""
            _panel_pages(pdf, xz_panels, xz_per_page, norm, cmap, earth_cmap, bar_label,
                         f"{title} — xz sections{vex_txt}", "X (m)", "Z (m)",
                         aspect=xz_vex)

    print(f"wrote {len(xy_panels)} xy slices and {len(xz_panels)} xz sections to {pdf_path}")
    return pdf_path


def plot_weight_opacity(weight_dict, freqs, vtk_file,
                        array_name="resistivity_ohm_m",
                        core_size=4000.0,
                        color_by="log10_rho",
                        cmap="turbo_r", clim=None,
                        opacity_log=True,
                        opacity_range=(0.01, 0.5),
                        opacity_gamma=1.0,
                        min_weight=None,
                        rho_range=(None, None),
                        save_path=None, show=True,
                        screenshot=None, shot_window_size=(1600, 1200),
                        shot_theta=SHOT_THETA, shot_phi=SHOT_PHI,
                        shot_zoom=SHOT_ZOOM, shot_parallel=SHOT_PARALLEL,
                        shot_shift_up=SHOT_SHIFT_UP,
                        depth_peeling=False):
    """
    Show the model over the central core area with each cell's opacity set
    by its skin-depth sensitivity weight (high weight = opaque).

    color_by : "log10_rho" or "log10_weight"
        Array used for colour. Opacity always comes from the weight.
    clim : (min, max), optional
        Colour limits for color_by. Default: range over core earth cells.
    opacity_log : bool
        Map log10(weight) to opacity (True) or linear weight (False).
    opacity_range : (min, max)
        Opacity given to the lowest and highest weighted cells.
        Overlapping translucent cells add up, so keep the max below 1 on
        dense meshes or the inside disappears behind the outer cells.
    opacity_gamma : float
        Applied to the normalised weight before scaling. >1 makes
        low-weight cells fade faster, <1 keeps them more visible.
    depth_peeling : bool
        Exact sorting of translucent faces. Looks better but is slower, and
        some (e.g. headless/software) OpenGL drivers render a blank image.
    rho_range : (min, max) in Ω·m
        Only show cells with min <= ρ <= max. Either end can be None (no
        limit on that side). Used for the screenshot, and as the starting
        positions of the two sliders on the left when show=True.
    min_weight : float, optional
        Drop cells with weight below this (linear) to cut render cost.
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

    # --- weights onto cells -------------------------------------------------
    w = _map_column_weights(xc, yc, ztop, earth, weight_dict)
    ug.cell_data["weight"] = w
    ug.cell_data["log10_weight"] = np.log10(np.where(w > 0, w, np.nan))
    ug.cell_data["log10_rho"] = np.log10(np.where(earth, rho, np.nan))

    # --- core area ----------------------------------------------------------
    xmin, xmax, ymin, ymax, _, _ = mesh.bounds
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    h = 0.5 * core_size
    in_core = (np.abs(xc - cx) <= h) & (np.abs(yc - cy) <= h)
    weighted = in_core & earth & (w > 0)
    if not weighted.any():
        print("no weighted cells in core area; nothing to plot")
        return None, ug

    # --- weight -> opacity ----------------------------------------------------
    wv = np.log10(np.where(w > 0, w, np.nan)) if opacity_log else w.copy()
    lo, hi = np.nanmin(wv[weighted]), np.nanmax(wv[weighted])
    t = (wv - lo) / (hi - lo) if hi > lo else np.ones_like(wv)
    t = np.clip(np.nan_to_num(t, nan=0.0), 0.0, 1.0) ** opacity_gamma
    a0, a1 = opacity_range
    alpha = np.where(weighted, a0 + (a1 - a0) * t, 0.0)
    ug.cell_data["opacity"] = alpha

    # fixed colour limits, independent of min_weight
    if clim is None:
        vals = np.asarray(ug.cell_data[color_by])
        base = in_core & earth if color_by == "log10_rho" else weighted
        clim = (np.nanmin(vals[base]), np.nanmax(vals[base]))

    show_mask = weighted.copy()
    thr_label = ""
    if min_weight is not None:
        show_mask &= w >= min_weight
        thr_label = f"\nweight ≥ {min_weight:g}"

    # z floor = bottom of deepest weighted cell
    z_floor = zbot[weighted].min()
    core_view = ug.extract_cells(np.flatnonzero(in_core & earth & (ztop > z_floor)))

    # A plain extract_cells() is drawn as its outer skin only, so interior
    # cells would never show through. Giving every cell its own points
    # (shrink with factor 1) makes all faces of all cells renderable.
    cells = ug.extract_cells(np.flatnonzero(show_mask))
    shell = cells.shrink(1.0).extract_surface(algorithm="dataset_surface")

    if save_path is not None:
        ug.extract_cells(np.flatnonzero(in_core)).save(save_path)

    fmin, fmax = min(freqs), max(freqs)
    base_title = (f"Opacity = sensitivity weight  ({len(freqs)} freqs, "
                  f"{fmin:g}–{fmax:g} Hz){thr_label}")
    bar_title = "log10 ρ (Ω·m)" if color_by == "log10_rho" else "log10 weight"

    # --- resistivity range ---------------------------------------------------
    # each face of the shell carries its cell's log10_rho, so filtering
    # is just a face mask on the already-built shell
    shell_logrho = np.asarray(shell.cell_data["log10_rho"])
    lr = np.asarray(ug.cell_data["log10_rho"])[show_mask]
    lr_min, lr_max = float(np.nanmin(lr)), float(np.nanmax(lr))

    r_lo, r_hi = rho_range
    state = {   # current limits in log10 ρ, clipped to the data range
        "lo": lr_min if r_lo is None else float(np.clip(np.log10(r_lo), lr_min, lr_max)),
        "hi": lr_max if r_hi is None else float(np.clip(np.log10(r_hi), lr_min, lr_max)),
    }

    def _draw_cells(p):
        """(Re)draw the translucent cells for the current log10 ρ range."""
        lo, hi = sorted((state["lo"], state["hi"]))    # sliders may cross
        keep = (shell_logrho >= lo) & (shell_logrho <= hi)
        rng_label = f"\n{10 ** lo:.3g} ≤ ρ ≤ {10 ** hi:.3g} Ω·m"
        p.add_text(base_title + rng_label, position="lower_right",
                   font_size=11, name="title")
        if keep.any():
            sub = shell.extract_cells(np.flatnonzero(keep))
            p.add_mesh(sub, scalars=color_by, opacity="opacity", cmap=cmap,
                       clim=clim, show_edges=False, name="cells",
                       show_scalar_bar=False, render=False)
        else:
            p.remove_actor("cells", render=False)

    def _add_static(p):
        if depth_peeling:
            p.enable_depth_peeling(number_of_peels=50, occlusion_ratio=0.0)
        p.add_mesh(core_view.outline(), color="black")
        # scalar bar from a hidden actor so it stays put while filtering
        p.add_mesh(shell.extract_cells([0]), scalars=color_by, cmap=cmap,
                   clim=clim, opacity=0.0,
                   scalar_bar_args=dict(TOP_BAR, title=bar_title))
        p.show_grid(xtitle="X (m)", ytitle="Y (m)", ztitle="Z (m)")

    # --- screenshot (uses the fixed rho_range) -------------------------------
    if screenshot is not None:
        ps = pv.Plotter(off_screen=True, window_size=shot_window_size)
        _add_static(ps)
        _draw_cells(ps)
        _set_shot_camera(ps, core_view.bounds, shot_theta, shot_phi,
                         shot_zoom, shot_parallel, shot_shift_up)
        ps.screenshot(str(screenshot))
        ps.close()

    # --- interactive plot ---------------------------------------------------
    p = pv.Plotter(window_size=(1200, 900), off_screen=not show)
    _add_static(p)
    _draw_cells(p)
    p.view_isometric()

    if show:
        p.camera.zoom(0.85)     # leave room on the left for the sliders

        def _make_callback(key):
            def _cb(value):
                state[key] = value
                _draw_cells(p)
            return _cb

        p.add_text("log10 ρ (Ω·m)", position=(0.015, 0.88),
                   viewport=True, font_size=10)
        for key, x, label in (("lo", 0.07, "min"), ("hi", 0.15, "max")):
            p.add_text(label, position=(x - 0.012, 0.83), viewport=True,
                       font_size=10)
            p.add_slider_widget(
                _make_callback(key),
                rng=(lr_min, lr_max), value=state[key],
                title="",
                pointa=(x, 0.15), pointb=(x, 0.80),     # vertical, left edge
                style="modern", fmt="%.2f",
                slider_width=0.025, tube_width=0.006,
                interaction_event="end",    # redraw on release, not while dragging
            )
        p.show()
    return p, ug


data_file = Path(r"3D_study\data") / "137_real_mdl.vtr"
freqs = [8.0566, 23.439, 52.748, 99.634, 234.4, 433.64, 984.4099999999999]

fig_out_root = Path("3D_study/figs")

z_cols = get_columns(data_file, "resistivity_ohm_m")
# for f in freqs:
#     sd = skin_depths(z_cols, f)
#     plot_skin_depth_mask(sd, f, data_file, 
#                         screenshot=fig_out_root / Path(f"SDmasked_threshold_{f:.2f}Hz.png"), 
#                         sigma_threshold=0.1, show=False)


weights = delta_sensitivity_weights(z_cols, freqs)
# plot_sensitivity_weights(weights, freqs, data_file,
#                          slices_pdf=fig_out_root / Path("sensitivity_weights.pdf"),
#                          slice_every=2, xz_every=4, xz_vex=2.0, show=False)


plot_weight_opacity(weights, freqs, data_file,
                    screenshot=fig_out_root / "weight_opacity.png",
                    opacity_range=(0.01, 0.5), opacity_log=False, show=True)