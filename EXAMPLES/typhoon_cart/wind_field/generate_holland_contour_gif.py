"""Animate the prescribed surface load over the run.

Reads the time stepping from DATA/config.yaml and the storm from
typhoon_setup.STORM, so the frames show exactly what make_bc_fields.py writes
into BC_FIELD -- including the spatial taper that keeps the load off the PML.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import typhoon_setup as ts                 # noqa: E402
from holland_model import micro_seis_hpa   # noqa: E402


def read_time_stepping(sample_every):
    """(nstep, dt, stride) from DATA/config.yaml."""
    nstep, dt = ts.read_time_stepping()
    print(f"{nstep * dt:.1f} seconds total simulation time")
    if sample_every is None:
        sample_every = max(nstep // 100, 1)     # ~100 frames
    return nstep, dt, max(int(sample_every), 1)


def build_grid(nx, ny):
    """Sample the whole model box; coordinates in km, as the mesh is."""
    x_km = np.linspace(ts.XMIN, ts.XMAX, nx, dtype=np.float64)
    y_km = np.linspace(ts.YMIN, ts.YMAX, ny, dtype=np.float64)
    x_grid_km, y_grid_km = np.meshgrid(x_km, y_km)
    return x_grid_km, y_grid_km, x_km, y_km


def advance_ddchi_frames(nstep, dt, x_m, y_m, sample_every, taper):
    sampled_steps = []
    sampled_times = []
    sampled_ddchi = []

    for it in range(nstep):
        t_s = it * dt
        # the prescribed surface pressure in hPa, exactly as make_bc_fields.py
        # evaluates it (km coordinates, storm from typhoon_setup, same taper)
        ddchi = (micro_seis_hpa(x_m, y_m, t_s, **ts.STORM) * taper).astype(np.float64)

        if it % sample_every == 0 or it == nstep - 1:
            sampled_steps.append(it)
            sampled_times.append(t_s)
            sampled_ddchi.append(ddchi.copy())

    return {
        "step": np.asarray(sampled_steps, dtype=np.int32),
        "time_s": np.asarray(sampled_times, dtype=np.float64),
        "ddchi": sampled_ddchi,
    }


def contour_levels(frames, nlevels):
    max_abs = max(float(np.max(np.abs(frame))) for frame in frames)
    if max_abs == 0.0:
        max_abs = 1.0
    return np.linspace(-max_abs, max_abs, nlevels, dtype=np.float64)


def remove_contour_set(contour_set):
    if contour_set is None:
        return

    remove = getattr(contour_set, "remove", None)
    if callable(remove):
        remove()
        return

    for collection in getattr(contour_set, "collections", []):
        collection.remove()


def save_gif(x_km, y_km, frames, times_s, field_name, output_path, fps, levels):
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    x_grid_km, y_grid_km = np.meshgrid(x_km, y_km)
    cmap = plt.get_cmap("RdBu_r")
    contourf = None
    contour = None
    colorbar = None

    writer = PillowWriter(fps=fps)
    with writer.saving(fig, output_path, dpi=140):
        for frame, t_s in zip(frames, times_s):
            remove_contour_set(contourf)
            remove_contour_set(contour)

            contourf = ax.contourf(
                x_grid_km,
                y_grid_km,
                frame,
                levels=levels,
                cmap=cmap,
                extend="both",
            )
            contour = ax.contour(
                x_grid_km,
                y_grid_km,
                frame,
                levels=levels[::2],
                colors="k",
                linewidths=0.35,
                alpha=0.35,
            )

            if colorbar is None:
                colorbar = fig.colorbar(contourf, ax=ax, pad=0.02)
                colorbar.set_label(field_name)

            ax.set_title(f"prescribed load, {field_name} at t = {t_s:.1f} s")
            ax.set_xlabel("x (km)")
            ax.set_ylabel("y (km)")
            ax.set_aspect("equal")
            ax.set_xlim(x_km[0], x_km[-1])
            ax.set_ylim(y_km[0], y_km[-1])

            writer.grab_frame()

    plt.close(fig)


def parse_args():
    base_dir = os.path.dirname(HERE)
    default_out = os.path.join(base_dir, "typhoon_load.gif")

    parser = argparse.ArgumentParser(
        description="Animate the prescribed free-surface load of typhoon_cart.")
    parser.add_argument("--nx", type=int, default=201, help="x samples")
    parser.add_argument("--ny", type=int, default=201, help="y samples")
    parser.add_argument("--sample-every", type=int, default=None,
                        help="time-step stride; default gives ~100 frames")
    parser.add_argument("--no-taper", action="store_true",
                        help="raw Holland field, without the PML load taper")
    parser.add_argument("--levels", type=int, default=21)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--output", default=default_out)
    return parser.parse_args()


def main():
    args = parse_args()
    nstep, dt, sample_every = read_time_stepping(args.sample_every)

    x_grid_km, y_grid_km, x_km, y_km = build_grid(args.nx, args.ny)
    taper = (np.ones(x_grid_km.shape) if args.no_taper
             else ts.load_taper(x_grid_km, y_grid_km))

    samples = advance_ddchi_frames(nstep, dt, x_grid_km, y_grid_km,
                                   sample_every, taper)
    frames = samples["ddchi"]
    levels = contour_levels(frames, args.levels)

    outdir = os.path.dirname(args.output)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    save_gif(x_km=x_km, y_km=y_km, frames=frames, times_s=samples["time_s"],
             field_name="prescribed surface pressure (hPa)",
             output_path=args.output, fps=args.fps, levels=levels)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
