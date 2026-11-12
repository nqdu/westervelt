#!/usr/bin/env python3
"""Vertical slices of the sensitivity kernels, with the half_space interpolation tools.

    python3 ../kernel_slice.py profile [--azimuth DEG] [--n N]   # before xcreate_slice
    python3 ../kernel_slice.py plot                              # after xinterp_slice

`profile` lays a regular grid on the vertical plane through the source at the given
azimuth (degrees from +x towards +y, default 0: the x-z plane), clipped to the mesh,
and writes SLICE/profile.txt (x y z per line, the input of bin/xcreate_slice) and
SLICE/geom.json. It also lists the kernels of KL/frechet_<l2|cc>.h5 in SLICE/names.txt
("<misfit> <dataset>" per line, e.g. "l2 solid/mu"); bin/xinterp_slice takes the
material's elements from the dataset's group.

`plot` reads SLICE/<misfit>/<solid|fluid>/<param>.out back and draws one figure per
misfit, kernels_<misfit>.png, one panel per parameter. The solid and the fluid value of
a parameter share a panel: xinterp_slice leaves 0 at the points of the other
material. Each panel's colour scale is symmetric, -c .. +c with 0 white, where c is
the --clip percentile of |K| over the slice's non-zero points (default 99; 100 is
max|K|): the source and receiver singularities would otherwise set the scale and
leave the rest white. Values beyond c take the end colours (arrows on the colorbar).
The kernels vanish in the absorbing layers, which therefore stay white.

Before plotting, each material's kernel is smoothed with a Gaussian of standard
deviation --smooth (model length units; default 1% of the slice width, 0 for none),
a normalised convolution over that material's points only, so nothing is smeared
across the fluid-solid interface or into the absorbing layers.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

SLICE = 'SLICE'
PARAMS = ('rho', 'kappa', 'mu')
MATERIALS = ('solid', 'fluid')       # the kernel groups, IO::MATERIAL_TYPE_NAMES
LABEL = {'rho': r'$K_{\rho}$', 'kappa': r'$K_{\kappa}$', 'mu': r'$K_{\mu}$'}


def _locations(pattern):
    """(x, y, z) of each 'location xs = .. ys = .. zs = ..' line, every matching file"""
    pts, seen = [], set()
    for fn in sorted(glob.glob(pattern)):
        for line in open(fn):
            m = re.search(r'xs\s*=\s*(\S+)\s+ys\s*=\s*(\S+)\s+zs\s*=\s*(\S+)', line)
            if m:
                p = tuple(float(v) for v in m.groups())
                if p not in seen:
                    seen.add(p)
                    pts.append(p)
    return pts


def profile(args):
    import h5py
    os.makedirs(SLICE, exist_ok=True)
    src = _locations('OUTPUT_FILES/output_sources_*.dat')
    rec = _locations('OUTPUT_FILES/output_receivers_*.dat')
    if not src:
        raise SystemExit('no OUTPUT_FILES/output_sources_*.dat: run step1 first')
    c = np.array(src[0])

    with h5py.File('OUTPUT_FILES/mesh.h5', 'r') as f:
        xyz = f['globcoord'][:]
        types = f['elem_mat_type'][:]
        skel = f['skelcoord'][:]
    lo, hi = xyz.min(0), xyz.max(0)
    pad = 1e-3 * (hi - lo)
    lo, hi = lo + pad, hi - pad

    # the horizontal line through the source, clipped to the box
    az = np.deg2rad(args.azimuth)
    u = np.array([np.cos(az), np.sin(az)])
    smin, smax = -np.inf, np.inf
    for i in range(2):
        if abs(u[i]) > 1e-12:
            a, b = sorted(((lo[i] - c[i]) / u[i], (hi[i] - c[i]) / u[i]))
            smin, smax = max(smin, a), min(smax, b)
    ns = args.n
    nz = max(2, int(round(ns * (hi[2] - lo[2]) / (smax - smin))))
    s = np.linspace(smin, smax, ns)
    z = np.linspace(lo[2], hi[2], nz)
    S, Z = np.meshgrid(s, z, indexing='ij')
    X, Y = c[0] + S * u[0], c[1] + S * u[1]
    np.savetxt(f'{SLICE}/profile.txt', np.c_[X.ravel(), Y.ravel(), Z.ravel()], fmt='%.6f')

    # stations within 2% of the slice width of the plane, projected onto it
    tol = 0.02 * (smax - smin)
    near = []
    for r in rec:
        d = np.array(r[:2]) - c[:2]
        off = abs(-d[0] * u[1] + d[1] * u[0])
        if off < tol:
            near.append([float(d @ u), r[2]])
    # top of the solid where a fluid lies on it (the fluid-solid interface)
    interface = None
    if len(np.unique(types)) > 1:
        interface = float(skel[types == 1][:, :, 2].max())

    json.dump(dict(azimuth=args.azimuth, source=c.tolist(), ns=ns, nz=nz,
                   s=[float(smin), float(smax)], z=[float(lo[2]), float(hi[2])],
                   stations=near, interface=interface),
              open(f'{SLICE}/geom.json', 'w'), indent=1)

    names = []
    for m in ('l2', 'cc'):
        fn = f'KL/frechet_{m}.h5'
        if not os.path.exists(fn):
            continue
        with h5py.File(fn, 'r') as kin:
            for grp in MATERIALS:
                if grp not in kin:
                    continue
                for p in PARAMS:
                    if p in kin[grp]:
                        names.append(f'{m} {grp}/{p}')
    open(f'{SLICE}/names.txt', 'w').write('\n'.join(names) + '\n')
    print(f'profile: {ns} x {nz} points, azimuth {args.azimuth} deg, '
          f'{len(near)} station(s) near the plane; {len(names)} kernels')


def _white_centred(name='RdBu_r'):
    """the colormap with its middle replaced by pure white"""
    import matplotlib as mpl
    base = mpl.colormaps[name].resampled(256)(np.linspace(0, 1, 256))
    base[127:129] = (1, 1, 1, 1)
    return mpl.colors.LinearSegmentedColormap.from_list(name + '_w', base)


def _smooth(k, mask, sigma):
    """Gaussian smoothing of k over the points of mask, sigma = (rows, columns) points"""
    from scipy.ndimage import gaussian_filter
    m = mask.astype(float)
    num = gaussian_filter(k * m, sigma, mode='constant')
    den = gaussian_filter(m, sigma, mode='constant')
    out = np.zeros_like(k)
    ok = mask & (den > 1e-12)
    out[ok] = num[ok] / den[ok]
    return out


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    g = json.load(open(f'{SLICE}/geom.json'))
    ns, nz = g['ns'], g['nz']
    extent = (g['s'][0], g['s'][1], g['z'][0], g['z'][1])
    cmap = _white_centred()
    case = os.path.basename(os.getcwd())
    width_s = extent[1] - extent[0]
    sig = 0.01 * width_s if args.smooth is None else args.smooth
    ds, dz = width_s / (ns - 1), (extent[3] - extent[2]) / (nz - 1)

    for m in ('l2', 'cc'):
        fields = {}
        for p in PARAMS:
            parts = [f'{SLICE}/{m}/{grp}/{p}.out' for grp in MATERIALS]
            parts = [fn for fn in parts if os.path.exists(fn)]
            if not parts:
                continue
            k = 0.
            for fn in parts:
                kg = np.loadtxt(fn, usecols=3).reshape(ns, nz).T    # rows z, columns s
                if sig > 0:
                    kg = _smooth(kg, kg != 0, (sig / dz, sig / ds))
                k = k + kg
            fields[p] = k
        if not fields:
            continue

        width = 4.6 * len(fields)
        aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])
        fig, axes = plt.subplots(1, len(fields), figsize=(width, 1.0 + 3.8 * aspect + 0.9),
                                 squeeze=False, constrained_layout=True)
        for ax, (p, k) in zip(axes[0], fields.items()):
            nz_ = np.abs(k[k != 0])
            vmax = float(np.percentile(nz_, args.clip)) if nz_.size else 1.0
            vmax = vmax or 1.0
            im = ax.imshow(k, origin='lower', extent=extent, cmap=cmap,
                           vmin=-vmax, vmax=vmax, interpolation='bilinear')
            if g['interface'] is not None:
                ax.axhline(g['interface'], color='0.3', lw=0.8, ls='--')
            ax.plot(0.0, g['source'][2], '*', ms=13, mfc='gold', mec='k', mew=0.7)
            for s, z in g['stations']:
                ax.plot(s, z, 'v', ms=9, mfc='crimson', mec='k', mew=0.7, clip_on=False)
            ax.set_title(LABEL[p])
            ax.set_xlabel(f"distance along azimuth {g['azimuth']:g} deg from the source")
            ax.set_ylabel('z')
            ax.set_aspect('equal')
            cb = fig.colorbar(im, ax=ax, orientation='horizontal', shrink=0.85, pad=0.02,
                              extend='both' if args.clip < 100 else 'neither')
            cb.formatter.set_powerlimits((-2, 2))
            cb.update_ticks()
        clip = '' if args.clip >= 100 else f', colour scale clipped at the {args.clip:g}th percentile of |K|'
        smooth = f', Gaussian smoothing sigma = {sig:.3g}' if sig > 0 else ''
        fig.suptitle(f'{case}: {m} misfit kernels, vertical slice through the source\n'
                     f'{(smooth + clip)[2:]}', fontsize=10)
        fig.savefig(f'kernels_{m}.png', dpi=150)
        plt.close(fig)
        print(f'kernels_{m}.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('profile')
    a.add_argument('--azimuth', type=float, default=0.0)
    a.add_argument('--n', type=int, default=401, help='points along the slice')
    a.set_defaults(func=profile)
    b = sub.add_parser('plot')
    b.add_argument('--clip', type=float, default=99.0,
                   help='percentile of |K| at which the symmetric colour scale ends')
    b.add_argument('--smooth', type=float, default=None,
                   help='Gaussian sigma, model length units (default 1%% of the slice '
                        'width, 0: none)')
    b.set_defaults(func=plot)
    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
