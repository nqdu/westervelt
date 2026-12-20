#!/usr/bin/env python3
"""Helpers of the adjoint finite-difference test (run.sh).

  perturb  database.h5 -> database.h5 with ln(m) += eps * b(x) for one parameter
  predict  sum over GLL points of K(x) b(x) dV, the kernel's prediction of d chi / d eps
  misfit   the total misfit of a misfit.py run (misfit.txt)
  compare  kernel prediction against the central difference of the misfit
  checktable  every comparison of a run, with a floor relative to the largest one
  diffkl   relative difference of two kernel files, e.g. two adjoint.save_state modes
  finite   every kernel of a file is finite and not identically zero
  checksls the Python attenuation factors reproduce the database's (Q kernels)
  setcfg   set one key of a config.yaml, e.g. adjoint.save_state.type checkpointing
  total    write "# total <sum>" of several misfit.txt files, for a coupled solver

Q kernels (Qmu, Qkappa) are with respect to Q^-1, so their perturbation is
additive, Q^-1 += eps b, and rebuilds the attenuation factors the solver reads.
The Westervelt beta kernel (fluid/beta) is with respect to beta itself (beta = 0
is a linear fluid), so its perturbation is additive too, beta += eps b. For a
power-law fluid (fluid/alpha0 present) a perturbation of rho, kappa or alpha0
(all ln) rebuilds the stored scale_kappa / Dfactor_k / Qkinv, which depend on them.

b(x) is a Gaussian bump exp(-|x - c|^2 / r^2), zero in the absorbing layer, sampled at
the GLL points of the elements of one material. Elements of a material appear in the
database and kernel files in the order the mesh lists them, rank after rank, so the
mesh rows of that material type, in order, line up with them. The heat group (TASI)
spans every element, in mesh order; its conductivity xkappa_T has three components per
point, which are perturbed together by the same bump.
"""
import argparse
import sys

import h5py
import numpy as np

# GLL weights of the 5-point rule, q = i + 5 j + 25 k
_WGLL = np.array([0.1, 49. / 90., 32. / 45., 49. / 90., 0.1])
WGLL3 = np.einsum('k,j,i->kji', _WGLL, _WGLL, _WGLL).reshape(-1)

MAT_TYPE = {'fluid': 0, 'solid': 1}


def element_geometry(mesh_file, group):
    """coordinates (nspec,125,3), dV (nspec,125) and is_abs (nspec) of one material"""
    with h5py.File(mesh_file, 'r') as f:
        L = float(np.asarray(f.attrs['SCALE_LENGTH']).ravel()[0])
        nel = np.asarray(f['nelmnts'][:]).ravel()
        ndof = np.asarray(f['ndof'][:]).ravel()
        mat = f['elem_mat_type'][:]
        conn = f['connectivity'][:]
        jac = f['jacodet'][:].astype(np.float64)
        xyz = f['globcoord'][:].astype(np.float64)
        is_abs = f['is_abs'][:]
    rank_of = np.repeat(np.arange(len(nel)), nel)
    node_off = np.concatenate([[0], np.cumsum(ndof)[:-1]])
    sel = np.arange(len(mat)) if group == 'heat' else np.nonzero(mat == MAT_TYPE[group])[0]
    nodes = conn[sel] + node_off[rank_of[sel]][:, None]
    coords = xyz[nodes]
    dV = jac[sel] * WGLL3[None, :] * L ** 3
    return coords, dV, is_abs[sel].astype(bool)


def bump(coords, is_abs, center, radius):
    r2 = np.sum((coords - np.asarray(center)[None, None, :]) ** 2, axis=2)
    b = np.exp(-r2 / radius ** 2)
    b[is_abs, :] = 0.
    return b


# kernel name of a Q kernel -> (database Q^-1 array, scale array, Dfactor array, is_modulus)
Q_PARAMS = {
    ('solid', 'Qkappa'): ('Qkinv', 'scale_kappa', 'Dfactor_k', True),
    ('solid', 'Qmu'): ('Qminv', 'scale_mu', 'Dfactor_m', True),
    ('fluid', 'Qkappa'): ('Qkinv', 'scale_kappa', 'Dfactor_k', False),
}


def sls_factors(qinv, tau_ref, om_ref, f_ref, fmin, fmax, is_modulus):
    """scale and Dfactor of set_sls_model() (src/database/attenuation_model.cpp)"""
    sgn = 1. if is_modulus else -1.
    tau_ref = sgn * np.asarray(tau_ref, dtype=np.float64)
    om_ref = np.asarray(om_ref, dtype=np.float64)
    om_c = 2 * np.pi * np.sqrt(fmin * fmax)
    log_ratio = np.log(om_c / (2 * np.pi * f_ref))
    x = om_c / om_ref
    band_kernel = x * x / (1 + x * x)
    # get_sls_model(): the corrected coefficients tau_p at this Q
    delta = np.ones_like(qinv)
    half_prev = np.zeros_like(qinv)
    tau = []
    for p in range(len(tau_ref)):
        t = tau_ref[p] * qinv
        half = 0.5 * t
        delta = delta * (1 + half_prev) / np.maximum(1 - half, 1e-3)
        tau.append(delta * t)
        half_prev = half
    disp = 1 + 2 / np.pi * qinv * log_ratio
    if not is_modulus:
        disp = 1 / disp
    band = 1 + sum(tp * bk for tp, bk in zip(tau, band_kernel))
    relaxed = disp / band
    scale = relaxed * (1 + sum(tau))
    dfac = np.stack([-relaxed * tp * om for tp, om in zip(tau, om_ref)], axis=1)
    return scale, dfac


# kernels with respect to the parameter itself rather than its logarithm
ADDITIVE_PARAMS = {('fluid', 'beta')}


def powerlaw_factors(g, alpha0, rho, kappa):
    """scale_kappa, Dfactor_k and Qkinv of a power-law fluid, set_powerlaw_model()
    (src/database/attenuation_model.cpp) in numpy: Westervelt.pdf (22), (23), (25), the
    complex inverse modulus of the power law matched at w_c. The database stores these
    factors and the solvers read them as stored (they are not recomputed from rho, kappa
    and alpha0 at start-up), so a perturbation of any of the three has to rebuild them."""
    attr = lambda k: np.asarray(g.attrs[k], np.float64).ravel()
    if int(attr('att_model')[0]) != 2:      # FluidAttModel::POWER_LAW
        sys.exit('the power-law fluid was calibrated by another version: rerun xgen_database')
    a0, wl = attr('tau_ref_sls'), attr('w_sls')
    f_ref, fmin, fmax, y0 = (float(attr(k)[0]) for k in ('f_ref_att', 'fmin_att', 'fmax_att', 'y0_att'))
    w0 = 2 * np.pi * f_ref
    wc = 2 * np.pi * np.sqrt(fmin * fmax)
    d, L = y0 - 1.0, np.log(wc / w0)
    # powerlaw_dispersion(y0, L), smooth through y0 = 1
    phi = 1.0 if d * L == 0 else np.expm1(d * L) / (d * L)
    t = 0.5 * np.pi * d
    sinc = 1.0 if t == 0 else np.sin(t) / t
    disp_c = -(2 / np.pi) * L * np.cos(t) * phi / sinc
    loss_c = np.exp(d * L)
    B = np.sum(a0 * wc * wl / (wl ** 2 + wc ** 2))
    V = np.sum(a0 * wl ** 2 / (wl ** 2 + wc ** 2))
    eps = alpha0 * np.sqrt(kappa / rho) / w0
    s_c, t_c = 1 + eps * disp_c, eps * loss_c
    G = 2 * s_c * t_c / B
    scale = s_c ** 2 - t_c ** 2 - G * V
    dfac = G[:, None, :] * (a0 * wl)[None, :, None]
    z = scale + np.sum(dfac / (wl[None, :, None] + 1j * w0), axis=1)
    return scale, dfac, -z.imag / z.real


def rebuild_powerlaw(g):
    """recompute the stored power-law factors from the stored rho, kappa, alpha0"""
    al, rh, ka = (g[n][:].astype(np.float64) for n in ('alpha0', 'rho', 'kappa'))
    scale, dfac, qkinv = powerlaw_factors(g, al, rh, ka)
    g['scale_kappa'][...] = scale.astype(g['scale_kappa'].dtype)
    g['Dfactor_k'][...] = dfac.astype(g['Dfactor_k'].dtype)
    g['Qkinv'][...] = qkinv.astype(g['Qkinv'].dtype)


def cmd_perturb(a):
    coords, _, is_abs = element_geometry(a.mesh, a.group)
    b = bump(coords, is_abs, a.center, a.radius)
    with h5py.File(a.db, 'r+') as f:
        g = f[a.group]
        if (a.group, a.param) in Q_PARAMS:
            # Q kernels are with respect to Q^-1 itself: Q^-1 += eps b, and the
            # attenuation factors the solver reads are rebuilt from it
            qname, sname, dname, is_mod = Q_PARAMS[(a.group, a.param)]
            qinv = g[qname][:].astype(np.float64) + a.eps * b
            attr = lambda k: np.asarray(g.attrs[k]).ravel()
            scale, dfac = sls_factors(qinv, attr('tau_ref_sls'), attr('w_sls'),
                                      float(attr('f_ref_att')[0]), float(attr('fmin_att')[0]),
                                      float(attr('fmax_att')[0]), is_mod)
            g[qname][...] = qinv.astype(g[qname].dtype)
            g[sname][...] = scale.astype(g[sname].dtype)
            g[dname][...] = dfac.astype(g[dname].dtype)
            return
        v = g[a.param][:].astype(np.float64)
        if (a.group, a.param) in ADDITIVE_PARAMS:
            g[a.param][...] = (v + a.eps * b).astype(g[a.param].dtype)
            return
        bb = b[:, None, :] if v.ndim == 3 else b    # xkappa_T: every component
        if v.shape[0] != b.shape[0] or v.shape[-1] != b.shape[-1]:
            sys.exit(f'{a.group}/{a.param} has shape {v.shape}, the mesh gives {b.shape}')
        g[a.param][...] = (v * np.exp(a.eps * bb)).astype(g[a.param].dtype)
        # a power-law fluid's factors depend on rho, kappa and alpha0 (through eps0)
        if a.group == 'fluid' and 'alpha0' in g and a.param in ('rho', 'kappa', 'alpha0'):
            rebuild_powerlaw(g)


def cmd_checksls(a):
    """the Python factors reproduce the database's own, before any perturbation"""
    worst = 0.
    with h5py.File(a.db, 'r') as f:
        if 'fluid' in f and 'alpha0' in f['fluid']:
            g = f['fluid']
            scale, dfac, _ = powerlaw_factors(g, *(g[n][:].astype(np.float64)
                                                   for n in ('alpha0', 'rho', 'kappa')))
            es = np.max(np.abs(scale - g['scale_kappa'][:])) / np.max(np.abs(scale))
            ed = np.max(np.abs(dfac - g['Dfactor_k'][:])) / max(np.max(np.abs(dfac)), 1e-300)
            print(f'fluid/scale_kappa {es:.1e}  fluid/Dfactor_k {ed:.1e} (power law)')
            worst = max(worst, es, ed)
        for (group, _), (qname, sname, dname, is_mod) in Q_PARAMS.items():
            if group not in f or qname not in f[group]:
                continue
            if 'alpha0' in f[group]:     # power law: its Qkinv is derived, checked above
                continue
            g = f[group]
            attr = lambda k: np.asarray(g.attrs[k]).ravel()
            scale, dfac = sls_factors(g[qname][:].astype(np.float64), attr('tau_ref_sls'),
                                      attr('w_sls'), float(attr('f_ref_att')[0]),
                                      float(attr('fmin_att')[0]), float(attr('fmax_att')[0]), is_mod)
            es = np.max(np.abs(scale - g[sname][:])) / np.max(np.abs(scale))
            ed = np.max(np.abs(dfac - g[dname][:])) / max(np.max(np.abs(dfac)), 1e-300)
            print(f'{group}/{sname} {es:.1e}  {group}/{dname} {ed:.1e}')
            worst = max(worst, es, ed)
    ok = worst < 1e-5
    print('checksls', 'OK' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def cmd_predict(a):
    coords, dV, is_abs = element_geometry(a.mesh, a.group)
    b = bump(coords, is_abs, a.center, a.radius)
    with h5py.File(a.kernel, 'r') as f:
        K = f[a.group + '/' + a.param][:].astype(np.float64)
    w = b * dV
    if K.ndim == 3:    # xkappa_T: the perturbation of every component
        w = w[:, None, :]
    print(f'{np.sum(K * w):.9e}')


def read_misfit(path):
    with open(path) as fp:
        for line in fp:
            if line.startswith('# total'):
                return float(line.split()[2])
    sys.exit(f'no total in {path}')


def cmd_misfit(a):
    print(f'{read_misfit(a.file):.9e}')


def cmd_compare(a):
    fd = (read_misfit(a.plus) - read_misfit(a.minus)) / (2 * a.eps)
    pred = a.predicted
    err = abs(pred - fd) / max(abs(fd), 1e-300)
    ok = err <= a.tol
    print(f'{a.label:<28s} kernel {pred:+.6e}  finite-difference {fd:+.6e}  '
          f'rel. error {err:.2e}  {"OK" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


def cmd_checktable(a):
    """compare every row of a table written by run.sh,
    <misfit> <label> <predicted> <chi+ file> <chi- file> <eps>, against its central
    difference. A row passes when |kernel - fd| <= max(tol |fd|, floor max|fd|), the
    maximum taken over the rows of the same misfit: a sensitivity hundreds of times
    smaller than the largest one has no meaningful relative error of its own."""
    rows = []
    with open(a.table) as fp:
        for line in fp:
            if line.strip():
                t, label, pred, plus, minus, eps = line.split()
                fd = (read_misfit(plus) - read_misfit(minus)) / (2 * float(eps))
                rows.append((t, label, float(pred), fd))
    fdmax = {}
    for t, _, _, fd in rows:
        fdmax[t] = max(fdmax.get(t, 0.), abs(fd))
    bad = 0
    for t, label, pred, fd in rows:
        err = abs(pred - fd)
        rel = err / max(abs(fd), 1e-300)
        bound = max(a.tol * abs(fd), a.floor * fdmax[t])
        ok = err <= bound
        why = '' if not ok or rel <= a.tol else f' (within {a.floor:g} of max|fd|)'
        print(f'{t} {label:<26s} kernel {pred:+.6e}  finite-difference {fd:+.6e}  '
              f'rel. error {rel:.2e}  {"OK" if ok else "FAIL"}{why}')
        bad += not ok
    sys.exit(1 if bad else 0)


def cmd_diffkl(a):
    """relative difference of two kernel files: max norm, or with --mesh the L1 norm
    weighted by the GLL volume, which a few singular points (receivers) cannot dominate"""
    worst = 0.
    with h5py.File(a.a, 'r') as fa, h5py.File(a.b, 'r') as fb:
        for group in ('solid', 'fluid', 'heat'):
            if group not in fa:
                continue
            dV = element_geometry(a.mesh, group)[1] if a.mesh else None
            for name in fa[group]:
                if name == 'nelmnts':
                    continue
                if name in a.skip:
                    print(f'{group}/{name:<8s} not compared')
                    continue
                ka = fa[group][name][:].astype(np.float64)
                kb = fb[group][name][:].astype(np.float64)
                if dV is None:
                    rel = np.max(np.abs(ka - kb)) / max(np.max(np.abs(ka)), 1e-300)
                    norm = 'max'
                else:
                    w = dV if ka.ndim == 2 else dV[:, None, :]
                    rel = np.sum(np.abs(ka - kb) * w) / max(np.sum(np.abs(ka) * w), 1e-300)
                    norm = 'L1'
                worst = max(worst, rel)
                print(f'{group}/{name:<8s} {norm} |diff|/|K| = {rel:.2e}')
    ok = worst <= a.tol
    print('diffkl', 'OK' if ok else 'FAIL', f'(tolerance {a.tol})')
    sys.exit(0 if ok else 1)


def cmd_finite(a):
    bad = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.dtype.kind == 'f':
            v = obj[:]
            mx = float(np.max(np.abs(v))) if v.size else 0.
            fin = bool(np.all(np.isfinite(v)))
            print(f'{name:<36s} max|K| = {mx:.3e}  finite = {fin}')
            if not fin or (v.size and mx == 0.):
                bad.append(name)

    with h5py.File(a.kernel, 'r') as f:
        f.visititems(visit)
    print('finite', 'OK' if not bad else 'FAIL ' + ' '.join(bad))
    sys.exit(0 if not bad else 1)


def cmd_setcfg(a):
    import yaml
    with open(a.file) as fp:
        cfg = yaml.safe_load(fp)
    node = cfg
    keys = a.key.split('.')
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = yaml.safe_load(a.value)
    with open(a.file, 'w') as fp:
        yaml.safe_dump(cfg, fp, sort_keys=False, default_flow_style=None)


def cmd_total(a):
    tot = sum(read_misfit(f) for f in a.files)
    with open(a.out, 'w') as fp:
        fp.write(f'# total {tot:.9e}\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def geo(q):
        q.add_argument('--mesh', required=True)
        q.add_argument('--group', required=True, choices=sorted(MAT_TYPE) + ['heat'])
        q.add_argument('--param', required=True)
        q.add_argument('--center', type=float, nargs=3, required=True)
        q.add_argument('--radius', type=float, required=True)

    q = sub.add_parser('perturb'); geo(q)
    q.add_argument('--db', required=True); q.add_argument('--eps', type=float, required=True)
    q.set_defaults(fn=cmd_perturb)

    q = sub.add_parser('predict'); geo(q)
    q.add_argument('--kernel', required=True)
    q.set_defaults(fn=cmd_predict)

    q = sub.add_parser('misfit'); q.add_argument('file'); q.set_defaults(fn=cmd_misfit)

    q = sub.add_parser('compare')
    q.add_argument('--label', required=True)
    q.add_argument('--predicted', type=float, required=True)
    q.add_argument('--plus', required=True); q.add_argument('--minus', required=True)
    q.add_argument('--eps', type=float, required=True); q.add_argument('--tol', type=float, default=0.05)
    q.set_defaults(fn=cmd_compare)

    q = sub.add_parser('checktable')
    q.add_argument('table'); q.add_argument('--tol', type=float, default=0.05)
    q.add_argument('--floor', type=float, default=0.01)
    q.set_defaults(fn=cmd_checktable)

    q = sub.add_parser('diffkl')
    q.add_argument('a'); q.add_argument('b'); q.add_argument('--tol', type=float, default=0.05)
    q.add_argument('--mesh', help='mesh.h5: volume-weighted L1 norm instead of the max norm')
    q.add_argument('--skip', nargs='*', default=[], help='kernel names left out, e.g. hess')
    q.set_defaults(fn=cmd_diffkl)

    q = sub.add_parser('finite'); q.add_argument('kernel'); q.set_defaults(fn=cmd_finite)

    q = sub.add_parser('checksls'); q.add_argument('db'); q.set_defaults(fn=cmd_checksls)

    q = sub.add_parser('setcfg')
    q.add_argument('file'); q.add_argument('key'); q.add_argument('value')
    q.set_defaults(fn=cmd_setcfg)

    q = sub.add_parser('total')
    q.add_argument('out'); q.add_argument('files', nargs='+')
    q.set_defaults(fn=cmd_total)

    a = p.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()
