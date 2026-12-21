#!/usr/bin/env python3
"""Misfit between synthetic and observed seismograms, and the adjoint sources an
adjoint run (xfwd_el / xfwd_ac / xasi / xtasi --adjoint) reads.

  python3 misfit.py --type l2|cc --syn OUTPUT_FILES/seismograms_el.h5 --obs OBS/seismograms_el.h5
                    [--measure semd|semv|sema|semp|semt] [--tmin t --tmax t --taper t]
                    [--max_lag t] [--min_energy f] [--components XYZ] [--implicit]
                    [--out OUTPUT_FILES]
  python3 misfit.py --selftest

Both files are solver output (h5 or bin, the same format). The adjoint sources are
written in that format, in the layout the solver reads for the same seismograms.format:
<out>/seismograms_adj_<el|ac>.h5 (dataset "NET.STA/BX?"), or <out>/NET.STA.BX?.adj.bin
(npts pairs time, value). A temperature (semt, OUTPUT_FILES/seismograms_heat.h5, datasets
"NET.STA.T", theta = T - T0) goes to <out>/seismograms_adj_heat.h5 in the same flat layout; that file
is h5 only. The misfit of every trace and the total go to <out>/misfit.txt
("# total <chi>").

Misfits of one trace, synthetic s and data d sampled at t_i = t0 + i dt, window w:

  l2  chi = 1/2 sum w^2 (s - d)^2 dt,  g = w^2 (s - d)
  cc  chi = 1/2 dT^2, dT the lag of the largest correlation of w s with w d
      (dT > 0: the data arrive later). The lag is refined below a sample by Newton's
      method on a natural cubic spline D of the windowed data, and g is the exact
      derivative of that measurement, g = -dT w D'(t + dT) / sum s D''(t + dT) dt,
      which tends to dT s' / int s'^2 dt for a small shift.

g = dchi/ds per unit time. It is converted to what the solver's adjoint run reads:
dchi/du for the solid (semd: g, semv: -dg/dt, sema: d2g/dt2), and -d2g/dt2 for a
pressure (semp): P = -chi.., and the fluid's adjoint run integrates the adjoint
potential itself (src/adjoint/AcousticKernel.hpp), and g itself for a temperature
(semt). A pressure also gets g itself as component BXR, which xtasi --adjoint reads
instead of BXP (its adjoint run takes the residual, not its derivative), and xgasi
--adjoint for the q.g part of its Lagrangian pressure (src/solver/GASI/io.cpp). The
files are in physical units; the solver converts them to its own.

--implicit is for xtasi, whose velocity and acceleration are those of the implicit
Newmark scheme, v = D u and a = D v with v_n = 2/dt (u_n - u_{n-1}) - v_{n-1} from rest:
semv is then converted by D^T and sema by D^T D^T, the exact transposes, instead of the
centred differences. It changes no other measure.

xwestervelt records the pressure itself (seismograms_wv, told apart by the file name)
and its 'A' run integrates the PDF's multiplier, whose source is the residual: there
the adjoint source is g itself, written to <out>/seismograms_adj_wv.h5 (dataset
"NET.STA/BXP"), or <out>/NET.STA.BXP.wv.adj.bin, physical units (Pa per the misfit's
own scaling); the solver multiplies it by scale_pressure * scale_t.

The adjoint source must vanish, with its slope, at the end of the record, where the
adjoint run starts from rest: that is the adjoint field's terminal state only for
such a source (xtasi has no such condition). Without a window the whole record is used, with cosine tapers on its
first and last 5%.

A negative number in scientific notation needs the "=" form: --tmin=-1e1.
"""
import argparse
import os
import sys

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

MEASURES = ('semd', 'semv', 'sema', 'semp', 'semt')


# --------------------------------------------------------------------------------------
# misfits of one trace

def cosine_window(n, t0, dt, tmin, tmax, taper):
    """1 on [tmin,tmax] with cosine tapers of `taper` inside each end, 0 outside;
    tmax <= tmin means 1 everywhere"""
    w = np.ones(n)
    if not tmax > tmin:
        return w
    t = t0 + dt * np.arange(n)
    w[(t < tmin) | (t > tmax)] = 0.
    if taper > 0:
        lo = (t >= tmin) & (t < tmin + taper)
        hi = (t <= tmax) & (t > tmax - taper) & ~lo
        w[lo] = 0.5 - 0.5 * np.cos(np.pi * (t[lo] - tmin) / taper)
        w[hi] = 0.5 - 0.5 * np.cos(np.pi * (tmax - t[hi]) / taper)
    return w


def l2(s, d, dt, w):
    """chi, g of the waveform misfit"""
    r = s - d
    return 0.5 * np.sum(w * w * r * r) * dt, w * w * r


def cc(s, d, dt, w, max_lag):
    """chi, g, dT of the cross-correlation traveltime misfit; raises ValueError when
    the correlation has no maximum near its largest integer-lag value"""
    n = len(s)
    s, d = w * s, w * d
    if not np.any(s) or not np.any(d):
        return 0., np.zeros(n), 0.
    K = int(np.ceil(max_lag / dt)) if max_lag > 0 else n // 2
    K = min(K, n - 1)

    # integer lag of the largest correlation sum_i s_i d_{i+k}, the first one if tied
    c = np.correlate(d, s, mode='full')[n - 1 - K:n + K]
    kbest = int(np.argmax(c)) - K

    # natural spline of the data padded with K+4 zeros each side, so it reaches zero
    # before its ends wherever t_i + tau can go
    pad = K + 4
    dp = np.concatenate([np.zeros(pad), d, np.zeros(pad)])
    D = CubicSpline(dt * np.arange(-pad, n + pad), dp, bc_type='natural')
    D1, D2 = D.derivative(1), D.derivative(2)
    t = dt * np.arange(n)

    def F(tau):    # Gamma'(tau) and Gamma''(tau)
        return np.sum(s * D1(t + tau)) * dt, np.sum(s * D2(t + tau)) * dt

    # Newton on Gamma' = 0 from the integer lag, steps of at most a sample
    tau = kbest * dt
    for _ in range(50):
        f, fp = F(tau)
        if not fp < 0:
            break
        step = min(max(-f / fp, -dt), dt)
        tau += step
        if abs(step) < 1e-13 * dt:
            break
    f, fp = F(tau)
    if not fp < 0:
        raise ValueError('the correlation has no maximum near the integer lag')
    g = -tau * D1(t + tau) / fp * w
    return 0.5 * tau * tau, g, tau


def newmark_rate_transpose(g, dt):
    """D^T g, D the velocity of the average-acceleration Newmark scheme from rest"""
    y, out = 0., np.zeros(len(g))
    nxt = 0.
    for n in range(len(g) - 1, -1, -1):
        y = 2. / dt * (float(g[n]) - nxt) - y
        nxt = float(g[n])
        out[n] = y
    return out


def adjoint_source_for_solver(g, dt, measure, implicit=False):
    """g = dchi/d(measurement) -> the adjoint source the solver reads (g = 0 beyond the
    record, second-order central differences; with implicit, the Newmark scheme's own
    velocity and acceleration)"""
    if implicit and measure in ('semv', 'sema'):
        g = newmark_rate_transpose(g, dt)
        return g if measure == 'semv' else newmark_rate_transpose(g, dt)
    gp = np.concatenate([[0.], g, [0.]])
    if measure in ('semd', 'semt'):
        return g.copy()
    if measure == 'semv':
        return -(gp[2:] - gp[:-2]) / (2 * dt)
    if measure == 'sema':
        return (gp[2:] - 2 * g + gp[:-2]) / (dt * dt)
    if measure == 'semp':
        return -(gp[2:] - 2 * g + gp[:-2]) / (dt * dt)
    raise ValueError(f'measure should be one of {MEASURES}, got {measure}')


# --------------------------------------------------------------------------------------
# seismogram files

def _read_bin(filename):
    """header [dt, t0 (Real), npts, nrecvs, it_begin (int32)], then records
    [namelen (int32)][name][npts Real]; Real is float32 or float64 as built, told
    apart by which one parses the file to its end"""
    raw = open(filename, 'rb').read()
    for real in (np.float32, np.float64):
        R = np.dtype(real).itemsize
        try:
            dt, t0 = np.frombuffer(raw, real, 2, 0)
            npts = int(np.frombuffer(raw, np.int32, 1, 2 * R)[0])
            pos, traces = 2 * R + 12, {}
            while pos < len(raw) and npts > 0:
                ln = int(np.frombuffer(raw, np.int32, 1, pos)[0])
                if ln <= 0 or ln > 256:
                    raise ValueError
                name = raw[pos + 4:pos + 4 + ln].decode()
                pos += 4 + ln
                traces[name] = np.frombuffer(raw, real, npts, pos).astype(np.float64)
                pos += npts * R
            if pos == len(raw) and npts > 0:
                return float(dt), float(t0), npts, traces, real
        except (ValueError, UnicodeDecodeError):
            continue
    raise ValueError(f'{filename} is not a seismogram file of float32 or float64')


def read_seismograms(filename):
    """dt, t0, npts, {trace name: samples (float64)}, Real dtype of the file"""
    if filename.endswith('.h5'):
        with h5py.File(filename, 'r') as f:
            dt = float(np.ravel(f.attrs['header/delta'])[0])
            t0 = float(np.ravel(f.attrs['header/t0'])[0])
            npts = int(np.ravel(f.attrs['header/npts'])[0])
            traces, real = {}, np.float32
            for name, obj in f.items():
                if isinstance(obj, h5py.Dataset):
                    traces[name] = np.asarray(obj[:], np.float64).reshape(-1)[:npts]
                    real = obj.dtype.type
        return dt, t0, npts, traces, real
    if filename.endswith('.bin'):
        return _read_bin(filename)
    raise ValueError(f'{filename} is neither .h5 nor .bin')


def write_adjoint_sources(out_dir, suffix, as_h5, t0, dt, sources, real):
    """sources: station -> {component: trace}; suffix ac/el/heat/wv"""
    if suffix == 'heat':
        # the heat solver's layout: one flat dataset NET.STA.T per receiver
        with h5py.File(os.path.join(out_dir, 'seismograms_adj_heat.h5'), 'w') as f:
            for sta, comps in sources.items():
                f.create_dataset(sta + '.T', data=np.asarray(comps['T'], real).reshape(-1))
        return
    if as_h5:
        with h5py.File(os.path.join(out_dir, f'seismograms_adj_{suffix}.h5'), 'w') as f:
            for sta, comps in sources.items():
                grp = f.create_group(sta)
                for comp, tr in comps.items():
                    grp.create_dataset(comp, data=np.asarray(tr, real).reshape(-1, 1))
        return
    for sta, comps in sources.items():
        for comp, tr in comps.items():
            buf = np.empty((len(tr), 2), real)
            buf[:, 0] = t0 + dt * np.arange(len(tr))
            buf[:, 1] = tr
            tag = '.wv' if suffix == 'wv' else ''     # xwestervelt's own file names
            buf.tofile(os.path.join(out_dir, f'{sta}.{comp}{tag}.adj.bin'))


# --------------------------------------------------------------------------------------

def run(a):
    syn_dt, t0, npts, syn, real = read_seismograms(a.syn)
    obs_dt, _, obs_npts, obs, _ = read_seismograms(a.obs)
    if npts != obs_npts or abs(syn_dt - obs_dt) > 1e-6 * syn_dt:
        sys.exit(f'misfit.py: --syn has npts {npts} dt {syn_dt}, --obs npts {obs_npts} dt {obs_dt}')
    dt = syn_dt

    measure = a.measure
    if measure is None:    # pressure for the fluid file, temperature for the heat file,
                           # displacement otherwise
        if any(k.endswith('.semp') for k in syn):
            measure = 'semp'
        elif any(k.endswith('.T') for k in syn):
            measure = 'semt'
        else:
            measure = 'semd'
    fluid = measure == 'semp'
    heat = measure == 'semt'
    # xwestervelt: the pressure is the unknown, the adjoint source the residual itself
    westervelt = fluid and os.path.basename(a.syn).startswith('seismograms_wv')
    suffix = '.T' if heat else '.' + measure

    t_end = t0 + (npts - 1) * dt
    tmin, tmax, taper = a.tmin, a.tmax, a.taper
    if not tmax > tmin:
        tmin, tmax = t0, t_end
        if not taper > 0:
            taper = 0.05 * (t_end - t0)
    elif tmax >= t_end and not taper > 0:
        print('misfit.py: warning: the window reaches the end of the record without a taper; '
              'the fluid kappa kernel needs the adjoint source to vanish there')
    w = cosine_window(npts, t0, dt, tmin, tmax, taper)

    names = sorted(k for k in syn if k.endswith(suffix) and len(k) > len(suffix))
    if a.components and not heat:
        # only these components (the last letter of NET.STA.BH?); the others get a zero
        # adjoint source, below
        names = [k for k in names if k[-len(suffix) - 1] in a.components.upper()]
    if not names:
        sys.exit(f'misfit.py: no {suffix} trace in {a.syn}')
    missing = [k for k in names if k not in obs]
    if missing:
        sys.exit(f'misfit.py: trace {missing[0]} is not in --obs')

    # A traveltime is not defined on a trace that carries no signal, e.g. a component
    # on a nodal plane of the source: cc skips the traces whose windowed energy is
    # below --min_energy of the largest one, and those with no correlation maximum.
    energy = lambda x: np.sum((w * x) ** 2)
    emax = max(energy(syn[k]) for k in names)

    total, nskipped, lines, sources = 0., 0, [], {}
    for name in names:
        s, d = syn[name], obs[name]
        # NET.STA.BHX.semd -> station NET.STA, component letter X (P for pressure);
        # NET.STA.T -> station NET.STA, component T
        stem = name[:-len(suffix)]
        if heat:
            sta, comp = stem, 'T'
        else:
            sta, comp = stem[:stem.rfind('.')], stem[-1]
        if a.type == 'l2':
            chi, g = l2(s, d, dt, w)
            lines.append(f'{name} {chi:.9e}')
        else:
            why = None
            if energy(s) < a.min_energy * emax or energy(d) < a.min_energy * emax:
                why = 'too little energy'
            else:
                try:
                    chi, g, dT = cc(s, d, dt, w, a.max_lag)
                except ValueError as e:
                    why = str(e)
            if why is not None:
                print(f'misfit.py: cc skips {name}: {why}')
                lines.append(f'{name} skipped')
                chi, g = 0., np.zeros(npts)
                nskipped += 1
            else:
                lines.append(f'{name} {chi:.9e} {dT:.9e}')
        total += chi
        sources.setdefault(sta, {})[comp if heat else 'BX' + comp] = \
            g.copy() if westervelt else adjoint_source_for_solver(g, dt, measure, a.implicit)
        if fluid and not westervelt:
            # the residual itself, what xtasi reads, and for GASI: its Lagrangian
            # pressure p = q.g - chi.. has a q.g part whose adjoint load is r, not
            # -d2r/dt2 (xgasi --adjoint)
            sources[sta]['BXR'] = g.copy()

    # a solid receiver needs all three components, zero where nothing was measured
    if not fluid and not heat:
        for comps in sources.values():
            for c in ('BXX', 'BXY', 'BXZ'):
                comps.setdefault(c, np.zeros(npts))
    as_h5 = a.syn.endswith('.h5')
    write_adjoint_sources(a.out, 'heat' if heat else 'wv' if westervelt else 'ac' if fluid else 'el',
                          as_h5, t0, dt, sources, real)

    with open(os.path.join(a.out, 'misfit.txt'), 'w') as fp:
        fp.write(f'# type {a.type} measure {measure} ntraces {len(names)} skipped {nskipped}\n')
        fp.write(f'# total {total:.9e}\n')
        fp.write('\n'.join(lines) + '\n')
    print(f'misfit ({a.type}, {measure}): {len(names)} traces, total chi = {total:.9e}')
    print(f'adjoint sources written to {a.out} ({"h5" if as_h5 else "bin"})')


# --------------------------------------------------------------------------------------

def selftest():
    """each misfit's g against central differences of itself, d chi = sum g ds dt"""
    N, DT = 600, 0.01

    def pulse(tc, f0, amp=1.):
        x = np.pi * f0 * (DT * np.arange(N) - tc)
        return amp * (1 - 2 * x * x) * np.exp(-x * x)

    def check(name, chi_of, s, g, tol):
        gmax, worst = np.max(np.abs(g)), 0.
        for j in range(0, N, 7):
            h = 1e-4 * (abs(s[j]) + 1e-2)
            sp, sm = s.copy(), s.copy()
            sp[j] += h
            sm[j] -= h
            fd = (chi_of(sp) - chi_of(sm)) / (2 * h)
            worst = max(worst, abs(fd - g[j] * DT) / (gmax * DT))
        print(f'{name}: max |fd - g dt| / max|g dt| = {worst:.2e} (tol {tol:.0e})')
        return worst <= tol

    ok = True
    s, d = pulse(2.0, 2.0), pulse(2.1, 2.0, 0.8)
    w = cosine_window(N, 0., DT, 0.5, 5.0, 0.5)
    _, g = l2(s, d, DT, w)
    ok &= check('l2 gradient', lambda x: l2(x, d, DT, w)[0], s, g, 1e-6)

    _, _, dT = cc(pulse(2.0, 2.0), pulse(2.0437, 2.0), DT, np.ones(N), 0.5)
    print(f'cc shift: dT = {dT:.6f}, expected 0.0437')
    ok &= abs(dT - 0.0437) < 2e-4

    d = pulse(2.0731, 2.0, 1.3)
    w = cosine_window(N, 0., DT, 0.8, 4.5, 0.4)
    _, g, _ = cc(s, d, DT, w, 0.5)
    ok &= check('cc gradient', lambda x: cc(x, d, DT, w, 0.5)[0], s, g, 1e-4)

    # sum h (D s) = sum (D^T h) s for the velocity and acceleration conversions
    s, h = pulse(2.0, 3.0), pulse(3.0, 2.0)
    sp = np.concatenate([[0.], s, [0.]])
    ds, d2s = (sp[2:] - sp[:-2]) / (2 * DT), (sp[2:] - 2 * s + sp[:-2]) / DT ** 2
    for m, ds_ in (('semv', ds), ('sema', d2s)):
        lhs, rhs = np.dot(h, ds_), np.dot(adjoint_source_for_solver(h, DT, m), s)
        print(f'{m} conversion: {lhs:.12e} vs {rhs:.12e}')
        ok &= abs(lhs - rhs) <= 1e-9 * abs(lhs)
    # the same for the implicit scheme, with random series: no smoothness, no taper
    rng = np.random.default_rng(0)
    u, r = rng.standard_normal(N), rng.standard_normal(N)
    v, a = np.zeros(N), np.zeros(N)
    for n in range(N):
        up, vp, ap = (u[n - 1], v[n - 1], a[n - 1]) if n > 0 else (0., 0., 0.)
        v[n] = 2. / DT * (u[n] - up) - vp
        a[n] = 2. / DT * (v[n] - vp) - ap
    for m, w_ in (('semv', v), ('sema', a)):
        lhs, rhs = np.dot(r, w_), np.dot(adjoint_source_for_solver(r, DT, m, True), u)
        size = np.linalg.norm(r) * np.linalg.norm(w_)
        print(f'{m} conversion, --implicit: {lhs:.12e} vs {rhs:.12e}')
        ok &= abs(lhs - rhs) <= 1e-9 * size
    lhs, rhs = -np.dot(h, d2s), np.dot(adjoint_source_for_solver(h, DT, 'semp'), s)
    print(f'semp conversion: {lhs:.12e} vs {rhs:.12e}')
    ok &= abs(lhs - rhs) <= 1e-9 * abs(lhs)
    print('selftest', 'OK' if ok else 'FAILED')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--type', choices=('l2', 'cc'), help='waveform or cross-correlation traveltime')
    p.add_argument('--syn', help='synthetic seismograms, OUTPUT_FILES/seismograms_<el|ac>.{h5,bin} '
                                 'or seismograms_heat.h5')
    p.add_argument('--obs', help='observed seismograms, same format and receivers')
    p.add_argument('--measure', choices=MEASURES,
                   help='seismogram compared (default semp for a fluid file, semt for the '
                        'heat file, semd otherwise)')
    p.add_argument('--tmin', type=float, default=0., help='window start, s')
    p.add_argument('--tmax', type=float, default=0.,
                   help='window end, s (default: the whole record, tapered on its first and last 5%%)')
    p.add_argument('--taper', type=float, default=0., help='cosine taper at each end of the window, s')
    p.add_argument('--max_lag', type=float, default=0.,
                   help='cc: largest traveltime difference searched, s (default half the record)')
    p.add_argument('--min_energy', type=float, default=1e-4,
                   help='cc: skip traces with less windowed energy than this fraction of the largest')
    p.add_argument('--components', default='',
                   help='solid: use only these components, e.g. Z (default all)')
    p.add_argument('--implicit', action='store_true',
                   help='seismograms of xtasi: exact semv/sema adjoint sources for its implicit scheme')
    p.add_argument('--out', default='OUTPUT_FILES', help='directory of the adjoint sources and misfit.txt')
    p.add_argument('--selftest', action='store_true', help='check the misfits against central differences')
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not (a.type and a.syn and a.obs):
        p.error('--type, --syn and --obs are required')
    run(a)


if __name__ == '__main__':
    main()
