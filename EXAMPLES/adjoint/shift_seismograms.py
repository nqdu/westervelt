#!/usr/bin/env python3
"""Time-shifted copy of a seismogram file, the "observed" data of the kernel examples.

    python3 ../shift_seismograms.py IN.h5 OUT.h5 --tshift TAU
    python3 ../shift_seismograms.py IN.h5 OUT.h5 --nshift N     # TAU = N samples

Every trace becomes d(t) = s(t - TAU): TAU > 0 makes the data arrive later, the sign
of the dT that misfit.py's cc measures. The shift is a phase shift of the trace's
FFT, zero-padded to at least twice its length so nothing wraps around, i.e. band
limited, exact for any TAU (for TAU = N samples it is the plain delay by N samples); the samples shifted in from outside the record are 0.
OUT is a copy of IN (h5 layout of misfit.py's read_seismograms: attributes
header/delta, header/t0, header/npts, one dataset per trace) with each dataset
overwritten in place, so the attributes, dtypes and shapes are those of IN.
"""
import argparse
import shutil

import h5py
import numpy as np


def shift(x, tau, dt):
    """x(t - tau) of the samples x, band-limited"""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n + abs(tau) / dt + 1)))
    w = 2 * np.pi * np.fft.rfftfreq(nfft, dt)
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.exp(-1j * w * tau), nfft)[:n]
    # the parts that came from outside the record are 0 up to round-off; make them 0
    k = int(np.floor(abs(tau) / dt))
    if tau > 0:
        y[:k] = 0.
    elif tau < 0 and k > 0:
        y[n - k:] = 0.
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('infile')
    ap.add_argument('outfile')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--tshift', type=float, help='seconds, > 0: later')
    g.add_argument('--nshift', type=int, help='samples of the seismograms, > 0: later')
    a = ap.parse_args()

    shutil.copyfile(a.infile, a.outfile)
    with h5py.File(a.outfile, 'r+') as f:
        dt = float(np.ravel(f.attrs['header/delta'])[0])
        npts = int(np.ravel(f.attrs['header/npts'])[0])
        if a.nshift is not None:
            a.tshift = a.nshift * dt
        ntr = 0
        for name, obj in f.items():
            if not isinstance(obj, h5py.Dataset):
                continue
            x = np.asarray(obj[:], np.float64).reshape(-1)
            x[:npts] = shift(x[:npts], a.tshift, dt)
            obj[...] = x.reshape(obj.shape).astype(obj.dtype)
            ntr += 1
    print(f'{a.outfile}: {ntr} traces shifted by {a.tshift:g} s')


if __name__ == '__main__':
    main()
