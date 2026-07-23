import numpy as np
import sys
import os
import yaml
import h5py
import matplotlib.pyplot as plt

def hann_taper(npts,p):
    from scipy.signal import windows
    max_len = int(npts * p)
    max_len = min(max_len, int(npts / 2))

    # get hann window
    wlen = max_len * 2 
    if wlen < npts:
        wlen += 1

    win = np.ones(npts)
    hanwindow = windows.hann(wlen)
    win[:max_len] = hanwindow[:max_len]
    win[npts-max_len:] = hanwindow[wlen-max_len:]

    return win

def sac_cos_taper(npts,p):
    frac = int(npts * p) 
    frac = min(frac,int(npts/2) - 1)

    idx1 = 0
    idx2 = frac - 1
    idx3 = npts - frac
    idx4 = npts - 1

    # Very small data lengths or small decimal taper percentages can result in
    # idx1 == idx2 and idx3 == idx4. This breaks the following calculations.
    if idx1 == idx2:
        idx2 += 1
    if idx3 == idx4:
        idx3 -= 1

    # the taper at idx1 and idx4 equals zero and
    # at idx2 and idx3 equals one
    cos_win = np.zeros(npts,'f4')
    cos_win[idx1:idx2 + 1] = np.cos(-(
        np.pi / 2.0 * (float(idx2) -
                        np.arange(idx1, idx2 + 1)) / (idx2 - idx1)))
    cos_win[idx2 + 1:idx3] = 1.0
    cos_win[idx3:idx4 + 1] = np.cos((
        np.pi / 2.0 * (float(idx3) -
                        np.arange(idx3, idx4 + 1)) / (idx4 - idx3)))

    # if indices are identical division by zero
    # causes NaN values in cos_win
    if idx1 == idx2:
        cos_win[idx1] = 0.0
    if idx3 == idx4:
        cos_win[idx3] = 0.0
    return cos_win

_TAPER_ENTRY_POINT = {
    "hann": hann_taper,
    "cos": sac_cos_taper
}

def bandpass(u,dt,freqmin,freqmax,max_percentage=0.05,type_='hann'):
    """
    Apply a SAC-like bandpass filter with pre-processing to a 1D signal.

    This function performs the following steps:
        1. Detrends and demeans the input signal to remove linear trends and DC offset.
        2. Applies a Hann taper to the signal to reduce edge effects.
        3. Applies a zero-phase Butterworth bandpass filter between `freqmin` and `freqmax`.
        4. taper again to reduce edge effects after filtering.

    Parameters
    ----------
    u : array_like
        Input 1D signal to be filtered.
    dt : float
        Sampling interval (in seconds).
    freqmin : float
        Lower frequency bound of the bandpass filter (in Hz).
    freqmax : float
        Upper frequency bound of the bandpass filter (in Hz).
    max_percentage : float
        Maximum percentage of taper to apply at both ends of the signal.
    type_ : str
        Type of tapering window to use ('hann' or 'cos').

    Returns
    -------
    u1 : ndarray
        The filtered signal after bandpass filtering and pre/post-processing.

    Notes
    -----
    - The function uses a 4th-order Butterworth filter implemented with second-order sections (SOS) for numerical stability.
    - The Hann taper is applied with a default fraction of 0.05 (5%) at both ends of the signal.
    - The function assumes the existence of a `hann_taper` function for tapering.
    """
    from scipy import signal 
    assert type_ in ['hann','cos'], "type_ should be one of hann/cos"

    # detrend/demean
    u1 = u - np.mean(u)
    u1 = signal.detrend(u1,type='linear')

    # taper 
    func = _TAPER_ENTRY_POINT[type_]
    win = func(len(u1),max_percentage)
    u1 = u1 * win

    # filter
    sos = signal.butter(4, [freqmin,freqmax], btype='bandpass', fs=1.0/dt, output='sos')
    u1 = signal.sosfiltfilt(sos, u1)

    # taper again
    win = func(len(u1),max_percentage * 0.5)
    u1 = u1 * win

    return u1


def cart2sph(x,y,z):
    import numpy as np
    XsqPlusYsq = x**2 + y**2
    r = np.sqrt(XsqPlusYsq + z**2)               # r
    theta = np.arccos(z / r)     # theta
    phi = np.arctan2(y,x)                           # phi
    return r, theta, phi


def read_source(data_dir, config):
    """
    Parse the source file referenced by DATA/config.yaml -> source.filename
    (single-source ascii format) for source coordinates, main frequency,
    time shift, factor, source type and force/moment components.
    """
    src_cfg = config["source"]
    assert src_cfg["format"] == "ascii", "read_source only supports the ascii source format"
    assert not src_cfg.get("use_external_stf", False), \
        "read_source does not support external source-time-functions"

    lines = []
    with open(os.path.join(data_dir, src_cfg["filename"])) as fid:
        for line in fid:
            line = line.split('#')[0].strip()
            if line:
                lines.append(line)

    nsrc = int(lines[0])
    assert nsrc == 1, "read_source only supports a single source"

    xs, ys, zs = (float(v) for v in lines[1].split()[:3])
    f0 = float(lines[2])
    timeshift = float(lines[3])
    factor = float(lines[4])
    sourcetype = int(lines[5])

    if sourcetype == 1:  # force
        fx, fy, fz = (float(v) for v in lines[6].split()[:3])
        force = np.array([fx, fy, fz]) * factor
        moment = None
    else:  # moment tensor
        mxx, mxy, mxz, myy, myz, mzz = (float(v) for v in lines[6].split()[:6])
        moment = np.array([[mxx, mxy, mxz],
                            [mxy, myy, myz],
                            [mxz, myz, mzz]]) * factor
        force = None

    return {
        "coords": (xs, ys, zs),
        "f0": f0,
        "timeshift": timeshift,
        "sourcetype": sourcetype,
        "force": force,
        "moment": moment,
    }


def read_receiver(data_dir, config, idx=0):
    """
    Parse the receiver file referenced by DATA/config.yaml -> receivers.filename
    and return (network, station, coords) for receiver number `idx` (0-based).
    """
    recv_cfg = config["receivers"]
    assert recv_cfg["format"] == "ascii", "read_receiver only supports the ascii receiver format"

    with open(os.path.join(data_dir, recv_cfg["filename"])) as fid:
        lines = [l.strip() for l in fid if l.strip()]

    nrec = int(lines[0])
    assert 0 <= idx < nrec, f"receiver index {idx} out of range [0,{nrec})"

    net, sta, x, y, z = lines[1 + idx].split()[:5]
    return net, sta, (float(x), float(y), float(z))


def read_material(data_dir, config):
    """
    Read rho, vp, vs from the (assumed-homogeneous) tomography file
    referenced by DATA/config.yaml -> materials.domain[0].filename.
    """
    tomo_file = config["materials"]["domain"][0]["filename"]
    tomo_path = os.path.join(data_dir, tomo_file)

    with open(tomo_path) as fid:
        fid.readline()  # bounds
        fid.readline()  # grid dims
        fid.readline()  # flags
        row = fid.readline().split()

    rho, vp, vs = (float(v) for v in row[3:6])
    return rho, vp, vs


def read_time_settings(config):
    dt = float(config["simulation"]["dt"])
    nt = int(config["simulation"]["nstep"])
    return dt, nt


def main():
    if len(sys.argv) not in (1, 2) or (len(sys.argv) == 2 and sys.argv[1] != "--check"):
        print("Usage: python step4_benchmark.py [--check]")
        sys.exit(1)
    check = len(sys.argv) == 2 and sys.argv[1] == "--check"

    data_dir = "DATA"
    with open(os.path.join(data_dir, "config.yaml")) as fid:
        config = yaml.safe_load(fid)

    #rho, alpha, beta = read_material(data_dir, config)
    dt, nt = read_time_settings(config)

    src = read_source(data_dir, config)
    src_coords = src["coords"]
    f0 = src["f0"]

    net, sta, rec_coords = read_receiver(data_dir, config, idx=0)

    # generate seismograms
    # fio = np.load("synthetic_seismograms.npz")
    # t = fio["t"]
    # displ = fio["u"]  # shape(3,nt)
    # #displ[0,:] *= -1  # flip X component to match the simulation's coordinate system
    # displ = displ.T * 1.0 # shape(nt,3)
    displ = np.zeros((nt,3))
    for i,comp in enumerate(['X','Y','Z']):
        displ[:,i] = np.loadtxt(f"SEISMOGRAMS_SEM/{net}.{sta}.BX{comp}.semd")[:,1]
    t = np.loadtxt(f"SEISMOGRAMS_SEM/{net}.{sta}.BXZ.semd")[:,0]
    # read synthetic seismograms from simulation
    displ_syn = displ * 0
    with h5py.File("OUTPUT_FILES/seismograms_ac.h5", "r") as fid:
        for i,comp in enumerate(['X','Y','Z']):
            displ_syn[:,i] = fid[f"{net}.{sta}.BH{comp}.semd"][:,0]

    print(f"synthetic max abs: {np.abs(displ_syn).max(axis=0)}")
    print(f"theoretical max abs: {np.abs(displ).max(axis=0)}")

    # normalized RMS error per component, restricted to the main pulse window
    rms_threshold = 0.15
    mask = (t > -3) & (t < 60)
    failed = []
    for i, comp in enumerate(['X', 'Y', 'Z']):
        den = np.sqrt(np.mean(displ[mask, i]**2))
        if den < 1e-6:
            # theoretical amplitude is ~zero for this component (e.g. Y for an
            # XZ-plane force/receiver geometry); nothing meaningful to compare.
            print(f"{comp}: theoretical amplitude ~0, skipping RMS check")
            continue
        num = np.sqrt(np.mean((displ_syn[mask, i] - displ[mask, i])**2))
        err = num / den
        print(f"{comp}: normalized RMS error = {err:.4f}")
        if err > rms_threshold:
            failed.append(comp)

    if check:
        if failed:
            print(f"FAILED: normalized RMS error exceeds {rms_threshold} for component(s) {failed}")
            sys.exit(1)
        print("PASSED: synthetic seismograms match the analytic solution")
        return

    fig,ax = plt.subplots(3,1,figsize=(8,10),sharex=True)
    umax = abs(displ).max()
    freqmin = 0.02
    freqmax = 3
    for i in range(3):
        u0 = bandpass(displ[:,i],dt,freqmin,freqmax,type_='hann')
        u1 = bandpass(displ_syn[:,i],dt,freqmin,freqmax,type_='hann')
        ax[i].plot(t, u0,label='specfem',linestyle='-')
        ax[i].plot(t, u1,label='Simulation',linestyle='--')
        ax[i].set_xlabel("Time (s)")
        ax[i].set_ylabel("Displacement")
        ax[i].set_title(f"Synthetic Seismograms - {['X','Y','Z'][i]} Component")
        ax[i].set_ylim(-umax*1.1, umax*1.1)
    plt.legend()
    plt.tight_layout()

    plt.suptitle("Single Force Source Seismograms Comparison",y=1.02)
    plt.savefig("seismograms_force.png",dpi=300)

if __name__ == "__main__":
    main()
