import numpy as np
from numba import jit
import sys
import os
import yaml
import h5py
import matplotlib.pyplot as plt

@jit(nopython=True)
def SourceTimeFunc(t,f0): # derivative of gaussian

    a = (np.pi* f0)**2 * t * t

    c = t * np.exp(-a)

    return c

@jit(nopython=True)
def SourceTimeFunc_deriv(t,f0):
    #ricker wavelet
    a = (np.pi * f0 * t)**2
    s =  (1 - 2 * a) * np.exp(-a)
    
    return s

@jit(nopython=True)
def SingleForceSolution(r,theta,phi,alpha,beta,rho,t,f0,stf_int):
    """
    Compute Single Force Solution Set for 3-D homogeneous media

    Parameters
    ==================================================
    r,theta,phi: float
        Spherical coordinates of receivers at source-centered coordinate system  
    alpha,beta,rho: float
        vp,vs,rho for homogeneous media
    t: np.ndarray(float)
        Time vector, shape(nt)
    f0: float
        ricker wavelet main frequency
    stf_int : np.ndarray(float)
        \\int_{r/alpha}^{r/beta} \\tau stf(t-\\tau) d\\tau  

    Returns
    =============================================
    u : np.ndarray(float)
        Solution set, shape(3,3,nt), Aki and Richards, (4.23)
    """
    gamma= np.array([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])

    nt = len(t)
    u = np.zeros((3,3,nt))
    for i in range(3):
        for j in range(3):
            gij = gamma[i] * gamma[j]
            dij = (i == j) * 1.0 
            u[i,j,:] = (3 * gij - dij) / r**3 * stf_int +  \
                        gij / (alpha**2 * r) * SourceTimeFunc(t - r/alpha,f0) -   \
                        (gij - dij) / (beta**2 * r) * SourceTimeFunc(t - r / beta,f0)
    
    u /= 4 * np.pi * rho 

    return u

@jit(nopython=True)
def delta(i,j):
    return 1.0 * (i==j)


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

@jit(nopython=True)
def MomentSolution(r,theta,phi,alpha,beta,rho,M,t,f0,stf_int):
    """
    Compute Single Force Solution Set for 3-D homogeneous media  

    Parameters
    ==================================================
    r,theta,phi: float
        Spherical coordinates of receivers at source-centered coordinate system  
    alpha,beta,rho: float
        vp,vs,rho for homogeneous media
    M : np.ndarray(float)
        Moment tensor, shape(3,3)
    t: np.ndarray(float)
        Time vector, shape(nt)
    f0: float
        ricker wavelet main frequency
    stf_int : np.ndarray(float)
        \\int_{r/alpha}^{r/beta} \\tau stf(t-\\tau) d\\tau  

    Returns
    =============================================
    u : np.ndarray(float)
        Solution set, shape(3,nt), Aki and Richards, (4.23)
    """
    gamma= np.array([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])

    nt = len(t)
    u = np.zeros((3,3,3,nt))
    for p in range(3): # p
        for q in range(3): # q 
            Mpq = M[p,q]
            for n in range(3): # components
                gnpq = gamma[p] * gamma[q] * gamma[n]
                a1 = 15 * gnpq - 3 * gamma[n] * delta(p,q) -  \
                      3 * gamma[p] * delta(n,q) - 3 * gamma[q] * delta(n,p)
                a2 = 6 * gnpq - gamma[n] * delta(p,q) - \
                     gamma[p] * delta(n,q) - gamma[q] * delta(n,p)
                a3 = a2 - gamma[q] * delta(n,p)
                a4 = gnpq
                a5 = gnpq - delta(n,p) * gamma[q]

                u[p,q,n,:] = a1 / r**4 * stf_int + a2 / (alpha* r)**2 * SourceTimeFunc(t-r/alpha,f0)  \
                            - a3 / (beta * r)**2 * SourceTimeFunc(t-r/beta,f0) +  \
                            a4 / (alpha**3 * r) * SourceTimeFunc_deriv(t-r/alpha,f0)  \
                            - a5 / (r * beta**3) * SourceTimeFunc_deriv(t-r/beta,f0) 
                u[p,q,n,:] *= Mpq
    
    u /= 4 * np.pi * rho 
    u = u.reshape(9,3,nt)
    u = np.sum(u,axis=0)
    
    return u

def cart2sph(x,y,z):
    import numpy as np
    XsqPlusYsq = x**2 + y**2
    r = np.sqrt(XsqPlusYsq + z**2)               # r
    theta = np.arccos(z / r)     # theta
    phi = np.arctan2(y,x)                           # phi
    return r, theta, phi


def gen_seismo_force(nt,dt,f0,alpha,beta,rho,src_coords,rec_coords,force):
    """
    Generate synthetic seismograms for single force source in homogeneous media

    Parameters
    ==================================================
    nt: int
        number of time steps
    dt: float
        time step
    f0: float
        ricker wavelet main frequency
    alpha,beta,rho: float
        vp,vs,rho for homogeneous media
    src_coords: tuple(float)
        source coordinates (xs,ys,zs)
    rec_coords: tuple(float)
        receiver coordinates (xr,yr,zr)
    force: np.ndarray(float)
        force vector, shape(3,)

    Returns
    =============================================
    displ : np.ndarray(float)
        seismograms, shape(3,nt)
    """
    from scipy.integrate import quad_vec
    xs,ys,zs = src_coords
    xr,yr,zr = rec_coords

    t = np.arange(nt) * dt 
    t0 = 1.2 / f0

    displ = np.zeros((3,nt))
    r,theta,phi = cart2sph(xr - xs,yr - ys,zr - zs)
    # compute integration of stf function 
    f = lambda tau : tau * SourceTimeFunc(t - t0 - tau,f0)
    stf_int,_ = quad_vec(f,r / alpha,r / beta)

    # source set 
    # source set 
    u = SingleForceSolution(r,theta,phi,alpha,beta,rho,t-t0,f0,stf_int)
    for i in range(3):
        displ += u[:,i,:] * force[i]

    return displ

def gen_seismo_moment(nt,dt,f0,alpha,beta,rho,src_coords,rec_coords,M):
    """
    Generate synthetic seismograms for moment tensor source in homogeneous media

    Parameters
    ==================================================
    nt: int
        number of time steps
    dt: float
        time step
    f0: float
        ricker wavelet main frequency
    alpha,beta,rho: float
        vp,vs,rho for homogeneous media
    src_coords: tuple(float)
        source coordinates (xs,ys,zs)
    rec_coords: tuple(float)
        receiver coordinates (xr,yr,zr)
    M : np.ndarray(float)
        Moment tensor, shape(3,3)

    Returns
    =============================================
    displ : np.ndarray(float)
        seismograms, shape(3,nt)
    """
    from scipy.integrate import quad_vec
    xs,ys,zs = src_coords
    xr,yr,zr = rec_coords

    t = np.arange(nt) * dt 
    t0 = 1.2 / f0

    displ = np.zeros((3,nt))
    r,theta,phi = cart2sph(xr - xs,yr - ys,zr - zs)
    # compute integration of stf function 
    f = lambda tau : tau * SourceTimeFunc(t - t0 - tau,f0)
    stf_int,_ = quad_vec(f,r / alpha,r / beta)

    # source set 
    displ = MomentSolution(r,theta,phi,alpha,beta,rho,M,t-t0,f0,stf_int)

    return displ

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
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--check"):
        print("Usage: python step4_benchmark.py forceormoment[0/1] [--check]")
        sys.exit(1)
    forceormoment = int(sys.argv[1])
    check = len(sys.argv) == 3

    data_dir = "DATA"
    with open(os.path.join(data_dir, "config.yaml")) as fid:
        config = yaml.safe_load(fid)

    rho, alpha, beta = read_material(data_dir, config)
    dt, nt = read_time_settings(config)

    src = read_source(data_dir, config)
    src_coords = src["coords"]
    f0 = src["f0"]

    net, sta, rec_coords = read_receiver(data_dir, config, idx=0)

    # generate seismograms
    if forceormoment == 0:
        force = src["force"] if src["force"] is not None else np.array([0., 0., 1.]) * 1.0e5
        displ = gen_seismo_force(nt,dt,f0,alpha,beta,rho,src_coords,rec_coords,force)
    else:
        M = src["moment"] if src["moment"] is not None else np.array([[0.,0.,1.],[0.,0.,0.],[1.,0.,0.]]) * 1.0e5
        displ = gen_seismo_moment(nt,dt,f0,alpha,beta,rho,src_coords,rec_coords,M)

    # theoretical seismograms
    displ = displ.T  # shape(nt,3)
    t = np.arange(nt) * dt - 1.2 / f0

    # read synthetic seismograms from simulation
    displ_syn = displ * 0
    with h5py.File("OUTPUT_FILES/seismograms_el.h5", "r") as fid:
        for i,comp in enumerate(['X','Y','Z']):
            displ_syn[:,i] = fid[f"{net}.{sta}.BH{comp}.semd"][:,0]

    print(f"synthetic max abs: {np.abs(displ_syn).max(axis=0)}")
    print(f"theoretical max abs: {np.abs(displ).max(axis=0)}")

    # normalized RMS error per component, restricted to the main pulse window
    rms_threshold = 0.15
    mask = (t > -3) & (t < 15)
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
    freqmax = 0.5
    for i in range(3):
        u0 = bandpass(displ[:,i],dt,freqmin,freqmax,type_='hann')
        u1 = bandpass(displ_syn[:,i],dt,freqmin,freqmax,type_='hann')
        ax[i].plot(t, u0,label='Theoretical',linestyle='-')
        ax[i].plot(t, u1,label='Simulation',linestyle='--')
        ax[i].set_xlabel("Time (s)")
        ax[i].set_ylabel("Displacement")
        ax[i].set_title(f"Synthetic Seismograms - {['X','Y','Z'][i]} Component")
        ax[i].set_ylim(-umax*1.1, umax*1.1)
    plt.legend()
    plt.tight_layout()

    if forceormoment == 0:
        plt.suptitle("Single Force Source Seismograms Comparison",y=1.02)
        plt.savefig("seismograms_force.png",dpi=300)
    else:
        plt.suptitle("Moment Tensor Source Seismograms Comparison",y=1.02)
        plt.savefig("seismograms_moment.png",dpi=300)

if __name__ == "__main__":
    main()
