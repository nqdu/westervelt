import numpy as np
import matplotlib.pyplot as plt
import yaml
import h5py

def correct_tau(tau0,Q_target):
    """Correct linearized coefficients for the denominator of Q^-1.

    `tau` must be ordered by increasing relaxation frequency.

    Matching the exact Q^-1 to the linearized one at each w = w_n, and using that
    widely separated mechanisms contribute tau_p to the denominator sum for p < n,
    tau_n/2 for p = n and ~0 for p > n, gives

        delta_n (1 - s tau_n/2) = 1 + s sum_{p<n} delta_p tau_p,    s = +-1

    with s = +1 for the modulus and s = -1 for the compliance, eq. (7.8).  The
    modulus branch is therefore unchanged from van Driel & Nissen-Meyer; the
    compliance branch is its sign-flipped twin, and is the better conditioned of
    the two -- its 1/(1 + tau_0/2) cannot blow up, whereas the modulus
    1/(1 - tau_0/2) diverges as tau_0 -> 2.

    scheme : 'recursion' -- eq. (24) of van Driel & Nissen-Meyer (2014)
             'exact'     -- same matching condition without linearizing the
                            self-term; marginally more accurate, same cost
             'none'      -- return tau unchanged (pure tau-method)
    """
    tau = np.asarray(tau0 , dtype=float)/ Q_target
    s = 1.
    n_mech = tau.size
    delta = np.empty(n_mech)
    delta[0] = 1.0 / (1.0 - s * 0.5 * tau[0])
    for n in range(n_mech - 1):
        delta[n + 1] = (delta[n] * (1.0 + s * 0.5 * tau[n])
                        / (1.0 - s * 0.5 * tau[n + 1]))

    return delta * tau


def complex_modulus(M_r, tau_p, w_p, w):
    """Causal SLS modulus M(w) = M_r * [1 + sum_p tau_p (x_p^2 + i x_p)/(1+x_p^2)], x_p = w/w_p.

    Same series as compute_q_sls_model() in attenuation_table.cpp: the real part
    gives the dispersion above the relaxed modulus M_r, the imaginary part gives
    the loss (Q^-1 = Im(M)/Re(M)) at this frequency.
    """
    x = w / np.asarray(w_p)
    re = 1.0 + np.sum(tau_p * x**2 / (1.0 + x**2))
    im = np.sum(tau_p * x / (1.0 + x**2))
    return M_r * (re + 1j * im)


def compute_ui(rho,vp,vs,Qk,Qmu,freqs,x,y,z,F,i:int):

    # load the attenuation parameters
    param = yaml.safe_load(open("./DATA/config.yaml"))
    att_param = param['materials']['attenuation']
    w_sls = att_param['solid']['w_sls']
    tau_sls = att_param['solid']['tau_sls']
    FMIN,FMAX = att_param['freq_range']
    FREF = att_param['freq_ref']

    # compute r 
    r = np.sqrt(x**2+y**2+z**2)
    gamma = np.array([x,y,z]) / r  # gamma_vector
    om = 2.0 * np.pi * freqs

    # comptue the complex moduli
    mu = vs**2 * rho
    kappa = vp**2 * rho - 4./3. * mu
    tau_sls_mu = correct_tau(tau_sls,Qmu)
    tau_sls_kappa = correct_tau(tau_sls,Qk)
    wc = 2 * np.pi * np.sqrt(FMIN * FMAX)
    w0 = 2 * np.pi * FREF
    vec = (wc / w_sls)**2 / (1 + (wc / w_sls)**2)
    mu_r = mu * (1 + 2/(np.pi * Qmu) * np.log(wc/w0)) /  \
                (1 + np.sum(tau_sls_mu * vec))
    kappa_r = kappa * (1 + 2/(np.pi * Qk) * np.log(wc/w0)) /  \
                (1 + np.sum(tau_sls_kappa * vec))

    # far field for p/s
    nf = len(freqs)
    up = np.zeros((nf),dtype=complex)
    us = np.zeros((nf),dtype=complex)
    u_near = np.zeros((nf),dtype=complex)
    for k in range(nf):
        w = om[k]
        freqseuil = 0.00005
        if w < freqseuil * np.pi * 2:
            w = freqseuil * np.pi * 2

        # complex, frequency-dependent modulus and wave speed at this bin --
        # NOT the constant relaxed-modulus speed: that only sets the w -> 0
        # limit and carries no dispersion or attenuation of its own.
        mu_c = complex_modulus(mu_r, tau_sls_mu, w_sls, w)
        kappa_c = complex_modulus(kappa_r, tau_sls_kappa, w_sls, w)
        vs_c = np.sqrt(mu_c / rho)
        vp_c = np.sqrt(kappa_c / rho + 4./3. * vs_c**2)

        # F is of shape (3,nf)
        up[k] = 1. / (4 * np.pi * rho * vp_c**2 * r) *   \
                    np.exp(-1j * w / vp_c * r) * gamma[i] *  \
                    gamma @ F[:,k]
        us[k] = -1. / (4 * np.pi * rho * vs_c**2 * r) *   \
                    np.exp(-1j * w / vs_c * r) * (
                        gamma[i] * gamma @ F[:,k] - F[i,k])

        tvp = 1j * (-w*r + 1j*vp_c) * np.exp(-1j * w * r / vp_c) / (vp_c * w**2)
        tvs = 1j * (-w*r + 1j*vs_c) * np.exp(-1j * w * r / vs_c) / (vs_c * w**2)
        u_near[k] = 1. / (4 * np.pi * rho * r**3) * (
            (3 * gamma[i] * gamma @ F[:,k] - F[i,k]) * (tvp - tvs))
    

    return up + us + u_near



def main():

    x,y,z = 500,500,500
    # compute r 
    r = np.sqrt(x**2+y**2+z**2)
    gamma = np.array([x,y,z]) / r  # gamma_vector
    nt = 500
    dt = 0.0015 
    t = np.arange(nt) * dt
    freqs = np.fft.rfftfreq(nt, dt)
    om = 2.0 * np.pi * freqs

    # create ricker wavelet
    nf = len(freqs)
    F = np.zeros((3,nf),dtype=complex)
    f0 = 10
    t0 = 1.2 / f0
    a = (np.pi * f0)**2
    F[-1,:] = np.sqrt(np.pi) * np.exp(-1j * om * t0) * om**2 * np.exp(-om**2 / 4 / a) / (2 * a**(3/2))


    # compute the far field for p/s
    rho = 2000
    vp = 3297.849
    vs = 2222.536
    Qk = 10
    Qmu = 20
    u = np.zeros((3,nt),dtype=float)
    for i in range(3):
        u[i,:] = np.fft.irfft(compute_ui(rho,vp,vs,Qk,Qmu,freqs,x,y,z,F,i),nt) / dt 

    # load the reference solution
    h5file = h5py.File("./OUTPUT_FILES/seismograms_el.h5","r")
    uref = u.copy()
    for i,c in enumerate(['X','Y','Z']):
        uref[i,:] = h5file[f'CE.1.BH{c}.semd'][:,0]

    # plot the results
    plt.figure(figsize=(12,8))
    for i,c in enumerate(['X','Y','Z']):
        plt.subplot(3,1,i+1)
        plt.plot(t,u[i,:],label='computed',color='C0')
        plt.plot(t,uref[i,:],label='reference',color='C1',linestyle='--')
        plt.title(f'Seismogram {c}')
        plt.xlabel('Time [s]')
        plt.ylabel('Amplitude')
        plt.grid()
        plt.legend()

    plt.tight_layout()
    plt.savefig('seismograms_comparison.png', dpi=300)

if __name__ == "__main__":
    main()