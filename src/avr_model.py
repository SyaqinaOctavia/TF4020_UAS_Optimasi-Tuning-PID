import numpy as np
from scipy import optimize, signal

from config import AVR, TIME


def plant_polys(params=None):
    p = AVR if params is None else params
    num_g = np.array([p["KA"] * p["KE"] * p["KG"]])
    den_g = np.polymul(np.polymul([p["TA"], 1.0], [p["TE"], 1.0]), [p["TG"], 1.0])
    return num_g, den_g, np.array([p["KS"]]), np.array([p["TS"], 1.0])


def pid_polys(pid):
    if pid is None:
        return np.array([1.0]), np.array([1.0])
    kp, ki, kd = pid
    return np.array([kd, kp, ki]), np.array([1.0, 0.0])


def open_loop(pid=None, params=None):
    num_g, den_g, num_s, den_s = plant_polys(params)
    num_c, den_c = pid_polys(pid)
    num = np.polymul(np.polymul(num_c, num_g), num_s)
    den = np.polymul(np.polymul(den_c, den_g), den_s)
    return num, den


def closed_loop(pid=None, params=None):
    num_g, den_g, num_s, den_s = plant_polys(params)
    num_c, den_c = pid_polys(pid)
    forward = np.polymul(num_c, num_g)
    num = np.polymul(forward, den_s)
    den = np.polyadd(np.polymul(np.polymul(den_c, den_g), den_s), np.polymul(forward, num_s))
    return num, den


def disturbance_loop(pid=None, params=None):
    num_g, den_g, num_s, den_s = plant_polys(params)
    num_c, den_c = pid_polys(pid)
    num = np.polymul(np.polymul(den_c, den_g), den_s)
    den = np.polyadd(num, np.polymul(np.polymul(num_c, num_g), num_s))
    return num, den


def poles_of(pid=None, params=None):
    return np.roots(closed_loop(pid, params)[1])


def is_stable(pid=None, params=None):
    return bool(np.all(poles_of(pid, params).real < 0.0))


def lsim_zoh(num, den, u, t=TIME):
    b, a, _ = signal.cont2discrete((num, den), t[1] - t[0], method="zoh")
    return signal.lfilter(b.ravel(), a, u)


def simulate_step(pid=None, params=None, t=TIME):
    if not is_stable(pid, params):
        return None
    num, den = closed_loop(pid, params)
    return lsim_zoh(num, den, np.ones_like(t), t)


def simulate_disturbance(pid, magnitude, t_dist, params=None, t=TIME):
    if not is_stable(pid, params):
        return None
    num, den = closed_loop(pid, params)
    num_d, den_d = disturbance_loop(pid, params)
    d = np.where(t >= t_dist - 1e-9, magnitude, 0.0)
    return lsim_zoh(num, den, np.ones_like(t), t) + lsim_zoh(num_d, den_d, d, t)


def interp_crossing(x, y, i, level):
    frac = (level - y[i]) / (y[i + 1] - y[i])
    return x[i] + frac * (x[i + 1] - x[i])


def frequency_analysis(pid=None, params=None):
    w = np.logspace(-2, 3, 5000)
    num_ol, den_ol = open_loop(pid, params)
    _, h_ol = signal.freqs(num_ol, den_ol, worN=w)
    ol_mag = 20.0 * np.log10(np.abs(h_ol))
    ol_phase = np.degrees(np.unwrap(np.angle(h_ol)))

    num_cl, den_cl = closed_loop(pid, params)
    _, h_cl = signal.freqs(num_cl, den_cl, worN=w)
    cl_mag = 20.0 * np.log10(np.abs(h_cl))

    gc = np.where(np.diff(np.sign(ol_mag)) != 0)[0]
    w_gc = pm = np.nan
    if len(gc):
        i = gc[-1]
        w_gc = interp_crossing(w, ol_mag, i, 0.0)
        pm = 180.0 + interp_crossing(ol_phase, ol_mag, i, 0.0)

    pc = np.where(np.diff(np.sign(ol_phase + 180.0)) != 0)[0]
    w_pc, gm = np.nan, np.inf
    if len(pc):
        i = pc[0]
        w_pc = interp_crossing(w, ol_phase, i, -180.0)
        gm = -interp_crossing(ol_mag, ol_phase, i, -180.0)

    dc_db = 20.0 * np.log10(abs(num_cl[-1] / den_cl[-1]))
    below = np.where(cl_mag < dc_db - 3.0)[0]
    bw = interp_crossing(w, cl_mag, below[0] - 1, dc_db - 3.0) if len(below) else np.nan

    return {
        "w": w, "ol_mag": ol_mag, "ol_phase": ol_phase, "cl_mag": cl_mag,
        "gm_db": float(gm), "w_pc": float(w_pc), "pm_deg": float(pm), "w_gc": float(w_gc),
        "bw": float(bw), "mr_db": float(cl_mag.max() - dc_db),
    }


def damping_ratios(poles):
    return -poles.real / np.abs(poles)


def ziegler_nichols(params=None):
    num_g, den_g, num_s, den_s = plant_polys(params)
    base = np.polymul(den_g, den_s)
    loop = np.polymul(num_g, num_s)

    def p_only_poles(k):
        return np.roots(np.polyadd(base, k * loop))

    def max_real(k):
        return p_only_poles(k).real.max()

    k_high = 1.0
    while max_real(k_high) < 0.0:
        k_high *= 2.0
    ku = optimize.brentq(max_real, 1e-3, k_high, xtol=1e-12)
    poles = p_only_poles(ku)
    wu = np.abs(poles[np.argmin(np.abs(poles.real))].imag)
    pu = 2.0 * np.pi / wu
    kp = 0.6 * ku
    return {"Ku": float(ku), "Pu": float(pu), "pid": [float(kp), float(kp / (0.5 * pu)), float(kp * 0.125 * pu)]}
