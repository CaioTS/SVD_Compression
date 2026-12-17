# %% ===========================================================================
# CLOSED LOOP ENSEMBLE: SEVERAL REALIZATIONS AND STEP SWEEP AT LOW DAMPING
# ==============================================================================
# Repeats the closed loop scenarios of the dissertation (sec:malha-fechada,
# sections "CLOSED LOOP WITH THE DISSERTATION METHODOLOGY" ... "LOW DAMPING"
# at the end of Main_ActiveControl_SVD.py) over several realizations, and adds
# a step-size sweep for the low damping tonal case. Answers items 6, 7 and 12 of
# the ARS review of 2026-12-13 (round2/author_letter.md):
#   6)  each scenario over ens.seeds realizations. A realization changes the
#       identification excitation and noise (so the models), the sensor noise
#       in closed loop and, for the broadband cases, the disturbance;
#   7)  low damping, tonal: convergence time over the steps in ens.lo_sweep_mus,
#       with the effective step factor |S/S_hat| cos(phase error) of each model
#       at the tone (FxNLMS normalization), for ens.lo_sweep_seeds;
#   12) low damping, broadband: attenuation around each mode also in a narrow
#       band of +-ens.narrow_k zeta f_n (a few half-power bandwidths), with a
#       long final window, since +-5 % of f_n is mostly off-resonance there.
#
# Seed 1 is the realization of the dissertation: same identification and
# sensor noise as Main_ActiveControl_SVD.py (the broadband disturbance of the
# low damping case is longer here, ens.lo_bb_tsim).
#
# HOW TO RUN (long: several hours, see ens.workers):
#   cd SVD_Compression/ActiveControl_Python
#   ../../.venv/bin/python ClosedLoop_Ensemble.py          # full run
#   ENS_QUICK=1 ../../.venv/bin/python ClosedLoop_Ensemble.py   # smoke test
# The run is resumable: finished groups are stored in figs/ensemble/*.csv and
# skipped when the script is started again. Delete the folder to start over.
# The analysis cell at the end reads the CSVs, prints the tables and writes
# figs/ensemble/summary.md and the figures; it can be run alone at any time.

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1") # One thread per worker process

import sys
import time
import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, welch


def _find_dir():
    """Folder of this script (works in the Interactive Window, without __file__)."""
    cands = []
    if "__file__" in globals():
        cands.append(os.path.dirname(os.path.abspath(__file__)))
    cwd = os.getcwd()
    cands += [cwd, os.path.join(cwd, "ActiveControl_Python"),
              os.path.join(cwd, "SVD_Compression", "ActiveControl_Python")]
    for c in cands:
        if os.path.isfile(os.path.join(c, "CantileverBeam.py")):
            return c
    raise FileNotFoundError("ActiveControl_Python folder not found")

HERE = _find_dir()
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from CantileverBeam import CantileverBeam
from AdaptiveOO import FIRFxNLMS, FIR

QUICK = os.environ.get("ENS_QUICK", "0") == "1"

ens = SimpleNamespace(
    seeds = list(range(1, 21)),     # Realizations (seed 1 = dissertation)
    workers = 6,                    # Parallel processes (RAM: ~150 MB each)
    outdir = "figs/ensemble",
    # Common settings (as in Main_ActiveControl_SVD.py, namespace cl):
    fs = 832.0, nmodes = 3, headlen = 2, snr_db = 20.0, mu_id = 0.4, gamma_id = 1e-3,
    tavg_id = 5.0, ctrlmem = 256, fi_ctrl = 1e-3,
    perturbpos = 30, controlpos = 60, referencepos = 75, errorpos = 95,
    # Nominal damping (zeta = 0.01):
    nom_zeta = 0.01, nom_nsettle = 2751, nom_tid = 120.0, nom_tsim = 60.0, nom_tctrl = 5.0,
    nom_tfinal = 10.0, nom_mus = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.014, 0.016],
    conv_thresholds = [0.05, 0.02, 0.01], conv_twin = 0.5, conv_refwin = 3.0, conv_tail = 5.0,
    att_conv = 20.0,
    bb_band = (5.0, 300.0), bb_seed0 = 7, bb_mu = 0.01, bb_bandwidth = 0.05, nom_nperseg = 4096,
    # Low damping (zeta = 0.001):
    lo_zeta = 0.001, lo_tid = 450.0, lo_tctrl = 2.0, lo_tfinal = 20.0,
    lo_cases = [(1e-4, 300.0), (0.002, 60.0)],   # Ensemble: (step, simulation time)
    lo_offsets = [-8, -4, -2, -1, 0, 1, 2, 4, 8],
    lo_att_conv = 13.0, lo_att_div = -60.0,
    lo_sweep_mus = [5e-5, 2e-4, 5e-4, 1e-3],   # Item 7, added to the steps of lo_cases
    lo_sweep_tsim = 300.0,
    lo_sweep_seeds = [1, 2, 3, 4, 5],
    lo_bb_mu = 1e-4, lo_bb_tsim = 600.0,
    lo_bb_tlong = 300.0,      # Final window for the per-mode attenuation (item 12)
    lo_nperseg = 32768,       # Welch segment for the long window (0.025 Hz resolution)
    lo_nperseg_short = 8192,  # As in the dissertation (last 20 s)
    narrow_k = 5,             # Narrow band: +- narrow_k zeta f_n
)

if QUICK: # Smoke test: everything short, two seeds, output in a separate folder
    ens.seeds, ens.lo_sweep_seeds, ens.workers = [1, 2], [1], 4
    ens.outdir = "figs/ensemble_quick"
    ens.nom_tid, ens.nom_tsim, ens.nom_mus = 20.0, 20.0, [0.004, 0.010]
    ens.lo_tid, ens.lo_cases = 40.0, [(1e-4, 20.0), (0.002, 20.0)]
    ens.lo_offsets, ens.lo_sweep_mus, ens.lo_sweep_tsim = [0, 8], [5e-4], 20.0
    ens.lo_bb_tsim, ens.lo_bb_tlong, ens.lo_nperseg = 40.0, 20.0, 8192

CACHE = os.path.join(ens.outdir, "cache")


# %% Beam, identification and models
# ------------------------------------------------------------------------------

_beams = {}

def get_beam(zeta):
    if zeta not in _beams:
        _beams[zeta] = CantileverBeam(npoints=100, width=0.05, thickness=0.006, length=0.58,
                                      Tsampling=1.0 / ens.fs, nmodes=ens.nmodes,
                                      damp=[zeta] * ens.nmodes)
    return _beams[zeta]

def scen_params(scen):
    if scen == "nom":
        return ens.nom_zeta, ens.nom_nsettle, ens.nom_tid
    beam = get_beam(ens.lo_zeta)
    nsettle = int(np.ceil(ens.fs * np.log(20) / (ens.lo_zeta * 2 * np.pi * beam.freqsHz.min())))
    return ens.lo_zeta, nsettle, ens.lo_tid

def choose_LK(n, max_ratio=1.5):
    """Same rule as Main_ActiveControl_SVD.choose_LK (choose_RC "extend")."""
    best = None
    for k in range(int(np.ceil(np.sqrt(n / max_ratio))), int(np.ceil(np.sqrt(n))) + 1):
        l = int(np.ceil(n / k))
        if l < k or l / k > max_ratio:
            continue
        key = (l * k - n, l + k)
        if best is None or key < best[0]:
            best = (key, l, k)
    return best[1], best[2]

def nlms_identify(x, d, ntaps, mu, gamma, navg):
    w = np.zeros(ntaps)
    wsum = np.zeros(ntaps)
    xbuf = np.zeros(ntaps)
    for k in range(len(x)):
        xbuf[1:] = xbuf[:-1]
        xbuf[0] = x[k]
        e = d[k] - xbuf @ w
        w += mu * e * xbuf / (gamma + xbuf @ xbuf)
        if k >= len(x) - navg:
            wsum += w
    return wsum / navg

def ser_db(h, happrox):
    return 10 * np.log10(np.sum(h**2) / np.sum((h - happrox)**2))

def ident_path(scen, seed):
    return os.path.join(CACHE, f"ident_{scen}_{seed}.npz")

def identify(scen, seed):
    """Identification as in Main_ActiveControl_SVD.py, with rng seed = seed."""
    zeta, nsettle, tid = scen_params(scen)
    beam = get_beam(zeta)
    L, K = choose_LK(nsettle - ens.headlen)
    nfir = ens.headlen + L * K
    beam.reset()
    beam.noisestd = 0.0
    hs_true, hf_true = np.zeros(nfir), np.zeros(nfir)
    for n in range(nfir):
        beam.setforce(ens.controlpos, 1.0 if n == 0 else 0.0)
        beam.update()
        hs_true[n] = beam.getaccelms2(ens.errorpos)
        hf_true[n] = beam.getaccelms2(ens.referencepos)
    rng = np.random.default_rng(seed)
    nid = int(tid * ens.fs)
    xid = rng.standard_normal(nid)
    beam.reset()
    ys, yf = np.zeros(nid), np.zeros(nid)
    for k in range(nid):
        beam.setforce(ens.controlpos, xid[k])
        beam.update()
        ys[k] = beam.getaccelms2(ens.errorpos)
        yf[k] = beam.getaccelms2(ens.referencepos)
    noisestd = np.std(ys) * 10 ** (-ens.snr_db / 20)
    ys_m = ys + noisestd * rng.standard_normal(nid)
    yf_m = yf + noisestd * rng.standard_normal(nid)
    navg = int(ens.tavg_id * ens.fs)
    hs_id = nlms_identify(xid, ys_m, nfir, ens.mu_id, ens.gamma_id, navg)
    hf_id = nlms_identify(xid, yf_m, nfir, ens.mu_id, ens.gamma_id, navg)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(ident_path(scen, seed), hs_id=hs_id, hf_id=hf_id, hs_true=hs_true, hf_true=hf_true,
             noisestd=noisestd, L=L, K=K, nfir=nfir, zeta=zeta, freqs=beam.freqsHz)
    I = load_ident(scen, seed)
    rows = []
    for name, (mk, ncoef) in build_models(I).items():
        s, f = mk()
        rows.append(dict(scen=scen, seed=seed, model=name, coefs=ncoef,
                         ser_s=ser_db(hs_true, impulse(s, nfir)), ser_f=ser_db(hf_true, impulse(f, nfir))))
    return rows

def load_ident(scen, seed):
    z = np.load(ident_path(scen, seed))
    return SimpleNamespace(**{k: z[k] for k in z.files}, scen=scen, seed=seed)


class HeadTailSVDFilter:
    """Streaming FIR-SVD with head, same as in Main_ActiveControl_SVD.py."""
    def __init__(self, head, U, V, core=None):
        self.head = np.asarray(head, dtype=float)
        self.U, self.V, self.core = U, V, core
        self.d = len(self.head)
        self.L, self.B = U.shape
        self.K = V.shape[0]
        self.taps = self.d + self.L * np.arange(self.K)
        self.reset()

    def reset(self):
        self.xbuf = np.zeros(self.d + self.L * (self.K - 1) + 1)
        self.zbuf = np.zeros((self.L, self.B))
        self.y = 0.0

    def filterstep(self, xsample):
        self.xbuf[1:] = self.xbuf[:-1]
        self.xbuf[0] = xsample
        z = self.V.T @ self.xbuf[self.taps]
        if self.core is not None:
            z = self.core @ z
        self.zbuf[1:] = self.zbuf[:-1]
        self.zbuf[0] = z
        self.y = self.head @ self.xbuf[:self.d] + np.sum(self.U * self.zbuf)
        return self.y

def impulse(f, n):
    if isinstance(f, FIR):
        return np.concatenate([f.w, np.zeros(n - f.N)])
    f.reset()
    out = np.array([f.filterstep(1.0 if k == 0 else 0.0) for k in range(n)])
    f.reset()
    return out

MODEL_KEYS = ["FIR", "FIR-SVD", "SVD conjunta", "Truncado (FIR-SVD)", "Truncado (conjunta)"]

def build_models(I):
    """name -> (factory of a new (secondary, feedback) pair, coefficients of the
    two paths). The truncated FIRs have the budget of the FIR-SVD and of the
    joint SVD per path, as in the dissertation (Tr. 632 / 353 at zeta = 0.01)."""
    d, r = ens.headlen, 2 * ens.nmodes
    L, K = int(I.L), int(I.K)
    Xs = I.hs_id[d:].reshape(K, L).T
    Xf = I.hf_id[d:].reshape(K, L).T
    def ind(X):
        U_, s_, Vt_ = np.linalg.svd(X, full_matrices=False)
        return dict(U=U_[:, :r] * s_[:r], V=Vt_[:r].T, core=None)
    fs_, ff_ = ind(Xs), ind(Xf)
    Xs_n, Xf_n = Xs / np.linalg.norm(Xs), Xf / np.linalg.norm(Xf)
    Uj = np.linalg.svd(np.hstack([Xs_n, Xf_n]), full_matrices=False)[0][:, :r]
    Vj = np.linalg.svd(np.hstack([Xs_n.T, Xf_n.T]), full_matrices=False)[0][:, :r]
    Cs, Cf = Uj.T @ Xs @ Vj, Uj.T @ Xf @ Vj
    n_ind = r * (L + K) + d
    n_joint = (r * (L + K) + 2 * r**2 + 2 * d) // 2
    hs, hf = I.hs_id, I.hf_id
    return {
        "FIR": (lambda: (FIR(hs.copy()), FIR(hf.copy())), 2 * int(I.nfir)),
        "FIR-SVD": (lambda: (HeadTailSVDFilter(hs[:d], **fs_), HeadTailSVDFilter(hf[:d], **ff_)), 2 * n_ind),
        "SVD conjunta": (lambda: (HeadTailSVDFilter(hs[:d], Uj, Vj, Cs), HeadTailSVDFilter(hf[:d], Uj, Vj, Cf)),
                         r * (L + K) + 2 * r**2 + 2 * d),
        "Truncado (FIR-SVD)": (lambda: (FIR(hs[:n_ind].copy()), FIR(hf[:n_ind].copy())), 2 * n_ind),
        "Truncado (conjunta)": (lambda: (FIR(hs[:n_joint].copy()), FIR(hf[:n_joint].copy())), 2 * n_joint),
    }


# %% Closed loop and metrics
# ------------------------------------------------------------------------------

def run_loop(I, dist, model=None, mu=0.01, tctrl=5.0, ideal_ref=False):
    """FxNLMS with feedback neutralization (eq:mf-referencia, eq:fxnlms), as
    run_closed_loop / run_closed_loop_bb / run_closed_loop_lo. The sensor noise
    realization is np.random.seed(seed), the same with and without control."""
    beam = get_beam(float(I.zeta))
    beam.reset()
    beam.noisestd = float(I.noisestd)
    np.random.seed(int(I.seed))
    control = model is not None
    if control:
        secmodel, fbkmodel = model
        controller = FIRFxNLMS(mem=ens.ctrlmem, memsec=int(I.nfir))
        secmodel.reset()
        fbkmodel.reset()
        controller.setSecondary(secmodel)
        controller.setAlgorithm('NLMS')
        controller.mu = mu
        controller.fi = ens.fi_ctrl
        controller.reset()
    err = np.zeros(len(dist))
    kc = int(tctrl * ens.fs)
    with np.errstate(all="ignore"):
        for k in range(len(dist)):
            u = -controller.y if control else 0.0
            beam.setforce(ens.perturbpos, dist[k])
            beam.setforce(ens.controlpos, u)
            beam.update()
            err[k] = beam.getaccelms2(ens.errorpos)
            ref = beam.getaccelms2(ens.referencepos)
            if control:
                if k >= kc:
                    controller.update(err[k])
                controller.evalout(dist[k] if ideal_ref else ref - fbkmodel.filterstep(u))
                if not np.isfinite(controller.y) or abs(controller.y) > 1e12:
                    err[k:] = np.nan # Diverged: stop here
                    break
    return err

def energy_curve(e, twin):
    n = int(twin * ens.fs)
    c = np.cumsum(np.concatenate([np.zeros(n), e**2]))
    return (c[n:] - c[:-n]) / n

def convergence_time(e, threshold, tctrl):
    """Energy criterion of Main_ActiveControl_SVD.convergence_time."""
    if not np.all(np.isfinite(e)):
        return np.nan
    en = energy_curve(e, ens.conv_twin)
    kc = int(tctrl * ens.fs)
    eref = np.mean(en[kc - int(ens.conv_refwin * ens.fs):kc])
    after = en[kc:]
    above = np.flatnonzero(after >= threshold * eref)
    if above.size == 0:
        return 0.0
    if above[-1] >= len(after) - int(ens.conv_tail * ens.fs):
        return np.nan
    return (above[-1] + 1) / ens.fs

def tone_amplitudes(x, freqs):
    tt = np.arange(len(x)) / ens.fs
    cols = [f(2 * np.pi * fr * tt) for fr in freqs for f in (np.sin, np.cos)]
    coef = np.linalg.lstsq(np.array(cols).T, x, rcond=None)[0]
    return np.hypot(coef[0::2], coef[1::2])

def band_att(P0, P, f, fc, halfwidth):
    band = (f > fc - halfwidth) & (f < fc + halfwidth)
    return 10 * np.log10(P0[band].sum() / P[band].sum()) if band.any() else np.nan

def bb_disturbance(seed, tsim):
    sos = butter(4, ens.bb_band, btype="band", fs=ens.fs, output="sos")
    d = sosfilt(sos, np.random.default_rng(ens.bb_seed0 + seed - 1).standard_normal(int(tsim * ens.fs)))
    return d / d.std()

def diff_db(e, efir, kc):
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(efir))):
        return np.nan
    return 10 * np.log10(np.mean((e - efir)[kc:]**2) / np.mean(efir[kc:]**2))


# %% Groups of runs (one task each)
# ------------------------------------------------------------------------------

def group_nom_tone(seed):
    """Tones at 0.98 f_n, every step of ens.nom_mus, 5 models."""
    I = load_ident("nom", seed)
    models = build_models(I)
    nsim = int(ens.nom_tsim * ens.fs)
    t = np.arange(nsim) / ens.fs
    tonefreqs = np.round(I.freqs * 0.98, 1)
    dist = sum(np.sin(2 * np.pi * f * t) for f in tonefreqs)
    e0 = run_loop(I, dist, None)
    nfin, kc = int(ens.nom_tfinal * ens.fs), int(ens.nom_tctrl * ens.fs)
    p0 = np.mean(e0[-nfin:]**2)
    a0 = tone_amplitudes(e0[-nfin:], tonefreqs)
    rows = []
    for mu in ens.nom_mus:
        errs = {name: run_loop(I, dist, mk(), mu=mu, tctrl=ens.nom_tctrl) for name, (mk, _) in models.items()}
        for name, e in errs.items():
            ok = np.all(np.isfinite(e)) and np.mean(e[-nfin:]**2) < 1e6 * p0
            row = dict(seed=seed, mu=mu, model=name)
            row["att"] = 10 * np.log10(p0 / np.mean(e[-nfin:]**2)) if ok else np.nan
            at = 20 * np.log10(a0 / tone_amplitudes(e[-nfin:], tonefreqs)) if ok else [np.nan] * 3
            for j in range(3):
                row[f"att_tone{j + 1}"] = at[j]
            if ok: # Time to att_conv dB (moving power vs. the final uncontrolled power)
                pdb = 10 * np.log10(energy_curve(e, 0.5) + 1e-30)
                above = np.flatnonzero(pdb[kc:] > 10 * np.log10(p0) - ens.att_conv)
                row["t20"] = (above[-1] + 1) / ens.fs if above.size else 0.0
            else:
                row["t20"] = np.nan
            for thr in ens.conv_thresholds:
                row[f"tconv_{round(100 * thr)}"] = convergence_time(e, thr, ens.nom_tctrl)
            row["diff_fir"] = diff_db(e, errs["FIR"], kc) if name != "FIR" else np.nan
            rows.append(row)
    return rows

def group_nom_bb(seed):
    """Broadband disturbance (new realization per seed), two references."""
    I = load_ident("nom", seed)
    models = build_models(I)
    dist = bb_disturbance(seed, ens.nom_tsim)
    e0 = run_loop(I, dist, None)
    nfin, kc = int(ens.nom_tfinal * ens.fs), int(ens.nom_tctrl * ens.fs)
    p0 = np.mean(e0[-nfin:]**2)
    f, P0 = welch(e0[-nfin:], fs=ens.fs, nperseg=ens.nom_nperseg)
    rows = []
    for refname, ideal in (("Acelerômetro", False), ("Ideal", True)):
        errs = {name: run_loop(I, dist, mk(), mu=ens.bb_mu, tctrl=ens.nom_tctrl, ideal_ref=ideal)
                for name, (mk, _) in models.items()}
        for name, e in errs.items():
            ok = np.all(np.isfinite(e)) and np.mean(e[-nfin:]**2) < 1e3 * p0
            row = dict(seed=seed, reference=refname, model=name)
            row["att"] = 10 * np.log10(p0 / np.mean(e[-nfin:]**2)) if ok else np.nan
            if ok:
                _, P = welch(e[-nfin:], fs=ens.fs, nperseg=ens.nom_nperseg)
            for j, fn in enumerate(I.freqs):
                row[f"att_mode{j + 1}_5pct"] = band_att(P0, P, f, fn, ens.bb_bandwidth * fn) if ok else np.nan
                row[f"att_mode{j + 1}_narrow"] = band_att(P0, P, f, fn, ens.narrow_k * float(I.zeta) * fn) \
                    if ok else np.nan
            row["diff_fir"] = diff_db(e, errs["FIR"], kc) if name != "FIR" else np.nan
            rows.append(row)
    return rows

H_at = lambda h, fr: np.sum(h * np.exp(-2j * np.pi * fr * np.arange(len(h)) / ens.fs))

def lo_attenuation(e, e0):
    """Main_ActiveControl_SVD.attenuation_lo: final attenuation and time to
    lo_att_conv dB (ratio with the uncontrolled run at the same instant)."""
    if not np.all(np.isfinite(e)):
        return np.nan, np.nan
    nfin, kc = int(ens.lo_tfinal * ens.fs), int(ens.lo_tctrl * ens.fs)
    att = 10 * np.log10(np.mean(e0[-nfin:]**2) / np.mean(e[-nfin:]**2))
    if att < ens.lo_att_div:
        return np.nan, np.nan
    ratio = 10 * np.log10(energy_curve(e0, ens.conv_twin) / (energy_curve(e, ens.conv_twin) + 1e-30))
    below = np.flatnonzero(ratio[kc:] < ens.lo_att_conv)
    if below.size and below[-1] >= len(ratio) - kc - int(5 * ens.fs):
        return att, np.nan
    return att, ((below[-1] + 1) / ens.fs if below.size else 0.0)

def group_lo_tone(seed, mu, tsim, offset):
    """One tone at f1 (1 + offset zeta), one step, 5 models."""
    I = load_ident("lo", seed)
    models = build_models(I)
    f1 = float(I.freqs.min())
    ftone = f1 * (1 + offset * float(I.zeta))
    dist = np.sin(2 * np.pi * ftone * np.arange(int(tsim * ens.fs)) / ens.fs)
    e0 = run_loop(I, dist, None)
    Hs = H_at(I.hs_true, ftone)
    rows = []
    for name, (mk, _) in models.items():
        m = mk()
        e = run_loop(I, dist, m, mu=mu, tctrl=ens.lo_tctrl)
        att, tconv = lo_attenuation(e, e0)
        ratio = H_at(impulse(m[0], int(I.nfir)), ftone) / Hs # S_hat / S
        rows.append(dict(seed=seed, mu=mu, tsim=tsim, offset=offset, freq=ftone, model=name,
                         att=att, tconv=tconv, phase_err=np.angle(ratio, deg=True),
                         mag_err_db=20 * np.log10(np.abs(ratio)),
                         eff_factor=np.cos(np.angle(ratio)) / np.abs(ratio)))
    return rows

def group_lo_bb(seed):
    """Low damping, broadband (long run), two references."""
    I = load_ident("lo", seed)
    models = build_models(I)
    dist = bb_disturbance(seed, ens.lo_bb_tsim)
    e0 = run_loop(I, dist, None)
    nlong, nfin = int(ens.lo_bb_tlong * ens.fs), int(ens.lo_tfinal * ens.fs)
    f, P0 = welch(e0[-nlong:], fs=ens.fs, nperseg=ens.lo_nperseg)
    fsh, P0s = welch(e0[-nfin:], fs=ens.fs, nperseg=ens.lo_nperseg_short)
    zeta = float(I.zeta)
    rows = []
    for refname, ideal in (("Acelerômetro", False), ("Ideal", True)):
        for name, (mk, _) in models.items():
            e = run_loop(I, dist, mk(), mu=ens.lo_bb_mu, tctrl=ens.lo_tctrl, ideal_ref=ideal)
            att, _ = lo_attenuation(e, e0)
            row = dict(seed=seed, reference=refname, model=name, att=att)
            ok = np.isfinite(att)
            row["att_long"] = 10 * np.log10(np.mean(e0[-nlong:]**2) / np.mean(e[-nlong:]**2)) if ok else np.nan
            if ok:
                _, P = welch(e[-nlong:], fs=ens.fs, nperseg=ens.lo_nperseg)
                _, Ps = welch(e[-nfin:], fs=ens.fs, nperseg=ens.lo_nperseg_short)
            for j, fn in enumerate(I.freqs):
                row[f"att_mode{j + 1}_5pct_20s"] = band_att(P0s, Ps, fsh, fn, ens.bb_bandwidth * fn) if ok else np.nan
                row[f"att_mode{j + 1}_5pct"] = band_att(P0, P, f, fn, ens.bb_bandwidth * fn) if ok else np.nan
                row[f"att_mode{j + 1}_narrow"] = band_att(P0, P, f, fn, ens.narrow_k * zeta * fn) if ok else np.nan
            rows.append(row)
    return rows


# %% Task list, resumable runner
# ------------------------------------------------------------------------------

GROUPS = {
    "nom_tone": (group_nom_tone, ["seed"]),
    "nom_bb": (group_nom_bb, ["seed"]),
    "lo_tone": (group_lo_tone, ["seed", "mu", "tsim", "offset"]),
    "lo_bb": (group_lo_bb, ["seed"]),
}

def task_list():
    tasks = []
    for s in ens.seeds:
        tasks.append(("nom_tone", (s,)))
        tasks.append(("nom_bb", (s,)))
        tasks.append(("lo_bb", (s,)))
        for mu, tsim in ens.lo_cases:
            for off in ens.lo_offsets:
                tasks.append(("lo_tone", (s, mu, tsim, off)))
    for s in ens.lo_sweep_seeds: # Item 7: extra steps (lo_cases are reused)
        for mu in ens.lo_sweep_mus:
            for off in ens.lo_offsets:
                tasks.append(("lo_tone", (s, mu, ens.lo_sweep_tsim, off)))
    return tasks

def _key(vals):
    return tuple(round(float(v), 10) for v in vals)

def done_keys(table):
    path = os.path.join(ens.outdir, f"{table}.csv")
    if not os.path.isfile(path):
        return set()
    df = pd.read_csv(path)
    cols = GROUPS[table][1]
    return {_key(r) for r in df[cols].itertuples(index=False)}

def append_rows(table, rows):
    path = os.path.join(ens.outdir, f"{table}.csv")
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)

def _run_task(task):
    table, args = task
    t0 = time.time()
    return table, args, GROUPS[table][0](*args), time.time() - t0

def _run_ident(job):
    scen, seed = job
    t0 = time.time()
    return scen, seed, identify(scen, seed), time.time() - t0

def run_all():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(CACHE, exist_ok=True)
    log = open(os.path.join(ens.outdir, "run.log"), "a")
    def say(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    ctx = mp.get_context("fork")
    seeds_needed = sorted(set(ens.seeds) | set(ens.lo_sweep_seeds))
    jobs = [(sc, s) for sc in ("lo", "nom") for s in seeds_needed if not os.path.isfile(ident_path(sc, s))]
    say(f"Identification: {len(jobs)} to run, {ens.workers} workers")
    with ProcessPoolExecutor(ens.workers, mp_context=ctx) as pool:
        for fut in as_completed([pool.submit(_run_ident, j) for j in jobs]):
            sc, s, rows, dt = fut.result()
            append_rows("models", rows)
            say(f"  identified {sc} seed {s} ({dt:.0f} s)")
    done = {t: done_keys(t) for t in GROUPS}
    tasks = [t for t in task_list() if _key(t[1]) not in done[t[0]]]
    # Longest first, so that the pool is not left with one long task at the end:
    cost = lambda t: (t[1][2] if t[0] == "lo_tone" else ens.lo_bb_tsim * 11 if t[0] == "lo_bb" else 0)
    tasks.sort(key=cost, reverse=True)
    say(f"Closed loop: {len(tasks)} groups to run ({sum(len(v) for v in done.values())} already done)")
    t0, n = time.time(), 0
    with ProcessPoolExecutor(ens.workers, mp_context=ctx) as pool:
        futs = [pool.submit(_run_task, t) for t in tasks]
        for fut in as_completed(futs):
            try:
                table, args, rows, dt = fut.result()
            except Exception as err:
                say(f"  FAILED: {err!r}")
                continue
            append_rows(table, rows)
            n += 1
            eta = (time.time() - t0) / n * (len(tasks) - n)
            say(f"  {n}/{len(tasks)} {table} {args} ({dt:.0f} s), ETA {eta / 60:.0f} min")
    say("All groups done.")
    log.close()

if __name__ == "__main__" and os.environ.get("ENS_RUN", "1") == "1":
    run_all()


# %% Analysis: tables (mean, std, min, max over the realizations) and figures
# ------------------------------------------------------------------------------
# Run this cell alone after the runs (or while they run) to see the results.

def _read(table):
    path = os.path.join(ens.outdir, f"{table}.csv")
    return pd.read_csv(path) if os.path.isfile(path) else None

def _ms(x):
    """mean ± std (n = finite values / total)."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if not ok.any():
        return f"-- (0/{len(x)})"
    s = f"{np.mean(x[ok]):.1f} ± {np.std(x[ok], ddof=1) if ok.sum() > 1 else 0:.1f}"
    return s + (f" ({ok.sum()}/{len(x)})" if ok.sum() < len(x) else "")

def _table(df, index, columns, value):
    t = df.groupby(index + ([columns] if columns else []))[value].apply(_ms)
    return t.unstack(columns) if columns else t

def analyze(make_figs=True):
    out = []
    def show(title, obj):
        txt = obj.to_string() if hasattr(obj, "to_string") else str(obj)
        print(f"\n## {title}\n{txt}")
        out.append(f"## {title}\n\n```\n{txt}\n```\n")
    order = lambda df: df.assign(model=pd.Categorical(df.model, MODEL_KEYS, ordered=True))

    m = _read("models")
    if m is not None:
        m = order(m)
        for sc in ("nom", "lo"):
            sub = m[m.scen == sc]
            if len(sub):
                show(f"SER vs. true path, {sc} (dB), n = {sub.seed.nunique()} realizations",
                     sub.groupby("model", observed=True)[["coefs", "ser_s", "ser_f"]].agg(
                         lambda x: _ms(x) if x.name != "coefs" else int(x.iloc[0])))

    nt = _read("nom_tone")
    if nt is not None:
        nt = order(nt)
        n = nt.seed.nunique()
        sub = nt[np.isclose(nt.mu, 0.01)]
        cols = ["att", "att_tone1", "att_tone2", "att_tone3", "t20", "diff_fir"]
        show(f"Nominal, tonal, mu = 0.01 (tab:mf-tonal), n = {n}",
             sub.groupby("model", observed=True)[cols].agg(_ms))
        for thr in (5, 1):
            show(f"Nominal, tonal, convergence time {thr} % (s) (tab:mf-convergencia), n = {n}",
                 _table(nt, ["mu"], "model", f"tconv_{thr}"))
        # Paired difference to the FIR (same realization), convergence 5 %:
        piv = nt.pivot_table(index=["seed", "mu"], columns="model", values="tconv_5", observed=True)
        dif = piv.sub(piv["FIR"], axis=0).drop(columns="FIR")
        show("Nominal, tonal, convergence 5 %: model minus FIR, same realization (s)",
             dif.groupby("mu").agg(_ms))

    nb = _read("nom_bb")
    if nb is not None:
        nb = order(nb)
        cols = ["att"] + [f"att_mode{j}_5pct" for j in (1, 2, 3)] + ["diff_fir"]
        show(f"Nominal, broadband (tab:mf-banda-larga), n = {nb.seed.nunique()}",
             nb.groupby(["reference", "model"], observed=True)[cols].agg(_ms))

    lt = _read("lo_tone")
    if lt is not None:
        lt = order(lt)
        for mu, tsim in ens.lo_cases:
            sub = lt[np.isclose(lt.mu, mu) & np.isclose(lt.tsim, tsim)]
            if not len(sub):
                continue
            n = sub.seed.nunique()
            show(f"Low damping, tonal, mu = {mu:g}: attenuation (dB), n = {n}",
                 _table(sub, ["offset"], "model", "att"))
            show(f"Low damping, tonal, mu = {mu:g}: time to {ens.lo_att_conv:.0f} dB (s), n = {n}",
                 _table(sub, ["offset"], "model", "tconv"))
        sub = lt[np.isclose(lt.mu, ens.lo_cases[0][0])]
        show("Low damping: model error at the tone (phase deg, magnitude dB, effective step factor)",
             sub.groupby(["offset", "model"], observed=True)[["phase_err", "mag_err_db", "eff_factor"]].agg(_ms))
        # Item 7: step sweep (tsim = lo_sweep_tsim and the lo_cases runs)
        sw = lt[lt.seed.isin(ens.lo_sweep_seeds)]
        show(f"Low damping, step sweep: time to {ens.lo_att_conv:.0f} dB (s), seeds {ens.lo_sweep_seeds}",
             _table(sw, ["offset", "mu"], "model", "tconv"))
        show("Low damping, step sweep: attenuation (dB)", _table(sw, ["offset", "mu"], "model", "att"))

    lb = _read("lo_bb")
    if lb is not None:
        lb = order(lb)
        cols = (["att"] + [f"att_mode{j}_5pct_20s" for j in (1, 2, 3)] + ["att_long"] +
                [f"att_mode{j}_5pct" for j in (1, 2, 3)] + [f"att_mode{j}_narrow" for j in (1, 2, 3)])
        show(f"Low damping, broadband (tab:mf-amortecimento-banda). *_20s: last {ens.lo_tfinal:.0f} s, "
             f"nperseg {ens.lo_nperseg_short}; att_long and the others: last {ens.lo_bb_tlong:.0f} s, "
             f"nperseg {ens.lo_nperseg}; narrow = +-{ens.narrow_k} zeta f_n. n = {lb.seed.nunique()}",
             lb.groupby(["reference", "model"], observed=True)[cols].agg(_ms).T)

    with open(os.path.join(ens.outdir, "summary.md"), "w") as fh:
        fh.write("# Closed loop ensemble (ClosedLoop_Ensemble.py)\n\nmean ± std over the realizations; "
                 "(k/n) = runs that converged / total.\n\n" + "\n".join(out))
    if make_figs:
        _figures(nt, lt)

def _figures(nt, lt):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    colors = dict(zip(MODEL_KEYS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))
    def save(fig, name):
        fig.update_layout(title_text=None, margin=dict(t=40), template="plotly_white")
        try:
            fig.write_image(os.path.join(ens.outdir, name))
        except Exception as err:
            print(f"Could not save {name}: {err}")
    if nt is not None: # Convergence vs. step with the spread (fig:mf-convergencia)
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                            subplot_titles=["5 % da energia (13 dB)", "1 % da energia (20 dB)"])
        for j, thr in enumerate((5, 1)):
            for name in MODEL_KEYS:
                g = nt[nt.model == name].groupby("mu")[f"tconv_{thr}"]
                fig.add_scatter(x=g.mean().index, y=g.mean().values, error_y=dict(array=g.std().values),
                                name=name, legendgroup=name, showlegend=(j == 0), mode="lines+markers",
                                line=dict(color=colors[name]), row=1, col=j + 1)
            fig.update_xaxes(title_text="Passo μ_c", row=1, col=j + 1)
        fig.update_yaxes(title_text="Tempo de convergência (s)", row=1, col=1)
        fig.update_layout(width=1000, height=420)
        save(fig, "MF_ens_tempo_convergencia.pdf")
    if lt is not None: # Item 7: time to 13 dB vs. step and vs. effective step
        offs = [o for o in (0, -4, -8) if o in set(lt.offset)]
        sw = lt[lt.seed.isin(ens.lo_sweep_seeds)]
        fig = make_subplots(rows=2, cols=len(offs), shared_yaxes=True,
                            subplot_titles=[f"k = {o}" for o in offs] * 2)
        for j, off in enumerate(offs):
            for name in MODEL_KEYS:
                g = sw[(sw.model == name) & (sw.offset == off)]
                gm = g.groupby("mu")[["tconv", "eff_factor"]].mean()
                for row_, x in ((1, gm.index.values), (2, gm.index.values * gm.eff_factor.values)):
                    fig.add_scatter(x=x, y=gm.tconv.values, name=name, legendgroup=name,
                                    showlegend=(j == 0 and row_ == 1), mode="lines+markers",
                                    line=dict(color=colors[name]), row=row_, col=j + 1)
            fig.update_xaxes(type="log", title_text="Passo μ_c", row=1, col=j + 1)
            fig.update_xaxes(type="log", title_text="Passo efetivo μ_c |S/Ŝ| cos φ", row=2, col=j + 1)
        fig.update_yaxes(title_text="Tempo até 13 dB (s)", row=1, col=1)
        fig.update_yaxes(title_text="Tempo até 13 dB (s)", row=2, col=1)
        fig.update_layout(width=1100, height=750)
        save(fig, "MF_ens_passo_efetivo.pdf")

if __name__ == "__main__" and os.environ.get("ENS_ANALYZE", "1") == "1":
    analyze()
