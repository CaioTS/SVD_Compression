# %%
"""
Damping (zeta) of the beam modes from the FFT: identified FIR vs. FFT of the whole
record vs. Welch H1. Companion of Joint_SVD_Real.py (same data and identification).

Question: the half-power band of the ~5 Hz mode (~0.024 Hz) is narrower than one
bin of the FFT of the 8000-tap FIR (fs/8000 = 0.052 Hz). Does the FFT of the whole
record (fs/50813 = 0.0082 Hz), or a Welch estimate, give a better zeta?

Method: the same half-power rule as aux_functions.plot_fft_onesided_n_modes
(parabolic peak in dB, -3 dB crossings interpolated in dB) is applied to
    1. the FFT of the 8000-tap FIR (FIR-NLMS, one pass, mu = 0.4: current method);
    2. one FFT of the whole record, Y/X;
    3. Welch H1 = Sxy / Sxx (Hann window, 50 % overlap) for several segment lengths.
Because the true zeta of the beam is unknown, the methods are first compared on a
SIMULATED beam with known zeta and the same fs, record length, white input and
output noise (NMSE about -12 dB) as the test, over several random runs.

Figures (figs/):
    Welch_fig1_peaks.pdf          zoom on the 5 and 32 Hz peaks (simulated and measured)
    Welch_fig2_montecarlo.pdf     bias and scatter of each method (122 s records)
    Welch_fig3_floor.pdf          estimated vs. true zeta at 5 Hz (floor of a 122 s record)
    Welch_fig4_segment_rule.pdf   Welch bias vs. segment length / decay time tau

Run cell by cell in the VS Code Interactive Window with the "Mestrado" kernel, or as
a script. Set SHOW=0 in the environment to only save the figures. Takes a few
minutes (most of it in the FIR-NLMS runs and the 30-min records).
"""
import os
import sys
import numpy as np
import matplotlib
if os.environ.get("SHOW", "1") != "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import csd, welch, coherence, lfilter, freqz
from ActVibModules import ActVibSystem, Adaptive

DATANAME = "testO1_1_3010_1318.feather"
if "__file__" in globals(): # Run as a script
    HERE = os.path.dirname(os.path.abspath(__file__))
else: # Interactive Window: the working directory is the file folder or the workspace root
    HERE = next((d for d in [os.getcwd(),
                             os.path.join(os.getcwd(), "Experimental_tests"),
                             os.path.join(os.getcwd(), "SVD_Compression", "Experimental_tests")]
                 if os.path.isfile(os.path.join(d, DATANAME))), os.getcwd())
FIGDIR = os.path.join(HERE, "figs")
os.makedirs(FIGDIR, exist_ok=True)
SHOW = os.environ.get("SHOW", "1") == "1"

def save_fig(fig, name):
    fig.savefig(os.path.join(FIGDIR, name))
    if SHOW:
        plt.show()
    plt.close(fig)


# %% PARAMETERS

nfir = 8000                          # Identified FIR (as in Joint_SVD_Real.py)
mu, reg, avg_time = 0.4, 1e-3, 5.0   # FIR-NLMS settings (as in Joint_SVD_Real.py)
resync = True                        # Same repeated-sample handling as Joint_SVD_Real.py
modes = [4.94, 31.93, 88.7]          # Resonances (Hz) of the identified paths
search = 1.0                         # Peak searched within mode +- search (Hz)

# Simulated beam: 3 modes, zeta close to the measured ones, white uniform input,
# white output noise giving an output NMSE of about -12 dB (as the identification).
zeta_sim = [0.0024, 0.0010, 0.0012]
amp_sim = [0.4, 1.0, 0.5]
noise_db = -12.0
n_runs = 30                          # Random runs per Monte Carlo case
n_runs_sens = 12                     # Runs per true-zeta value (Fig. 3)
n_runs_long = 6                      # Runs of the 30-min records (Fig. 4)
welch_segs = [8192, 16384, 32768]    # Welch segment lengths on 122 s records
long_minutes = 30                    # Record length of the segment-rule study
long_segs = [4096, 8192, 16384, 32768, 65536, 131072]

C1, C2, C3, TXT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False})


# %% DATA (same as Joint_SVD_Real.py)

data = ActVibSystem.ActVibData(os.path.join(HERE, DATANAME))
fs = 1.0 / np.median(np.diff(data.time.values))
N = len(data)
x = data.dac1.values - np.mean(data.dac1.values)
y_s = data.imu2accz.values - np.mean(data.imu2accz.values) # Secondary path output
y_f = data.imu1accz.values - np.mean(data.imu1accz.values) # Feedback path output

def stale_rows(imu):
    """Rows that repeat the previous IMU sample (>= 2 of 3 acc. axes equal)."""
    v = data[[f"{imu}acc{a}" for a in "xyz"]].values
    return np.flatnonzero((v[1:] == v[:-1]).sum(axis=1) >= 2) + 1

def resync_imu(y, stale):
    """Drop the stale samples and put each fresh one at its sampling instant on the
    DAC1 grid (sample age falls linearly from 1 to 0 between repeats)."""
    k = np.arange(len(y))
    age = np.zeros(len(y))
    for a, b in zip(np.r_[0, stale], np.r_[stale, len(y)]):
        age[a:b] = (b - k[a:b]) / (b - a)
    keep = np.setdiff1d(k, stale)
    return np.interp(k, k[keep] - age[keep], y[keep])

if resync:
    y_s = resync_imu(y_s, stale_rows("imu2"))
    y_f = resync_imu(y_f, stale_rows("imu1"))
print(f"{N} samples, fs = {fs:.2f} Hz ({N / fs:.1f} s) | FFT bin: FIR {fs / nfir:.4f} Hz, "
      f"whole record {fs / N:.4f} Hz")


# %% ESTIMATORS

def half_power(f, A2, f0, w=search):
    """zeta by half power, same rule as aux_functions.plot_fft_onesided_n_modes
    (parabolic peak in dB, -3 dB crossings interpolated in dB), with the peak
    searched within f0 +- w. Returns (peak frequency, zeta)."""
    db = 10 * np.log10(A2 + 1e-300)
    m = np.flatnonzero((f > f0 - w) & (f < f0 + w))
    p = m[np.argmax(db[m])]
    y1, y2, y3 = db[p - 1], db[p], db[p + 1]
    dl = 0.5 * (y1 - y3) / (y1 - 2 * y2 + y3)
    fp = f[p] + dl * (f[1] - f[0])
    level = y2 - 0.25 * (y1 - y3) * dl - 3.0
    l = p
    while l > 0 and db[l] > level:
        l -= 1
    r = p
    while r < len(db) - 1 and db[r] > level:
        r += 1
    fl = f[l] + (level - db[l]) * (f[l + 1] - f[l]) / (db[l + 1] - db[l])
    fh = f[r - 1] + (level - db[r - 1]) * (f[r] - f[r - 1]) / (db[r] - db[r - 1])
    return fp, (fh - fl) / (2 * fp)

def fir_spectrum(x, y):
    """Current method: FFT of the 8000-tap FIR identified by FIR-NLMS (one pass)."""
    flt = Adaptive.FIRNLMS(memorysize=nfir, stepsize=mu, regularization=reg,
                           wwavgwindow=int(round(avg_time * fs)))
    flt.run(x, y, maxiter=None)
    return np.fft.rfftfreq(nfir, 1 / fs), np.abs(np.fft.rfft(flt.wwavg))**2

def record_spectrum(x, y):
    """One FFT of the whole record: Y/X (finest bin, no averaging)."""
    return np.fft.rfftfreq(len(y), 1 / fs), np.abs(np.fft.rfft(y) / np.fft.rfft(x))**2

def welch_h1(x, y, nps, overlap=0.5):
    """Welch H1 = Sxy / Sxx (Hann window). It averages the segments and removes the
    output noise that is not correlated with the input."""
    kw = dict(fs=fs, window="hann", nperseg=nps, noverlap=int(nps * overlap), detrend=False)
    f, Pxy = csd(x, y, **kw)
    _, Pxx = welch(x, **kw)
    return f, np.abs(Pxy / Pxx)**2

def n_segments(n, nps, overlap=0.5):
    return (n - nps) // int(nps * (1 - overlap)) + 1

def sim_sections(zt):
    """One 2nd-order section (damped sinusoid impulse response) per mode."""
    out = []
    for f0, z, a in zip(modes, zt, amp_sim):
        w = 2 * np.pi * f0 / fs
        r, wd = np.exp(-z * w), w * np.sqrt(1 - z * z)
        out.append((a * np.array([0.0, np.sin(wd)]), np.array([1.0, -2 * r * np.cos(wd), r * r])))
    return out

def simulate(rng, zt, n=None):
    """Simulated test: white uniform input, 3 modes, white output noise."""
    n = N if n is None else n
    xx = rng.uniform(-1, 1, n)
    yy = sum(lfilter(b, a, xx) for b, a in sim_sections(zt))
    return xx, yy + rng.normal(0, np.sqrt(10**(noise_db / 10)) * yy.std(), n)


# %% MEASURED DATA: ZETA BY EACH METHOD

meas = {}
for name, y in [("secondary", y_s), ("feedback", y_f)]:
    meas[name] = {"FIR 8000 (current)": fir_spectrum(x, y),
                  "whole record Y/X": record_spectrum(x, y),
                  **{f"Welch H1 {nps}": welch_h1(x, y, nps) for nps in welch_segs}}
    print(f"\n{name} path (measured): zeta by half power")
    for meth, (f, A2) in meas[name].items():
        row = " | ".join(f"{half_power(f, A2, m)[1]:.5f}" for m in modes)
        print(f"  {meth:20s} {row}")
for nps in welch_segs:
    _, Cxy = coherence(x, y_s, fs=fs, window="hann", nperseg=nps, noverlap=nps // 2)
    f = np.fft.rfftfreq(nps, 1 / fs)
    print(f"  coherence, secondary, Welch {nps} ({n_segments(N, nps)} seg.): " +
          " | ".join(f"{m} Hz {Cxy[np.argmin(abs(f - m))]:.2f}" for m in modes))


# %% FIGURE 1: ZOOM ON THE 5 AND 32 Hz PEAKS (simulated and measured)

style = {"FIR 8000 (current)": dict(color=C1, lw=2, marker="o", ms=4),
         "whole record Y/X": dict(color=C2, lw=1, alpha=0.8),
         "Welch H1 32768": dict(color=C3, lw=2, ls="--", marker="s", ms=3)}
labels = {"FIR 8000 (current)": "FFT of the 8000-tap FIR (current)",
          "whole record Y/X": "one FFT of the whole record, Y/X",
          "Welch H1 32768": f"Welch H1, Hann, 32768 ({n_segments(N, 32768)} segments)"}
x_sim, y_sim = simulate(np.random.default_rng(7), zeta_sim)
sim_spec = {k: fn for k, fn in [("FIR 8000 (current)", fir_spectrum(x_sim, y_sim)),
                                ("whole record Y/X", record_spectrum(x_sim, y_sim)),
                                ("Welch H1 32768", welch_h1(x_sim, y_sim, 32768))]}
f_true = np.linspace(0.01, fs / 2, 400000)
H_true = sum(freqz(b, a, worN=f_true, fs=fs)[1] for b, a in sim_sections(zeta_sim))

fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
for row, (spec, title) in enumerate([(sim_spec, "SIMULATED beam"), (meas["secondary"], "MEASURED secondary path")]):
    for col, (f0, span) in enumerate([(modes[0], 0.25), (modes[1], 0.35)]):
        a = ax[row, col]
        for k in style:
            f, A2 = spec[k]
            m = (f > f0 - span) & (f < f0 + span)
            ref = A2[(f > f0 - 0.1) & (f < f0 + 0.1)].max()
            a.plot(f[m], 10 * np.log10(A2[m] / ref), label=f"{labels[k]}: ζ = {half_power(f, A2, f0)[1]:.4f}", **style[k])
        if row == 0:
            m = (f_true > f0 - span) & (f_true < f0 + span)
            A = np.abs(H_true[m])**2
            a.plot(f_true[m], 10 * np.log10(A / A.max()), color=TXT, lw=1.5, ls=":",
                   label=f"true response: ζ = {zeta_sim[col]}")
        a.axhline(-3, color="#666666", lw=1, ls="-.")
        a.text(f0 + span * 0.97, -2.6, "−3 dB", ha="right", color="#666666", fontsize=9)
        a.set_ylim(-25, 6)
        a.set_xlim(f0 - span, f0 + span)
        a.set_xlabel("Frequency (Hz)")
        a.set_ylabel("|H|² (dB, peak = 0)")
        a.set_title(f"{title} - {f0} Hz mode", loc="left", fontsize=11)
        a.legend(fontsize=8, loc="lower center", frameon=False)
fig.suptitle("Fig. 1  Zoom on the 5 Hz and 32 Hz peaks: the whole-record FFT has fine bins but jagged, random peaks\n"
             "(top row: simulation with the same fs, length, white input and noise level as the test)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
save_fig(fig, "Welch_fig1_peaks.pdf")


# %% MONTE CARLO (122 s records): BIAS AND SCATTER OF EACH METHOD

rng = np.random.default_rng(1)
methods_mc = ["FIR 8000 (current)", "whole record Y/X"] + [f"Welch H1 {nps}" for nps in welch_segs]
est = {k: [] for k in methods_mc}
for it in range(n_runs):
    xx, yy = simulate(rng, zeta_sim)
    spec = {"FIR 8000 (current)": fir_spectrum(xx, yy), "whole record Y/X": record_spectrum(xx, yy),
            **{f"Welch H1 {nps}": welch_h1(xx, yy, nps) for nps in welch_segs}}
    for k, (f, A2) in spec.items():
        est[k].append([half_power(f, A2, m)[1] for m in modes])
ratio = {k: np.array(v) / np.array(zeta_sim) for k, v in est.items()}
print(f"\nSimulation, {n_runs} runs of {N / fs:.0f} s: zeta_est / zeta_true, mean ± std (5 | 32 | 89 Hz)")
for k, v in ratio.items():
    print(f"  {k:20s} " + " | ".join(f"{m:5.2f} ± {s:4.2f}" for m, s in zip(v.mean(0), v.std(0))))


# %% FIGURE 2: MONTE CARLO SUMMARY

names = {"FIR 8000 (current)": "FFT of 8000-tap FIR\n(current)",
         "whole record Y/X": "one FFT of whole\nrecord, Y/X",
         **{f"Welch H1 {nps}": f"Welch Hann {nps}\n({n_segments(N, nps)} seg.)" for nps in welch_segs}}
fig, ax = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
for j, nm in enumerate(["5 Hz", "32 Hz", "89 Hz"]):
    a = ax[j]
    for i, k in enumerate(methods_mc):
        m, s = ratio[k][:, j].mean(), ratio[k][:, j].std()
        c = C1 if i == 0 else (C2 if i == 1 else C3)
        a.errorbar(m, i, xerr=s, fmt="o", color=c, ms=8, capsize=4, lw=2)
        a.text(m, i + 0.3, f"{m:.2f} ± {s:.2f}", ha="center", fontsize=8, color=TXT)
    a.axvline(1, color=TXT, lw=1.2, ls=":")
    a.set_yticks(range(len(methods_mc)))
    a.set_yticklabels([names[k] for k in methods_mc], fontsize=8.5)
    a.set_ylim(len(methods_mc) - 0.4, -0.5)
    a.set_title(f"{nm} mode", loc="left", fontsize=11)
    a.set_xlabel("ζ estimated / ζ true")
fig.suptitle(f"Fig. 2  SIMULATION, {n_runs} random runs of {N / fs:.0f} s each: bias (dot) and scatter "
             "(bar = ± 1 std) of each method.  1.0 = exact.", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
save_fig(fig, "Welch_fig2_montecarlo.pdf")


# %% FIGURE 3: THE 5 Hz FLOOR OF A 122 s RECORD (estimated vs. true zeta)

z5_values = np.array([0.0006, 0.0012, 0.0024, 0.0048])
sens = {"FIR 8000 (current)": [], "Welch H1 32768": []}
for z5 in z5_values:
    zt = [z5, zeta_sim[1], zeta_sim[2]]
    runs = {k: [] for k in sens}
    for it in range(n_runs_sens):
        xx, yy = simulate(rng, zt)
        for k, (f, A2) in [("FIR 8000 (current)", fir_spectrum(xx, yy)),
                           ("Welch H1 32768", welch_h1(xx, yy, 32768))]:
            runs[k].append(half_power(f, A2, modes[0])[1])
    for k in sens:
        sens[k].append((np.mean(runs[k]), np.std(runs[k])))
print("\nTrue zeta at 5 Hz -> estimated (mean ± std)")
for i, z5 in enumerate(z5_values):
    print(f"  {z5:.4f}: " + " | ".join(f"{k} {sens[k][i][0]:.5f} ± {sens[k][i][1]:.5f}" for k in sens))

fig, a = plt.subplots(figsize=(6.5, 5))
a.plot([0, .0055], [0, .0055], color=TXT, ls=":", lw=1.2, label="perfect estimate (y = x)")
for (k, v), c, fmt, sh in [(("FIR 8000 (current)", sens["FIR 8000 (current)"]), C1, "o-", 0.97),
                           (("Welch H1 32768", sens["Welch H1 32768"]), C3, "s--", 1.03)]:
    v = np.array(v)
    a.errorbar(z5_values * sh, v[:, 0], yerr=v[:, 1], fmt=fmt, color=c, ms=7, capsize=4, lw=2,
               label=labels.get(k, k))
floor = np.mean([sens[k][0][0] for k in sens])
a.axhline(floor, color="#666666", lw=1, ls="--")
a.text(0.0049, floor + 0.0001, f"floor ≈ {floor:.4f}", ha="right", fontsize=9, color="#666666")
a.axvline(0.0024, color="#666666", lw=1, ls="-.")
a.text(0.00245, 0.0050, "envelope estimate\nof the real beam", fontsize=8.5, color="#666666")
a.set_xlim(0, .0053)
a.set_ylim(0, .0053)
a.set_xlabel("true ζ of the 5 Hz mode")
a.set_ylabel("estimated ζ")
a.legend(fontsize=8.5, frameon=False, loc="upper left")
a.set_title(f"Fig. 3  SIMULATION, {N / fs:.0f} s records: below the floor\n"
            "neither method can follow the true 5 Hz damping", loc="left", fontsize=11)
fig.tight_layout()
save_fig(fig, "Welch_fig3_floor.pdf")


# %% FIGURE 4: WELCH BIAS vs. SEGMENT LENGTH / DECAY TIME (long records)
# Proposed procedure for a new test: Welch H1, Hann, 50 % overlap, segment length
# T_seg >= ~20 tau for each mode (tau = 1 / (2 pi f zeta)), >= ~10 segments.

n_long = int(long_minutes * 60 * fs)
res = {nps: [] for nps in long_segs}
for it in range(n_runs_long):
    xx, yy = simulate(rng, zeta_sim, n_long)
    for nps in long_segs:
        f, A2 = welch_h1(xx, yy, nps)
        res[nps].append([half_power(f, A2, m)[1] for m in modes])
tau = 1 / (2 * np.pi * np.array(modes) * np.array(zeta_sim))
print(f"\n{long_minutes}-min records, Welch H1 (Hann, 50 %): zeta_est / zeta_true (5 | 32 | 89 Hz)")
for nps in long_segs:
    v = np.array(res[nps]) / np.array(zeta_sim)
    print(f"  nperseg {nps:6d} ({nps / fs:6.1f} s, {n_segments(n_long, nps):3d} seg.): " +
          " | ".join(f"{m:4.2f} ± {s:4.2f}" for m, s in zip(v.mean(0), v.std(0))))

fig, a = plt.subplots(figsize=(8, 5))
for j, (c, mk, nm) in enumerate([(C1, "o", "5 Hz"), (C2, "s", "32 Hz"), (C3, "^", "89 Hz")]):
    T = np.array(long_segs) / fs / tau[j]
    v = np.array([res[s] for s in long_segs])[:, :, j] / zeta_sim[j]
    a.errorbar(T, v.mean(1), yerr=v.std(1), fmt=mk + "-", color=c, ms=7, capsize=3, lw=2,
               label=f"{nm} mode (τ = {tau[j]:.1f} s)")
a.axhline(1, color=TXT, ls=":", lw=1.2)
a.axvline(20, color="#666666", ls="-.", lw=1)
a.text(21, 3.2, "proposed rule:\nT_seg ≥ 20 τ", fontsize=9, color="#666666")
a.set_xscale("log")
a.set_xlabel("segment length T_seg / decay time τ   (τ = 1 / (2π f ζ))")
a.set_ylabel("ζ estimated / ζ true")
a.legend(frameon=False, fontsize=9)
a.set_title(f"Fig. 4  SIMULATION, {long_minutes}-min records, Welch H1 (Hann, 50 %): a segment shorter than ~20 τ\n"
            "widens the peak and overestimates ζ, whatever the mode", loc="left", fontsize=11)
fig.tight_layout()
save_fig(fig, "Welch_fig4_segment_rule.pdf")

# %%
