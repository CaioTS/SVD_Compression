# %%
"""
Joint SVD of the secondary and feedback paths with REAL data (simple version).

Steps:
    1. Identify both paths with an 8000-tap FIR (FIR-NLMS, one pass, mu = 0.4).
    2. Apply the decisions of SVD_FPGA/python/methodology.py to the identified
       FIRs: resonances, rank r = 2 x modes, half-power damping, accommodation
       times and choose_RC.
    3. Head and tail: head length n_delay chosen from the measured responses, and
       the 2 singular values (pair) of each mode shown with the Hankel (SSA)
       decomposition of the tail.
    4. Individual SVD (one per path) and joint SVD (shared U, V) of the stacked
       FIRs: singular values, errors and compression rates against the FIR.
    5. Noise floor of the identified FIRs (non-causal taps), compared with the
       compression errors.

Paths (same actuator, DAC1 noise excitation):
    secondary path: DAC1 -> IMU2 acc. z (upper position)
    feedback path : DAC1 -> IMU1 acc. z (lower position)

Run cell by cell in the VS Code Interactive Window with the "Mestrado" kernel,
or as a script. Set SHOW=0 in the environment to only save the figures.
"""
import os
import sys
import numpy as np
from scipy.signal import lfilter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
if not SHOW: # The aux_functions plots call fig.show() themselves
    go.Figure.show = lambda *args, **kwargs: None

FPGA_PY = os.path.normpath(os.path.join(HERE, "..", "..", "SVD_FPGA", "python"))
if FPGA_PY not in sys.path:
    sys.path.append(FPGA_PY)
from aux_functions import (plot_fft_onesided_pair, plot_fft_onesided_n_modes, choose_RC,
                           format_W, calc_fir_utilization, lagged_matrix)

def save_fig(fig, name):
    """No title (the LaTeX caption is used), as in methodology.py."""
    fig.update_layout(title_text=None, margin=dict(t=40))
    fig.write_image(os.path.join(FIGDIR, name))
    if SHOW:
        fig.show()


# %% PARAMETERS

nfir = 8000           # FIR length (19.2 s)
mu = 0.4              # NLMS step size: best output NMSE in one pass with 8000 taps
                      # (one-pass sweep, NMSE S / F: 0.3 -> -9.09 / -9.34 dB,
                      #  0.4 -> -9.32 / -9.65 dB, 0.5 -> -9.18 / -9.52 dB,
                      #  0.6 -> -8.91 / -9.24 dB)
reg = 1e-3            # NLMS regularization (as in Real_filters_creation.ipynb)
avg_time = 5.0        # The coefficients are averaged over the last 5 s
n_modes = 3           # Resonances searched (methodology.py): ~5, ~32 and ~89 Hz
Threshold = [0.05, 0.02, 0.01] # Accommodation thresholds (methodology.py)
d_values = np.arange(0, 21) # Head lengths tested (samples); n_delay is chosen among them
head_tol = 0.005      # n_delay: shortest head within 0.5 % of the smallest error
ssa_L = 1000          # Rows of the Hankel matrix used to show the pairs (L >> period of 5 Hz)
nacausal = 250        # Non-causal taps used to estimate the noise floor of the FIR
rc_mode = "extend"    # choose_RC mode (methodology.py)
rc_max_ratio = 1.5
resync = True         # Remove the repeated (stale) IMU samples and resynchronize them
                      # with DAC1 (see the DATA cell). False = raw data, as before.


# %% DATA AND IDENTIFICATION (FIR-NLMS, one pass)

data = ActVibSystem.ActVibData(os.path.join(HERE, DATANAME))
fs = 1.0 / np.median(np.diff(data.time.values)) # ~416 Hz
x = data.dac1.values
y_s = data.imu2accz.values - np.mean(data.imu2accz.values) # Secondary path output
y_f = data.imu1accz.values - np.mean(data.imu1accz.values) # Feedback path output

# Repeated IMU samples (capture bug). The IMU clocks are a little slower than the
# loop, so the loop sometimes reads the same IMU sample twice (stale read): every
# ~79 rows for IMU2 and ~117 rows for IMU1. Between two repeats the true sampling
# instant drifts by one full sample, which modulates the response and puts
# sidebands at f_mode +- k * fs / 79 (or / 117) in the FFT of the identified FIR.
# Fix: drop the repeated IMU samples and interpolate the fresh ones back onto the
# DAC1 grid at their sampling instants. DAC1 is not touched (each DAC1 sample did
# reach the actuator), so both paths keep the same fs.
def stale_rows(imu):
    """Rows that repeat the previous IMU sample. A read during the register update
    can change one axis, so a row is stale when >= 2 of the 3 accelerometer axes
    repeat (3 equal axes by chance is negligible)."""
    v = data[[f"{imu}acc{a}" for a in "xyz"]].values
    return np.flatnonzero((v[1:] == v[:-1]).sum(axis=1) >= 2) + 1

def resync_imu(y, stale):
    """Drop the stale samples and put each fresh one at its sampling instant on the
    DAC1 grid. Between two repeats a and b the age of the sample read falls
    linearly from 1 to 0 samples (the IMU is slower than the loop)."""
    k = np.arange(len(y))
    age = np.zeros(len(y))
    for a, b in zip(np.r_[0, stale], np.r_[stale, len(y)]):
        age[a:b] = (b - k[a:b]) / (b - a)
    keep = np.setdiff1d(k, stale)
    return np.interp(k, k[keep] - age[keep], y[keep])

if resync:
    for imu, name in [("imu2", "secondary"), ("imu1", "feedback")]:
        st = stale_rows(imu)
        period = np.median(np.diff(st))
        print(f"{imu} ({name}): {len(st)} repeated samples, one every {period:.0f} rows "
              f"-> IMU rate {fs * (1 - len(st) / len(x)):.2f} Hz, sidebands every "
              f"{fs / period:.2f} Hz")
    y_s = resync_imu(y_s, stale_rows("imu2"))
    y_f = resync_imu(y_f, stale_rows("imu1"))

# Excitation check (Arranjo experimental): sampling period, distribution and
# whiteness of the DAC1 noise. Whiteness: fraction of the normalized
# autocorrelation lags 1..100 inside +-2/sqrt(N) (about 95 % for white noise).
dt = np.diff(data.time.values)
xc = x - np.mean(x)
r = np.fft.irfft(np.abs(np.fft.rfft(xc, 2 * len(xc)))**2)[:len(xc)]
r = r / r[0]
bound = 2 / np.sqrt(len(xc))
print(f"Sampling period {np.median(dt) * 1e3:.3f} ms (min {dt.min() * 1e3:.3f}, "
      f"max {dt.max() * 1e3:.3f}) -> fs = {fs:.2f} Hz")
print(f"DAC1: min {x.min():.4f}, max {x.max():.4f}, std {x.std():.4f} "
      f"(uniform on [-1, 1]: {1 / np.sqrt(3):.4f})")
print(f"Autocorrelation lags 1-100: {np.mean(np.abs(r[1:101]) < bound) * 100:.0f} % "
      f"inside +-{bound:.4f}, max |r| = {np.abs(r[1:101]).max():.4f}")

def identify(x, y, n):
    f = Adaptive.FIRNLMS(memorysize=n, stepsize=mu, regularization=reg,
                         wwavgwindow=int(round(avg_time * fs)))
    f.run(x, y, maxiter=None)
    return f.wwavg

def nmse_db(y, h):
    """Output NMSE (dB) of h predicting the measured y from x (start-up skipped)."""
    e = y[nfir:] - lfilter(h, 1.0, x)[nfir:]
    return 10 * np.log10(np.mean(e**2) / np.mean(y[nfir:]**2))

wsecimpulse = identify(x, y_s, nfir) # Names used in methodology.py
wfbkimpulse = identify(x, y_f, nfir)
print(f"{len(x)} samples, fs = {fs:.2f} Hz ({len(x) / fs:.1f} s) | FIR: {nfir} taps, mu = {mu}")
print(f"Output NMSE of the FIR: secondary {nmse_db(y_s, wsecimpulse):.2f} dB, "
      f"feedback {nmse_db(y_f, wfbkimpulse):.2f} dB")


# %% METHODOLOGY: FFT OF SECONDARY AND FEEDBACK PATH
fig = plot_fft_onesided_pair(wsecimpulse, wfbkimpulse, fs=fs,
                             labels=("Secondary path", "Feedback path"),
                             title="Frequency response of the paths")

# %% METHODOLOGY: RESONANCES, RANK AND HALF-POWER DAMPING
damping = {}
for name, h in [("secondary", wsecimpulse), ("feedback", wfbkimpulse)]:
    results = plot_fft_onesided_n_modes(h, fs, title=f"FFT {name}", n_modes=n_modes)
    frequencies = np.array([r["frequency"] for r in results])
    bw = np.array([r["bandwidth_3db"] for r in results])
    damping[name] = (frequencies, bw / (2 * frequencies))
    print(f"{name:9s}: f = {np.round(frequencies, 2)} Hz | zeta = {np.round(damping[name][1], 5)}")

frequencies, damping_coef = damping["secondary"]
rank = 2 * len(frequencies) # Each mode is a pair of complex conjugate poles
print(f"{len(frequencies)} resonances -> rank r = {rank}")

rank_joint = rank # Same number of branches in the joint SVD (r = 2 x modes)

# %% FIGURE: IDENTIFIED IMPULSE RESPONSES AND FREQUENCY RESPONSES (dissertation)
fig = make_subplots(rows=2, cols=1, vertical_spacing=0.15,
                    subplot_titles=("Resposta ao impulso identificada", "Resposta em frequência"))
for name, h, color in [("Caminho secundário", wsecimpulse, "#1f77b4"),
                       ("Caminho de <i>feedback</i>", wfbkimpulse, "#ff7f0e")]:
    fig.add_trace(go.Scatter(x=np.arange(len(h)) / fs, y=h, name=name, legendgroup=name,
                             line=dict(color=color, width=1)), row=1, col=1)
    f_db, m_db = np.fft.rfftfreq(len(h), 1 / fs), 20 * np.log10(np.abs(np.fft.rfft(h)) + 1e-12)
    fig.add_trace(go.Scatter(x=f_db, y=m_db, name=name, legendgroup=name, showlegend=False,
                             line=dict(color=color, width=1)), row=2, col=1)
for f0 in frequencies:
    fig.add_vline(x=f0, line=dict(color="gray", dash="dot"), row=2, col=1)
fig.update_xaxes(title_text="Tempo (s)", row=1, col=1)
fig.update_xaxes(title_text="Frequência (Hz)", range=[0, fs / 2], row=2, col=1)
fig.update_yaxes(title_text="Amplitude", row=1, col=1)
fig.update_yaxes(title_text="Magnitude (dB)", row=2, col=1)
fig.update_layout(template="plotly_white", width=900, height=650)
save_fig(fig, "Real_identified_paths.pdf")

# %% METHODOLOGY: ACCOMMODATION TIME AND FILTER LENGTH
acc_time = np.array([-np.log(t) / (2 * np.pi * damping_coef * frequencies) for t in Threshold])
filter_lengths = {t: int(np.ceil(acc_time[i].max() * fs)) for i, t in enumerate(Threshold)}
for i, t in enumerate(Threshold):
    print(f"Threshold {t:.2f}: times {np.round(acc_time[i], 2)} s -> {filter_lengths[t]} samples")

# The FIR length is set by the 5 % accommodation time of the SECOND mode
# (~32 Hz), not of the slowest one. The ~5 Hz mode would need far more taps
# than the 8000 identified (its half-power band is about one FFT bin wide and
# the envelope gives ~40 s, ~16700 taps), so it is truncated before reaching 5 %.
mode_len = np.argsort(frequencies)[1] # Index of the 2nd mode (in frequency)
len_filter = int(np.ceil(acc_time[Threshold.index(0.05), mode_len] * fs))
assert len_filter <= nfir
print(f"5 % length of the {frequencies[mode_len]:.2f} Hz mode: {len_filter} taps "
      f"(slowest mode would need {filter_lengths[0.05]})")

# %% HEAD AND TAIL: CHOICE OF THE HEAD LENGTH n_delay
# The tail h[d:] is a sum of decaying exponentials (2 per mode, rank 2M), but
# the first samples are not: transport delay (h[0] ~ 0 in the secondary path,
# h[0..1] small in the feedback path), sensor and actuator dynamics and fast
# decaying modes. They are kept as a direct FIR "head" of d taps. In the
# simulation d = 2 was exact; here d is chosen from the data: for each d, the
# tail h[d:] is stacked (same R x C for every d, so the cases are comparable)
# and compressed with r branches, and the error of the whole response (head
# kept) is computed. Both paths must use the same d, because the joint SVD
# shares U and V between their tails.
Rh, Ch, _, _ = choose_RC(len_filter - d_values.max(), rc_mode, rc_max_ratio, verbose=False)
if d_values.max() + Rh * Ch > len_filter: # "extend" took more samples than available
    Rh, Ch, _, _ = choose_RC(len_filter - d_values.max(), "factor", rc_max_ratio, verbose=False)

def compression_errors(d, R, C, r, rj):
    """Relative error of the whole response (head kept), individual SVD with rank
    r and joint SVD with rank rj, of the tails h[d:d+R*C].
    Returns (ind S, ind F, joint S, joint F)."""
    hs_d, hf_d = wsecimpulse[:d + R * C], wfbkimpulse[:d + R * C]
    Xs_d, Xf_d = format_W(hs_d[d:], C), format_W(hf_d[d:], C)
    out = []
    for X, h in [(Xs_d, hs_d), (Xf_d, hf_d)]:
        sv = np.linalg.svd(X, compute_uv=False)
        out.append(np.sqrt(np.sum(sv[r:]**2)) / np.linalg.norm(h))
    Xs_n, Xf_n = Xs_d / np.linalg.norm(Xs_d), Xf_d / np.linalg.norm(Xf_d)
    U = np.linalg.svd(np.hstack([Xs_n, Xf_n]), full_matrices=False)[0][:, :rj]
    V = np.linalg.svd(np.vstack([Xs_n, Xf_n]), full_matrices=False)[2][:rj].T
    for X, h in [(Xs_d, hs_d), (Xf_d, hf_d)]:
        out.append(np.linalg.norm(X - U @ (U.T @ X @ V) @ V.T) / np.linalg.norm(h))
    return out

head_err = np.array([compression_errors(d, Rh, Ch, rank, rank_joint) for d in d_values])
err_joint = np.sqrt(head_err[:, 2]**2 + head_err[:, 3]**2) # Both paths together
n_delay = int(d_values[np.argmax(err_joint <= (1 + head_tol) * err_joint.min())])

print(f"\nHead length sweep (tail {Rh} x {Ch}, r = {rank} individual, {rank_joint} joint), "
      f"relative error of the whole response (dB):")
print(f"{'d':>3s} | {'ind. S':>7s} {'ind. F':>7s} | {'joint S':>7s} {'joint F':>7s}")
for d, e in zip(d_values, 20 * np.log10(head_err)):
    print(f"{d:3d} | {e[0]:7.2f} {e[1]:7.2f} | {e[2]:7.2f} {e[3]:7.2f}"
          + ("   <- n_delay" if d == n_delay else ""))
print(f"n_delay = {n_delay} samples ({1000 * n_delay / fs:.1f} ms): shortest head within "
      f"{100 * head_tol:.1f} % of the smallest joint error")

fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                    subplot_titles=("Primeiras amostras da resposta ao impulso",
                                    f"Erro, r = {rank} (individual) e {rank_joint} (conjunta)"))
for name, h, color in [("Caminho secundário", wsecimpulse, "#1f77b4"),
                       ("Caminho de <i>feedback</i>", wfbkimpulse, "#ff7f0e")]:
    n0 = np.arange(30)
    fig.add_trace(go.Scatter(x=n0, y=h[:30] / np.abs(h).max(), mode="lines+markers", name=name,
                             legendgroup=name, line=dict(color=color, width=1)), row=1, col=1)
for k, (lab, color, dash) in enumerate([("Secundário, SVD individual", "#1f77b4", "solid"),
                                        ("<i>Feedback</i>, SVD individual", "#ff7f0e", "solid"),
                                        ("Secundário, SVD conjunta", "#1f77b4", "dash"),
                                        ("<i>Feedback</i>, SVD conjunta", "#ff7f0e", "dash")]):
    fig.add_trace(go.Scatter(x=d_values, y=20 * np.log10(head_err[:, k]), mode="lines+markers",
                             name=lab, line=dict(color=color, dash=dash)), row=1, col=2)
fig.add_vline(x=n_delay - 0.5, line=dict(color="gray", dash="dot"), row=1, col=1)
fig.add_vline(x=n_delay, line=dict(color="gray", dash="dot"), row=1, col=2)
fig.update_xaxes(title_text="Amostra n", row=1, col=1)
fig.update_xaxes(title_text="Comprimento da cabeça d (amostras)", row=1, col=2)
fig.update_yaxes(title_text="h[n] / max|h|", row=1, col=1)
fig.update_yaxes(title_text="‖h − h<sub>c</sub>‖ / ‖h‖ (dB)", row=1, col=2)
fig.update_layout(template="plotly_white", width=1100, height=450)
save_fig(fig, "Real_head_length.pdf")


# %% METHODOLOGY: R x C OF THE STACKED MATRIX
# Largest R x C (choose_RC) whose tail still fits in the identified taps.
n_svd = len_filter - n_delay
while True:
    R_rows, C_cols, len_svd, n_zeros = choose_RC(n_svd, rc_mode, rc_max_ratio, verbose=False)
    if n_delay + len_svd <= nfir:
        break
    n_svd -= 1
len_total = n_delay + len_svd
assert n_zeros == 0
print(f"R x C = {R_rows} x {C_cols} | len_total = {len_total} = {n_delay} (head) + {len_svd}")

hs, hf = wsecimpulse[:len_total], wfbkimpulse[:len_total]
Xs = format_W(hs[n_delay:], C_cols) # R x C, as in methodology.py
Xf = format_W(hf[n_delay:], C_cols)
assert np.array_equal(Xs.ravel(order="F"), hs[n_delay:]) # Stacking is exact (no padding)


# %% HEAD AND TAIL: TWO SINGULAR VALUES PER MODE (HANKEL / SSA OF THE TAIL)
# In the stacked matrix (R x C blocks) the two singular values of a mode are not
# equal, so the pairs are hard to see. In the Hankel matrix of the tail
# (L x K, both much longer than the period of the slowest mode) each mode gives
# two almost equal singular values. Each elementary term sigma_i u_i v_i^T is
# turned back into a time series by diagonal averaging (SSA reconstructed
# component, Golyandina2013 Sec. 2.1.1), and the FFT of the sum of each pair
# shows which resonance it carries (same as methodology.py, section "FFT OF THE
# RECONSTRUCTED COMPONENTS OF EACH PAIR"). The pair after the 2M modelled ones
# is also shown: it is the level the modelled modes must stand out from.
def reconstructed_components(xt, L, n_comp):
    N, K = len(xt), len(xt) - L + 1
    U_x, S_x, VT_x = np.linalg.svd(lagged_matrix(xt, L), full_matrices=False)
    n = np.arange(N)
    count = np.minimum.reduce([n + 1, np.full(N, L), np.full(N, K), N - n])
    rc = np.stack([S_x[i] * np.convolve(U_x[:, i], VT_x[i]) / count for i in range(n_comp)], axis=1)
    return rc, S_x

npair = rank // 2 + 1 # Modelled pairs + the next one
nfft_p = 1 << 15
freqs_p = np.fft.rfftfreq(nfft_p, 1 / fs)
pair_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"][:npair - 1] + ["#7f7f7f"]
fig = make_subplots(rows=1, cols=3, column_widths=[0.28, 0.36, 0.36], horizontal_spacing=0.07,
                    subplot_titles=("Valores singulares (Hankel)", "Caminho secundário",
                                    "Caminho de <i>feedback</i>"))
for col, (name, h, color) in enumerate([("Secundário", hs, "#1f77b4"),
                                        ("<i>Feedback</i>", hf, "#ff7f0e")], 2):
    rc, S_h = reconstructed_components(h[n_delay:], ssa_L, 2 * npair)
    fig.add_trace(go.Scatter(x=np.arange(1, 13), y=S_h[:12] / S_h[0], mode="lines+markers",
                             name=name, line=dict(color=color)), row=1, col=1)
    print(f"\n{name.replace('<i>', '').replace('</i>', '')} path, Hankel {ssa_L} x {len(h) - n_delay - ssa_L + 1}:")
    for k in range(npair):
        comp = rc[:, 2 * k] + rc[:, 2 * k + 1]
        spec = 20 * np.log10(np.abs(np.fft.rfft(comp, nfft_p)) + 1e-12)
        fpk = freqs_p[np.argmax(spec)]
        modelled = k < rank // 2
        print(f"  pair {k + 1} (sigma {2 * k + 1}, {2 * k + 2}): sigma/sigma1 = "
              f"{S_h[2 * k] / S_h[0]:.3f}, {S_h[2 * k + 1] / S_h[0]:.3f} | peak at {fpk:6.2f} Hz"
              + ("" if modelled else "   (not modelled)"))
        fig.add_trace(go.Scatter(x=freqs_p, y=spec, showlegend=False,
                                 name=f"σ{2 * k + 1} + σ{2 * k + 2}",
                                 line=dict(color=pair_colors[k], width=1.5 if modelled else 1,
                                           dash="solid" if modelled else "dot")), row=1, col=col)
        fig.add_annotation(x=fpk, y=spec.max(), text=f"σ{2 * k + 1}+σ{2 * k + 2}<br>{fpk:.1f} Hz",
                           showarrow=False, yshift=18, font=dict(size=10, color=pair_colors[k]),
                           row=1, col=col)
    fig.update_xaxes(title_text="Frequência (Hz)", range=[0, fs / 2], row=1, col=col)
fig.add_vline(x=rank + 0.5, line=dict(color="gray", dash="dot"), row=1, col=1)
fig.update_yaxes(type="log", title_text="σ<sub>k</sub> / σ<sub>1</sub>", row=1, col=1)
fig.update_xaxes(title_text="Índice k", row=1, col=1)
fig.update_yaxes(title_text="Magnitude (dB)", row=1, col=2)
fig.update_layout(template="plotly_white", width=1300, height=450,
                  legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"))
save_fig(fig, "Real_Hankel_pairs.pdf")


# %% INDIVIDUAL AND JOINT SVD

# Individual: one SVD per path.
Us, Ss, VTs = np.linalg.svd(Xs, full_matrices=False)
Uf, Sf, VTf = np.linalg.svd(Xf, full_matrices=False)

# Joint: each matrix normalized (same weight for both paths). U from the columns
# of [Xs Xf] and V from the rows of [Xs; Xf], shared by the two paths; each path
# keeps only its r x r core M = U^T X V.
Xs_n, Xf_n = Xs / np.linalg.norm(Xs), Xf / np.linalg.norm(Xf)
Uj, Sj_cols, _ = np.linalg.svd(np.hstack([Xs_n, Xf_n]), full_matrices=False)
_, Sj_rows, VTj = np.linalg.svd(np.vstack([Xs_n, Xf_n]), full_matrices=False)
U, V = Uj[:, :rank_joint], VTj[:rank_joint].T
Ms, Mf = U.T @ Xs @ V, U.T @ Xf @ V # rank_joint x rank_joint cores

def rebuild(h, Xr):
    """Head (direct taps) + compressed tail (format_W stacks in column order)."""
    return np.concatenate([h[:n_delay], Xr.ravel(order="F")])

def relerr(h, hc):
    return np.linalg.norm(h - hc) / np.linalg.norm(h)

hs_ind = rebuild(hs, (Us[:, :rank] * Ss[:rank]) @ VTs[:rank])
hf_ind = rebuild(hf, (Uf[:, :rank] * Sf[:rank]) @ VTf[:rank])
hs_joint = rebuild(hs, U @ Ms @ V.T)
hf_joint = rebuild(hf, U @ Mf @ V.T)

print(f"\nNormalized singular values (first 10):")
for name, s in [("secondary", Ss), ("feedback", Sf), ("joint [Xs Xf]", Sj_cols), ("joint [Xs; Xf]", Sj_rows)]:
    print(f"  {name:15s}: {np.round(s[:10] / s[0], 4)}")

print(f"\nRank r = {rank} (individual), {rank_joint} (joint)")
print(f"{'':16s} {'coef. err. S':>12s} {'coef. err. F':>12s} {'NMSE S (dB)':>12s} {'NMSE F (dB)':>12s}")
for name, a, b in [("FIR", hs, hf), ("individual SVD", hs_ind, hf_ind), ("joint SVD", hs_joint, hf_joint)]:
    print(f"{name:16s} {relerr(hs, a):12.3f} {relerr(hf, b):12.3f} "
          f"{nmse_db(y_s, a):12.2f} {nmse_db(y_f, b):12.2f}")


# %% NOISE FLOOR OF THE IDENTIFIED FIR (NON-CAUSAL TAPS)
# The identification is repeated with `nacausal` extra NON-CAUSAL taps (input
# advanced by nacausal samples), with the same NLMS (one pass, same mu, same
# averaging). The paths are causal and the test is open loop (DAC1 is generated
# noise), so the true value of these taps is zero: what they hold is the
# estimation noise of the NLMS. The input is close to white, so this noise has
# about the same variance on every tap (for LMS with white input the
# coefficient-error covariance is proportional to the identity, Diniz2013
# Eq. 15.52), and the noise energy of the len_total-tap FIR is estimated as
# len_total * mean(noncausal taps^2). Compression errors below this floor cannot
# be told apart from the identification noise. With 250 taps the floor itself
# is known within about +-0.4 dB (relative std sqrt(2/250)).
def noncausal_taps(y, D):
    f = Adaptive.FIRNLMS(memorysize=nfir + D, stepsize=mu, regularization=reg,
                         wwavgwindow=int(round(avg_time * fs)))
    f.run(x[D:], y[:len(y) - D], maxiter=None)
    return f.wwavg[:D]

ns_taps = noncausal_taps(y_s, nacausal)
nf_taps = noncausal_taps(y_f, nacausal)

print(f"\nRelative L2 errors (whole response, dB) vs. noise floor ({nacausal} non-causal taps):")
print(f"{'':10s} {'individual':>10s} {'joint':>8s} {'noise floor':>12s}")
for name, h, hi, hj, nt in [("secondary", hs, hs_ind, hs_joint, ns_taps),
                            ("feedback", hf, hf_ind, hf_joint, nf_taps)]:
    floor = 10 * np.log10(len_total * np.mean(nt**2) / np.sum(h**2))
    print(f"{name:10s} {20 * np.log10(relerr(h, hi)):10.1f} {20 * np.log10(relerr(h, hj)):8.1f} "
          f"{floor:12.1f}")


# %% NOISE FLOOR CHECK: WHITE INPUT AND EQUAL VARIANCE ON ALL TAPS
# The floor above assumes (1) a white input and (2) the same noise variance on
# every tap. (1) Welch PSD of DAC1: for white noise its spread across frequency
# should be close to the scatter of the estimate itself, about
# 10 log10(e) / sqrt(K) dB with K averaged segments (my own approximation;
# 50 % overlap makes the segments slightly correlated). (2) The identification
# (with the same non-causal taps) is repeated on the two disjoint halves of
# the test. The difference h1 - h2 removes the true response and any error
# common to both halves, so (h1 - h2)^2 / 2 estimates the random noise on each
# causal tap; it is compared with the non-causal taps of the same two runs.
from scipy.signal import welch
nseg = 1024
f_w, P_w = welch(x - np.mean(x), fs=fs, nperseg=nseg)
P_db = 10 * np.log10(P_w[1:-1])
K_w = 2 * len(x) // nseg - 1
print(f"\nInput PSD (Welch, {nseg} samples, K = {K_w}): std {P_db.std():.2f} dB "
      f"(white-noise scatter ~ {10 * np.log10(np.e) / np.sqrt(K_w):.2f} dB)")

def noncausal_run(xx, yy, D):
    """Same NLMS as noncausal_taps, on a data segment; returns all taps."""
    f = Adaptive.FIRNLMS(memorysize=nfir + D, stepsize=mu, regularization=reg,
                         wwavgwindow=int(round(avg_time * fs)))
    f.run(xx[D:], yy[:len(yy) - D], maxiter=None)
    return f.wwavg

half = len(x) // 2
blk = 500
noise_ratio = {}
print(f"Disjoint halves: causal-tap noise (h1 - h2)^2 / 2 relative to the non-causal "
      f"taps of the same runs, per {blk}-tap block (dB):")
for name, y in [("secondary", y_s), ("feedback", y_f)]:
    h1 = noncausal_run(x[:half], y[:half], nacausal)
    h2 = noncausal_run(x[half:], y[half:], nacausal)
    nc_msq = np.mean(np.r_[h1[:nacausal], h2[:nacausal]]**2)
    dd2 = (h1 - h2)[nacausal:nacausal + len_total]**2 / 2
    nb = len_total // blk
    blocks = 10 * np.log10(dd2[:nb * blk].reshape(nb, blk).mean(axis=1) / nc_msq)
    noise_ratio[name] = 10 * np.log10(dd2.mean() / nc_msq)
    print(f"  {name:10s} {np.round(blocks, 1)}")
    print(f"  {'':10s} whole filter ({len_total} taps): {noise_ratio[name]:+.1f} dB")

print("Margin SER - floor (dB): non-causal floor | floor scaled by the halves")
for name, h, hi, hj, nt in [("secondary", hs, hs_ind, hs_joint, ns_taps),
                            ("feedback", hf, hf_ind, hf_joint, nf_taps)]:
    floor = 10 * np.log10(len_total * np.mean(nt**2) / np.sum(h**2))
    for lab, hc in [("individual", hi), ("joint", hj)]:
        ser = -20 * np.log10(relerr(h, hc))
        m = ser + floor # Error energy below the noise energy (dB)
        # If the causal-tap noise is noise_ratio dB below the non-causal level,
        # the floor moves by noise_ratio and the margin by the same amount.
        print(f"  {name:10s} {lab:10s} {m:5.1f} | {m + noise_ratio[name]:5.1f}")

# %% COMPRESSION RATES AGAINST THE FIR (both paths together)
# Same metric as methodology.py (calc_fir_utilization, calc_svd_utilizations,
# head_resources). The joint SVD stores U and V once, plus one rj x rj core per
# path (rj^2 coefficients, rj^2 multiplications and rj(rj - 1) additions each).
R, C, d = R_rows, C_cols, n_delay

def svd_resources(r):
    """Memory, coefficients and operations of one SVD path with its head."""
    coefs = r * (R + C)
    return R * C + coefs + C + r * R + 2 * d, coefs + d, 2 * coefs + r - 1 + 2 * d

def joint_resources(rj):
    """Memory, coefficients and operations of the joint SVD (both paths)."""
    one = svd_resources(rj)
    shared = rj * (R + C) # U and V, stored once
    return [2 * one[0] - shared + 2 * rj**2, 2 * one[1] - shared + 2 * rj**2,
            2 * (one[2] + rj**2 + rj * (rj - 1))]

fir_1 = calc_fir_utilization(len_total)
resources = {
    "FIR": [2 * v for v in fir_1],
    f"Individual SVD (r = {rank})": [2 * v for v in svd_resources(rank)],
    f"Joint SVD (r = {rank_joint})": joint_resources(rank_joint),
}
print(f"\n{'':24s} {'memory':>8s} {'coefs':>8s} {'ops':>8s} | compression vs. FIR (%)")
for name, (m, c, o) in resources.items():
    rates = [100 * (1 - v / f) for v, f in zip((m, c, o), resources["FIR"])]
    print(f"{name:24s} {m:8d} {c:8d} {o:8d} | mem {rates[0]:5.1f}  coefs {rates[1]:5.1f}  "
          f"ops {rates[2]:5.1f}")

# Storage with a 16-bit word (fixed point, no quantization study yet) and
# operations per second at the sampling rate.
wordlen = 16
for name, (m, c, o) in resources.items():
    print(f"{name:24s} memory {m * wordlen / 1e3:7.1f} kbit ({wordlen}-bit words), "
          f"{o * fs / 1e6:5.2f} M operations/s at fs = {fs:.2f} Hz")


# %% EQUAL-BUDGET BASELINE: TRUNCATED FIR WITH THE SAME NUMBER OF COEFFICIENTS
# Keeps the first n taps of each path, with n = coefficients of the compressed
# filter / 2 (2 paths). Shows that the accuracy comes from the SVD structure
# and not only from the coefficient budget. SER = -20 log10(relative error).
def truncated(h, n):
    hc = h.copy(); hc[n:] = 0
    return hc

print(f"\nEqual-budget truncated FIR (SER, dB):")
for name, (_, coefs, _) in list(resources.items())[1:]:
    n = coefs // 2
    print(f"  {name:24s} budget {coefs:5d} -> {n} taps/path: "
          f"secondary {-20 * np.log10(relerr(hs, truncated(hs, n))):5.1f}, "
          f"feedback {-20 * np.log10(relerr(hf, truncated(hf, n))):5.1f}, "
          f"ops {2 * calc_fir_utilization(n)[2]}")


# %% JOINT SVD vs. ITERATIVE GLRAM (same B, same cores)
# The joint SVD takes U from the SVD of [Xs Xf] and V from the SVD of [Xs; Xf]
# (one pass). GLRAM (Jalmby2024, Eq. 3 and Algorithm 1) minimizes
# sum_j ||X_j - U M_j V^T||_F^2 by alternating: V = leading eigenvectors of
# sum_j X_j^T U U^T X_j, U = leading eigenvectors of sum_j X_j V V^T X_j^T,
# M_j = U^T X_j V. Same structure and number of coefficients as the joint SVD,
# so only the error can change. Started from the joint SVD U, on the same
# normalized matrices.
import scipy.linalg as sla

def glram(mats, U0, r, n_iter=50):
    Ug = U0.copy()
    for _ in range(n_iter):
        Vg = np.linalg.eigh(sum(Xm.T @ Ug @ Ug.T @ Xm for Xm in mats))[1][:, ::-1][:, :r]
        Ug = np.linalg.eigh(sum(Xm @ Vg @ Vg.T @ Xm.T for Xm in mats))[1][:, ::-1][:, :r]
    return Ug, Vg

Ug, Vg = glram([Xs_n, Xf_n], U, rank_joint)
hs_glram = rebuild(hs, Ug @ (Ug.T @ Xs @ Vg) @ Vg.T)
hf_glram = rebuild(hf, Ug @ (Ug.T @ Xf @ Vg) @ Vg.T)
print(f"\nSER (dB), B = {rank_joint}:  {'individual':>10s} {'joint SVD':>10s} {'GLRAM':>8s}")
for name, h, hi, hj, hg in [("secondary", hs, hs_ind, hs_joint, hs_glram),
                            ("feedback", hf, hf_ind, hf_joint, hf_glram)]:
    print(f"  {name:10s} {-20 * np.log10(relerr(h, hi)):10.2f} {-20 * np.log10(relerr(h, hj)):10.2f} "
          f"{-20 * np.log10(relerr(h, hg)):8.2f}")
print(f"  GLRAM vs joint SVD bases: max principal angle U {np.degrees(sla.subspace_angles(U, Ug)).max():.1f} deg, "
      f"V {np.degrees(sla.subspace_angles(V, Vg)).max():.1f} deg")
# Same fit from a random orthonormal start, to check that the result does not
# depend on starting from the joint SVD.
U_rand = np.linalg.qr(np.random.default_rng(0).standard_normal(U.shape))[0]
Ug_r, Vg_r = glram([Xs_n, Xf_n], U_rand, rank_joint)
print(f"  GLRAM from a random start: SER secondary "
      f"{-20 * np.log10(relerr(hs, rebuild(hs, Ug_r @ (Ug_r.T @ Xs @ Vg_r) @ Vg_r.T))):.2f}, feedback "
      f"{-20 * np.log10(relerr(hf, rebuild(hf, Ug_r @ (Ug_r.T @ Xf @ Vg_r) @ Vg_r.T))):.2f}")


# %% JOINT vs. INDIVIDUAL SVD: SHARED DIRECTIONS AND ERROR vs. COEFFICIENTS
# Each pole gives one direction in the column space (U) and one in the row
# space (V) of the stacked matrix. A pole present in both paths is one shared
# direction; a pole present in only one path (or at a different frequency in
# each, like the weak ~92-94 Hz resonance) is not. Two checks:
#  - principal angles between the individual subspaces of S and F (rank r):
#    small angles = shared directions, large angles = not shared;
#  - error vs. number of coefficients (both paths) of the individual and joint
#    SVD for several ranks: how much the joint SVD needs to grow to follow the
#    non-shared modes, and whether it is still cheaper than two individual SVDs.
import scipy.linalg as sla
ang_U = np.degrees(sla.subspace_angles(Us[:, :rank], Uf[:, :rank]))
ang_V = np.degrees(sla.subspace_angles(VTs[:rank].T, VTf[:rank].T))
print(f"\nPrincipal angles between the rank-{rank} subspaces of S and F (deg):")
print(f"  U: {np.round(ang_U, 1)}\n  V: {np.round(ang_V, 1)}")

def joint_errors(rj):
    U_, V_ = Uj[:, :rj], VTj[:rj].T
    return [np.linalg.norm(X - U_ @ (U_.T @ X @ V_) @ V_.T) / np.linalg.norm(h)
            for X, h in [(Xs, hs), (Xf, hf)]]

def ind_errors(ri):
    return [np.sqrt(np.sum(sv[ri:]**2)) / np.linalg.norm(h) for sv, h in [(Ss, hs), (Sf, hf)]]

r_ind = np.arange(2, rank + 5)
r_jnt = np.arange(2, rank_joint + 5)
e_ind = 20 * np.log10(np.array([ind_errors(ri) for ri in r_ind]))
e_jnt = 20 * np.log10(np.array([joint_errors(rj) for rj in r_jnt]))
c_ind = np.array([2 * svd_resources(ri)[1] for ri in r_ind])
c_jnt = np.array([joint_resources(rj)[1] for rj in r_jnt])
print(f"\n{'':10s} {'r':>3s} {'coefs':>6s} | {'err S (dB)':>10s} {'err F (dB)':>10s}")
for lab, rr, cc, ee in [("individual", r_ind, c_ind, e_ind), ("joint", r_jnt, c_jnt, e_jnt)]:
    for r_, c_, e_ in zip(rr, cc, ee):
        mark = "   <- 2 x modes" if r_ == (rank if lab == "individual" else rank_joint) else ""
        print(f"{lab:10s} {r_:3d} {c_:6d} | {e_[0]:10.2f} {e_[1]:10.2f}{mark}")

fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                    subplot_titles=("Caminho secundário", "Caminho de <i>feedback</i>"))
for col in (1, 2):
    for lab, rr, cc, ee, color, rmark in [("SVD individual", r_ind, c_ind, e_ind, "#d62728", rank),
                                          ("SVD conjunta", r_jnt, c_jnt, e_jnt, "#2ca02c", rank_joint)]:
        fig.add_trace(go.Scatter(x=cc, y=ee[:, col - 1], mode="lines+markers+text", name=lab,
                                 text=[f"r={r_}" if r_ in (rmark, rmark - 2) else "" for r_ in rr],
                                 textposition="top right", textfont=dict(size=10, color=color),
                                 legendgroup=lab, showlegend=(col == 1),
                                 line=dict(color=color)), row=1, col=col)
    fig.update_xaxes(title_text="Coeficientes (dois caminhos)", row=1, col=col)
fig.update_yaxes(title_text="‖h − h<sub>c</sub>‖ / ‖h‖ (dB)", row=1, col=1)
fig.update_layout(template="plotly_white", width=1100, height=450)
save_fig(fig, "Real_Joint_nonshared.pdf")


# %% FIGURE: SINGULAR VALUES, INDIVIDUAL vs. JOINT
nsv = 20
k = np.arange(1, nsv + 1)
fig = go.Figure()
for label, s, color, dash in [("Secundário", Ss, "#1f77b4", "solid"),
                              ("<i>Feedback</i>", Sf, "#ff7f0e", "solid"),
                              ("Conjunta [X<sub>s</sub> X<sub>f</sub>]", Sj_cols, "#2ca02c", "dash"),
                              ("Conjunta [X<sub>s</sub>; X<sub>f</sub>]", Sj_rows, "#9467bd", "dot")]:
    fig.add_trace(go.Scatter(x=k, y=s[:nsv] / s[0], mode="lines+markers", name=label,
                             line=dict(color=color, dash=dash)))
fig.add_vline(x=rank + 0.5, line=dict(color="gray", dash="dot"))
fig.add_vline(x=rank_joint + 0.5, line=dict(color="#2ca02c", dash="dot"))
fig.update_yaxes(type="log", title_text="σ<sub>k</sub> / σ<sub>1</sub>")
fig.update_xaxes(title_text="Índice k")
fig.update_layout(template="plotly_white", width=800, height=450)
save_fig(fig, "Real_Joint_S_values.pdf")


# %% FIGURE: FREQUENCY RESPONSES AND COMPRESSION ERRORS
nfft = 1 << 15
freqs = np.fft.rfftfreq(nfft, 1 / fs)
db = lambda h: 20 * np.log10(np.abs(np.fft.rfft(h, nfft)) + 1e-12)

def db_smooth(h, width_hz, ntaps_scale=1.0):
    """|FFT(h)|^2 smoothed by a moving average of width_hz (dB), times ntaps_scale."""
    nb = max(1, int(round(width_hz / (freqs[1] - freqs[0]))))
    p = np.convolve(np.abs(np.fft.rfft(h, nfft))**2, np.ones(nb) / nb, mode="same")
    return 10 * np.log10(p * ntaps_scale + 1e-30)

# Errors smoothed over 0.5 Hz; noise floor (250 taps, coarser) over 5 Hz and
# scaled to len_total taps (noise energy grows with the number of taps).
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=("Caminho secundário", "Caminho de <i>feedback</i>"))
for row, (h, hi, hj, nt) in enumerate([(hs, hs_ind, hs_joint, ns_taps),
                                       (hf, hf_ind, hf_joint, nf_taps)], 1):
    first = row == 1
    fig.add_trace(go.Scatter(x=freqs, y=db(h), name=f"FIR ({len_total} coef.)", showlegend=first,
                             legendgroup="h", line=dict(color="black", width=1)), row=row, col=1)
    fig.add_trace(go.Scatter(x=freqs, y=db_smooth(h - hi, 0.5), name="Erro, SVD individual",
                             showlegend=first, legendgroup="i",
                             line=dict(color="#d62728", width=1.5)), row=row, col=1)
    fig.add_trace(go.Scatter(x=freqs, y=db_smooth(h - hj, 0.5), name="Erro, SVD conjunta",
                             showlegend=first, legendgroup="j",
                             line=dict(color="#2ca02c", width=1.5)), row=row, col=1)
    fig.add_trace(go.Scatter(x=freqs, y=db_smooth(nt, 5.0, len_total / len(nt)),
                             name="Piso de ruído da identificação", showlegend=first,
                             legendgroup="n", line=dict(color="gray", width=2, dash="dot")),
                  row=row, col=1)
    fig.update_yaxes(title_text="Magnitude (dB)", row=row, col=1)
fig.update_xaxes(title_text="Frequência (Hz)", row=2, col=1)
fig.update_layout(template="plotly_white", width=900, height=700,
                  legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.12))
save_fig(fig, "Real_Joint_freq_error.pdf")

# %%
