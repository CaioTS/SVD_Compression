# `Joint_SVD_Real.py`: joint SVD of the secondary and feedback paths with real data

This script checks whether the **joint SVD** also works on paths identified from a
measured test. It is the experimental counterpart of
`SVD_Compression/ActiveControl_Python/Joint_SVD_Paths.py`, which uses a simulated
beam. In the joint SVD, both paths share one pair of bases (U, V), and only a small
r × r core differs between them.

```
measured data ─► 8000-tap FIR (NLMS, one pass) ─► methodology.py decisions
              ─► head/tail (head length, 2 singular values per mode)
              ─► individual SVD / joint SVD ─► singular values, errors, compression
```

## 1. Files and how to run

| File | Role |
|---|---|
| `testO1_1_3010_1318.feather` | Measured test: fs ≈ 416 Hz, 50813 samples (122 s) |
| `Real_filters_creation.ipynb` | Original notebook (template for the identification) |
| `Joint_SVD_Real.py` | The script described here |
| `figs/` | PDF figures written by the script |

- **VS Code Interactive Window**: run cell by cell (`# %%`) with the **"Mestrado"**
  kernel (`Mestrado/.venv`, which has `ActVibModules` and `pyarrow`).
- **As a script**: `SHOW=0 ../../.venv/bin/python Joint_SVD_Real.py`, run from this
  folder. With `SHOW=0`, figures are saved but not shown. The run takes about 20 s.
- The script imports `plot_fft_onesided_pair`, `plot_fft_onesided_n_modes`,
  `choose_RC`, `format_W`, `calc_fir_utilization` and `lagged_matrix` from
  `SVD_FPGA/python/aux_functions.py`. These are the same functions that
  `methodology.py` uses.

Signals:

| Signal | Path |
|---|---|
| `dac1` (`x`) | Actuator Output1: noise excitation, input of both paths |
| `imu2accz` (`y_s`) | **Secondary path** output (IMU2, upper position) |
| `imu1accz` (`y_f`) | **Feedback path** output (IMU1, lower position) |

## 2. Parameters

| Parameter | Value | Meaning |
|---|---|---|
| `nfir` | 8000 | Identified FIR length (19.2 s) |
| `len_filter` | 7275 | FIR length used: 5 % accommodation time of the 2nd mode (~32 Hz) |
| `mu` | 0.4 | NLMS step size: the best single-pass value for 8000 taps (sweep in the code comment) |
| `reg` | 1e-3 | NLMS regularization (as in the notebook) |
| `avg_time` | 5 s | The coefficients are averaged over the last 5 s |
| `n_modes` | 3 | Resonances searched (methodology.py): ~5, ~32 and ~89 Hz |
| `Threshold` | 5, 2, 1 % | Accommodation thresholds (methodology.py) |
| `d_values` | 0 … 20 | Head lengths tested; `n_delay` is chosen among them (§4) |
| `head_tol` | 0.5 % | `n_delay` = shortest head within 0.5 % of the smallest joint error |
| `ssa_L` | 1000 | Rows of the Hankel matrix used to show the pairs |
| `nacausal` | 250 | Non-causal taps used to estimate the noise floor |
| `rc_mode`, `rc_max_ratio` | "extend", 1.5 | `choose_RC` settings (methodology.py) |
| `resync` | True | Removes repeated IMU samples (stale reads) and puts the fresh ones back on the DAC1 grid; set False for data without repeated samples |

## 3. Steps

1. **Identification**: `ActVibModules.Adaptive.FIRNLMS`, one pass over the data,
   8000 taps, μ = 0.4.
   - It returns `wsecimpulse` and `wfbkimpulse`, the names `methodology.py` uses.
   - `nmse_db` gives the **output NMSE**: how well a filter predicts the measured
     sensor signal from the input. The first `nfir` samples are skipped.
2. **Methodology decisions** (same steps as `methodology.py`):
   1. FFT of both paths, then the 3 largest resonances and their −3 dB points.
   2. Rank **r = 2 × number of modes = 6**, used by the individual SVD and by the
      joint SVD (`rank_joint = rank`). Each mode is a pair of complex conjugate
      poles.
   3. Half-power damping ζ = (f_h − f_l)/(2f) and accommodation time
      t = −ln(thr)/(2π ζ f). Length = ceil(t of the 2nd mode (~32 Hz) at 5 % · fs)
      = 7275. The slowest (~5 Hz) mode would need 13952 taps (§5), so it is
      truncated.
   4. Head length `n_delay`: chosen from the data (§4).
   5. `choose_RC(len_filter − n_delay, "extend", 1.5)` gives the matrix size. If
      "extend" needs more samples than the 8000 identified, the size is reduced
      until the tail fits. With n_delay = 8, the tail has 7267 samples and this
      gives 92 × 79 = 7268 (extended by 1 sample).
3. **Stacking**: `format_W(h[n_delay:], C)`, the same as `methodology.py`. It is
   column-major: column j holds samples j·R … j·R + R − 1. The compressed tail
   is rebuilt with `ravel(order="F")`.
4. **Individual SVD**: truncated SVD of X_s and of X_f, each with r = 6.
5. **Joint SVD**: both matrices are normalized by their Frobenius norm, so the two
   paths have the same weight. Then:
   - U = first r left singular vectors of [X_s X_f];
   - V = first r right singular vectors of [X_s; X_f];
   - cores M_s = Uᵀ X_s V and M_f = Uᵀ X_f V (6 × 6), so X_s ≈ U M_s Vᵀ and
     X_f ≈ U M_f Vᵀ.

   The idea of compressing several responses together with shared bases comes from
   Jalmby et al.
   [Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, PDF p. 4, Eq. (9)].
6. **Compression rates** use the metric of `methodology.py`: memory,
   coefficients and operations, both paths together, each with its head,
   compared with the two FIRs.
   - The individual SVD stores r(R + C) coefficients per path.
   - The joint SVD stores U and V once, plus two r × r cores.
7. **Joint vs. individual**: principal angles between the subspaces of S and F,
   and error vs. number of coefficients for several ranks (§4.3).

8. **Noise floor**: the identification is repeated with `nacausal = 250` extra
   non-causal taps (input advanced by 250 samples, same NLMS). Their true value is
   zero, so they hold only estimation noise. The noise energy of the FIR is
   estimated as len_total × mean(taps²), and is printed next to the compression
   errors. In `Real_Joint_freq_error.pdf`, the floor is drawn smoothed over 5 Hz
   and scaled to len_total taps, and the errors are smoothed over 0.5 Hz.

## 4. Head and tail

### 4.1 Head length `n_delay`

The tail h[d:] is a sum of decaying exponentials, 2 per mode. The first samples
are not:

- **Transport delay:** h[0] is small in both paths (about 12 % and 5 % of the
  largest |h|, secondary and feedback).
- **Fast components:** sensor and actuator dynamics, and fast-decaying modes.

These first samples are kept as a direct FIR, the "head". In the simulation
d = 2 was exact. On real data, d is chosen from the measured responses:

1. For d = 0 … 20, the tail h[d:] is stacked with the same R × C (92 × 79), so all
   cases are comparable.
2. Each tail is compressed with r = 6, and the error of the whole response is
   computed with the head kept.
3. `n_delay` is the shortest d whose joint error (S and F together) is within
   0.5 % of the smallest one.

Both paths must use the same d, because the joint SVD shares U and V between their
tails.

| d | 0 | 2 | 4 | 5 | 6 | **8** | 10 | 20 |
|---|---|---|---|---|---|---|---|---|
| Individual S (dB) | −23.60 | −25.18 | −27.54 | −27.80 | −27.99 | **−27.98** | −27.99 | −28.04 |
| Individual F (dB) | −26.60 | −27.22 | −27.98 | −28.03 | −28.05 | **−28.07** | −28.05 | −28.05 |
| Joint S (dB) | −22.54 | −24.25 | −27.05 | −27.41 | −27.62 | **−27.61** | −27.63 | −27.68 |
| Joint F (dB) | −24.43 | −25.59 | −27.28 | −27.47 | −27.54 | **−27.56** | −27.55 | −27.56 |

- The error falls until d ≈ 6 and is flat afterwards. **n_delay = 8** samples
  (19.2 ms).
- The gain over d = 2 (joint SVD) is 3.4 dB (S) and 2.0 dB (F). The first samples
  (delay, actuator and sensor dynamics) do not follow the modal exponentials, so
  keeping them in the head matters.
- Figure: `Real_head_length.pdf`. It shows the first 30 samples of h and the error
  vs. d.

### 4.2 Two singular values per mode (Hankel / SSA)

In the stacked matrix (R × C blocks), the two singular values of a mode are not
equal, so the pairs are hard to see. In the Hankel matrix of the tail, each mode
gives two almost equal singular values. The Hankel matrix used here is
L × K = 1000 × 6269, and both sizes are much longer than the period of the
slowest mode.

Each term σᵢ uᵢ vᵢᵀ is turned back into a time series by diagonal averaging: the
SSA reconstructed component, as in `methodology.py`. The FFT of the sum of each
pair shows which resonance it carries.

| Pair | Secondary σ/σ1 | Feedback σ/σ1 | Peak |
|---|---|---|---|
| σ1, σ2 | 1.000, 0.997 | 1.000, 0.997 | 31.9 Hz |
| σ3, σ4 | 0.454, 0.453 | 0.421, 0.420 | 88.6 Hz |
| σ5, σ6 | 0.369, 0.365 | 0.104, 0.103 | 4.95 Hz |
| σ7, σ8 (not modelled) | 0.048, 0.048 | 0.045, 0.045 | 88.7 Hz |

- **The three modelled modes:** each is clearly one pair of equal singular values.
- **5 Hz in the feedback path:** this pair (0.104) is much smaller than in S
  (0.369), so the 5 Hz mode is weak at that sensor, but it is still well above the
  4th pair (0.045).
- **The 4th pair:** about 5 % of σ1, at the same frequency as the 88.7 Hz mode in
  both paths (about 9 times below that mode's main pair). A second pair at the
  same frequency means that this mode is not exactly one damped sinusoid (cause
  to verify; my guess: damping that varies during the test, or two very close
  modes). It is not modelled (r = 2 × 3 modes).
- Figure: `Real_Hankel_pairs.pdf`. It shows the Hankel singular values and the FFT
  of each pair, for each path.

### 4.3 Joint vs. individual: shared directions and error vs. coefficients

Cell "JOINT vs. INDIVIDUAL SVD". In the stacked matrix, each pole gives directions
in U and in V. A sum of m_s decaying sinusoids, reshaped into a matrix, "will have
rank 2m_s"
[Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, p. 851 (PDF p. 2), Sec. II].
Poles shared by S and F give the same directions; the others do not.

- **Principal angles** between the rank-6 subspaces of S and F:
  - U: 8.0°, 4.5°, 1.6°, 1.0°, 0.9°, 0.7°;
  - V: 3.0°, 2.5°, 1.2°, 0.9°, 0.6°, 0.4°.

  An angle θ is 0° when a direction exists in both subspaces and 90° when it is
  orthogonal to the whole other subspace; cos²θ is the fraction of energy of
  that direction found in the other subspace. All six directions are shared:
  cos²θ ≥ 0.98 in U and ≥ 0.99 in V.
  - In the stacked matrix of F, σ5, σ6 = 0.083, 0.079 are well above
    σ7, σ8 = 0.023, 0.020, so the 5 Hz directions of F are well defined even
    though the mode is weak at that sensor.
  - The V angles are smaller than the U angles (up to 3.0° vs. 8.0°), as Jalmby
    et al. observed for nearby receivers [same PDF, p. 852, Sec. II; p. 854, Fig. 3].
  - (my own reasoning, not verified) The largest U angle (8.0°) probably comes
    from the 5 Hz mode, which is weak in F.
- **Error vs. coefficients** (`Real_Joint_nonshared.pdf`), both paths:

| | r | Coefficients | Error S | Error F |
|---|---|---|---|---|
| Individual | 6 | 2068 | −27.98 dB | −28.07 dB |
| Joint | 6 | 1114 | −27.61 dB | −27.56 dB |
| Joint | 10 | 1926 | −29.50 dB | −28.27 dB |

- **Same r:** the joint SVD is 0.4 dB (S) and 0.5 dB (F) worse in coefficient
  error.
- **Same coefficient count:** the joint SVD has the lower error.
- These errors use the whole response with the head kept, so they differ slightly
  from the head sweep, which uses a different R × C.

## 5. The 5 % length (why N comes from the 2nd mode)

The methodology's 5 % length is set by the ~5 Hz mode. Its half-power band is
about one FFT bin wide, so the damping it gives depends on the FIR length itself:

| FIR length | ζ at 5 Hz (half-power) | 5 % length |
|---|---|---|
| 2500 | 0.0140 | 4851 |
| 6000 | 0.0052 | 7667 |
| 8000 | 0.0029 | 13952 |

(rerun on 2026-12-13 with μ = 0.4; the 5 % length is the largest over the 3 modes; the FFT bin at 8000 taps is 0.052 Hz, wider
than the 5 Hz half-power band, ~0.028 Hz.)

The decay of the impulse-response envelope gives ζ ≈ 0.0024 for this mode, which
means ~40 s (~16700 taps) to reach 5 %. Therefore N is set by the 5 %
accommodation time of the **2nd mode (31.93 Hz): 17.49 s → 7275 taps**, which
fits in the 8000 identified taps. The 5 Hz mode is truncated before reaching 5 %.

## 6. Results (current run)

Methodology: modes at 4.94, 31.93 and 88.7 Hz. r = 6. N = 7275 (5 % of the
2nd mode). n_delay = 8. R × C = 92 × 79. len_total = 7276.

**Normalized singular values of the stacked matrices (first 8):**

| | σ1 | σ2 | σ3 | σ4 | σ5 | σ6 | σ7 | σ8 |
|---|---|---|---|---|---|---|---|---|
| Secondary | 1 | 0.878 | 0.632 | 0.510 | 0.292 | 0.274 | 0.027 | 0.024 |
| Feedback | 1 | 0.880 | 0.590 | 0.480 | 0.083 | 0.079 | 0.023 | 0.020 |
| Joint [X_s X_f] (U) | 1 | 0.878 | 0.623 | 0.503 | 0.216 | 0.202 | 0.023 | 0.021 |
| Joint [X_s; X_f] (V) | 1 | 0.879 | 0.610 | 0.495 | 0.211 | 0.198 | 0.020 | 0.020 |

There is a clear drop after σ6: about 20 dB in S and 11 dB in F.

**Errors (r = 6):**

| | Coef. error S / F | Output NMSE S / F |
|---|---|---|
| FIR (7276 taps) | 0 / 0 | −11.73 / −12.14 dB |
| Individual SVD | 0.040 / 0.040 | −11.69 / −12.09 dB |
| Joint SVD | 0.042 / 0.042 | −11.69 / −12.08 dB |

(The 8000-tap identified FIR has NMSE −11.91 / −12.22 dB.)

**Resources (both paths) and compression against the FIR:**

| | Memory | Coefficients | Operations | Compression mem / coefs / ops |
|---|---|---|---|---|
| FIR | 29104 | 14552 | 29102 | — |
| Individual SVD (r = 6) | 17882 | 2068 | 4146 | 38.6 / 85.8 / 85.8 % |
| Joint SVD (r = 6) | 16928 | 1114 | 4278 | 41.8 / 92.3 / 85.3 % |

**Noise floor (whole response, relative to ‖h‖²):**

| | Individual | Joint | Noise floor |
|---|---|---|---|
| Secondary | −28.0 dB | −27.6 dB | −17.8 dB |
| Feedback | −28.1 dB | −27.6 dB | −17.7 dB |

The report `Relatorio_Joint_SVD_Real.md` explains these results, together with
the tests made with 4 modes (r = 8 and r = 10), which were not adopted.

## 7. Figures (`figs/`)

| File | Content |
|---|---|
| `Real_head_length.pdf` | First samples of h and error with r = 6 vs. head length d |
| `Real_Hankel_pairs.pdf` | Hankel singular values and FFT of each pair (SSA components), both paths |
| `Real_Joint_nonshared.pdf` | Error vs. coefficients (both paths), individual and joint SVD, for several ranks |
| `Real_Joint_S_values.pdf` | Normalized singular values: secondary, feedback, joint [X_s X_f] and joint [X_s; X_f]; dotted line at r = 6 |
| `Real_Joint_freq_error.pdf` | \|H\| of the FIR, error spectra \|H − H_c\| (0.5 Hz smoothing) of the individual and joint SVD, and noise floor (5 Hz smoothing), for each path |

`plot_fft_onesided_pair` and `plot_fft_onesided_n_modes` (from `aux_functions`)
also show the FFTs and resonances. Figure labels are in Portuguese, for the
dissertation.

## 8. Closed-loop simulation (`Main_ActiveControl_SVD.py`)

The closed-loop test is not in this script. It is in the last sections of
`SVD_Compression/ActiveControl_Python/Main_ActiveControl_SVD.py`, uses the simulated
beam (3 modes, 832 Hz), and follows the same methodology (head/tail, r = 2M = 6,
joint SVD). The results are summarized in `Relatorio_Joint_SVD_Real.md`, Section 8,
and in the dissertation (`sec:malha-fechada`).

Run the sections in order in the Interactive Window (kernel "Mestrado"); each
section uses variables from the previous ones. The old cells at the top of the file
use other parameters, and one of them (around `np.diag(Ss) @ VsT`) fails, so
start from the first section below.

| Section | What it does | Runtime | Outputs (`ActiveControl_Python/figs/`) |
|---|---|---|---|
| CLOSED LOOP WITH THE DISSERTATION METHODOLOGY | NLMS identification with sensor noise (SNR 20 dB), models FIR / FIR-SVD / joint SVD (`HeadTailSVDFilter`), FxNLMS control with feedback neutralization, three tones | ~1 min | `Closed_loop_error_power.pdf`, `Closed_loop_error_spectrum.pdf`, `Closed_loop_difference.pdf` |
| CONVERGENCE TIME (ENERGY CRITERION) | Energy criterion (0.5 s moving average, 3 s reference, thresholds 5/2/1 %), sweep of μ | ~3 min | `Closed_loop_convergence.csv`, `Closed_loop_convergence_time.pdf`, `Closed_loop_energy_curves.pdf` |
| TRUNCATED FIR WITH THE SAME NUMBER OF COEFFICIENTS | FIR truncated to the per-path budget of FIR-SVD (632) and joint SVD (353) | ~2 min | `Closed_loop_error_power_truncated.pdf`, `Closed_loop_convergence_time_truncated.pdf` |
| BROADBAND DISTURBANCE | 5–300 Hz noise, accelerometer and ideal reference, per-mode attenuation, truncation sweep | ~2 min | `Closed_loop_broadband.csv`, `Closed_loop_broadband_attenuation.pdf`, `Closed_loop_broadband_truncation.pdf` |
| LOW DAMPING | ζ = 0.001 (N = 27 785), tone sweep f₁(1 + kζ) with μ = 10⁻⁴ (300 s) and 0.002 (60 s), model phase/magnitude error, broadband with μ = 10⁻⁴ | ~35 min | `Closed_loop_lowdamping_sweep.csv/.pdf`, `Closed_loop_lowdamping_model_error.pdf`, `Closed_loop_lowdamping_broadband.csv/.pdf` |

Main parameters (`cl` and `lo` namespaces): controller 256 taps, ψ = 10⁻³,
μ = 0.01 (ζ = 0.01; 0.02 diverges), identification 120 s (450 s for ζ = 0.001),
control start 5 s (2 s for ζ = 0.001), noise seed 1. The same noise realization
is used in every run.

**Main results:**
- FIR-SVD and joint SVD give the same attenuation and convergence as the FIR in
  every scenario.
- With tones, truncated FIRs with the same coefficient budget also work. They
  converge faster and are stable at larger μ, despite much lower SER.
- With ζ = 0.001 and broadband disturbance (ideal reference, μ = 10⁻⁴), the
  first-mode attenuation is 16.2 dB with FIR / FIR-SVD / joint SVD, against
  6.5 dB (truncated, 2018 taps) and 4.2 dB (truncated, 1046 taps).

## References

- Artigos/Active_Control/batista2022.pdf (`\cite{Batista2022}`), p. 2324, Sec. II-A, Eqs. (4) and (9): feedback neutralization and FxNLMS update used in the closed-loop sections.

- Artigos/Signal_Processing/Adaptive_Filtering.pdf (`\cite{Diniz2013}`), p. 603, Eq. (15.52): coefficient-error covariance ∝ identity for white input (equal noise on every tap).

- Golyandina & Zhigljavsky, *Singular Spectrum Analysis for Time Series* (2013),
  file Artigos/Signal_Processing/SSA_for_time_series.pdf (`\cite{Golyandina2013}`),
  p. 12–13, Sec. 2.1.1 ("4th step: Diagonal averaging"), Eq. (2.4): reconstructed
  components.

- Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf
  (`\cite{Jalmby2024}`): PDF p. 4, Eq. (9), joint low-rank compression with shared
  bases; p. 851 (PDF p. 2), Sec. II, rank 2m_s of a reshaped sum of decaying
  sinusoids and the fully shared decomposition being "too restrictive" for RIRs far
  apart; p. 852, Sec. II and p. 854, Fig. 3, V subspaces of nearby receivers much
  more similar than the U subspaces.
