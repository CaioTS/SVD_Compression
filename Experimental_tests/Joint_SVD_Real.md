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
| `len_filter` | 7246 | FIR length used: 5 % accommodation time of the 2nd mode (~32 Hz) |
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
      = 7246. The slowest (~5 Hz) mode would need 14044 taps (§5), so it is
      truncated.
   4. Head length `n_delay`: chosen from the data (§4).
   5. `choose_RC(len_filter − n_delay, "extend", 1.5)` gives the matrix size. If
      "extend" needs more samples than the 8000 identified, the size is reduced
      until the tail fits. With n_delay = 6, the tail has 7240 samples and this
      gives 102 × 71 = 7242 (extended by 2 samples).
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

- **Transport delay:** h[0] ≈ 0 in the secondary path; h[0] and h[1] are small in
  the feedback path.
- **Fast components:** sensor and actuator dynamics, and fast-decaying modes.

These first samples are kept as a direct FIR, the "head". In the simulation
d = 2 was exact. On real data, d is chosen from the measured responses:

1. For d = 0 … 20, the tail h[d:] is stacked with the same R × C (99 × 73), so all
   cases are comparable.
2. Each tail is compressed with r = 6, and the error of the whole response is
   computed with the head kept.
3. `n_delay` is the shortest d whose joint error (S and F together) is within
   0.5 % of the smallest one.

Both paths must use the same d, because the joint SVD shares U and V between their
tails.

| d | 0 | 2 | 4 | 5 | **6** | 10 | 20 |
|---|---|---|---|---|---|---|---|
| Individual S (dB) | −17.78 | −18.10 | −18.43 | −18.50 | **−18.51** | −18.52 | −18.53 |
| Individual F (dB) | −18.37 | −18.47 | −18.60 | −18.61 | **−18.63** | −18.61 | −18.68 |
| Joint S (dB) | −17.16 | −17.63 | −18.14 | −18.23 | **−18.25** | −18.27 | −18.28 |
| Joint F (dB) | −17.44 | −17.76 | −18.14 | −18.18 | **−18.20** | −18.20 | −18.25 |

- The error falls until d ≈ 5–6 and is flat afterwards. **n_delay = 6** samples
  (14.4 ms).
- The gain over d = 2 (joint SVD) is about 0.6 dB (S) and 0.4 dB (F). It is small, because
  the error with r = 6 is dominated by the identification noise and the modes that
  are not modelled.
- Figure: `Real_head_length.pdf`. It shows the first 30 samples of h and the error
  vs. d.

### 4.2 Two singular values per mode (Hankel / SSA)

In the stacked matrix (R × C blocks), the two singular values of a mode are not
equal, so the pairs are hard to see. In the Hankel matrix of the tail, each mode
gives two almost equal singular values. The Hankel matrix used here is
L × K = 1000 × 6243, and both sizes are much longer than the period of the
slowest mode.

Each term σᵢ uᵢ vᵢᵀ is turned back into a time series by diagonal averaging: the
SSA reconstructed component, as in `methodology.py`. The FFT of the sum of each
pair shows which resonance it carries.

| Pair | Secondary σ/σ1 | Feedback σ/σ1 | Peak |
|---|---|---|---|
| σ1, σ2 | 1.000, 0.998 | 1.000, 0.998 | 31.9 Hz |
| σ3, σ4 | 0.489, 0.487 | 0.454, 0.453 | 88.6 Hz |
| σ5, σ6 | 0.362, 0.359 | 0.103, 0.102 | 4.95 Hz |
| σ7, σ8 (not modelled) | 0.094, 0.094 | 0.077, 0.077 | 93.9 Hz (S) / 92.2 Hz (F) |

- **The three modelled modes:** each is clearly one pair of equal singular values.
- **5 Hz in the feedback path:** this pair (0.103) is only slightly above the 4th
  pair (0.077). The 5 Hz mode is weak at that sensor.
- **The 4th pair:** a weaker resonance next to the 89 Hz mode, at 93.9 Hz in S and
  92.2 Hz in F. The first three modes match within 0.01 Hz, so this one is
  probably not a pole shared by both paths (to verify). It is not modelled
  (r = 2 × 3 modes).
- Figure: `Real_Hankel_pairs.pdf`. It shows the Hankel singular values and the FFT
  of each pair, for each path.

### 4.3 Joint vs. individual: shared directions and error vs. coefficients

Cell "JOINT vs. INDIVIDUAL SVD". In the stacked matrix, each pole gives directions
in U and in V. A sum of m_s decaying sinusoids, reshaped into a matrix, "will have
rank 2m_s"
[Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, p. 851 (PDF p. 2), Sec. II].
Poles shared by S and F give the same directions; the others do not.

- **Principal angles** between the rank-6 subspaces of S and F:
  - U: 43.5°, 26.1°, 3.5°, 3.2°, 2.1°, 1.7°;
  - V: 36.2°, 21.1°, 3.3°, 2.5°, 0.8°, 0.7°.

  An angle θ is 0° when a direction exists in both subspaces and 90° when it is
  orthogonal to the whole other subspace; cos²θ is the fraction of energy of
  that direction found in the other subspace. Four directions are shared
  (≤ 3.5°, cos²θ ≈ 1). The last two are shared only in part (cos²θ = 0.53 and
  0.81 in U; 0.65 and 0.87 in V).
  - The 4 shared directions come from the two strong modes (32 and 89 Hz).
  - In the stacked matrix of F, σ5…σ8 = 0.087, 0.079, 0.076, 0.071 are almost
    equal, so the 5th and 6th directions of F are not well defined: the weak 5 Hz
    mode of F mixes with the 92–94 Hz component and the noise
    (Golyandina2013, p. 48: close singular values cause mixing). Part of the
    5 Hz direction of F falls in its 7th–8th directions (24–26 % of the energy of
    F's 8th direction is inside the rank-6 subspace of S).
  - Because these directions are ill-defined, the large angles are unstable:
    with the old 8000-tap FIR they were 86.7° and 82.1° (U).
  - (my own reasoning, not verified)
- **Error vs. coefficients** (`Real_Joint_nonshared.pdf`), both paths:

| | r | Coefficients | Error S | Error F |
|---|---|---|---|---|
| Individual | 6 | 2088 | −18.46 dB | −18.49 dB |
| Joint | 6 | 1122 | −18.25 dB | −18.10 dB |
| Joint | 10 | 1942 | −20.01 dB | −19.65 dB |

- **Same r:** the joint SVD is 0.2 dB (S) and 0.4 dB (F) worse in coefficient
  error.
- **Same coefficient count:** the joint SVD has the lower error.
- These errors use the whole response with the head kept, so they differ slightly
  from the head sweep, which uses a different R × C.

## 5. The 5 % length (why N comes from the 2nd mode)

The methodology's 5 % length is set by the ~5 Hz mode. Its half-power band is
about one FFT bin wide, so the damping it gives depends on the FIR length itself:

| FIR length | ζ at 5 Hz (half-power) | 5 % length |
|---|---|---|
| 2500 | 0.0133 | 4857 |
| 6000 | 0.0052 | 7684 |
| 8000 | 0.0029 | 14044 |

(rerun on 2026-12-02 with μ = 0.4; the FFT bin at 8000 taps is 0.052 Hz, wider
than the 5 Hz half-power band, ~0.028 Hz.)

The decay of the impulse-response envelope gives ζ ≈ 0.0024 for this mode, which
means ~40 s (~16700 taps) to reach 5 %. Therefore N is set by the 5 %
accommodation time of the **2nd mode (31.93 Hz): 17.42 s → 7246 taps**, which
fits in the 8000 identified taps. The 5 Hz mode is truncated before reaching 5 %.

## 6. Results (current run)

Methodology: modes at 4.94, 31.93 and 88.7 Hz. r = 6. N = 7246 (5 % of the
2nd mode). n_delay = 6. R × C = 102 × 71. len_total = 7248.

**Normalized singular values of the stacked matrices (first 8):**

| | σ1 | σ2 | σ3 | σ4 | σ5 | σ6 | σ7 | σ8 |
|---|---|---|---|---|---|---|---|---|
| Secondary | 1 | 0.935 | 0.622 | 0.545 | 0.286 | 0.245 | 0.093 | 0.070 |
| Feedback | 1 | 0.925 | 0.585 | 0.503 | 0.087 | 0.079 | 0.076 | 0.071 |
| Joint [X_s X_f] (U) | 1 | 0.925 | 0.672 | 0.576 | 0.222 | 0.196 | 0.082 | 0.073 |
| Joint [X_s; X_f] (V) | 1 | 0.929 | 0.603 | 0.523 | 0.208 | 0.180 | 0.067 | 0.060 |

**Errors (r = 6):**

| | Coef. error S / F | Output NMSE S / F |
|---|---|---|
| FIR (7248 taps) | 0 / 0 | −9.24 / −9.56 dB |
| Individual SVD | 0.119 / 0.119 | −9.13 / −9.38 dB |
| Joint SVD | 0.122 / 0.124 | −9.12 / −9.39 dB |

(The 8000-tap identified FIR has NMSE −9.32 / −9.65 dB.)

**Resources (both paths) and compression against the FIR:**

| | Memory | Coefficients | Operations | Compression mem / coefs / ops |
|---|---|---|---|---|
| FIR | 28992 | 14496 | 28990 | — |
| Individual SVD (r = 6) | 17950 | 2088 | 4186 | 38.1 / 85.6 / 85.6 % |
| Joint SVD (r = 6) | 16984 | 1122 | 4318 | 41.4 / 92.3 / 85.1 % |

**Noise floor (whole response, relative to ‖h‖²):**

| | Individual | Joint | Noise floor |
|---|---|---|---|
| Secondary | −18.5 dB | −18.2 dB | −14.3 dB |
| Feedback | −18.5 dB | −18.1 dB | −15.9 dB |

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

## References

- Artigos/Signal_Processing/Adaptive_Filtering.pdf (`\cite{Diniz2013}`), p. 603, Eq. (15.52): coefficient-error covariance ∝ identity for white input (equal noise on every tap).

- Golyandina & Zhigljavsky, *Singular Spectrum Analysis for Time Series* (2013),
  file Artigos/Signal_Processing/SSA_for_time_series.pdf (`\cite{Golyandina2013}`),
  p. 12–13, Sec. 2.1.1 ("4th step: Diagonal averaging"), Eq. (2.4): reconstructed
  components.

- Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf
  (`\cite{Jalmby2024}`): PDF p. 4, Eq. (9), joint low-rank compression with shared
  bases; p. 851 (PDF p. 2), Sec. II, rank 2m_s of a reshaped sum of decaying
  sinusoids and the fully shared decomposition being "too restrictive" for RIRs far
  apart.
