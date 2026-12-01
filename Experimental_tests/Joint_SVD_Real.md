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
| `nfir` | 8000 | FIR length (19.2 s) |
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
      t = −ln(thr)/(2π ζ f). Length = ceil(max t · fs).
   4. Head length `n_delay`: chosen from the data (§4).
   5. `choose_RC(len_filter − n_delay, "extend", 1.5)` gives the matrix size. If
      "extend" needs more samples than the 8000 identified, the size is reduced
      until the tail fits. With n_delay = 6, this gives 108 × 74 = 7992.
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

1. For d = 0 … 20, the tail h[d:] is stacked with the same R × C (95 × 84), so all
   cases are comparable.
2. Each tail is compressed with r = 6, and the error of the whole response is
   computed with the head kept.
3. `n_delay` is the shortest d whose joint error (S and F together) is within
   0.5 % of the smallest one.

Both paths must use the same d, because the joint SVD shares U and V between their
tails.

| d | 0 | 2 | 4 | 5 | **6** | 10 | 20 |
|---|---|---|---|---|---|---|---|
| Individual S (dB) | −17.29 | −17.59 | −17.92 | −18.00 | **−18.01** | −18.01 | −18.04 |
| Individual F (dB) | −17.49 | −17.58 | −17.77 | −17.78 | **−17.79** | −17.80 | −17.77 |
| Joint S (dB) | −16.82 | −17.26 | −17.74 | −17.84 | **−17.85** | −17.85 | −17.87 |
| Joint F (dB) | −16.76 | −17.01 | −17.31 | −17.32 | **−17.34** | −17.36 | −17.38 |

- The error falls until d ≈ 5–6 and is flat afterwards. **n_delay = 6** samples
  (14.4 ms).
- The gain over d = 2 is about 0.6 dB (S) and 0.3 dB (F). It is small, because
  the error with r = 6 is dominated by the identification noise and the modes that
  are not modelled.
- Figure: `Real_head_length.pdf`. It shows the first 30 samples of h and the error
  vs. d.

### 4.2 Two singular values per mode (Hankel / SSA)

In the stacked matrix (R × C blocks), the two singular values of a mode are not
equal, so the pairs are hard to see. In the Hankel matrix of the tail, each mode
gives two almost equal singular values. The Hankel matrix used here is
L × K = 1000 × 6993, and both sizes are much longer than the period of the
slowest mode.

Each term σᵢ uᵢ vᵢᵀ is turned back into a time series by diagonal averaging: the
SSA reconstructed component, as in `methodology.py`. The FFT of the sum of each
pair shows which resonance it carries.

| Pair | Secondary σ/σ1 | Feedback σ/σ1 | Peak |
|---|---|---|---|
| σ1, σ2 | 1.000, 0.998 | 1.000, 0.998 | 31.9 Hz |
| σ3, σ4 | 0.489, 0.488 | 0.455, 0.454 | 88.6 Hz |
| σ5, σ6 | 0.370, 0.366 | 0.105, 0.104 | 4.95 Hz |
| σ7, σ8 (not modelled) | 0.095, 0.095 | 0.088, 0.088 | 93.9 Hz (S) / 92.2 Hz (F) |

- **The three modelled modes:** each is clearly one pair of equal singular values.
- **5 Hz in the feedback path:** this pair (0.105) is only slightly above the 4th
  pair (0.088). The 5 Hz mode is weak at that sensor.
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
  - U: 86.7°, 82.1°, 10.4°, 3.0°, 2.3°, 2.1°;
  - V: 89.2°, 82.8°, 11.3°, 1.6°, 0.8°, 0.7°.

  About 4 directions are shared and 2 are not. Possible reason (my own reasoning,
  not verified): in F, the 5 Hz pair is at the level of the 92 Hz pair, so the 6th
  direction of F mixes the two.
- **Error vs. coefficients** (`Real_Joint_nonshared.pdf`), both paths:

| | r | Coefficients | Error S | Error F |
|---|---|---|---|---|
| Individual | 6 | 2196 | −18.19 dB | −18.58 dB |
| Joint | 6 | 1176 | −17.94 dB | −17.23 dB |
| Joint | 10 | 2032 | −19.68 dB | −18.85 dB |

- **Same r:** the joint SVD is 0.3 dB (S) and 1.4 dB (F) worse in coefficient
  error.
- **Same coefficient count:** the joint SVD has the lower error.
- These errors use the whole response with the head kept, so they differ slightly
  from the head sweep, which uses a different R × C.

## 5. The 5 % length (why the FIR stays at 8000 taps)

The methodology's 5 % length is set by the ~5 Hz mode. Its half-power band is
about one FFT bin wide, so the damping it gives depends on the FIR length itself:

| FIR length | ζ at 5 Hz (half-power) | 5 % length |
|---|---|---|
| 2500 | 0.0099 | ~4500 |
| 6000 | 0.0055 | ~7300 |
| 8000 | 0.0029 | 14044 |

The decay of the impulse-response envelope gives ζ ≈ 0.0023 for this mode, which
means ~41 s (~17000 taps) to reach 5 %. The FIR is therefore **fixed at 8000
taps**. The script prints the 5 % length and states that the 5 Hz mode is not
fully settled.

## 6. Results (current run)

Methodology: modes at 4.94, 31.93 and 88.7 Hz. r = 6. n_delay = 6.
R × C = 108 × 74. len_total = 7998.

**Normalized singular values of the stacked matrices (first 8):**

| | σ1 | σ2 | σ3 | σ4 | σ5 | σ6 | σ7 | σ8 |
|---|---|---|---|---|---|---|---|---|
| Secondary | 1 | 0.912 | 0.792 | 0.197 | 0.169 | 0.154 | 0.086 | 0.085 |
| Feedback | 1 | 0.930 | 0.773 | 0.188 | 0.096 | 0.082 | 0.065 | 0.062 |
| Joint [X_s X_f] (U) | 1 | 0.922 | 0.848 | 0.202 | 0.161 | 0.145 | 0.087 | 0.084 |
| Joint [X_s; X_f] (V) | 1 | 0.921 | 0.783 | 0.191 | 0.127 | 0.116 | 0.072 | 0.064 |

**Errors (r = 6):**

| | Coef. error S / F | Output NMSE S / F |
|---|---|---|
| FIR (7998 taps) | 0 / 0 | −9.32 / −9.64 dB |
| Individual SVD | 0.123 / 0.118 | −9.21 / −9.43 dB |
| Joint SVD | 0.127 / 0.138 | −9.21 / −9.42 dB |

**Resources (both paths) and compression against the FIR:**

| | Memory | Coefficients | Operations | Compression mem / coefs / ops |
|---|---|---|---|---|
| FIR | 31992 | 15996 | 31990 | — |
| Individual SVD (r = 6) | 19636 | 2196 | 4402 | 38.6 / 86.3 / 86.2 % |
| Joint SVD (r = 6) | 18616 | 1176 | 4534 | 41.8 / 92.6 / 85.8 % |

**Noise floor (whole response, relative to ‖h‖²):**

| | Individual | Joint | Noise floor |
|---|---|---|---|
| Secondary | −18.2 dB | −17.9 dB | −13.9 dB |
| Feedback | −18.6 dB | −17.2 dB | −15.5 dB |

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
