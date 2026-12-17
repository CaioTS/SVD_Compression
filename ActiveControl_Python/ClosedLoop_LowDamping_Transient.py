# Low damping (zeta = 0.001), tonal disturbance at f1 (1 + k zeta), mu = 1e-4:
# energy ratio without/with control over time, realization (seed) 1.
# Checks the "time to 13 dB" criterion of ClosedLoop_Ensemble.lo_attenuation
# (last instant below 13 dB): with the FIR model the attenuation reaches
# 13 dB and then drops for a while, so that time measures the recovery, not
# the first crossing (dissertation, subsec:mf-amortecimento and
# subsec:mf-discussao). Uses the cached identification of ClosedLoop_Ensemble.
# Run from this folder (VS Code Interactive Window or the terminal).
import numpy as np
import ClosedLoop_Ensemble as C

ens = C.ens
I = C.load_ident("lo", 1)
models = C.build_models(I)
f1, fs = float(I.freqs.min()), ens.fs
times = (10, 20, 30, 40, 60, 80, 120, 200, 290)
for off in (0, -1, 2, 4, 8):
    ft = f1 * (1 + off * float(I.zeta))
    dist = np.sin(2 * np.pi * ft * np.arange(int(300 * fs)) / fs)
    e0 = C.run_loop(I, dist, None)
    for name in ("FIR", "Truncado (FIR-SVD)", "Truncado (conjunta)"):
        e = C.run_loop(I, dist, models[name][0](), mu=1e-4, tctrl=ens.lo_tctrl)
        att, tlast = C.lo_attenuation(e, e0)
        r = 10 * np.log10(C.energy_curve(e0, ens.conv_twin) / (C.energy_curve(e, ens.conv_twin) + 1e-30))
        kc = int(ens.lo_tctrl * fs)
        above = np.flatnonzero(r[kc:] >= ens.lo_att_conv)
        tfirst = above[0] / fs if above.size else np.nan
        curve = " ".join(f"{t}:{r[int(t * fs)]:.0f}" for t in times)
        print(f"k={off:+d} {name:20s} att={att:5.1f} dB  first 13 dB={tfirst:6.1f} s  "
              f"last below 13 dB={tlast:6.1f} s | ratio (dB) at t (s): {curve}", flush=True)
