# %%
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from CantileverBeam import CantileverBeam
from Adaptive import FIRNLMS
from AdaptiveOO import FIRFxNLMS, FIR

# %% General Definitions:

fs = 100.0 # Sampling frequency in Hertz

pathmem = 400 # Number of samples for modeling the secondary and feedback paths
maxtimeformodeling = 100.0 # in seconds
nsteps = int(maxtimeformodeling * fs)

# General controller definitions:
controllermem = 300


# Simulation definitions:
maxtimeformodeling = 120.0
vibstart = 0.0 # Start time for the vibration
controlstart = 30.0 # Start time for the control
vibfreq = 14.5 # Hertz
vibampl = 1.0

errwocompression = None # Variable to store the error signal without compression
errcompressed = None # Variable to store the compressed error signal



# %% Beam definitions:

npoints = 100 # Number of points in the beam (finite element method)
beamlength = 0.58 # Length of the beam in meters
beamwidth = 0.05 # Width of the beam in meters
beamthickness = 0.006 # Thickness of the beam in meters
dampingfactors = [0.015, 0.0023, 0.01, 0.01, 0.01] 

# Positions of sensors and forces:
perturbpos = 30 # Position of the perturbation force, which causes beam vibration.
referencepos = 75 # Position of the acceleration measurement at the beam.
controlpos = 60 # Position of the control force
errorpos = 95 # Position of the error acceleration measurement in the beam

cbeam = CantileverBeam(npoints=npoints, width=beamwidth, thickness=beamthickness, 
                        length=beamlength, Tsampling=1.0/fs,
                        damp=dampingfactors)
cbeam.reset()
print("Natural frequencies are:\n",
      ",\n".join(cbeam.freqsHz.astype(str).tolist()),
      " (all in Hz).")

xcoords = np.linspace(0.0, cbeam.length, npoints)
xcoords = np.concatenate((xcoords, xcoords[::-1]))
ycoords = np.array([0.0]*npoints + [beamthickness]*npoints)
fig = go.Figure()
fig.add_trace(go.Scatter(x=xcoords, y=ycoords, fill='toself', mode='lines'))
fig.add_annotation(x=perturbpos*beamlength/npoints, y=beamthickness*1.1, 
            ax=0, ay=-30, text="Perturbation",
            showarrow=True, arrowhead=1)
fig.add_annotation(x=referencepos*beamlength/npoints, y=beamthickness*1.1, 
            ax=0, ay=-50, text="Accel. Measurement",
            showarrow=True, arrowhead=1, arrowside="start")
fig.add_annotation(x=controlpos*beamlength/npoints, y=0, 
            ax=0, ay=30, text="Control Force",
            showarrow=True, arrowhead=1)
fig.add_annotation(x=errorpos*beamlength/npoints, y=0, 
            ax=0, ay=50, text="Error Accel.",
            showarrow=True, arrowhead=1, arrowside="start")
fig.update_layout(title="Cantilever Beam", xaxis_title="x (m)", yaxis_title="y (m)")
fig.update_layout(xaxis=dict(range=[0, beamlength*1.1]), yaxis=dict(range=[-(beamthickness + 0.1), beamthickness + 0.1]))
fig.update_layout(width=600, height=350)
fig.show()



# %% Active control requires modeling both the secondary and feedback paths:
# The secondary path is the path from the control force to the error sensor.
# The feedback path is the path from the control force to the reference sensor.
# Modeling carried out using the FIRNLMS algorithm.

firnlms = FIRNLMS(memorysize=pathmem,stepsize=0.15,regularization=1e-3) # Create the FIRNLMS object

# Secondary path via impulse response (ideal but not practical):
wsecimpulse = np.zeros(pathmem) # Impulse response vector
cbeam.reset()
cbeam.setforce(controlpos,1.0) # Force is applied at the control position
cbeam.update()
wsecimpulse[0] = cbeam.getaccelms2(errorpos) # Read the acceleration at the error position
cbeam.setforce(controlpos,0.0) # Force is removed
for k in range(1,pathmem):
  cbeam.update() # Update the beam for 1 sampling period.
  wsecimpulse[k] = cbeam.getaccelms2(errorpos) # Read the acceleration at the error position

# Secondary path via adaptive modeling (the practical way):
cbeam.reset()
xrandom = np.random.randn(nsteps) # Random force vector
yerror = np.zeros(nsteps) # Error signal vector
for k in range(nsteps):
  cbeam.setforce(controlpos,xrandom[k]) # Force is applied at the control position
  cbeam.update() # Update the beam for 1 sampling period.
  yerror[k] = cbeam.getaccelms2(errorpos) # Read the acceleration at the error position

firnlms.run(insignal=xrandom,outsignal=yerror,maxiter=nsteps) # Run the FIRNLMS algorithm
wsecadaptive = firnlms.ww # Adaptive model of the secondary path

# Comparing the two methods:
fig = px.line()
fig.add_scatter(y=wsecimpulse, name="Impulse response", mode="lines")
fig.add_scatter(y=wsecadaptive, name="Adaptive model", mode="lines")
fig.update_layout(title="Secondary path response (FIR)")
fig.show() # Plot the secondary path coefficients

# %% Feedback path via impulse response (ideal but not practical):

wfbkimpulse = np.zeros(pathmem) # Impulse response vector
cbeam.reset()
cbeam.setforce(controlpos,1.0) # Force is applied at the control position
cbeam.update()
wfbkimpulse[0] = cbeam.getaccelms2(referencepos) # Read the acceleration at the error position
cbeam.setforce(controlpos,0.0) # Force is removed
for k in range(1,pathmem):
  cbeam.update() # Update the beam for 1 sampling period.
  wfbkimpulse[k] = cbeam.getaccelms2(referencepos) # Read the acceleration at the error position

# Secondary path via adaptive modeling (the practical way):
cbeam.reset()
xrandom = np.random.randn(nsteps) # Random force vector
yerror = np.zeros(nsteps) # Error signal vector
for k in range(nsteps):
  cbeam.setforce(controlpos,xrandom[k]) # Force is applied at the control position
  cbeam.update() # Update the beam for 1 sampling period.
  yerror[k] = cbeam.getaccelms2(referencepos) # Read the acceleration at the error position

firnlms.run(insignal=xrandom,outsignal=yerror,maxiter=nsteps) # Run the FIRNLMS algorithm
wfbkadaptive = firnlms.ww # Adaptive model of the secondary path

# Comparing the two methods:
fig = px.line()
fig.add_scatter(y=wfbkimpulse, name="Impulse response", mode="lines")
fig.add_scatter(y=wfbkadaptive, name="Adaptive model", mode="lines")
fig.update_layout(title="Feedback path response")
fig.show() # Plot the secondary path coefficients



# %% Now, after obtaining the secondary and feedback responses,
# the active control using the FIRFxNLMS algorithm can be performed:
stdpathmem = 40
stdmu = 0.006
stdfi = 1e-3

nsteps = int(maxtimeformodeling * fs) # Total number of steps

controller = FIRFxNLMS(mem=controllermem, memsec=stdpathmem) # Create the controller
# controller.setSecondary(wsecimpulse) # Set the secondary path
controller.setSecondary(FIR(wsecadaptive[:stdpathmem])) # Set the secondary path
controller.setAlgorithm('NLMS') # Set the algorithm to NLMS
controller.mu = stdmu # Set the step size
controller.fi = stdfi # Set the regularization parameter
controller.reset() # Reset the controller

feedbackfilter = FIR(wfbkadaptive[:stdpathmem]) # Create the feedback filter
feedbackfilter.reset() # Reset the filter


th = np.linspace(0.0,maxtimeformodeling,nsteps) # Time vector
xh = vibampl*np.sin(2*np.pi*th*vibfreq) # Sinusoidal force vector
xh[0:int(fs*vibstart)] = 0.0 # Force is zero for the first 10 seconds

cbeam.reset()
err = np.zeros(nsteps) # Vibration response
yfbk = np.zeros(nsteps) # Vibration response

# Running the simulation:
for k in range(nsteps):
  cbeam.setforce(perturbpos,xh[k]) # force is applied
  cbeam.setforce(controlpos,-controller.y) # Control force is applied

  if th[k] >= controlstart: # Control starts at 30 seconds
    controller.update(cbeam.getaccelms2(errorpos)) 
  yfbk[k] = feedbackfilter.filterstep(-controller.y) # Get the feedback force
  controller.evalout(cbeam.getaccelms2(referencepos) - yfbk[k])

  err[k] = cbeam.getaccelms2(errorpos) # Error acceleration is read

  cbeam.update() # beam is updated

errwocompression = err.copy()

# Plotting the results:
fig = px.line()
fig.add_scatter(x=th, y=xh**2, name="Perturbation force (N)", mode="lines")
fig.add_scatter(x=th, y=errwocompression**2, name="Vib. w.o. compression (m/s²)", mode="lines")
if errcompressed is not None:
  fig.add_scatter(x=th, y=errcompressed**2, name="Vib. with compression (m/s²)", mode="lines")
fig.update_xaxes(range=[controlstart-2, controlstart+20])
fig.show()



# %% FILTER COMPRESSION

# Matrix formatting with zero padding:
def format_W(W,R):
    n_pad = W.shape[0] % R
    W_pad = np.zeros(int(W.shape[0] + (R - n_pad)) if n_pad != 0 else W.shape[0])
    W_pad[:W.shape[0]] = W
    C = W_pad.shape[0]/R
    lower_dim = min(R,C)
    return  W_pad.reshape((int(lower_dim),-1),order = 'F')

# FIRSVD Implementation: 
class FIRSVDFilterPy(FIR):
    def __init__(self, C_weights, R_weights):
        self.R  =  R_weights.shape[1] # Rows
        self.C  =  C_weights.shape[1] # Collunms
        self.B  =  C_weights.shape[0] # Number of bases
        self.N = self.R*self.C
        self.vdot = C_weights        
        self.inputbuffer = np.zeros(self.N)
        self.util = []
        for k in range(B):
           self.util.append(FIR(R_weights[k,:]))
        self.reset()

    def reset(self):
        self.y = 0
        self.inputbuffer[:] = 0.0
        for k in range(self.B):
            self.util[k].reset()
            
    def filterstep(self, xn):
        self.inputbuffer[1:] = self.inputbuffer[:-1]
        self.inputbuffer[0] = xn
        self.youts = self.vdot @ self.inputbuffer[::self.R]
        for k in range(self.B):
            self.youts[k] = self.util[k].filterstep(self.youts[k])
        self.y = np.sum(self.youts)
        return self.y

# %% Secondary path compression:
C_chosen = 20
B = 1

print("Shape for wsecimpulse: ",wsecimpulse.shape)

W = format_W(wsecimpulse,C_chosen)
print(f'{W.shape = }')
R = W.shape[0]
U,S,VT = np.linalg.svd(W)

SM = np.zeros((R,C_chosen))
np.fill_diagonal(SM,S)
US = U @ SM
C_weights = np.zeros((B,VT.shape[1]))
R_weights = np.zeros((B,U.shape[0]))
print(f'{C_chosen = }\n',
      f'{R = }\n',
      f'{S.shape = }\n',
      f'{U.shape = }\n',
      f'{VT.shape = }\n')
for i in range(B):
    C_weights[i,:] = VT.T[:,i]
    R_weights[i,:] = US[:,i]

print(f'{C_weights.shape = }')
print(f'{R_weights.shape = }')
print(f'Total number of coefficients: {C_weights.size + R_weights.size} vs {wsecimpulse.size} ({100*(1 - (C_weights.size + R_weights.size)/wsecimpulse.size):.2f}% reduction)')

px.line(y=S, title='Singular values of the secondary path').show()

y = np.zeros(pathmem)
firsvdsec = FIRSVDFilterPy(C_weights, R_weights)
firsvdsec.reset()
y[0] = firsvdsec.filterstep(1.0)
for k in range(1,pathmem):
    y[k] = firsvdsec.filterstep(0.0)

fig = px.line(title='Impulse response from FIRSVDFilterPy')
fig.add_scatter(y=wsecimpulse, name="ideal", mode="lines")
fig.add_scatter(y=y, name="FIRSVDFilter2", mode="lines")
fig.show()

# %% Feedback path compression:
C_chosen = 20
B = 1

print("Shape for wfbkimpulse: ",wfbkimpulse.shape)

W = format_W(wfbkimpulse,C_chosen)
print(f'{W.shape = }')
R = W.shape[0]
U,S,VT = np.linalg.svd(W)

SM = np.zeros((R,C_chosen))
np.fill_diagonal(SM,S)
US = U @ SM
C_weightsfbk = np.zeros((B,VT.shape[1]))
R_weightsfbk = np.zeros((B,U.shape[0]))
print(f'{C_chosen = }\n',
      f'{R = }\n',
      f'{S.shape = }\n',
      f'{U.shape = }\n',
      f'{VT.shape = }\n')
for i in range(B):
    C_weightsfbk[i,:] = VT.T[:,i]
    R_weightsfbk[i,:] = US[:,i]

print(f'{C_weightsfbk.shape = }')
print(f'{R_weightsfbk.shape = }')
print(f'Total number of coefficients: {C_weightsfbk.size + R_weightsfbk.size} vs {wfbkimpulse.size} ({100*(1 - (R_weightsfbk.size + R_weightsfbk.size)/wfbkimpulse.size):.2f}% reduction)')

px.line(y=S, title='Singular values of the feedback path').show()

y = np.zeros(pathmem)
firsvdfbk = FIRSVDFilterPy(C_weightsfbk, R_weightsfbk)
firsvdfbk.reset()
y[0] = firsvdfbk.filterstep(1.0)
for k in range(1,pathmem):
    y[k] = firsvdfbk.filterstep(0.0)

fig = px.line(title='Impulse response from FIRSVDFilterPy')
fig.add_scatter(y=wfbkimpulse, name="ideal", mode="lines")
fig.add_scatter(y=y, name="FIRSVDFilter2", mode="lines")
fig.show()

fig = px.line(title='C basis vectors')
fig2 = px.line(title='R basis vectors')
for nb in range(B):
    fig.add_scatter(y=C_weightsfbk[nb,:], name=f"Basis {nb+1}", mode="lines") 
    fig2.add_scatter(y=R_weightsfbk[nb,:], name=f"Basis {nb+1}", mode="lines")
fig.show()
fig2.show()

# %%
cprmu = 0.01
cprfi = 1e-3

nsteps = int(maxtimeformodeling * fs) # Total number of steps

controller = FIRFxNLMS(mem=controllermem, memsec=pathmem) # Create the controller
# controller.setSecondary(wsecimpulse) # Set the secondary path
firsvdsec.reset()
controller.setSecondary(firsvdsec) # Set the secondary path
controller.setAlgorithm('NLMS') # Set the algorithm to NLMS
controller.mu = cprmu # Set the step size
controller.fi = cprfi # Set the regularization parameter
controller.reset() # Reset the controller

# feedbackfilter = FIR(wfbkimpulse) # Create the feedback filter
feedbackfilter = firsvdfbk
feedbackfilter.reset() # Reset the filter

th = np.linspace(0.0,maxtimeformodeling,nsteps) # Time vector
xh = 1.0*np.sin(2*np.pi*th*vibfreq) # Sinusoidal force vector
xh[0:int(fs*vibstart)] = 0.0 # Force is zero for the first 10 seconds

cbeam.reset()
err = np.zeros(nsteps) # Vibration response
yfbk = np.zeros(nsteps) # Vibration response

# Running the simulation:
for k in range(nsteps):
  cbeam.setforce(perturbpos,xh[k]) # force is applied
  cbeam.setforce(controlpos,-controller.y) # Control force is applied

  if th[k] >= controlstart: # Control starts at 30 seconds
    controller.update(cbeam.getaccelms2(errorpos)) 
  yfbk[k] = feedbackfilter.filterstep(-controller.y) # Get the feedback force
  controller.evalout(cbeam.getaccelms2(referencepos) - yfbk[k])

  err[k] = cbeam.getaccelms2(errorpos) # Error acceleration is read

  cbeam.update() # beam is updated

errcompressed = err.copy()

# Plotting the results:
fig = px.line()
# fig.add_scatter(x=th, y=xh, name="Perturbation force (N)", mode="lines")
if errwocompression is not None:
  fig.add_scatter(x=th, y=errwocompression**2, name="Vib. w.o. compr. (m/s²)", mode="lines")
fig.add_scatter(x=th, y=errcompressed**2, name="Vib. with compr. (m/s²)", mode="lines")
fig.update_xaxes(range=[controlstart-2, controlstart+50])
fig.show()

print(np.sum((err-errwocompression)**2))

# %%
rp = (errcompressed[int((controlstart-10)*fs):int(controlstart*fs)]**2).max()
nivel2pct = rp*0.02
nivel5pct = rp*0.05
print("\nNivel 2%: ",nivel2pct,"-------------------------------")
ondewoc = np.where(errwocompression[int(controlstart*fs):]**2 > nivel2pct)
print("Tau 2% w.o. compr.",ondewoc[0][-1]/fs)
ondewc = np.where(errcompressed[int(controlstart*fs):]**2 > nivel2pct)
print("Tau 2% with compr.",ondewc[0][-1]/fs)

print("\nNivel 5%: ",nivel5pct,"-------------------------------")
ondewoc5 = np.where(errwocompression[int(controlstart*fs):]**2 > nivel5pct)
print("Tau 5% w.o. compr.",ondewoc5[0][-1]/fs)
ondewc5 = np.where(errcompressed[int(controlstart*fs):]**2 > nivel5pct)
print("Tau 5% with compr.",ondewc5[0][-1]/fs)


# %% FILTER COMPRESSION WITH SHARED BASIS


# %% Let's try to use the basis from WK in WS:
print("Shape for wfbkimpulse: ",wfbkimpulse.shape)
C_chosen = 25
B = 3

W = format_W(wfbkimpulse,C_chosen)
print(f'{W.shape = }')
R = W.shape[0]
U,S,VT = np.linalg.svd(W)

SM = np.zeros((R,C_chosen))
np.fill_diagonal(SM,S)
US = U @ SM
C_weightsfbk = np.zeros((B,VT.shape[1]))
R_weightsfbk = np.zeros((B,U.shape[0]))
print(f'{C_chosen = }\n',
      f'{R = }\n',
      f'{S.shape = }\n',
      f'{U.shape = }\n',
      f'{VT.shape = }\n')
for i in range(B):
    C_weightsfbk[i,:] = VT.T[:,i]
    R_weightsfbk[i,:] = US[:,i]

print(f'{C_weightsfbk.shape = }')
print(f'{R_weightsfbk.shape = }')
print(f'Total number of coefficients: {C_weightsfbk.size + R_weightsfbk.size} vs {wfbkimpulse.size} ({100*(1 - (R_weightsfbk.size + R_weightsfbk.size)/wfbkimpulse.size):.2f}% reduction)')

px.line(y=S, title='Singular values of the feedback path').show()

y = np.zeros(pathmem)
firsvdfbk = FIRSVDFilterPy(C_weightsfbk, R_weightsfbk)
firsvdfbk.reset()
y[0] = firsvdfbk.filterstep(1.0)
for k in range(1,pathmem):
    y[k] = firsvdfbk.filterstep(0.0)

fig = px.line(title='Impulse response from FIRSVDFilterPy')
fig.add_scatter(y=wfbkimpulse, name="ideal", mode="lines")
fig.add_scatter(y=y, name="FIRSVDFilter2", mode="lines")
fig.show()

# %%
print(C_weightsfbk.shape)
fig = px.line(title='Feedback path basis vectors')
for k in range(B):
    fig.add_scatter(y=(C_weightsfbk[k,:]))
fig.show()

# %%
Wsec = format_W(wsecimpulse,C_chosen)
USsec = Wsec @ np.linalg.inv(VT)
px.line(y=(USsec**2).sum(axis=0), title='Energy of U branchs for the secondary path').show()

C_weightssec = np.zeros((B,VT.shape[1]))
R_weightssec = np.zeros((B,U.shape[0]))
for i in range(B):
    C_weightssec[i,:] = VT.T[:,i]
    R_weightssec[i,:] = USsec[:,i]

print(f'{C_weightssec.shape = }')
print(f'{R_weightssec.shape = }')
print(f'Total number of coefficients: {C_weightssec.size + R_weightssec.size} vs {wsecimpulse.size} ({100*(1 - (C_weightssec.size + R_weightssec.size)/wsecimpulse.size):.2f}% reduction)')


y = np.zeros(pathmem)
firsvdsec = FIRSVDFilterPy(C_weightssec, R_weightssec)
firsvdsec.reset()
y[0] = firsvdsec.filterstep(1.0)
for k in range(1,pathmem):
    y[k] = firsvdsec.filterstep(0.0)

fig = px.line(title='Impulse response from FIRSVDFilterPy')
fig.add_scatter(y=wsecimpulse, name="ideal", mode="lines")
fig.add_scatter(y=y, name="FIRSVDFilter2", mode="lines")
fig.show()



# %%
print("Shape for wfbkimpulse: ",wfbkimpulse.shape)
print("Shape for wsecimpulse: ",wsecimpulse.shape)

WK = format_W(wfbkimpulse,50)
WS = format_W(wsecimpulse,50)

Uk,Sk,VkT = np.linalg.svd(WK)
Us,Ss,VsT = np.linalg.svd(WS)

fig = px.line()
fig.add_scatter(y=Sk, name="Feedback path", mode="lines")
fig.add_scatter(y=Ss, name="Secondary path", mode="lines")
fig.update_layout(title="Singular values comparison")
fig.show()


# %%
X = np.linalg.inv(Uk) @ WS
Xen = np.sqrt((X**2).sum(axis=0))

fig = px.line()
fig.add_scatter(y=Xen, name="Energy projection of secondary path on feedback path", mode="lines")
fig.add_scatter(y=Ss, name="Secondary path singular values", mode="lines")
fig.update_layout(title="Energy projection of secondary path on feedback path")
fig.show()


# %%
print(X.shape)
print((np.diag(Ss) @ VsT).shape)
# %%
print(np.diag(Ss).shape)
print(VsT.shape)
# %%


# %% ===========================================================================
# CLOSED LOOP WITH THE DISSERTATION METHODOLOGY: FIR vs. FIR-SVD vs. JOINT SVD
# ==============================================================================
# Self-contained section (run it alone after the imports cell). It does not
# reuse the variables above, which use an older configuration (fs = 100 Hz,
# B = 1, zero padding, no head). Here the configuration is the one of the
# dissertation's simulation (sec:viga, SVD_FPGA/python/methodology.py and
# Joint_SVD_Paths.py): fs = 832 Hz, 3 modes with zeta = 0.01, N = 2752 taps,
# head d = 2, tail stacked in 55 x 50 without zero padding and B = 2M = 6.
#
# The exact impulse responses have rank exactly 2M after the head split, so the
# compressed filters would be identical to the FIR filters (SER ~ 286 dB) and
# the closed loop results would be the same. As in the experiment, the paths
# are therefore IDENTIFIED by NLMS from noisy accelerometers, and the FIR,
# FIR-SVD and joint SVD models are built from the identified responses. The
# plant is always the simulated beam.
#
# Loop convention (the same in the identification and in the control):
#   set forces -> beam.update() -> read accelerations.
# This is the same convention used to obtain the impulse responses in
# Joint_SVD_Paths.py, so the head of the identified paths is d = 2.

import os
from types import SimpleNamespace

os.makedirs("figs", exist_ok=True)

def save_fig_cl(fig, path, show=True):
    """Removes the title (the dissertation uses the LaTeX caption) and writes
    the figure (PDF export needs kaleido, available in the Mestrado venv)."""
    fig.update_layout(title_text=None, margin=dict(t=40))
    try:
        fig.write_image(path)
    except Exception as err:
        print(f"Could not save {path}: {err}")
    if show:
        fig.show()

cl = SimpleNamespace(
    fs = 832.0,              # Sampling frequency (Hz)
    nmodes = 3,              # Number of beam modes (M)
    damping = [0.01] * 3,    # Damping factor of each mode
    nsettle = 2751,          # FIR length for 5 % settling (tab:n-coef)
    headlen = 2,             # Head d (subsec:atraso)
    snr_db = 20.0,           # SNR of the accelerometers during identification (dB)
    tid = 120.0,             # Identification time (s)
    mu_id = 0.4,             # NLMS step for the identification (as in the experiment)
    gamma_id = 1e-3,         # NLMS regularization for the identification
    tavg_id = 5.0,           # Identified response = mean of the last tavg_id s
    ctrlmem = 256,           # Controller (FxNLMS) length
    mu_ctrl = 0.01,          # FxNLMS step (0.02 diverges)
    fi_ctrl = 1e-3,          # FxNLMS regularization
    tsim = 60.0,             # Closed loop simulation time (s)
    tctrl = 5.0,             # Control start (s)
    tfinal = 10.0,           # Final window used for the attenuation (s)
    seed = 1,                # Seed of the sensor noise (same in every run)
    att_conv = 20.0,         # Attenuation (dB) that defines the convergence time
)
cl.rank = 2 * cl.nmodes      # B = 2M branches

# Same geometry as the dissertation's simulation (fig:beam-model):
cl.perturbpos = 30   # Perturbation (17.4 cm)
cl.controlpos = 60   # Actuator (34.8 cm)
cl.referencepos = 75 # Reference accelerometer (43.5 cm)
cl.errorpos = 95     # Error accelerometer (55.1 cm)

beam_cl = CantileverBeam(npoints=100, width=0.05, thickness=0.006, length=0.58,
                         Tsampling=1.0/cl.fs, nmodes=cl.nmodes, damp=cl.damping)
cl.freqs = beam_cl.freqsHz.copy()
print("Natural frequencies (Hz):", np.round(cl.freqs, 2))

# Disturbance: one tone near each mode (slightly detuned, so that the beam is
# not driven exactly at a resonance), with the amplitudes adjusted so that the
# three tones have similar levels at the error sensor.
cl.tonefreqs = np.round(cl.freqs * 0.98, 1)
cl.toneampl = np.array([1.0, 1.0, 1.0])


# Stacked matrix dimensions: choose_RC(mode="extend") of aux_functions.py.
def choose_LK(n, max_ratio=1.5):
    best = None
    for k in range(int(np.ceil(np.sqrt(n / max_ratio))), int(np.ceil(np.sqrt(n))) + 1):
        l = int(np.ceil(n / k))
        if l < k or l / k > max_ratio:
            continue
        key = (l * k - n, l + k)
        if best is None or key < best[0]:
            best = (key, l, k)
    return best[1], best[2]

cl.L, cl.K = choose_LK(cl.nsettle - cl.headlen)
cl.nfir = cl.headlen + cl.L * cl.K
print(f"FIR length: {cl.nfir} = {cl.headlen} (head) + {cl.L} x {cl.K} (tail)")


# %% True impulse responses (noise free), only for reference:

def impulse_responses_cl(beam, nsamples):
    beam.reset()
    beam.noisestd = 0.0
    hs = np.zeros(nsamples)
    hf = np.zeros(nsamples)
    for n in range(nsamples):
        beam.setforce(cl.controlpos, 1.0 if n == 0 else 0.0)
        beam.update()
        hs[n] = beam.getaccelms2(cl.errorpos)
        hf[n] = beam.getaccelms2(cl.referencepos)
    return hs, hf

hs_true, hf_true = impulse_responses_cl(beam_cl, cl.nfir)


# %% Identification of both paths by NLMS (as in the experiment):

def nlms_identify(x, d, ntaps, mu, gamma, navg):
    """FIR-NLMS, one pass. Returns the mean of the coefficients over the last
    navg samples."""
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

rng_cl = np.random.default_rng(cl.seed)
nid = int(cl.tid * cl.fs)
xid = rng_cl.standard_normal(nid) # White excitation at the actuator
beam_cl.reset()
beam_cl.noisestd = 0.0
ys_clean = np.zeros(nid)
yf_clean = np.zeros(nid)
for k in range(nid):
    beam_cl.setforce(cl.controlpos, xid[k])
    beam_cl.update()
    ys_clean[k] = beam_cl.getaccelms2(cl.errorpos)
    yf_clean[k] = beam_cl.getaccelms2(cl.referencepos)

# Sensor noise: the same standard deviation is used for both sensors and in the
# closed loop. It is set from the SNR of the error sensor during identification.
cl.noisestd = np.std(ys_clean) * 10 ** (-cl.snr_db / 20)
ys_meas = ys_clean + cl.noisestd * rng_cl.standard_normal(nid)
yf_meas = yf_clean + cl.noisestd * rng_cl.standard_normal(nid)

navg = int(cl.tavg_id * cl.fs)
hs_id = nlms_identify(xid, ys_meas, cl.nfir, cl.mu_id, cl.gamma_id, navg)
hf_id = nlms_identify(xid, yf_meas, cl.nfir, cl.mu_id, cl.gamma_id, navg)

def ser_db(h, happrox):
    return 10 * np.log10(np.sum(h**2) / np.sum((h - happrox)**2))

print(f"Identification (SNR {cl.snr_db:.0f} dB): SER vs. true response "
      f"{ser_db(hs_true, hs_id):.1f} dB (secondary), {ser_db(hf_true, hf_id):.1f} dB (feedback)")


# %% FIR-SVD (individual) and joint SVD of the identified paths:

def stack_tail(h):
    """X[l, m] = h[d + m L + l] (no zero padding: L K = N - d)."""
    return h[cl.headlen:].reshape(cl.K, cl.L).T

def unstack_tail(h, X):
    return np.concatenate([h[:cl.headlen], X.T.ravel()])

Xs = stack_tail(hs_id)
Xf = stack_tail(hf_id)
r = cl.rank

# Individual: one truncated SVD per path.
Us_, ss_, Vts_ = np.linalg.svd(Xs, full_matrices=False)
Uf_, sf_, Vtf_ = np.linalg.svd(Xf, full_matrices=False)
ind_s = dict(U=Us_[:, :r] * ss_[:r], V=Vts_[:r].T, core=None)
ind_f = dict(U=Uf_[:, :r] * sf_[:r], V=Vtf_[:r].T, core=None)

# Joint: shared U and V (SVD of the concatenated, normalized matrices), one
# r x r core per path (eq:joint-svd).
Xs_n = Xs / np.linalg.norm(Xs)
Xf_n = Xf / np.linalg.norm(Xf)
Uj = np.linalg.svd(np.hstack([Xs_n, Xf_n]), full_matrices=False)[0][:, :r]
Vj = np.linalg.svd(np.hstack([Xs_n.T, Xf_n.T]), full_matrices=False)[0][:, :r]
joint_s = dict(U=Uj, V=Vj, core=Uj.T @ Xs @ Vj)
joint_f = dict(U=Uj, V=Vj, core=Uj.T @ Xf @ Vj)


class HeadTailSVDFilter:
    """Streaming FIR-SVD with head (eq:cabeca-cauda):
        y[n] = sum_{k<d} h[k] x[n-k] + sum_l U[l,:] . z[n-l],
        z[n] = core @ (V^T x_sparse[n]),  x_sparse[n][m] = x[n - d - m L].
    core = None for the individual FIR-SVD (Sigma is absorbed in U). The joint
    SVD uses the same U and V arrays in both paths and one core per path.
    Same interface as AdaptiveOO.FIR (reset, filterstep)."""
    def __init__(self, head, U, V, core=None):
        self.head = np.asarray(head, dtype=float)
        self.U, self.V, self.core = U, V, core
        self.d = len(self.head)
        self.L, self.B = U.shape
        self.K = V.shape[0]
        self.taps = self.d + self.L * np.arange(self.K) # Sparse taps of the tail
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

    def impulse(self, n):
        self.reset()
        out = np.array([self.filterstep(1.0 if k == 0 else 0.0) for k in range(n)])
        self.reset()
        return out


models = {
    "FIR": (FIR(hs_id.copy()), FIR(hf_id.copy())),
    "FIR-SVD": (HeadTailSVDFilter(hs_id[:cl.headlen], **ind_s),
                HeadTailSVDFilter(hf_id[:cl.headlen], **ind_f)),
    "SVD conjunta": (HeadTailSVDFilter(hs_id[:cl.headlen], **joint_s),
                     HeadTailSVDFilter(hf_id[:cl.headlen], **joint_f)),
}

# Verification of the streaming filters against the matrix reconstruction:
recon = {
    "FIR-SVD": (unstack_tail(hs_id, ind_s["U"] @ ind_s["V"].T),
                unstack_tail(hf_id, ind_f["U"] @ ind_f["V"].T)),
    "SVD conjunta": (unstack_tail(hs_id, Uj @ joint_s["core"] @ Vj.T),
                     unstack_tail(hf_id, Uj @ joint_f["core"] @ Vj.T)),
}
print("\nCompression of the identified paths (B = %d):" % r)
for name, (hs_c, hf_c) in recon.items():
    fs_filt, ff_filt = models[name]
    dev = max(np.abs(fs_filt.impulse(cl.nfir) - hs_c).max(),
              np.abs(ff_filt.impulse(cl.nfir) - hf_c).max())
    print(f"  {name:13s}: SER vs. identified FIR {ser_db(hs_id, hs_c):5.1f} / {ser_db(hf_id, hf_c):5.1f} dB"
          f" | vs. true path {ser_db(hs_true, hs_c):5.1f} / {ser_db(hf_true, hf_c):5.1f} dB"
          f" | streaming check {dev:.1e}")
print(f"  {'FIR':13s}: SER vs. true path {ser_db(hs_true, hs_id):5.1f} / {ser_db(hf_true, hf_id):5.1f} dB")

# Number of coefficients of the two paths together (eq:recursos-fir,
# eq:recursos-svd and eq:recursos-joint):
R_, C_, d_ = cl.L, cl.K, cl.headlen
cl.ncoef = {
    "FIR": 2 * cl.nfir,
    "FIR-SVD": 2 * (r * (R_ + C_) + d_),
    "SVD conjunta": r * (R_ + C_) + 2 * r**2 + 2 * d_,
}
print("Coefficients (2 paths):", cl.ncoef)


# %% Closed loop simulation (FxNLMS with feedback neutralization):

def run_closed_loop(model, control=True):
    """Feedforward FxNLMS control. The reference is the reference accelerometer
    minus the feedback path model driven by the control force; the filtered
    reference uses the secondary path model. Returns the error signal."""
    secmodel, fbkmodel = model if model is not None else (None, None)
    beam_cl.reset()
    beam_cl.noisestd = cl.noisestd
    np.random.seed(cl.seed) # Same sensor noise realization in every run
    nsim = int(cl.tsim * cl.fs)
    t = np.arange(nsim) / cl.fs
    dist = sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(cl.tonefreqs, cl.toneampl))
    if control:
        controller = FIRFxNLMS(mem=cl.ctrlmem, memsec=cl.nfir)
        secmodel.reset()
        fbkmodel.reset()
        controller.setSecondary(secmodel)
        controller.setAlgorithm('NLMS')
        controller.mu = cl.mu_ctrl
        controller.fi = cl.fi_ctrl
        controller.reset()
    err = np.zeros(nsim)
    kctrl = int(cl.tctrl * cl.fs)
    for k in range(nsim):
        u = -controller.y if control else 0.0
        beam_cl.setforce(cl.perturbpos, dist[k])
        beam_cl.setforce(cl.controlpos, u)
        beam_cl.update()
        err[k] = beam_cl.getaccelms2(cl.errorpos)
        ref = beam_cl.getaccelms2(cl.referencepos)
        if control:
            if k >= kctrl:
                controller.update(err[k])
            controller.evalout(ref - fbkmodel.filterstep(u))
    return t, err

import time
results = {}
tic = time.time()
t_cl, results["Sem controle"] = run_closed_loop(None, control=False)
for name, model in models.items():
    _, results[name] = run_closed_loop(model)
    print(f"{name} done ({time.time() - tic:.0f} s)")


# %% Attenuation and convergence:

def tone_amplitudes(x, freqs):
    """Amplitude of each tone in x (least squares fit of sines and cosines)."""
    tt = np.arange(len(x)) / cl.fs
    cols = [f(2 * np.pi * fr * tt) for fr in freqs for f in (np.sin, np.cos)]
    coef = np.linalg.lstsq(np.array(cols).T, x, rcond=None)[0]
    return np.hypot(coef[0::2], coef[1::2])

def moving_power_db(x, twin=0.5):
    """Trailing (causal) moving average of x**2, in dB."""
    n = int(twin * cl.fs)
    c = np.cumsum(np.concatenate([np.zeros(n), x**2]))
    p = (c[n:] - c[:-n]) / n
    return 10 * np.log10(p + 1e-30)

nfin = int(cl.tfinal * cl.fs)
kctrl = int(cl.tctrl * cl.fs)
ref_power = np.mean(results["Sem controle"][-nfin:]**2)
ref_tones = tone_amplitudes(results["Sem controle"][-nfin:], cl.tonefreqs)
noise_power = cl.noisestd**2

summary = []
for name in models:
    e = results[name]
    att = 10 * np.log10(ref_power / np.mean(e[-nfin:]**2))
    att_tones = 20 * np.log10(ref_tones / tone_amplitudes(e[-nfin:], cl.tonefreqs))
    # Convergence: time after the control start until the moving power stays
    # cl.att_conv dB below the uncontrolled power.
    pdb = moving_power_db(e)
    above = np.flatnonzero(pdb[kctrl:] > 10 * np.log10(ref_power) - cl.att_conv)
    tconv = (above[-1] + 1) / cl.fs if above.size else 0.0
    diff = 10 * np.log10(np.mean((e - results["FIR"])[kctrl:]**2) / np.mean(results["FIR"][kctrl:]**2)) \
        if name != "FIR" else np.nan
    summary.append((name, cl.ncoef[name], att, att_tones, tconv, diff))

print(f"\nSensor noise floor: {10*np.log10(ref_power/noise_power):.1f} dB below the uncontrolled error power")
print(f"{'Model':14s} {'Coefs':>6s} {'Atten.':>7s}  " +
      "  ".join(f"{f:6.1f} Hz" for f in cl.tonefreqs) + f"  {'t_20dB':>7s}  {'e - e_FIR':>9s}")
for name, nc, att, att_t, tconv, diff in summary:
    print(f"{name:14s} {nc:6d} {att:6.1f} dB  " + "  ".join(f"{a:6.1f} dB" for a in att_t) +
          f"  {tconv:6.1f} s  {diff:7.1f} dB")


# %% Figures:

colors_cl = {"Sem controle": "#9e9e9e", "FIR": "#1f77b4", "FIR-SVD": "#ff7f0e", "SVD conjunta": "#2ca02c"}
dashes_cl = {"Sem controle": "solid", "FIR": "solid", "FIR-SVD": "dash", "SVD conjunta": "dot"}

# Error power over time:
fig = go.Figure()
step = 8 # Decimation of the plotted curve
for name, e in results.items():
    fig.add_scatter(x=t_cl[::step], y=moving_power_db(e)[::step], name=name, mode="lines",
                    line=dict(color=colors_cl[name], dash=dashes_cl[name], width=2))
fig.add_vline(x=cl.tctrl, line_dash="dash", line_color="gray")
fig.update_layout(title="Error sensor power (0.5 s moving average)",
                  xaxis_title="Tempo (s)", yaxis_title="Potência do erro (dB)",
                  width=800, height=450, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_error_power.pdf")

# Error spectrum in the final window:
fig = go.Figure()
win = np.hanning(nfin)
fgrid = np.fft.rfftfreq(nfin, 1 / cl.fs)
for name, e in results.items():
    spec = np.abs(np.fft.rfft(e[-nfin:] * win)) / np.sum(win) * 2
    fig.add_scatter(x=fgrid, y=20 * np.log10(spec + 1e-30), name=name, mode="lines",
                    line=dict(color=colors_cl[name], dash=dashes_cl[name], width=1.5))
for f in cl.tonefreqs:
    fig.add_vline(x=f, line_dash="dot", line_color="gray")
fig.update_layout(title=f"Error spectrum (last {cl.tfinal:.0f} s)",
                  xaxis_title="Frequência (Hz)", yaxis_title="Amplitude (dB)",
                  width=800, height=450, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_error_spectrum.pdf")

# Difference between the compressed and the FIR controllers:
fig = go.Figure()
sl = slice(kctrl + int(0.5 * cl.fs), None, step) # After the control start
for name in ("FIR-SVD", "SVD conjunta"):
    fig.add_scatter(x=t_cl[sl], y=moving_power_db(results[name] - results["FIR"])[sl],
                    name=f"{name} - FIR", mode="lines",
                    line=dict(color=colors_cl[name], dash=dashes_cl[name], width=2))
fig.add_scatter(x=t_cl[sl], y=moving_power_db(results["FIR"])[sl], name="FIR", mode="lines",
                line=dict(color=colors_cl["FIR"], width=2))
fig.update_layout(title="Error difference with respect to the FIR models",
                  xaxis_title="Tempo (s)", yaxis_title="Potência (dB)",
                  width=800, height=450, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_difference.pdf")


# %% ===========================================================================
# CONVERGENCE TIME (ENERGY CRITERION): FIR vs. FIR-SVD vs. JOINT SVD
# ==============================================================================
# Same idea as ActiveControl_convergence_time.py: the controller has converged
# when the error energy stays below a fraction of the uncontrolled energy.
# Differences with respect to that script:
#   - the energy is a trailing moving average of e^2 (cl.conv_twin), not the
#     instantaneous e^2, so that the criterion does not depend on the phase of
#     the tones or on single noise samples;
#   - the reference energy is the mean uncontrolled energy just before the
#     control starts (cl.conv_refwin), measured in the same run;
#   - the controller length is fixed (cl.ctrlmem); only the path models change;
#   - the thresholds are fractions of the ENERGY: 5 %, 2 % and 1 % correspond
#     to 13.0, 17.0 and 20.0 dB of attenuation.
# Convergence time = last instant (after the control start) in which the energy
# is above the threshold, minus the control start. If the energy is still above
# the threshold in the last cl.conv_tail seconds, the run did not converge.
# Requires the cells of the closed loop section above (models, run_closed_loop).

cl.conv_twin = 0.5                    # Moving average window of the energy (s)
cl.conv_refwin = 3.0                  # Uncontrolled reference window before tctrl (s)
cl.conv_thresholds = [0.05, 0.02, 0.01] # Fractions of the reference energy
cl.conv_tail = 5.0                    # Final window to decide if it converged (s)
cl.conv_mus = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.014, 0.016]

def energy_curve(e, twin=cl.conv_twin):
    """Trailing moving average of e**2 (linear scale)."""
    n = int(twin * cl.fs)
    c = np.cumsum(np.concatenate([np.zeros(n), e**2]))
    return (c[n:] - c[:-n]) / n

def convergence_time(e, threshold):
    """Energy criterion. Returns (time to converge in s or nan, overshoot)."""
    if not np.all(np.isfinite(e)):
        return np.nan, np.inf
    en = energy_curve(e)
    kctrl = int(cl.tctrl * cl.fs)
    eref = np.mean(en[kctrl - int(cl.conv_refwin * cl.fs):kctrl])
    after = en[kctrl:]
    overshoot = after.max() / eref # > 1: the energy grew after the control start
    above = np.flatnonzero(after >= threshold * eref)
    if above.size == 0:
        return 0.0, overshoot
    if above[-1] >= len(after) - int(cl.conv_tail * cl.fs):
        return np.nan, overshoot # Still above the threshold at the end
    return (above[-1] + 1) / cl.fs, overshoot

mu_saved = cl.mu_ctrl
conv_rows = []
conv_runs = {} # (model, mu) -> error signal
tic = time.time()
for mu in cl.conv_mus:
    cl.mu_ctrl = mu
    for name, model in models.items():
        with np.errstate(all="ignore"):
            _, e = run_closed_loop(model)
        conv_runs[(name, mu)] = e
        for thr in cl.conv_thresholds:
            tconv, ovs = convergence_time(e, thr)
            conv_rows.append(dict(model=name, mu=mu, threshold=thr, tconv=tconv, overshoot=ovs))
    print(f"mu = {mu:.3f} done ({time.time() - tic:.0f} s)")
cl.mu_ctrl = mu_saved

import pandas as pd
conv_df = pd.DataFrame(conv_rows)
conv_table = conv_df.pivot_table(index="mu", columns=["threshold", "model"], values="tconv",
                                 dropna=False)
conv_table = conv_table.reindex(columns=[(t, m) for t in cl.conv_thresholds for m in models])
print("\nConvergence time (s) after the control start (nan = did not converge):")
with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 1):
    print(conv_table)
ovs_table = conv_df[conv_df.threshold == cl.conv_thresholds[0]].pivot(index="mu", columns="model",
                                                                      values="overshoot")[list(models)]
print("\nOvershoot (max energy after the control start / uncontrolled energy):")
with pd.option_context("display.precision", 2):
    print(ovs_table)
conv_df.to_csv("figs/Closed_loop_convergence.csv", index=False)


# %% Convergence time vs. step size, one panel per threshold:

from plotly.subplots import make_subplots
fig = make_subplots(rows=1, cols=len(cl.conv_thresholds), shared_yaxes=True,
                    subplot_titles=[f"{100*t:.0f} % da energia ({-10*np.log10(t):.0f} dB)"
                                    for t in cl.conv_thresholds])
for j, thr in enumerate(cl.conv_thresholds):
    for name in models:
        sub = conv_df[(conv_df.model == name) & (conv_df.threshold == thr)]
        fig.add_scatter(x=sub.mu, y=sub.tconv, name=name, legendgroup=name, showlegend=(j == 0),
                        mode="lines+markers", line=dict(color=colors_cl[name], dash=dashes_cl[name], width=2),
                        row=1, col=j + 1)
    fig.update_xaxes(title_text="Passo μ", row=1, col=j + 1)
fig.update_yaxes(title_text="Tempo de convergência (s)", row=1, col=1)
fig.update_layout(title="Convergence time (energy criterion)", width=1000, height=420,
                  template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_convergence_time.pdf")


# %% Energy curves for one step size, with the thresholds:

mu_plot = 0.010
fig = go.Figure()
kctrl = int(cl.tctrl * cl.fs)
eref = np.mean(energy_curve(results["Sem controle"])[kctrl - int(cl.conv_refwin * cl.fs):kctrl])
for name in models:
    en = energy_curve(conv_runs[(name, mu_plot)])
    fig.add_scatter(x=t_cl[::step], y=10 * np.log10(en[::step] / eref + 1e-30), name=name, mode="lines",
                    line=dict(color=colors_cl[name], dash=dashes_cl[name], width=2))
for thr in cl.conv_thresholds:
    fig.add_hline(y=10 * np.log10(thr), line_dash="dot", line_color="gray",
                  annotation_text=f"{100*thr:.0f} %", annotation_position="top right")
fig.add_vline(x=cl.tctrl, line_dash="dash", line_color="gray")
fig.update_layout(title=f"Error energy relative to the uncontrolled energy (μ = {mu_plot})",
                  xaxis_title="Tempo (s)", yaxis_title="Energia relativa (dB)",
                  width=800, height=450, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_energy_curves.pdf")


# %% ===========================================================================
# TRUNCATED FIR WITH THE SAME NUMBER OF COEFFICIENTS AS THE COMPRESSED FILTERS
# ==============================================================================
# Baseline: does the accuracy of the compressed filters come from the
# FIR-SVD structure or only from the number of coefficients? Each path model is
# the identified FIR truncated to its first n coefficients, with n equal to the
# coefficients per path of the FIR-SVD (B(R+C)+d) and of the joint SVD
# ((B(R+C)+2B^2+2d)/2), as in tab:real-baseline of the dissertation.
# Requires the closed loop and convergence time sections above.

cl.ntrunc = {
    f"FIR truncado ({cl.ncoef['FIR-SVD'] // 2})": cl.ncoef["FIR-SVD"] // 2,
    f"FIR truncado ({cl.ncoef['SVD conjunta'] // 2})": cl.ncoef["SVD conjunta"] // 2,
}
models_tr = {name: (FIR(hs_id[:n].copy()), FIR(hf_id[:n].copy())) for name, n in cl.ntrunc.items()}
for name, n in cl.ntrunc.items():
    cl.ncoef[name] = 2 * n

trunc_colors = ["#d62728", "#9467bd"]
for name, c in zip(cl.ntrunc, trunc_colors):
    colors_cl[name] = c
    dashes_cl[name] = "dashdot"

def pad(h):
    return np.concatenate([h, np.zeros(cl.nfir - len(h))])

print("Truncated FIR models:")
for name, n in cl.ntrunc.items():
    print(f"  {name:20s}: SER vs. identified FIR {ser_db(hs_id, pad(hs_id[:n])):5.1f} / "
          f"{ser_db(hf_id, pad(hf_id[:n])):5.1f} dB | vs. true path "
          f"{ser_db(hs_true, pad(hs_id[:n])):5.1f} / {ser_db(hf_true, pad(hf_id[:n])):5.1f} dB")

# Closed loop with the default step (cl.mu_ctrl):
for name, model in models_tr.items():
    with np.errstate(all="ignore"):
        _, results[name] = run_closed_loop(model)
    print(f"{name} done")

all_models = list(models) + list(models_tr)

def closed_loop_summary(e):
    """Attenuation (total and per tone) in the final window and time to reach
    cl.att_conv dB, as in the summary of the closed loop section."""
    if not np.all(np.isfinite(e)) or np.mean(e[-nfin:]**2) > 1e6 * ref_power:
        return np.nan, np.full(len(cl.tonefreqs), np.nan), np.nan
    att = 10 * np.log10(ref_power / np.mean(e[-nfin:]**2))
    att_t = 20 * np.log10(ref_tones / tone_amplitudes(e[-nfin:], cl.tonefreqs))
    pdb = moving_power_db(e)
    above = np.flatnonzero(pdb[kctrl:] > 10 * np.log10(ref_power) - cl.att_conv)
    tconv = (above[-1] + 1) / cl.fs if above.size else 0.0
    return att, att_t, tconv

print(f"\nClosed loop, mu = {cl.mu_ctrl} (nan = diverged):")
print(f"{'Model':20s} {'Coefs':>6s} {'Atten.':>8s}  " +
      "  ".join(f"{f:6.1f} Hz" for f in cl.tonefreqs) + f"  {'t_20dB':>7s}")
for name in all_models:
    att, att_t, tconv = closed_loop_summary(results[name])
    print(f"{name:20s} {cl.ncoef[name]:6d} {att:6.1f} dB  " + "  ".join(f"{a:6.1f} dB" for a in att_t) +
          f"  {tconv:6.1f} s")


# %% Convergence time of the truncated FIR models (same sweep and criterion):

mu_saved = cl.mu_ctrl
tic = time.time()
for mu in cl.conv_mus:
    cl.mu_ctrl = mu
    for name, model in models_tr.items():
        with np.errstate(all="ignore"):
            _, e = run_closed_loop(model)
        conv_runs[(name, mu)] = e
        for thr in cl.conv_thresholds:
            with np.errstate(all="ignore"):
                tconv, ovs = convergence_time(e, thr)
            conv_rows.append(dict(model=name, mu=mu, threshold=thr, tconv=tconv, overshoot=ovs))
    print(f"mu = {mu:.3f} done ({time.time() - tic:.0f} s)")
cl.mu_ctrl = mu_saved

conv_df = pd.DataFrame(conv_rows).drop_duplicates(subset=["model", "mu", "threshold"], keep="last")
conv_table = conv_df.pivot_table(index="mu", columns=["threshold", "model"], values="tconv", dropna=False)
conv_table = conv_table.reindex(columns=[(t, m) for t in cl.conv_thresholds for m in all_models])
print("\nConvergence time (s) after the control start (nan = did not converge):")
for thr in cl.conv_thresholds:
    print(f"\nThreshold {100*thr:.0f} % of the energy ({-10*np.log10(thr):.0f} dB):")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 1):
        print(conv_table[thr])
ovs_table = conv_df[conv_df.threshold == cl.conv_thresholds[0]].pivot(index="mu", columns="model",
                                                                      values="overshoot")[all_models]
print("\nOvershoot (max energy after the control start / uncontrolled energy):")
with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 2):
    print(ovs_table)
conv_df.to_csv("figs/Closed_loop_convergence.csv", index=False)


# %% Figures with the five models:

# Error power over time (default step):
fig = go.Figure()
for name in ["Sem controle"] + all_models:
    e = results[name]
    if not np.all(np.isfinite(e)):
        continue
    fig.add_scatter(x=t_cl[::step], y=moving_power_db(e)[::step], name=name, mode="lines",
                    line=dict(color=colors_cl[name], dash=dashes_cl[name], width=2))
fig.add_vline(x=cl.tctrl, line_dash="dash", line_color="gray")
fig.update_layout(title=f"Error sensor power, mu = {cl.mu_ctrl} (0.5 s moving average)",
                  xaxis_title="Tempo (s)", yaxis_title="Potência do erro (dB)",
                  width=800, height=450, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_error_power_truncated.pdf")

# Convergence time vs. step size, one panel per threshold:
fig = make_subplots(rows=1, cols=len(cl.conv_thresholds), shared_yaxes=True,
                    subplot_titles=[f"{100*t:.0f} % da energia ({-10*np.log10(t):.0f} dB)"
                                    for t in cl.conv_thresholds])
for j, thr in enumerate(cl.conv_thresholds):
    for name in all_models:
        sub = conv_df[(conv_df.model == name) & (conv_df.threshold == thr)].sort_values("mu")
        fig.add_scatter(x=sub.mu, y=sub.tconv, name=name, legendgroup=name, showlegend=(j == 0),
                        mode="lines+markers", line=dict(color=colors_cl[name], dash=dashes_cl[name], width=2),
                        row=1, col=j + 1)
    fig.update_xaxes(title_text="Passo μ", row=1, col=j + 1)
fig.update_yaxes(title_text="Tempo de convergência (s)", row=1, col=1)
fig.update_layout(title="Convergence time (energy criterion), compressed vs. truncated FIR",
                  width=1050, height=420, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_convergence_time_truncated.pdf")


# %% ===========================================================================
# BROADBAND DISTURBANCE: FIR vs. FIR-SVD vs. JOINT SVD vs. TRUNCATED FIR
# ==============================================================================
# The tonal test above does not separate the models. Here the perturbation is
# band-limited white noise covering the three modes (cl.bb_band), with the same
# realization in every run. Two reference configurations are compared:
#   - "Acelerômetro": reference accelerometer minus the feedback path model
#     (the configuration of the dissertation, as in run_closed_loop);
#   - "Ideal": the disturbance signal itself is the reference (the feedback
#     path model is not used), so that the result depends only on the
#     secondary path model and on the plant.
# Metrics in the final window (cl.tfinal): total attenuation and attenuation in
# a band of +-5 % around each mode (Welch PSDs). A truncation sweep shows how
# much model error the FxNLMS controller tolerates.
# Requires the closed loop, convergence time and truncated FIR sections above.

from scipy.signal import butter, sosfilt, welch

cl.bb_band = (5.0, 300.0)   # Band of the disturbance (Hz)
cl.bb_seed = 7              # Seed of the disturbance
cl.bb_mu = 0.01             # FxNLMS step
cl.bb_bandwidth = 0.05      # Half width of the band around each mode (fraction of f_n)
cl.bb_ntrunc = [200, 100, 50, 20, 8] # Truncation sweep (coefficients per path)

nsim_bb = int(cl.tsim * cl.fs)
sos_bb = butter(4, cl.bb_band, btype="band", fs=cl.fs, output="sos")
dist_bb = sosfilt(sos_bb, np.random.default_rng(cl.bb_seed).standard_normal(nsim_bb))
dist_bb /= dist_bb.std()

def run_closed_loop_bb(model, ideal_ref=False, control=True, mu=None):
    """Same loop as run_closed_loop, with the broadband disturbance and,
    optionally, the disturbance signal as the reference."""
    beam_cl.reset()
    beam_cl.noisestd = cl.noisestd
    np.random.seed(cl.seed)
    if control:
        secmodel, fbkmodel = model
        controller = FIRFxNLMS(mem=cl.ctrlmem, memsec=cl.nfir)
        secmodel.reset()
        fbkmodel.reset()
        controller.setSecondary(secmodel)
        controller.setAlgorithm('NLMS')
        controller.mu = cl.bb_mu if mu is None else mu
        controller.fi = cl.fi_ctrl
        controller.reset()
    err = np.zeros(nsim_bb)
    kc = int(cl.tctrl * cl.fs)
    for k in range(nsim_bb):
        u = -controller.y if control else 0.0
        beam_cl.setforce(cl.perturbpos, dist_bb[k])
        beam_cl.setforce(cl.controlpos, u)
        beam_cl.update()
        err[k] = beam_cl.getaccelms2(cl.errorpos)
        ref = beam_cl.getaccelms2(cl.referencepos)
        if control:
            if k >= kc:
                controller.update(err[k])
            controller.evalout(dist_bb[k] if ideal_ref else ref - fbkmodel.filterstep(u))
    return err

e0_bb = run_closed_loop_bb(None, control=False)
p0_bb = np.mean(e0_bb[-nfin:]**2)
f_w, P0_w = welch(e0_bb[-nfin:], fs=cl.fs, nperseg=4096)
print(f"Sensor noise floor: {10*np.log10(p0_bb/cl.noisestd**2):.1f} dB below the uncontrolled error power")

def bb_metrics(e):
    """Total attenuation and attenuation around each mode (dB); nan if it diverged."""
    if not np.all(np.isfinite(e)) or np.mean(e[-nfin:]**2) > 1e3 * p0_bb:
        return np.nan, np.full(cl.nmodes, np.nan), None
    att = 10 * np.log10(p0_bb / np.mean(e[-nfin:]**2))
    _, P = welch(e[-nfin:], fs=cl.fs, nperseg=4096)
    att_m = []
    for fn in cl.freqs:
        band = (f_w > fn * (1 - cl.bb_bandwidth)) & (f_w < fn * (1 + cl.bb_bandwidth))
        att_m.append(10 * np.log10(P0_w[band].sum() / P[band].sum()))
    return att, np.array(att_m), P

bb_models = {**models, **models_tr}
bb_refs = {"Acelerômetro": False, "Ideal": True}
bb_results = {} # (reference, model) -> (attenuation, per mode, PSD, error)
tic = time.time()
for refname, ideal in bb_refs.items():
    for name, model in bb_models.items():
        with np.errstate(all="ignore"):
            e = run_closed_loop_bb(model, ideal_ref=ideal)
        bb_results[(refname, name)] = (*bb_metrics(e), e)
    print(f"{refname} done ({time.time() - tic:.0f} s)")

hdr = "  ".join(f"{f:6.1f} Hz" for f in cl.freqs)
for refname in bb_refs:
    print(f"\nBroadband disturbance, reference: {refname} (mu = {cl.bb_mu})")
    print(f"{'Model':20s} {'Coefs':>6s} {'Total':>8s}  {hdr}  {'e - e_FIR':>9s}")
    efir = bb_results[(refname, "FIR")][3]
    for name in bb_models:
        att, att_m, _, e = bb_results[(refname, name)]
        diff = 10 * np.log10(np.mean((e - efir)[kctrl:]**2) / np.mean(efir[kctrl:]**2)) \
            if name != "FIR" and np.isfinite(att) else np.nan
        print(f"{name:20s} {cl.ncoef[name]:6d} {att:6.1f} dB  " +
              "  ".join(f"{a:6.1f} dB" for a in att_m) + f"  {diff:7.1f} dB")


# %% Tolerance of the controller to model error (truncation sweep):

bb_sweep = []
for n in cl.bb_ntrunc:
    model = (FIR(hs_id[:n].copy()), FIR(hf_id[:n].copy()))
    row = dict(n=n, ser_s=ser_db(hs_true, pad(hs_id[:n])), ser_f=ser_db(hf_true, pad(hf_id[:n])))
    for refname, ideal in bb_refs.items():
        with np.errstate(all="ignore"):
            e = run_closed_loop_bb(model, ideal_ref=ideal)
        att, att_m, _ = bb_metrics(e)
        row[f"{refname} total"] = att
        for fn, a in zip(cl.freqs, att_m):
            row[f"{refname} {fn:.0f} Hz"] = a
    bb_sweep.append(row)
# Adds the models of the comparison above, for reference:
def model_impulse(m):
    return m.impulse(cl.nfir) if hasattr(m, "impulse") else pad(m.w)

for name in bb_models:
    label = name if "(" in name else f"{name} ({cl.ncoef[name] // 2})"
    secm, fbkm = bb_models[name]
    row = dict(n=label, ser_s=ser_db(hs_true, model_impulse(secm)),
               ser_f=ser_db(hf_true, model_impulse(fbkm)))
    for refname in bb_refs:
        att, att_m, _, _ = bb_results[(refname, name)]
        row[f"{refname} total"] = att
        for fn, a in zip(cl.freqs, att_m):
            row[f"{refname} {fn:.0f} Hz"] = a
    bb_sweep.append(row)
bb_sweep_df = pd.DataFrame(bb_sweep)
print("\nTruncation sweep (SER of the truncated models vs. the true paths, attenuation in dB):")
with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 1):
    print(bb_sweep_df)
bb_sweep_df.to_csv("figs/Closed_loop_broadband.csv", index=False)


# %% Figures:

# Attenuation spectrum (uncontrolled PSD / controlled PSD), one panel per reference:
fig = make_subplots(rows=1, cols=len(bb_refs), shared_yaxes=True,
                    subplot_titles=[f"Referência: {r}" for r in bb_refs])
for j, refname in enumerate(bb_refs):
    for name in bb_models:
        att, _, P, _ = bb_results[(refname, name)]
        if P is None:
            continue
        fig.add_scatter(x=f_w, y=10 * np.log10(P0_w / P), name=name, legendgroup=name, showlegend=(j == 0),
                        mode="lines", line=dict(color=colors_cl[name], dash=dashes_cl[name], width=1.5),
                        row=1, col=j + 1)
    for fn in cl.freqs:
        fig.add_vline(x=fn, line_dash="dot", line_color="gray", row=1, col=j + 1)
    fig.update_xaxes(title_text="Frequência (Hz)", range=[0, cl.bb_band[1] + 20], row=1, col=j + 1)
fig.update_yaxes(title_text="Atenuação (dB)", row=1, col=1)
fig.update_layout(title=f"Attenuation spectrum, broadband disturbance (last {cl.tfinal:.0f} s)",
                  width=1050, height=430, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_broadband_attenuation.pdf")

# Attenuation around each mode vs. truncation length (ideal reference), with
# the compressed models as horizontal lines:
fig = go.Figure()
sweep_num = bb_sweep_df[bb_sweep_df.n.apply(lambda v: isinstance(v, (int, np.integer)))]
mode_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
for fn, c in zip(cl.freqs, mode_colors):
    fig.add_scatter(x=sweep_num.n, y=sweep_num[f"Ideal {fn:.0f} Hz"], name=f"FIR truncado, {fn:.1f} Hz",
                    mode="lines+markers", line=dict(color=c, width=2))
    a_svd = bb_results[("Ideal", "SVD conjunta")][1][list(cl.freqs).index(fn)]
    fig.add_hline(y=a_svd, line_dash="dot", line_color=c,
                  annotation_text=f"SVD conjunta, {fn:.1f} Hz", annotation_position="top left")
fig.update_xaxes(type="log", title_text="Coeficientes por caminho")
fig.update_layout(title="Attenuation around each mode vs. truncation length (ideal reference)",
                  yaxis_title="Atenuação (dB)", width=800, height=450, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_broadband_truncation.pdf")


# %% ===========================================================================
# LOW DAMPING (CLOSER TO THE REAL BEAM): TONE SWEEP AROUND MODE 1 AND BROADBAND
# ==============================================================================
# The FIR-SVD needs about 4M sqrt(N) coefficients (eq:recursos-svd-n), so the
# fraction of the response that a truncated FIR with the same budget keeps,
# ~4M/sqrt(N), shrinks as the filter gets longer. With zeta = 0.01 (above),
# N = 2752 and the truncated models kept 13-17 dB of SER, and the controller
# tolerated that. Here the same beam has zeta = lo.zeta for all modes (the real
# beam has 0.0009-0.003), so N is ~10x longer and truncation is much harsher.
#   1) Same identification, models and budgets as above, with the new N.
#   2) Tone sweep around mode 1: one tone at f1 + k zeta f1 (k = offsets, in
#      units of half the half-power bandwidth), where a truncated model has its
#      largest errors. Phase and magnitude error of each secondary path model
#      at the tone, attenuation and convergence, for each (mu, tsim) in
#      lo.cases. The step mu = 0.01 used above diverges here for all models: a
#      mode with zeta = 0.001 takes ~11 s to settle, and the step must be much
#      smaller. lo.cases has one stable step (1e-4, slow, needs a long run) and
#      one close to the stability limit (0.002).
#   3) Broadband disturbance (as above) with the sensor and the ideal
#      reference, with the stable step.
# Requires the previous closed loop sections (helpers, classes, colors).
# Runtime: ~2 min identification + ~25 s per 300 s closed loop run (~35 min).

lo = SimpleNamespace(
    zeta = 0.001,          # Damping factor of all modes
    tid = 450.0,           # Identification time (s); N is ~10x longer than above
    tctrl = 2.0,           # Control start (s)
    tfinal = 20.0,         # Final window for the attenuation (s)
    cases = [(1e-4, 300.0), (0.002, 60.0)], # (FxNLMS step, simulation time in s)
    mu_bb = 1e-4,          # Step for the broadband disturbance
    tsim_bb = 300.0,       # Simulation time for the broadband disturbance (s)
    offsets = [-8, -4, -2, -1, 0, 1, 2, 4, 8], # Tone offsets (x zeta f1)
    att_conv = 13.0,       # Convergence: attenuation (dB) w.r.t. the uncontrolled run
    att_div = -60.0,       # Attenuation below this (dB) is reported as divergence
)

beam_lo = CantileverBeam(npoints=100, width=0.05, thickness=0.006, length=0.58,
                         Tsampling=1.0/cl.fs, nmodes=cl.nmodes, damp=[lo.zeta] * cl.nmodes)
lo.freqs = beam_lo.freqsHz.copy()
lo.nsettle = int(np.ceil(cl.fs * np.log(20) / (lo.zeta * 2 * np.pi * lo.freqs.min())))
lo.L, lo.K = choose_LK(lo.nsettle - cl.headlen)
lo.nfir = cl.headlen + lo.L * lo.K
print(f"zeta = {lo.zeta}: N = {lo.nfir} = {cl.headlen} + {lo.L} x {lo.K}")

def responses_lo(nsamples):
    beam_lo.reset()
    beam_lo.noisestd = 0.0
    hs, hf = np.zeros(nsamples), np.zeros(nsamples)
    for n in range(nsamples):
        beam_lo.setforce(cl.controlpos, 1.0 if n == 0 else 0.0)
        beam_lo.update()
        hs[n] = beam_lo.getaccelms2(cl.errorpos)
        hf[n] = beam_lo.getaccelms2(cl.referencepos)
    return hs, hf

lo.hs_true, lo.hf_true = responses_lo(lo.nfir)

# Identification (same procedure as above: white excitation, 20 dB SNR, NLMS):
rng_lo = np.random.default_rng(cl.seed)
nid = int(lo.tid * cl.fs)
xid_lo = rng_lo.standard_normal(nid)
beam_lo.reset()
ys_lo, yf_lo = np.zeros(nid), np.zeros(nid)
for k in range(nid):
    beam_lo.setforce(cl.controlpos, xid_lo[k])
    beam_lo.update()
    ys_lo[k] = beam_lo.getaccelms2(cl.errorpos)
    yf_lo[k] = beam_lo.getaccelms2(cl.referencepos)
lo.noisestd = np.std(ys_lo) * 10 ** (-cl.snr_db / 20)
tic = time.time()
lo.hs_id = nlms_identify(xid_lo, ys_lo + lo.noisestd * rng_lo.standard_normal(nid),
                         lo.nfir, cl.mu_id, cl.gamma_id, int(cl.tavg_id * cl.fs))
lo.hf_id = nlms_identify(xid_lo, yf_lo + lo.noisestd * rng_lo.standard_normal(nid),
                         lo.nfir, cl.mu_id, cl.gamma_id, int(cl.tavg_id * cl.fs))
print(f"Identification done ({time.time() - tic:.0f} s)")

# Models (FIR, FIR-SVD, joint SVD, truncated FIR with the same budgets):
d_, r = cl.headlen, cl.rank
Xs_lo = lo.hs_id[d_:].reshape(lo.K, lo.L).T
Xf_lo = lo.hf_id[d_:].reshape(lo.K, lo.L).T

def ind_factors(X):
    U_, s_, Vt_ = np.linalg.svd(X, full_matrices=False)
    return dict(U=U_[:, :r] * s_[:r], V=Vt_[:r].T, core=None)

Uj_lo = np.linalg.svd(np.hstack([Xs_lo / np.linalg.norm(Xs_lo), Xf_lo / np.linalg.norm(Xf_lo)]),
                      full_matrices=False)[0][:, :r]
Vj_lo = np.linalg.svd(np.hstack([Xs_lo.T / np.linalg.norm(Xs_lo), Xf_lo.T / np.linalg.norm(Xf_lo)]),
                      full_matrices=False)[0][:, :r]
lo.ncoef = {"FIR": 2 * lo.nfir,
            "FIR-SVD": 2 * (r * (lo.L + lo.K) + d_),
            "SVD conjunta": r * (lo.L + lo.K) + 2 * r**2 + 2 * d_}
n_ind, n_joint = lo.ncoef["FIR-SVD"] // 2, lo.ncoef["SVD conjunta"] // 2
lo.trunc_names = {f"FIR truncado ({n_ind})": n_ind, f"FIR truncado ({n_joint})": n_joint}
for name, n in lo.trunc_names.items():
    lo.ncoef[name] = 2 * n

def make_models_lo():
    """New filter objects (each run resets them)."""
    m = {"FIR": (FIR(lo.hs_id.copy()), FIR(lo.hf_id.copy())),
         "FIR-SVD": (HeadTailSVDFilter(lo.hs_id[:d_], **ind_factors(Xs_lo)),
                     HeadTailSVDFilter(lo.hf_id[:d_], **ind_factors(Xf_lo))),
         "SVD conjunta": (HeadTailSVDFilter(lo.hs_id[:d_], Uj_lo, Vj_lo, Uj_lo.T @ Xs_lo @ Vj_lo),
                          HeadTailSVDFilter(lo.hf_id[:d_], Uj_lo, Vj_lo, Uj_lo.T @ Xf_lo @ Vj_lo))}
    for name, n in lo.trunc_names.items():
        m[name] = (FIR(lo.hs_id[:n].copy()), FIR(lo.hf_id[:n].copy()))
    return m

models_lo = make_models_lo()
lo_names = list(models_lo)
for name, c in zip(lo.trunc_names, trunc_colors):
    colors_cl[name], dashes_cl[name] = c, "dashdot"

def impulse_lo(f):
    return f.impulse(lo.nfir) if hasattr(f, "impulse") else np.concatenate([f.w, np.zeros(lo.nfir - f.N)])

lo.imp = {name: (impulse_lo(s), impulse_lo(f)) for name, (s, f) in models_lo.items()}
print("\nModels (SER vs. true path, secondary / feedback):")
for name in lo_names:
    hs_m, hf_m = lo.imp[name]
    print(f"  {name:22s} {lo.ncoef[name]:6d} coefs: {ser_db(lo.hs_true, hs_m):5.1f} / {ser_db(lo.hf_true, hf_m):5.1f} dB")


# %% Closed loop with the low damping beam (generic disturbance and reference):

def run_closed_loop_lo(model, dist, ideal_ref=False, control=True, mu=1e-4):
    beam_lo.reset()
    beam_lo.noisestd = lo.noisestd
    np.random.seed(cl.seed)
    if control:
        secmodel, fbkmodel = model
        controller = FIRFxNLMS(mem=cl.ctrlmem, memsec=lo.nfir)
        secmodel.reset()
        fbkmodel.reset()
        controller.setSecondary(secmodel)
        controller.setAlgorithm('NLMS')
        controller.mu = mu
        controller.fi = cl.fi_ctrl
        controller.reset()
    err = np.zeros(len(dist))
    kc = int(lo.tctrl * cl.fs)
    for k in range(len(dist)):
        u = -controller.y if control else 0.0
        beam_lo.setforce(cl.perturbpos, dist[k])
        beam_lo.setforce(cl.controlpos, u)
        beam_lo.update()
        err[k] = beam_lo.getaccelms2(cl.errorpos)
        ref = beam_lo.getaccelms2(cl.referencepos)
        if control:
            if k >= kc:
                controller.update(err[k])
            controller.evalout(dist[k] if ideal_ref else ref - fbkmodel.filterstep(u))
    return err

nfin_lo = int(lo.tfinal * cl.fs)
kc_lo = int(lo.tctrl * cl.fs)

def attenuation_lo(e, e0):
    """Final attenuation (dB), nan if diverged, and convergence time: last
    instant in which the moving energy ratio e0/e is below lo.att_conv dB (the
    uncontrolled response is still building up, so the reference is the
    uncontrolled run at the same instant). nan time = not converged."""
    if not np.all(np.isfinite(e)):
        return np.nan, np.nan
    att = 10 * np.log10(np.mean(e0[-nfin_lo:]**2) / np.mean(e[-nfin_lo:]**2))
    if att < lo.att_div:
        return np.nan, np.nan
    ratio = 10 * np.log10(energy_curve(e0) / (energy_curve(e) + 1e-30))
    below = np.flatnonzero(ratio[kc_lo:] < lo.att_conv)
    if below.size and below[-1] >= len(ratio) - kc_lo - int(5 * cl.fs):
        return att, np.nan # Not converged at the end
    return att, ((below[-1] + 1) / cl.fs if below.size else 0.0)


# %% Tone sweep around mode 1:

H_at = lambda h, fr: np.sum(h * np.exp(-2j * np.pi * fr * np.arange(len(h)) / cl.fs))
f1 = lo.freqs.min()
sweep_rows = []
tic = time.time()
for mu, tsim in lo.cases:
    t_lo = np.arange(int(tsim * cl.fs)) / cl.fs
    for off in lo.offsets:
        ftone = f1 * (1 + off * lo.zeta)
        dist = np.sin(2 * np.pi * ftone * t_lo)
        e0 = run_closed_loop_lo(None, dist, control=False)
        Hs_true = H_at(lo.hs_true, ftone)
        for name in lo_names:
            with np.errstate(all="ignore"):
                e = run_closed_loop_lo(make_models_lo()[name], dist, mu=mu)
            att, tconv = attenuation_lo(e, e0)
            Hs_m = H_at(lo.imp[name][0], ftone)
            sweep_rows.append(dict(mu=mu, offset=off, freq=ftone, model=name, att=att, tconv=tconv,
                                   phase_err=np.angle(Hs_m / Hs_true, deg=True),
                                   mag_err_db=20 * np.log10(np.abs(Hs_m / Hs_true))))
        print(f"mu = {mu:g}, offset {off:+3d} ({ftone:.3f} Hz) done ({time.time() - tic:.0f} s)")
lo.sweep = pd.DataFrame(sweep_rows)
lo.sweep.to_csv("figs/Closed_loop_lowdamping_sweep.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 1):
    first = lo.sweep[lo.sweep.mu == lo.cases[0][0]]
    for col, label in [("phase_err", "Phase error of the secondary path model (deg)"),
                       ("mag_err_db", "Magnitude error of the secondary path model (dB)")]:
        print(f"\n{label}, tone at f1 + k zeta f1:")
        print(first.pivot(index="offset", columns="model", values=col)[lo_names])
    for mu, _ in lo.cases:
        sub = lo.sweep[lo.sweep.mu == mu]
        for col, label in [("att", "Attenuation (dB, nan = diverged)"),
                           ("tconv", f"Time to {lo.att_conv:.0f} dB (s, nan = not reached)")]:
            print(f"\n{label}, mu = {mu:g}, tone at f1 + k zeta f1:")
            print(sub.pivot(index="offset", columns="model", values=col)[lo_names])


# %% Broadband disturbance with the low damping beam:

dist_bb_lo = sosfilt(sos_bb, np.random.default_rng(cl.bb_seed).standard_normal(int(lo.tsim_bb * cl.fs)))
dist_bb_lo /= dist_bb_lo.std()
e0_bb_lo = run_closed_loop_lo(None, dist_bb_lo, control=False)
f_w_lo, P0_lo = welch(e0_bb_lo[-nfin_lo:], fs=cl.fs, nperseg=8192)
bb_lo_rows = []
lo.bb_psd = {}
for refname, ideal in bb_refs.items():
    for name in lo_names:
        model = make_models_lo()[name]
        with np.errstate(all="ignore"):
            e = run_closed_loop_lo(model, dist_bb_lo, ideal_ref=ideal, mu=lo.mu_bb)
        att, _ = attenuation_lo(e, e0_bb_lo)
        row = dict(reference=refname, model=name, total=att)
        if np.isfinite(att):
            _, P = welch(e[-nfin_lo:], fs=cl.fs, nperseg=8192)
            lo.bb_psd[(refname, name)] = P
            for fn in lo.freqs:
                band = (f_w_lo > fn * (1 - cl.bb_bandwidth)) & (f_w_lo < fn * (1 + cl.bb_bandwidth))
                row[f"{fn:.0f} Hz"] = 10 * np.log10(P0_lo[band].sum() / P[band].sum())
        bb_lo_rows.append(row)
    print(f"Broadband, {refname} done")
lo.bb = pd.DataFrame(bb_lo_rows)
lo.bb.to_csv("figs/Closed_loop_lowdamping_broadband.csv", index=False)
print(f"\nBroadband disturbance, zeta = {lo.zeta}, mu = {lo.mu_bb:g} (attenuation in dB):")
with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 1):
    print(lo.bb)


# %% Figures:

# Tone sweep: attenuation vs. tone frequency, one panel per step.
fig = make_subplots(rows=1, cols=len(lo.cases), shared_yaxes=True,
                    subplot_titles=[f"μ = {mu:g}" for mu, _ in lo.cases])
for j, (mu, _) in enumerate(lo.cases):
    for name in lo_names:
        sub = lo.sweep[(lo.sweep.model == name) & (lo.sweep.mu == mu)].sort_values("offset")
        fig.add_scatter(x=sub.offset, y=sub.att, name=name, legendgroup=name, showlegend=(j == 0),
                        mode="lines+markers", line=dict(color=colors_cl[name], dash=dashes_cl[name], width=2),
                        row=1, col=j + 1)
    fig.update_xaxes(title_text="Desvio do tom (múltiplos de ζ f₁)", row=1, col=j + 1)
fig.update_yaxes(title_text="Atenuação (dB)", row=1, col=1)
fig.update_layout(title=f"Tone sweep around mode 1 (zeta = {lo.zeta})", width=1000, height=430,
                  template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_lowdamping_sweep.pdf")

# Secondary path model error at the tones (phase and magnitude):
fig = make_subplots(rows=1, cols=2, subplot_titles=["Erro de fase de Ŝ (°)", "Erro de módulo de Ŝ (dB)"])
first = lo.sweep[lo.sweep.mu == lo.cases[0][0]]
for name in lo_names:
    sub = first[first.model == name].sort_values("offset")
    style = dict(color=colors_cl[name], dash=dashes_cl[name], width=2)
    fig.add_scatter(x=sub.offset, y=sub.phase_err, name=name, legendgroup=name, mode="lines+markers",
                    line=style, row=1, col=1)
    fig.add_scatter(x=sub.offset, y=sub.mag_err_db, name=name, legendgroup=name, showlegend=False,
                    mode="lines+markers", line=style, row=1, col=2)
for j in (1, 2):
    fig.update_xaxes(title_text="Desvio do tom (múltiplos de ζ f₁)", row=1, col=j)
fig.update_layout(title=f"Secondary path model error around mode 1 (zeta = {lo.zeta})", width=1000,
                  height=430, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_lowdamping_model_error.pdf")

# Broadband attenuation spectrum, one panel per reference:
fig = make_subplots(rows=1, cols=len(bb_refs), shared_yaxes=True,
                    subplot_titles=[f"Referência: {r_}" for r_ in bb_refs])
for j, refname in enumerate(bb_refs):
    for name in lo_names:
        if (refname, name) not in lo.bb_psd:
            continue
        fig.add_scatter(x=f_w_lo, y=10 * np.log10(P0_lo / lo.bb_psd[(refname, name)]), name=name,
                        legendgroup=name, showlegend=(j == 0), mode="lines",
                        line=dict(color=colors_cl[name], dash=dashes_cl[name], width=1.5), row=1, col=j + 1)
    for fn in lo.freqs:
        fig.add_vline(x=fn, line_dash="dot", line_color="gray", row=1, col=j + 1)
    fig.update_xaxes(title_text="Frequência (Hz)", range=[0, cl.bb_band[1] + 20], row=1, col=j + 1)
fig.update_yaxes(title_text="Atenuação (dB)", row=1, col=1)
fig.update_layout(title=f"Attenuation spectrum, broadband disturbance (zeta = {lo.zeta})",
                  width=1050, height=430, template="plotly_white")
save_fig_cl(fig, "figs/Closed_loop_lowdamping_broadband.pdf")
