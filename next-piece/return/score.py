"""Skim, alternate six seconds following Gemini's critique. Original master is read only."""
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import sosfilt,butter
root=Path(__file__).resolve().parent
original,s=sf.read(root.parent/'gpt/master.wav')
assert s==96000 and len(original)==s*24
t=np.arange(6*s)/s
tau=2*np.pi
cos,sin=np.cos,np.sin
rng=np.random.default_rng(361)
def ease(x):
    v=np.clip(x,0,1)
    return v*v*(3-2*v)
def hz(n):return 440*2**((n-69)/12)
z=np.zeros(t.shape,complex)
def segment(j,d):
    i=slice(round(j*s),round((j+d)*s))
    u=t[i]-j
    return i,u
# The expected third note is withheld. It returns on a short pickup.
# Only the long notes cast a second image. Their separation sets a low pitch.
def wing(j,n,d,split=0,bend=0):
    i,u=segment(j,d)
    p=tau*np.cumsum(hz(n+bend*np.exp(-u/.042)+.09*sin(30*u)))/s
    x=sin(p+.095*sin(3*p)*np.exp(-u/.065))
    y=(.54+.66*cos(5.5*u+.9*j))*((x*x+.004)**.36-.675)+.28*cos(p)
    slope=.44*sin(2.5*j+4*u)-.33
    a=(x+1j*y)*np.exp(1j*slope)
    if split:
        r=tau*hz(split)*u
        c=ease(u/.065)
        a*=1-.34*c
        a+=c*np.exp(1j*(1.25+.57*sin(2*j+3.8*u)))*(.91*np.tanh(8*sin(r))+.075j*cos(r))
    z[i]+=.425*a*(.81+.19*np.exp(-u/.05))*ease(u/.004)*ease((d-u)/.041)
def chime(j,n,d,v=1,angle=0):
    i,u=segment(j,d)
    p=tau*hz(n)*(u+.0018*(1-np.exp(-u/.042)))
    q=p+.34*sin(2*p)*np.exp(-u/.065)
    shape=np.exp(1j*q)+.475*np.exp(-2j*q+1j*(1.35+angle+6*u))
    z[i]+=.36*v*shape*ease(u/.003)*ease((d-u)/.046)*np.exp(-u/.24)
def bottom(j,n,d):
    i,u=segment(j,d)
    p=tau*hz(n)*(u+.003*(1-np.exp(-u/.03)))
    z[i]+=.43*(cos(p)+.31j*sin(p)+.11j*sin(3*p+7*u))*ease(u/.004)*np.exp(-u/.31)*ease((d-u)/.046)
def splash(j,v=1):
    i,u=segment(j,.165)
    p=tau*(50*u+2.6*(1-np.exp(-u/.018)))
    z[i]+=v*.58*np.exp(1j*p)*np.exp(-u/.054)*ease(u/.001)*ease((.165-u)/.04)
def rim(j):
    i,u=segment(j,.095)
    a=sosfilt(butter(2,[1600,10200],fs=s,btype='bandpass',output='sos'),rng.normal(size=len(u)))
    z[i]+=.25*(1-.45j)*(a+.48*sin(tau*201*u))*ease(u/.0015)*np.exp(-u/.024)*ease((.095-u)/.02)
splash(.01)
wing(.21,69,.21)
wing(.53,72,.15)
chime(.79,57,.20,.96)
chime(1.05,62,.21,1,-.75)
bottom(1.27,38,.21)
wing(1.49,74,.485,38,-2.4)
splash(2)
bottom(2.12,41,.205)
chime(2.34,60,.19)
rim(2.51)
wing(2.68,69,.172)
wing(2.91,65,.44,41)
chime(3.36,65,.18)
chime(3.56,69,.24,1,-1.6)
bottom(3.78,36,.21)
splash(4)
wing(4.19,67,.214)
rim(4.5)
wing(4.64,71,.165)
wing(4.84,74,.46,43,-1.45)
chime(5.31,62,.17)
chime(5.48,65,.168,1,-1.24)
chime(5.67,69,.155,1,-2.1)
wing(5.81,69,.18)
y=original.copy()
mix=ease(t/.009)*ease((6-t)/.011)
y[16*s:22*s]+=mix[:,None]*(np.c_[z.real,z.imag]-y[16*s:22*s])
assert np.abs(y).max()<1
sf.write(root/'master.wav',y,s,subtype='PCM_16')
r,_=sf.read(root/'master.wav')
assert np.array_equal(original[:16*s],r[:16*s]) and np.array_equal(original[22*s:],r[22*s:])
