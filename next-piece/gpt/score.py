"""低飞 / Skim. 12 bars in 4/4. Render the two speaker signals directly as XY."""
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt
S=96000
T=24
rng=np.random.default_rng(811)
tau=2*np.pi
sin,cos=np.sin,np.cos
def ease(x):
    a=np.clip(x,0,1)
    return a*a*(3-2*a)
def freq(n):return 440*2**((n-69)/12)
def win(a,d):
    i=round(a*S); j=min(len(t),round((a+d)*S))
    return slice(i,j),np.arange(j-i)/S
t=np.arange(S*T)/S
base=np.zeros_like(t,dtype=complex)
lead=base.copy(); reply=base.copy(); drum=base.copy()
front=t*0; impact=t*0
# The waterline follows the changes, even when the bass is silent.
roots=[38,34,41,36,38,43,34,33,38,41,43,38]
f=np.array([freq(n) for n in roots])[(t/2).astype(int)]
phase=tau*np.cumsum(f)/S
def bass(a,n,d,amp,slide=0):
    i,u=win(a,d)
    p=tau*freq(n)*(u+slide*(1-np.exp(-u/.054))*.054)
    b=amp*ease(u/.007)*ease((d-u)/.062)*np.exp(-u/(.46+d))
    # A bright whisk at the start subsides to a low oval with a travelling crest.
    q=p+.26*sin(3*p+.75*u)*np.exp(-u/.24)
    r=b*(1+.16*sin(4*p-4*u))
    base[i]+=r*(cos(q)+1j*(.39*sin(q)+.16*sin(2*p+5*u)))*np.exp(1j*.18*sin(7*u))
for j,n in enumerate(roots):
    if j<2:
        bass(2*j+.015,n,.85,.25,.23)
        bass(2*j+1.6,n+12,.30,.18)
    elif j==7:
        bass(14,n,1.45,.37,-.33)
    elif j==11:
        bass(22,n,1.94,.34)
    else:
        for b,p,d,amp in [(0,0,.60,.37),(.79,7,.16,.20),(1.03,12,.24,.24),(1.375,0,.37,.32),(1.82,7,.158,.22)]:
            bass(2*j+b,n+p,d,amp,.17 if b==0 else -.04)
# Wind carried in the ornament and second harmonic, with a softly folding wing.
def bird(a,n,d,v=1,up=0):
    i,u=win(a,d+.35); g=t[i]
    pitch=freq(n+up*np.exp(-u/.029)+.08*ease(u/.25)*sin(tau*5.5*u))
    p=tau*np.cumsum(pitch)/S
    bend=p+(.245*np.exp(-u/.05)+.022)*sin(3*p+.4)
    x=sin(bend)
    w=.78*cos(6.7*g-.4)+.38
    y=w*((x*x+.004)**.36-.675)+(.29+.085*sin(3*g))*cos(bend)+.095*sin(2*bend+.8)
    turn=np.exp(1j*(.27*sin(4*g)+.22*np.exp(-u/.09)))
    silhouette=(x+1j*y)*turn
    # A second image dips under the first. Alternating height also sounds the bass.
    depth=.5*ease((g-4)/3)*ease((14.35-g)/2)+.88*ease((g-15.9)/2.3)*ease((22.6-g)/1.5)
    side=np.tanh(3.4*sin(phase[i]))
    silhouette*=1-.33*depth
    silhouette+=depth*(.14*sin(3*g)+.58j)*side
    tone=ease(u/.005)*(.72+.28*np.exp(-u/.068))*ease((d+.058-u)/min(.16,d*.58))
    lead[i]+=v*.54*tone*silhouette
    front[i]=np.maximum(front[i],tone)
    # A quiet, displaced glass overtone remains in the gaps.
    reply[i]+=.04*v*(1+.45j)*sin(2*p+.35*sin(3*p))*ease(u/.04)*np.exp(-u/.28)*ease((d+.35-u)/.15)
# A descending answer on hollow, asymmetrically struck rings.
def bell(a,n,v=1):
    i,u=win(a,.86)
    p=tau*freq(n)*u
    q=p+.54*sin(2*p)*np.exp(-u/.105)
    r=.34*v*ease(u/.002)*np.exp(-u/.192)*ease((.86-u)/.21)
    reply[i]+=r*(np.exp(1j*q)+.48*np.exp(-2j*q+4j*u)+.16*np.exp(5j*p)*np.exp(-u/.038))*np.exp(.84j)
call=[(.21,69,.22),(.53,72,.15),(.78,74,.59),(1.54,69,.19),(1.79,65,.35)]
for where in [0,8,16]:
    for a,n,d in call:bird(where+a,n,d,1,-1.4 if n==74 else .18)
for a,n,d in [(2.36,67,.29),(2.79,65,.12),(3.02,62,.62),(4.25,69,.18),(4.55,72,.14),(4.80,76,.49),(5.46,74,.16),(5.77,72,.23),(6.11,67,.33),(6.55,64,.18),(6.8,67,.42),(7.48,60,.26),(10.29,71,.26),(10.8,74,.22),(11.14,77,.59),(12,76,.17),(12.28,74,.39),(13.3,69,.38),(14.03,73,1.24),(15.75,64,.14),(18.35,67,.18),(18.56,69,.12),(18.8,72,.65),(19.57,69,.17),(19.8,65,.23),(20.13,67,.28),(20.53,71,.13),(20.78,74,.36),(21.26,76,.21),(21.53,72,.23),(21.8,69,.17),(22.04,62,1.32)]:
    bird(a,n,d,.94,-3 if a in (14.03,22.04) else -.4)
for j,notes in [(1,[57,62,65]),(2,[60,65,69]),(3,[55,60,64]),(4,[57,62,65]),(5,[55,59,62]),(6,[53,58,62]),(8,[57,62,65]),(9,[60,65,69]),(10,[55,59,62])]:
    pattern=[(.025,0),(.665,2),(1.31,1),(1.56,0)] if j<8 else [(.05,0),(.40,1),(1.065,2),(1.31,1),(1.68,0)]
    for b,k in pattern:
        if j==1 and b<.7:continue
        bell(j*2+b,notes[k],.87 if j<4 else 1.1)
for a,n in [(7.76,67),(7.89,69),(12.78,74),(13.04,72),(13.82,65),(15.32,64),(15.45,67),(15.59,73),(22.54,57),(22.79,60),(23.05,62),(23.33,69)]:
    bell(a,n,.94)
# Brush, rim, and a pitched splash. No additional graphics.
def hit(a,kind,v):
    i,u=win(a,.34)
    noise=rng.normal(size=len(u))
    edge=sin(tau*(49*u+2.25*(1-np.exp(-u/.017))))
    if kind==0:
        p=tau*(51*u+2.34*(1-np.exp(-u/.018)))
        y=.59*(cos(p)+.86j*sin(p))*np.exp(-u/.068)
        impact[i]=np.maximum(impact[i],ease(u/.001)*np.exp(-u/.060))
    elif kind==1:
        z=sosfilt(butter(2,[870,7200],fs=S,btype='bandpass',output='sos'),noise)
        y=.16*(1-.68j)*(sin(tau*183*u)*np.exp(-u/.041)+1.45*z*np.exp(-u/.052))
    else:
        z=sosfilt(butter(2,[6400,12700],fs=S,btype='bandpass',output='sos'),noise)
        y=.14*(1+.3j)*z*np.exp(-u/.026)
    drum[i]+=v*y*ease(u/.001)*ease((.34-u)/.075)
for j in [2,3,4,5,6,8,9,10]:
    for a in ([0,.78,1.38] if j%2==0 else [0,.92,1.29,1.82]):hit(j*2+a,0,.96)
    for a in [.5,1.5]:hit(j*2+a,1,1 if j>3 else .74)
    for a in [.04,.29,.655,.79,1.03,1.29,1.555,1.795]:hit(j*2+a,2,.93 if a in [.29,1.29] else .51)
hit(14,0,1);hit(22,0,.92)
z=(base*(1-.85*front)+lead+reply*(1-.58*front))*(1-.89*impact)+drum
z*=ease((24-t)/.63)
out=np.c_[z.real,z.imag]
out*=.88/np.abs(out).max()
sf.write(Path(__file__).with_name('master.wav'),out,S,subtype='PCM_16')
