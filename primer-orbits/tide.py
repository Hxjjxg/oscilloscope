"""Tide Dial / 潮汐钟. All motion is in the stereo waveform."""
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
from scope import ROOT,pane,sheet
S=96000
tau=2*np.pi
def smooth(x):
    v=np.clip(x,0,1)
    return v*v*(3-2*v)
def hz(m):return 440*2**((m-69)/12)
def rot(x,y,a):
    c=np.cos(a);s=np.sin(a)
    return np.column_stack((x*c-y*s,y*c+x*s))
def order(k):
    slot=np.arange(12)+.5
    i=np.sign(np.sin(tau*slot/12))
    j=np.sign(np.cos(tau*slot*k/12))
    index=(i>0)*2+(j>0)
    assert np.all(np.bincount(index)==3)
    # Each of four centers gets 3 equal phase intervals, irrespective of order.
    arc=np.empty(12)
    for z in range(4):arc[index==z]=np.arange(3)
    return i,j,arc
def pointers(u,k):
    w=(u%1)*12
    n=w.astype(int)
    x,y,arc=order(k)
    return x[n],y[n],(arc[n]+(w-n))/3

def seal(p,twist,depth,bloom):
    # A rotating (2,3) torus knot opens into a cinquefoil rosette.
    a=tau*p
    c=np.cos(3*a+twist);s=np.sin(3*a+twist)
    m=np.cos(5*a-twist)
    r=.69+.285*(c*(1-bloom)+bloom*m)
    h=.39*(s*(1-bloom)+bloom*np.sin(5*a-twist))
    v=2*a+.17*np.sin(3*a+twist)
    return r*np.cos(v),r*np.sin(v)*np.cos(depth)+h*np.sin(depth)
def voice(u,k,t,dx,dy,r,turn,tilt,bloom,whole=False):
    x,y,p=pointers(u,k)
    if whole:p=(u*4)%1
    i,j=seal(p,t*1.95,tilt,bloom)
    # orientation of local figure independent of orbit
    return rot(i*r,j*r,.64*t)+rot(dx*x,dy*y,turn)
roots=[38,34,31,33,38,34,31,33,29,36,34,33,38,34,31,38]
codes=[1,1,1,1,1,2,3,3,3,1,3,2,3,1,3,1]
# Time within bar, pitch, gate in beats. Small delayed replies are separate events.
lines=[
 [(1.5,69,.67),(2.25,72,.37),(3,76,.81)],
 [(0,77,1.14),(1.5,72,.45),(2.25,69,1.35)],
 [(.5,67,.5),(1.25,69,.51),(2,70,.42),(2.75,74,.88)],
 [(0,73,.78),(1.5,69,.50),(2.5,64,.45),(3.25,67,.56)],
 [(0,65,.57),(.75,69,.37),(1.5,72,.75),(2.5,76,.48),(3.25,74,.58)],
 [(.5,77,.94),(1.75,76,.38),(2.5,72,.86)],
 [(0,70,.37),(.75,69,.5),(1.5,67,.68),(2.5,62,.95)],
 [(.5,64,.55),(1.25,67,.37),(2,69,.43),(2.75,73,.66)],
 [(0,77,1.5),(1.75,76,.44),(2.5,72,.84),(3.5,69,.42)],
 [(0,67,.55),(.75,72,.34),(1.5,76,.68),(2.5,79,1.16)],
 [(0,77,.59),(.75,76,.48),(1.5,74,.92),(2.75,69,.45),(3.5,72,.36)],
 [(0,73,.45),(.75,76,.4),(1.5,79,.52),(2.25,81,.58)],
 [(0,65,.52),(.75,69,.35),(1.5,72,.86),(2.5,76,.42),(3.25,74,.7)],
 [(.5,77,.96),(1.75,76,.38),(2.5,72,1.05)],
 [(0,70,.38),(.75,69,.47),(1.5,67,.63),(2.5,69,.55),(3.25,73,.55)],
 [(0,74,2.7)]]
def plucks(bar,t):
    lead=np.zeros((len(t),2))
    if bar<2:return lead
    for b,n,g in playable(bar):
        for echo in range(2):
            age=t-b*.5-.375*echo
            sel=age>=0
            a=age[sel]
            if not len(a):continue
            # Change duty and excursion independently. A new mark begins at each attack.
            env=smooth(a/.006)*np.exp(-a/(.16+g*.105))*smooth((.5*g+.06-a)/.075)
            width=.112+.313*np.exp(-a/.129)
            ph=(a*hz(n)+.06*(1-np.exp(-a/.026)))%1
            wave=((ph<width)-width)*env
            size=(.49 if bar<4 else .645)*(.26 if echo else 1)
            ang=(.31 if n%2 else 1.21)+.33*np.sin(3.3*a)+echo*1.42
            lead[sel]+=rot(size*wave,0,ang)
    return sosfilt(butter(2,3300,fs=S,output='sos'),lead,axis=0)

def playable(j):
    for b,n,g in lines[j]:
        if b==0 and j in (4,6,8,9,10,11,12,14,15):
            b=.25
        yield b,n,g

def chimes(j,t):
    """One resonant loop per note. Its modulation index decays with the strike."""
    out=np.zeros((len(t),2))
    share=np.zeros(len(t))
    for b,n,g in playable(j):
        a=np.maximum(0,t-.5*b)
        h=smooth(a/.014)*smooth((.5*g+.095-a)/.124)
        v=tau*(hz(n)*a+.013*np.sin(tau*5.3*a))
        idx=1.65*np.exp(-a/.098)+.21
        fm=v+idx*np.sin(2*v)
        amp=.67*np.exp(-a/.43)*h
        z=rot(amp*np.cos(fm),amp*(.68*np.sin(fm)+.25*np.sin(3*v)),.56*j+2.5*a)
        share=np.maximum(share,h)
        out+=z
    return out,share

def drums(bar,t):
    rng=np.random.default_rng(3407+bar)
    kick=np.zeros((len(t),2));top=kick.copy();duck=np.ones(len(t))
    if bar<3:return kick,top,duck
    beats=([3.5] if bar==3 else [0,1,2,3] if bar in (4,5,6,12,13,14) else
           [0,1,2,2.75,3.5] if bar==7 else [0,1.5,2.75] if bar in (8,9,10) else
           [0,1,1.75] if bar==11 else [0])
    for b in beats:
        a=t-b*.5
        sel=(a>=0)&(a<.31)
        a=a[sel]
        kp=tau*(46*a+3.2*(1-np.exp(-a/.023)))
        amp=.78*smooth(a/.001)*np.exp(-a/.089)*smooth((.157-a)/.083)
        kick[sel]+=rot(amp*np.sin(kp),amp*np.cos(kp),.46)
        duck[sel]*=smooth((a-.078)/.089)
        before=(b*.5-t)/.009
        duck*=np.where(before>=0,smooth(before),1)
    if bar>=4 and bar!=15:
        for b in ([1,3] if bar not in (8,9,10,11) else ([2] if bar!=11 else [2,2.5,2.75,3,3.25])):
            a=t-b*.5
            sel=a>=0
            a=a[sel]
            noise=sosfilt(butter(2,[750,6400],fs=S,btype='bandpass',output='sos'),rng.normal(size=len(a)))
            env=sum(np.where(a>=z,np.exp(-(a-z)/d),0) for z,d in [(0,.007),(.011,.008),(.023,.035)])
            clap=.29*env*noise+.17*np.sin(tau*(178*a+.55*(1-np.exp(-a/.011))))*np.exp(-a/.041)
            top[sel]+=rot(clap,0,1.80)
        for b in ([.5,1.5,2.5,3.5] + ([.78,1.29,2.79,3.79] if bar in (6,7,10,12,13,14) else [])):
            if bar==11 and b>3:continue
            a=t-b*.5;sel=a>=0;a=a[sel]
            noise=sosfilt(butter(2,[6400,13200],fs=S,btype='bandpass',output='sos'),rng.normal(size=len(a)))
            hat=.105*noise*np.exp(-a/(.021 if b%1==.5 else .012))
            top[sel]+=rot(hat,0,.8)
    return kick,top,duck
def bar_audio(j):
    t=np.arange(S*2)/S;T=2*j+t
    on=lambda a,d:smooth((T-a)/d)
    note=roots[j]+0*t
    if j in (3,7,11,14):note+=np.where(t>1.5,12*smooth((t-1.5)/.026),0)
    u=np.cumsum(hz(note))/S
    ex=on(3.5,1.25)*(1-on(28.7,1.26))
    ey=on(6.25,1.55)*(1-on(27,1.7))
    bind=1-(on(15.45,.94)-on(19.7,2.45))
    ex*=bind;ey*=bind
    wob=.017*np.sin(tau*T*.5)
    dx=ex*(.336+wob);dy=ey*(.31-wob)
    r=(.59-.303*ex-.065*ey)*(.84+.16*np.exp(-3*((t*2+.5)%1)))
    turn=.28*(on(3.5,.8)-on(5,1.4))+np.pi*(on(8,7.5)+on(20,4.5)*.75+on(26,4)*.75)
    tilt=1.53*(1-on(.1,2.9))+.78*np.sin(.8*T)+.54*(on(15,2)-on(18,2))
    bloom=on(6.8,2.5)-on(14,2)+on(20,3.2)-on(28,2.2)
    core=voice(u,codes[j],T,dx,dy,r,turn,tilt,bloom)
    if 4<=j<15:
        # Alternate the traversal on weak beats. Dip at the jump.
        pattern=([codes[j],3,2,1] if j%2==0 else [codes[j],1,3,2])
        cuts=[0,.75,1.125,1.5,2]
        for k,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
            idx=(t>=lo)&(t<hi)
            if k:
                core[idx]=voice(u[idx],pattern[k],T[idx],dx[idx],dy[idx],r[idx],turn[idx],tilt[idx],bloom[idx])
            core[idx]*=(.48+.52*smooth((hi-t[idx])/.052)*smooth((t[idx]-lo)/.013))[:,None]
    core*=((.84+.16*smooth((t%.5)/.13))*smooth(t/.005)*smooth((2-t)/.007))[:,None]
    core=sosfilt(butter(2,7900,fs=S,output='sos'),core,axis=0)
    lead=plucks(j,t)
    kick,top,duck=drums(j,t)
    stop=1-on(23.46,.25)+on(23.98,.02)
    master=on(0,.58)*(1-on(30.6,1.38))*stop
    # Drop the pedal for each melodic attack. A quiet fundamental carries the kick.
    space=np.ones(len(t))
    if j>=2:
        for b,n,g in playable(j):
            a=t-b*.5
            space*=1-.37*smooth((a+.016)/.022)*smooth((.15-a)/.11)
    if j in (8,9):
        lead,share=chimes(j,t)
        space*=1-.965*share
        lead*=smooth((duck/.7))[:,None]
    else:
        lead*=(.25+.75*duck)[:,None]
    layers=np.stack((core*(duck*space)[:,None],lead,kick,top))
    return layers*master[:,None],core,lead,duck

def create():
    parts=[]
    for j in range(16):
        z,*_=bar_audio(j)
        parts.append(z.sum(0))
    m=np.vstack(parts)
    pk=max(abs(resample_poly(z,4,1,axis=0)).max() for z in parts)
    gain=.86/pk
    print('peak',pk,'gain',gain,'rms',np.sqrt(np.mean((m*gain)**2)))
    sf.write(ROOT/'Tide Dial.wav',m*gain,S,subtype='PCM_24')
    frames=[.6,1.65,3.25,4.6,5.3,6.4,7.5,8.04,8.25,8.79,10.86,12.4,14.22,15.89,17.5,19.2,21.3,22.34,23.85,24.22,26.46,28.39,29.35,30.67,31.5]
    sheet('score.png',[[pane(m[round(s*S):][:S//25]*gain,str(s),265,1) for s in frames[i:i+5]] for i in range(0,25,5)])
if __name__=='__main__':create()
