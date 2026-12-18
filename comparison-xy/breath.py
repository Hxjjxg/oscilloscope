from library import *
from scipy.optimize import minimize_scalar
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
F=192000
def circle(u):return (u+.5)%1-.5
def angle(z):return np.angle(z)/(2*np.pi)
def edges(x):
    r=np.linalg.norm(x,axis=1)
    j=signal.find_peaks(abs(r[6:]-r[:-6]),height=.08,distance=14)[0]
    c=(x[j]*x[j+6]).sum(1)/(r[j]*r[j+6]+1e-12)
    delta=np.log((r[j+6]+1e-8)/(r[j]+1e-8))
    m=(c>.96)&(abs(delta)>.21)
    return j[m]+3,delta[m]
def oscillator(t,w):
    spec=lambda f:np.sum(np.exp(2j*np.pi*t*f)*w)/np.sum(abs(w))
    grid=np.arange(575,605,.025)
    f=grid[np.argmax([abs(spec(h)) for h in grid])]
    for tol in [.08,.03,.014]:
        f=minimize_scalar(lambda h:-abs(spec(h)),bounds=(f-.04,f+.04),method='bounded').x
        off=angle(spec(f))%1
        ok=abs(circle(t*f-off-.5*(w<0)))<tol
        t,w=t[ok],w[ok]
    return f,off
def frame(x,N=238):
    i,j=np.round(N*.5+np.array([1,-1])[:,None]*x.T*N*.84).astype(int)
    a=np.zeros((N,N),np.float32)
    q=(i>=0)&(i<N)&(j>=0)&(j<N)
    np.add.at(a,(j[q],i[q]),1)
    l=cv2.GaussianBlur(a,(5,5),.63)
    return np.clip((1-np.exp(-l[:,:,None]*.6))*[215,247,130]+[18,14,9],0,255).astype('uint8')
def analyze():
    x=read('P',162,7,F).astype(float)
    t=np.arange(len(x))/F
    r=np.linalg.norm(x,axis=1)
    j,z=edges(x)
    tr=(j>F)&(j<3.5*F)
    f,b=oscillator(j[tr]/F,z[tr])
    print('Radial',f,b)
    ph=(f*t-b)%1
    # candidate scan returns by sign crossing
    k=signal.find_peaks(x[:-6,0]-x[6:,0],height=.12,distance=80)[0]
    k=k[(x[k,0]>.04)&(x[k+6,0]<-.04)]+3
    inside=(k>1*F)&(k<5.45*F)
    k=k[inside]
    # circular mean recovers phase of radial oscillator at horizontal returns.
    # unwrap only across adjacent time bins (never assume one observation per cycle).
    def grid(u,w):
        return np.array([np.mean(w[(u>=a-.02)&(u<a+.02)]) for a in np.arange(1.04,5.43,.02)])
    at=np.arange(1.04,5.43,.02)
    osc=grid(t[k],np.exp(2j*np.pi*ph[k]))
    rel=np.unwrap(np.angle(osc))/(2*np.pi)
    beat=np.gradient(gaussian_filter1d(np.pad(rel,15,mode='reflect',reflect_type='odd'),4)[15:-15],.02)
    # amplitude of X second harmonic, and a separate projective measurement
    def env(a):
        return abs(signal.sosfiltfilt(signal.butter(3,16,fs=F,output='sos'),a[:,0]*np.exp(-2j*np.pi*1174*t)))*2
    y=env(x)
    amp=grid(t[::192],y[::192]).real
    wings=grid(t,abs(x[:,0])>.24).real
    # empirical timing calibration only in first 2.5s
    train=at<3.5
    def regression(a):
        m=np.c_[np.ones(len(a)),at,np.cos(2*np.pi*rel),np.sin(2*np.pi*rel)]
        h=np.linalg.lstsq(m[train],a[train],rcond=None)[0]
        q=~train
        detrend=lambda u:signal.detrend(u[q])
        ctrl=np.c_[np.ones(len(a)),at,np.cos(2*np.pi*2.06*at),np.sin(2*np.pi*2.06*at)]
        base=ctrl@np.linalg.lstsq(ctrl[train],a[train],rcond=None)[0]
        print('test correlations',np.corrcoef(detrend(m@h),detrend(a))[0,1],np.corrcoef(detrend(a),detrend(base))[0,1])
        return angle(h[2]+1j*h[3]),m@h
    phase,pred=regression(amp)
    _,predw=regression(wings)
    pks=signal.find_peaks(amp,distance=9,prominence=.025)[0]
    hits=np.interp(np.arange(np.ceil(rel[0]-phase),rel[-1]-phase)+phase,rel,at)
    print('maxima',at[pks]+162,'predicted',hits+162)
    print('held prediction errors ms',np.round([min(abs(at[pks]-l))*1000 for l in hits if l>3.5]))
    report=[]
    for a in np.arange(1,6.9,.5):
        e=(t[j]>=a)&(t[j]<a+.5)
        d=abs(circle(ph[j]-.5*(z<0)))
        v=e&(d<.025)
        u=abs(z[v]);val=np.median(u) if len(u) else 0
        good=(at>=a)&(at<a+.5)
        report.append([a+162,e.sum(),v.sum(),round(np.exp(val),3),round(np.median(beat[good]),3) if good.any() else ''])
    print(report)
    tab('clock',['start','radial_candidates','near_phase','median_gain','beat_Hz'],report)
    tab('pulses',['second','relative_cycles','difference_Hz','X1174','wing_fraction','fit_X1174','fit_wing'],np.c_[at+162,rel,beat,amp,wings,pred,predw])
    # stable test passage only. Compare dividing out a constant square step with wrong phase.
    sel=(t>=3.55)&(t<5.15)
    stable=(t[j]>=3.55)&(t[j]<5.15)
    ok=abs(circle(ph[j]-.5*(z<0)))<.025
    gain=np.exp(np.median(abs(z[stable&ok])))
    # disagreement of the vector before and after predicted transitions
    e=np.flatnonzero(np.diff((ph<.5).astype(int)))+1
    e=e[sel[e]]
    cos=(x[e-4]*x[e+4]).sum(1)/(r[e-4]*r[e+4]+1e-10)
    print('gain and alignment',gain, np.mean(cos>.97),len(e))
    aud=[];photo=[];ab=[]
    for name,off in [('raw',None),('remove',0),('wrong',.25)]:
        yy=x.copy()
        if off!=None:yy/=np.where(((ph-off)%1)<.5,gain,1)[:,None]
        yy*=np.linalg.norm(x[sel])/np.linalg.norm(yy[sel])
        e2=env(yy)[sel][::192]
        dif=np.linalg.norm(yy[e-4]-yy[e+4],axis=1)
        ab.append([name,np.median(dif),np.std(e2)/np.mean(e2)])
        aud.append(fade(signal.resample_poly(yy[sel],1,4,axis=0)))
        frames=[]
        for pos in [165.76,165.92,166.09,166.24,166.40]:
            frame1=frame(yy[abs(t+162-pos)<.02])
            cv2.putText(frame1,f'{name}   {pos:.2f}',(9,20),0,.45,(209,225,238),1,16)
            frames.append(frame1)
        photo.append(np.hstack(frames))
    tab('demod',['variant','median_step','amp_CV'],ab);print(ab)
    cv2.imwrite('demod.png',np.vstack(photo))
    samples=np.vstack(aud)
    save('demod',samples*.86/abs(samples).max())
    fig,axes=plt.subplots(3,1,sharex=True,figsize=(10.5,6.1),layout='constrained')
    for ax,a,label in zip(axes,[beat,amp,wings],['Relative rate (Hz)','X at 1174 Hz','Fraction |X| > .24']):
        ax.plot(at+162,a,c='#006f71')
        ax.axvspan(165.5,167.43,color='#ecad60',alpha=.16)
        for h in hits:ax.axvline(162+h,c='#cc5a37',alpha=.63,lw=.85)
        ax.set_ylabel(label);ax.spines[['right','top']].set_visible(False)
    axes[-1].set_xlabel('Primer  /  seconds     |     vertical lines = predicted crests     |     shaded = held out')
    fig.savefig(root/'clock.png',dpi=135)
if __name__=='__main__':analyze()
