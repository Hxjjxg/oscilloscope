"""Timeline, independent scan and harmonic checks, aural microscope."""
from probe import *
from scipy.signal import resample_poly
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def peak(c):
    s=abs(np.fft.rfft(c*np.hanning(len(c)),S))[:1000]*4/len(c)
    j=s[25:].argmax()+25
    return j,s[j]
def amp(c,f):
    return abs(np.sum(c*np.hanning(len(c))*np.exp(2j*np.pi*f*np.arange(len(c))/S)))*4/len(c)
def rhythm(a):
    rows=[]
    for i in range(2700):
        t=40+.01*i
        x=clip(a,t,.04);d=deriv(x)
        j=find_peaks(-d[:,0],distance=11,height=.12)[0]
        j=j[abs(d[j,1])<.095]
        h=np.diff(j);h=h[(h>215)&(h<540)]
        if len(h)<4:continue
        l=abs(h[:,None]-h)<4; g=h[l[np.argmax(l.sum(1))]]
        if len(g)>=4:rows.append([t+.02,S/g.mean(),len(g)])
    write('scan.csv',['midpoint','X_return_Hz','n_intervals'],rows)
    ts=np.array(rows)
    for start in (53.8,57.49):
        r=ts[(ts[:,0]>start)&(ts[:,0]<start+1.78)]
        print(r[np.r_[True,abs(np.diff(r[:,1]))>16],:2].round(3))
    return ts

def diagnostics(a):
    tests=[];stats=[]; visuals=[]
    for t in [40,42,45.5,*anchors]:
        x=clip(a,t)
        y=x.copy()
        for k,f in enumerate(anchors.get(t,[])):
            try:z,m,_=fit(x,k,f,t)
            except ValueError:continue
            y-=z
            ch=int(abs(m[3])>abs(m[2])) if k!=2 else 0
            # A held-out amplitude, predicted by edge size & width alone
            for h in (1,2,3,5):
                test=x[S//10:,ch]
                tests.append([t,'ABD'[k],h,h*m[0],2*abs(m[ch+2]*np.sin(np.pi*h*m[1]/100))/(np.pi*h),amp(test,h*m[0])])
        q=y[int(.1*S):]
        stats.append([t,*peak(y[:,0]),*peak(y[:,1]),amp(y[:,1],peak(y[:,0])[0]*6),np.quantile(np.hypot(*q.T),.95),np.mean(np.hypot(*q.T)>.3)])
    write('partials.csv',['start','layer','h','Hz','predicted_amplitude','PCM_amplitude'],tests)
    write('scan_residual.csv',['start','X_peak','X_amp','Y_peak','Y_amp','Y_at_6X','radius_p95','outside_0.30'],stats)
    # Show the checker pattern depends on Y fine motion, not just global X/Y frequencies
    from scipy.signal import butter,sosfiltfilt
    for t in (42,45.5,47.9):
        z=clip(a,t,.2)
        low=sosfiltfilt(butter(6,1350,fs=S,output='sos'),z,axis=0)
        mid=slice(int(.07*S),int(.13*S))
        visuals.append([pane(v[mid],str(t)+'   '+label,312,2,0,.36) for v,label in [(z,'PCM'),(np.c_[z[:,0],low[:,1]],'Y below 1350 Hz'),(np.c_[low[:,0],z[:,1]],'X below 1350 Hz')]])
    sheet('texture.png',visuals)
def listen(a):
    rows=[];mix=[]
    for t,seed in [(55.5,[147,443]),(59.3,[117,351,523]),(62.48,[98,295,494])]:
        n=round(1.1*S);x=clip(a,t,1.1);w=np.zeros(n);parts=np.zeros((len(seed),n,2))
        for i in range(20):
            l=i*S//20; sl=slice(l,l+S//10); win=np.hanning(S//10)
            for k,f in enumerate(seed):
                try:z,m,_=fit(clip(a,t+i*.05),k,f,t)
                except ValueError:
                    print('gap',t,i,k)
                    continue
                parts[k,sl]+=z[:len(win)]*win[:,None]
            w[sl]+=win
        parts/=np.maximum(w,.0001)[:,None]
        for name,z in [('PCM',x),('residue',x-parts.sum(0)),*zip('ABD',parts),('A+B',parts[0]+parts[1])]:
            g=np.clip(np.minimum(np.arange(n),np.arange(n)[::-1])/(.02*S),0,1)
            rows.append([round(len(mix)*1.25,2),t,name])
            mix.append(np.pad(z*g[:,None],((0,round(.15*S)),(0,0))))
    write('solos.csv',['reel_second','source_start','part'],rows)
    u=resample_poly(np.vstack(mix),1,4,axis=0)
    print('monitor peak',abs(u).max())
    sf.write(ROOT/'solos.wav',u*.65,48000,subtype='PCM_24')
def overview(a,scan):
    ts=[40,42,45.5,46.8,48.9,50.3,51.8,53,54.8,56,57,58,58.46,59.3,60.3,62.8,64.7,65.7,66.6,67.5]
    sheet('timeline.png',[[pane(clip(a,t,.06),str(t),292,1.18,0,.46) for t in ts[i:i+5]] for i in range(0,20,5)])
    plt.style.use('dark_background')
    fig,ax=plt.subplots(3,1,figsize=(14,7),sharex=True,layout='constrained')
    ax[0].scatter(*scan[:,:2].T,s=2,color='#65e7e4',label='X return')
    for k,col in zip('ABD',['#ffb454','#99cd4b','#ef85aa']):
        with (ROOT/'prediction.csv').open(encoding='utf8') as f:
            tab=np.array([[float(r[i]) for i in (0,2,3,4,5)] for r in list(csv.reader(f))[1:] if r[1]==k and r[2]!='unresolved'])
        t,h,w,x,y=tab.T
        for v,r in zip(ax,[h,w,np.hypot(x,y)]):
            v.scatter(t+.05,r,s=32,label=k,color=col)
    for v,label in zip(ax,['Hz','Pulse width (%)','Step length (FS)']):
        v.set_ylabel(label);v.grid(alpha=.18);v.set_xlim(40,67);v.set_xticks(np.arange(40,68))
    ax[0].legend(ncol=4);ax[-1].set_xlabel('Seconds in Primer  /  dots are local fits')
    fig.savefig(ROOT/'events.png',dpi=125)
if __name__=='__main__':
    a=read()
    overview(a,rhythm(a))
    diagnostics(a)
    listen(a)
