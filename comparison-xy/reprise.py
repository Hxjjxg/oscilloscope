from library import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from breath import frame
import cv2

def similarity(x,y):
    u=x.reshape(-1,882);v=y.reshape(-1,882)
    return np.sum(u*v,1)/np.maximum(1e-10,np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
def repeat():
    a,s=sf.read(src['O']); assert s==44100
    blocks=[a[t*s:(t+8)*s] for t in range(72,120,8)]
    sims=[similarity(blocks[0],x) for x in blocks[1:]]
    tab('reprise',['midpoint','80','88','96','104','112'],np.c_[np.arange(800)*.01+.005,np.array(sims).T])
    fig,ax=plt.subplots(2,1,figsize=(12,4),layout='constrained',sharex=True)
    ax[0].imshow(sims,aspect='auto',extent=[0,8,116,76],cmap='viridis',vmin=0,vmax=1,interpolation='none')
    ax[0].set_yticks([80,88,96,104,112]);ax[0].set_ylabel('Reprise start / s')
    ax[0].set_title('Oscillofun     /     matches to 72–80 s   ·   yellow = waveform retained')
    for b,col,j in [(blocks[0],'#207976',72),(blocks[3],'#cc692c',96)]:
        ax[1].plot(np.arange(800)*.01+.005,np.sqrt((b.reshape(-1,882)**2).mean(1)),color=col,label=f'{j} s',lw=1)
    ax[1].legend(loc='lower right',ncol=2)
    ax[1].set(xlabel='Seconds into phrase',ylabel='Stereo RMS')
    for aa in ax:aa.set_xticks(np.arange(0,8.1,.5))
    fig.savefig('reprise.png',dpi=128)
    groups=sims[2]>.94
    times=np.flatnonzero(np.diff(np.r_[False,groups,False])).reshape(-1,2)/100
    print('windows',times,'ratios',[np.mean(u>.94) for u in sims])
    for tol in [.90,.94,.98]:
        print(tol,'common',np.mean(np.min(sims[1:],axis=0)>tol),'shift',[np.mean(similarity(blocks[0],np.roll(blocks[3],j,axis=0))>tol) for j in [0,4410,5512,11025]])
    mask=np.repeat(groups,441)
    a,b=blocks[0],blocks[3]
    for x in a,b:
        for m in [mask,~mask]:
            z=x[m];print('rms',np.mean(z**2)**.5)
    # Preserve the actual shared attacks, then listen to only what was between them.
    l=signal.windows.hann(351);l/=l.sum()
    m=np.convolve(mask*1.,l,mode='same')[:,None]
    pieces=[a,b,b*m,b*(1-m)]
    save('gaps',np.vstack([fade(signal.resample_poly(z,160,147,axis=0)) for z in pieces])*.75)
    rows=[]
    for x,off in [(a,72),(b,96)]:
        row=[]
        for p in [.30,.48,.68,1.44,1.64,3.67]:
            v=frame(.54*x[round((p-.02)*s):round((p+.02)*s)],210)
            cv2.putText(v,f'{p+off:.2f}',(8,20),0,.45,(200,230,236),1,16)
            row.append(v)
        rows.append(np.hstack(row))
    cv2.imwrite('windows.png',np.vstack(rows))
    rows=[]
    for u in (a,b):
        row=[]
        for p in [.31,.69,1.075,1.44,1.82,2.085,2.325,2.69,3.085]:
            # Half-turn only for legibility, compared to X=L,Y=R-up.
            v=frame(-.53*u[round((p-.014)*s):round((p+.014)*s)],144)
            row.append(v)
        rows.append(np.hstack(row))
    cv2.imwrite('glyph.png',np.vstack(rows))
    peaks=[]
    for st in range(72,120,4):
        row=[st]
        for p in [.31,.69,1.075,1.44,1.82,2.085,2.325,2.69,3.085]:
            u=read('O',st+p-.036,.072,44100)
            v=np.linalg.norm(np.fft.rfft(u*np.hanning(len(u))[:,None],44100,axis=0),axis=1)
            row.append(int(np.argmax(v[185:1550])+185))
        peaks.append(row)
    tab('letters',['start','A','T','O','M','D','E','L','T2','A2'],peaks)
def aligned():
    # Fixed 100 ms frames. Check whether alignment adds information for each pair.
    stats=[]
    for k,t,h,d in [('P',206,302,16),('P',222,318,8),('O',72,96,8),('T',8,24,4),('M',22.5,37.5,4),('K',15.5,23.25,3)]:
        def feat(t):
            x=read(k,t,d,12000)
            spec=np.log1p(2*abs(np.fft.rfft(x.reshape(-1,1200,2)*np.hanning(1200)[None,:,None],axis=1))[:,:260])
            return spec.reshape(len(spec),-1)
        x,y=feat(t),feat(h)
        u=np.array([np.corrcoef(x.ravel(),np.roll(y,j,axis=0).ravel())[0,1] for j in range(len(x))])
        stats.append([k,t,h,d,*np.round([u[0],np.median(u[1:]),u[1:].max()],3)])
    print(stats);tab('pairs',['work','t1','t2','length','aligned','median_shift','best_nonzero_shift'],stats)
def ears():
    seq=[];rows=[]
    for k,t in [('K',18),('M',24),('T',10),('P',215),('O',96)]:
        z=read(k,t,3); a,b=z.T
        rows.append([k,t,np.corrcoef(a,b)[0,1],np.std(a),np.std(b),np.std((a+b)/2),np.std((a-b)/2)])
        for x in fade(z).T:seq.append(x*.63)
    save('ears',np.concatenate(seq))
    tab('channels',['work','start','correlation','stdL','stdR','stdMid','stdSide'],rows)
if __name__=='__main__':repeat();aligned();ears()
