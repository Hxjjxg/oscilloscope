"""Predict pulse transitions in unseen audio. Times and coarse pitches are exploratory, not a blind test."""
import numpy as np, soundfile as sf, csv, hashlib
from scipy.signal import find_peaks
from scope import ROOT, pane, sheet
S=192000
src=ROOT.parent/'references'/'Primer Final.flac'
def read():
    a,s=sf.read(src,start=40*S,frames=29*S,dtype='float64')
    assert s==S
    return a
def clip(a,t,d=.15):
    i=round((t-40)*S)
    return a[i:i+round(d*S)]
# Seed within about 1 Hz of a repeated interval. D is negative, A and B positive.
anchors={46.8:[110],48.85:[98],50.1:[131],52.1:[147],53.0:[147],
    54.77:[175,526],55.5:[147,443],56.75:[147,443],57.05:[147,443],
    57.98:[117,351],58.43:[175,526],59.3:[117,351,523],60.3:[117,351,523],
    61.48:[110,332,440],62.8:[98,295,494],63.6:[98,295,494],64.7:[131,394,523],65.25:[131,394,523]}
def deriv(x):
    z=x[4:]-x[:-4]
    return np.pad(z,((2,2),(0,0)))
def project(d,k):
    return [d[:,0],d[:,1],-d.mean(1)][k]
def lattice(d,k,sign,seed,mode):
    y=project(d,k)*sign
    pk=find_peaks(y,height=.068,distance=9)[0]
    if mode=='early': pk=pk[sign*d[pk,1]>.105]
    if mode=='late': pk=pk[sign*d[pk,1]<.13]
    if k==2: pk=pk[np.max(sign*d[pk],1)<-.07]
    if k==1: pk=pk[abs(d[pk,0])<.12]
    if not len(pk): raise ValueError()
    # Peak consensus in a +/-1.15 Hz search band, independent intercept and rate for each edge.
    f=seed+np.arange(-23,24)*.05
    p=S/f
    r=pk[None,:]%p[:,None]
    score=np.minimum(.38,y[pk])
    best=(-1,None,None)
    for period,t in zip(p,r):
        delta=abs(t[None,:]-t[:,None])
        q=(np.minimum(delta,period-delta)<3.5)@score
        j=np.argmax(q)
        if q[j]>best[0]:best=(q[j],period,t[j])
    _,p,b=best
    for eps in (6,4,3):
        n=np.rint((pk-b)/p)
        mask=abs(pk-(n*p+b))<eps
        if mask.sum()<4: raise ValueError()
        p,b=np.polyfit(n[mask],pk[mask],1)
    return p,b
def times(ab,n):
    p,b=ab
    return np.arange(b%p,n,p)
def hit(d,ab,k,sign,offset=0):
    n=len(d); j=np.rint(times(ab,n)+offset).astype(int)
    j=j[(j>=S//10+4)&(j<n-4)]
    y=project(d,k)*sign
    return (np.max(y[j[:,None]+np.arange(-4,5)],1)>.095).astype(int).tolist()
def fit(x,k,seed,t):
    d=deriv(x); n=S//10
    mode=('early' if t<51 else 'late' if t>59 else '') if k==0 else ''
    ab=[lattice(d[:n],k,sg,seed,mode) for sg in (1,-1)]
    (p,b),(q,c)=ab
    duty=lambda u: ((c-b+(q-p)*(u-b)/p)/p)%1
    # Reject implausible phase wrap and principal edges inconsistent with a pulse.
    if abs(p/q-1)>.009: raise ValueError()
    edge=[]
    for sg,line in zip([1,-1],ab):
        j=np.rint(times(line,n)).astype(int)
        j=j[(j>6)&(j<n-6)]
        edge.append(sg*(x[j+4]-x[j-5]))
    vec=np.median(np.vstack(edge),axis=0)
    i=np.arange(len(x)); width=duty(i)
    model=((((i-b+.5)/p)%1<width)*1.-width)[:,None]*vec
    h=lambda offset:sum([hit(d,line,k,sg,offset) for line,sg in zip(ab,[1,-1])],[])
    test=h(0)
    return model,[S/p,100*duty(n/2),*vec,sum(test),len(test),np.mean([np.mean(h(p*u)) for u in (.17,.31,.63,.81)])],ab
def run(a):
    rows=[];pics=[]; controls=[]
    for t,freq in anchors.items():
        x=clip(a,t); layers=[]
        for k,f in enumerate(freq):
            try:
                z,data,ab=fit(x,k,f,t)
                rows.append([t,'ABD'[k],*data])
                layers.append(z)
            except ValueError:
                print('no fit',t,k)
                rows.append([t,'ABD'[k],'unresolved'])
                layers.append(x*0)
        if t in [48.85,53.,57.05,57.98,59.3,62.8,64.7]:
            test=slice(S//10,None)
            modes=[x,x-layers[0],x-sum(layers[:2]),x-sum(layers),x-sum(np.roll(z,round(.24*S/f),axis=0) for z,f in zip(layers,freq))]
            labels=['PCM']+['-'+('ABD'[:min(i,len(freq))].replace('A','') if t==64.7 else 'ABD'[:min(i,len(freq))]) for i in range(1,4)]+['wrong phase']
            pics.append([pane(z[test],f'{t+.1:.2f}s  '+('PCM' if l=='-' else l),248,1.18, int(j==4)) for j,(z,l) in enumerate(zip(modes,labels))])
            controls.append([t,*[np.sqrt(np.mean(z[test]**2)) for z in modes]])
    sheet('subtraction.png',pics)
    write('prediction.csv',['start','layer','rate_Hz','width_pct','step_x','step_y','hits','tested','shift_hit_rate'],rows)
    write('residual.csv',['start','rms','minusA','minusAB','minusABD','wrong_phase'],controls)
def write(path,head,rows):
    with (ROOT/path).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(head)
        for row in rows:w.writerow([round(float(x),5) if isinstance(x,(float,np.floating)) else x for x in row])
if __name__=='__main__':
    print(hashlib.sha256(src.read_bytes()).hexdigest())
    run(read())
