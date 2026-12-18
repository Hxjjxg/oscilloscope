"""Folding Kites. Reconstruct the hook and change where it is exposed, holding the score fixed."""
from tests import *
sys.path.insert(0,str(root.parent/'primer-study'))
import compose as kite
def compare():
    n=sf.info(src['K']).frames
    s=kite.SR
    start=kite.event_time(8,0)
    sl=slice(start,start+4*s)
    y,_=sf.read(src['K'],start=start,frames=4*s)
    # Integrate pitch up to the excerpt, then trace only the desired window.
    t=np.arange(sl.stop)/s
    root_note=kite.hz(np.array(kite.ROOTS)[(t/kite.BAR).astype(int)%4])
    alpha=np.exp(-1/(.010*s))
    freq=signal.lfilter([1-alpha],[1,-alpha],root_note,zi=[alpha*root_note[0]])[0]
    phase=np.cumsum(freq)[sl]/s
    tt=t[sl].copy()
    del t,root_note,freq
    bar=tt/kite.BAR
    # Offsets can be recovered exactly, leaving the continuous trace in the bed.
    sx=kite.glide(bar,[(0,0),(3,0),(4.1,.236),(7.5,.236),(8.25,.221),(13.5,.221),(15,0)])
    sy=kite.glide(bar,[(0,0),(7,0),(8.25,.207),(13.2,.207),(14,0)])
    offsets=np.c_[sx*np.tanh(17*np.sin(4*np.pi*phase)),sy*np.tanh(17*np.sin(2*np.pi*phase))]
    kick,drums,bass,chord,notes,trig=(p[sl].copy() for p in kite.build_stems(n))
    z=notes*(.072*.77*(1-.28*trig))[:,None]
    bed=y-z
    # Independent check against score functions, with original bar time.
    mv=kite.glide(tt/kite.BAR,[(0,0),(2,.12),(4,.34),(7.75,.34),(8.25,1),(13.5,.73),(14.6,0)])
    rhythm=(.138*kick)[:,None]+.15*drums+(.106*bass*.68*(1-.78*trig))[:,None]+.028*chord*(.57*(1-.55*trig))[:,None]
    # Recompute the original table with precisely the same vertices and filter as compose.py.
    vertices=np.array([[0,1,0],[-.72,.10,.16],[0,-.88,0],[.72,.10,.16],[0,1,0],[.18,.15,-.46],[0,-.88,0],[-.31,.10,-.24],[.18,.15,-.46],[.72,.10,.16],[.18,.15,-.46],[0,1,0]])
    duration=np.array([1.22,1.03,1.03,1.15,.93,.75,.70,.53,.6,.52,.80])
    weights=np.r_[0,np.cumsum(duration)/sum(duration)]
    idx=np.arange(8192)/8192
    table=np.stack([np.interp(idx,weights,axis) for axis in vertices.T],axis=1)
    table=signal.sosfiltfilt(signal.butter(2,.06,output='sos'),np.tile(table,(3,1)),axis=0)[8192:16384]
    table-=table.mean(0)
    a,b,c=[np.interp((4*phase)%1,idx,q,period=1) for q in table.T]
    angle=.64*np.sin(2*np.pi*bar/4)+.52
    tilt=.14*np.sin(2*np.pi*bar/8)
    amp=kite.glide(bar,[(0,.27),(1.8,.37),(3,.33),(4.1,.223),(7,.218),(8.2,.155),(13.2,.155),(14.4,.24),(16,.32)])
    trace=np.c_[a*np.cos(angle)+c*np.sin(angle),b*(1-.06*np.sin(2*np.pi*bar/4))+a*tilt]*amp[:,None]
    shape=(trace+offsets)*(1+.075*trig*mv)[:,None]
    err=abs(shape+rhythm+z-y).max()
    print('sample error',err)
    assert err<1.3e-7
    ons=np.array([.25,1,1.75,3,4.75,5.5,6.5,7.25])*kite.BEAT
    def weight(offset):
        gate=np.zeros(len(y))
        for j in ons:
            age=np.arange(len(y))/s-j-offset
            gate+=smooth((age+.012)/.02)*smooth((.127-age)/.052)
        gain=1-.82*gate[:,None]
        return (shape*gain)*np.linalg.norm(shape)/np.linalg.norm(shape*gain)
    boost=z*5
    # Change the sound source itself. Let each struck note draw a tilted diamond
    # inside the four offset positions. Keep the written hook below the new part.
    attack=np.zeros_like(y)
    mix=np.zeros(len(y))
    for j,note in zip(ons,[73,76,80,76,73,69,66,69]):
        u=np.arange(len(y))/s-j
        age=np.maximum(u,0)
        m=smooth((u+.003)/.011)*smooth((.214-u)/.11)
        theta=2*np.pi*kite.hz(note)*age
        a=(2/np.pi)*np.arcsin(.999*np.sin(theta))
        b=(2/np.pi)*np.arcsin(.999*np.cos(theta))
        # tilt and slight crease decay after the strike
        v=turn(a*.81,b+.15*np.sin(3*theta)*np.exp(-age/.07),.48*np.exp(-age/.09))
        attack+=v*(m*.207*np.exp(-age/.24))[:,None]
        mix+=m
    changed=(offsets*(1-.26*mix[:,None])+trace*(1-mix[:,None]))*(1+.075*trig*mv)[:,None]
    answer=changed+rhythm+attack+z*(1-.85*mix[:,None])
    cases=[y,z,bed+boost,weight(0)+rhythm+boost,weight(.161)+rhythm+boost,answer]
    labels=['01    KITES    /    original','02    THEME    /    solo','03    GAIN    /    louder theme','04    SPACE    /    aligned','05    SPACE    /    delayed','06    REDRAW    /    pitched diamond']
    chunks,original,target=match([fade(signal.resample_poly(v,1,2,axis=0)) for v in cases],-21)
    report=[]
    take=(np.arange(len(y))/s)[:,None]-ons
    mask=((take>=.013)&(take<.084)).any(1)
    for i,(x,c) in enumerate(zip(cases,chunks)):
        part=z if i<2 else boost if i<5 else attack+z*(1-.85*mix[:,None])
        snr=20*np.log10(np.linalg.norm(part[mask])/np.linalg.norm((x-part)[mask])) if i!=1 else ''
        report.append([i*4,labels[i],original[i],lufs(c),snr])
    print(report)
    tab('kites',['time','case','LUFS_in','LUFS_out','attack_ratio_dB'],report)
    save('kites6',np.vstack(chunks))
    m,_=sf.read('kites6.wav')
    movie(m,[4]*6,labels,'kites6')
    pics=[]
    for c in chunks:
        pics.append(np.hstack([frame(c[round(t*S):round(t*S)+1920],164) for t in [.16,.52,.90,1.49,1.72,2.34]]))
    cv2.imwrite('kites.png',np.vstack(pics))
if __name__=='__main__':compare()
