from tide import *
from scipy.spatial import cKDTree
from probe import write
import sys
sys.path.insert(0,str(ROOT.parent))
import make_phase_shift_v3 as v3
def rms(z):return np.sqrt(np.mean(z*z))
def reel(name,segments,fs=S):
    out=[]
    for z in segments:
        gain=smooth(np.minimum(np.arange(len(z)),np.arange(len(z))[::-1])/(.006*fs))
        out.append(z*gain[:,None])
    a=np.vstack(out)
    sf.write(ROOT/name,a*(.77/np.max(abs(a))),fs,subtype='PCM_24')
def distance(base,test):
    def near(a,b):return cKDTree(a).query(b)[0]
    return [np.mean(near(base,test)>.02),np.mean(near(test,base)>.02)]
def perm(k):
    # 12 blocks of exactly the same floating-point PCM pairs per period.
    w=(np.arange(128)+.5)/128
    x,y,arc=order(k)
    return np.vstack([rot(*[.234*v for v in seal((a+w)/3,.26,.52,.83)],.66)+[.345*i,.31*j] for i,j,a in zip(x,y,arc)])
def bins(z):
    Z=2*abs(np.fft.rfft(z,axis=0))/len(z)
    return [Z[1,0],*Z[[1,2,3,5],1]]
def compare():
    periods=[perm(k) for k in (1,2,3,5)]
    def canon(z):return z[np.lexsort(z.T)]
    for z in periods:assert np.array_equal(canon(z),canon(periods[0]))
    write('order.csv',['k','rms','x1','y1','y2','y3','y5','ordered_jump_rms'],[[k,rms(z),*bins(z),rms(np.diff(z,axis=0))] for k,z in zip([1,2,3,5],periods)])
    reel('order.wav',[np.tile(z,(125,1)) for z in periods])
    rows=[]
    for z,k in zip(periods,[1,2,3,5]):
        u=np.tile(z,(4,1))
        frame=np.arange(960)
        rows.append([pane(u[:3072],f'k = {k}   32 ms',284,1.26),pane(u[frame],f'k = {k}   10 ms',284,1.26),pane(sosfilt(butter(2,7900,fs=S,output='sos'),u,axis=0)[1536:4608],f'k = {k}   filtered',284,1.26)])
    sheet('order.png',rows)
    # Controlled EDM transfers at constant geometry and pitch
    z=periods[2]; x=np.tile(z,(125,1))
    t=np.arange(len(x))/S
    def filt(f,typ):return sosfilt(butter(2,f,fs=S,btype=typ,output='sos'),x,axis=0)
    def echo(d):return (x+.35*np.roll(x,d,axis=0))/1.35
    a=np.sin(tau*277.18*t)
    b=(np.mod(t*277.18,1)<.17)-.17
    modes={'clean':x,'low pass 7900':filt(7900,'low'),'high pass 20':filt(20,'high'),
            'high pass 100':filt(100,'high'),'echo 128ms':echo(12288),'echo 125ms':echo(12000),
            'soft clip':np.tanh(2*x)/2,'sine +':x+.12*a[:,None]/rms(a),'pulse +':x+.12*b[:,None]/rms(b)}
    stats=[];pic=[]
    for name,y in modes.items():
        y=y*rms(x)/rms(y)
        sl=slice(S,S+3072)
        stats.append([name,rms(y),*distance(z,y[sl]),*bins(y[S:S+1536])])
        pic.append(pane(y[sl],name,332,1.13))
    write('mix.csv',['mode','rms','outside','missing','x1','y1','y2','y3','y5'],stats)
    sheet('mix.png',[pic[i:i+3] for i in range(0,9,3)])
    reel('mix.wav',[y*rms(x)/rms(y) for y in modes.values()])
def layers():
    import draft
    rows=[]; clips=[]
    for j in [4,5,8,9]:
        z,core,lead,duck=bar_audio(j)
        old=draft.bar_audio(j)[0]
        for label,m in [('v1',old),('final',z)]:
            rows.append([j+1,label,*[rms(k) for k in m],20*np.log10(rms(m[1])/rms(m[0])),20*np.log10(rms(m[1].mean(1))/rms(m[0].mean(1)))])
        clips.append([z[0],z[1],z[2]+z[3],z.sum(0),old.sum(0)])
    reel('parts.wav',[np.vstack([c[n] for c in pair]) for pair in [clips[:2],clips[2:]] for n in range(5)])
    write('layers.csv',['bar','version','core','lead','kick','top','lead_to_core_dB','mono_dB'],rows)
def transfer():
    fs=v3.RATE
    t=np.arange(8*fs)/fs
    scan=v3.scanner_mix(t)
    keys,rhythm,answers=v3.ensemble(len(t))
    sl=slice(5*fs,int(7.5*fs))
    scan=scan[sl]
    bed=keys[sl]
    music=np.zeros_like(bed)
    # Use the actual piano note times & pitches. Continuous envelope, two possible positions.
    for beat,note,gate in v3.MELODY[2]:
        u=t[sl]-5-v3.BEAT*beat
        en=smooth(u/.012)*smooth((gate*v3.BEAT+.115-u)/.14)
        p=(u*v3.hz(note))%1
        music+=rot(en*((p<.25)-.25),0,.57)
    music*=rms(bed)/rms(music)
    # At this point in v3 both halves of the scan have identical geometry.
    # Speed up the pen so each half of a key period contains the entire body.
    phase=v3.scan_note(t)
    fast=.66*v3.scan_voice(t,2*phase)[sl]
    carrier=rot(np.where((2*phase[sl])%1<.5,1.,-1.),0,.17)
    carrier*=rms(bed)/rms(carrier)
    alt=fast+carrier
    seq=[scan,scan+bed,scan+music,scan+music+rhythm[sl],scan+bed+rhythm[sl]+answers[sl],scan+carrier,alt]
    print('keys vs pulse',rms(bed),rms(music))
    reel('v3.wav',seq,fs)
    scale=.80/max(np.max(abs(z)) for z in seq)
    pics=[]
    for moment in [.24,.77,1.2,1.66,2.12]:
        s=slice(round(moment*fs),round((moment+.04)*fs))
        pics.append([pane(y[s]*scale,title,232,1.31,0,1.65) for y,title in zip(seq,[str(5+moment)+'  scan','+ keys','+ pulse','+ pulse & beat','all original','locked','locked x2'])])
    sheet('v3.png',pics)
if __name__=='__main__':
    compare()
    transfer()
    layers()
