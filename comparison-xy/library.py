from pathlib import Path
import soundfile as sf, numpy as np, subprocess as sp, re, csv
from scipy import signal
root=Path(__file__).resolve().parent
src={k:root.parent/p for k,p in dict(P='references/Primer Final.flac',O='references/oscillofun-wave.flac',T='primer-orbits/Tide Dial.wav',K='primer-study/out/folding-kites.flac',M='primer-lab/experiments/minkowski_etude/minkowski_etude.wav').items()}
S=48000
def read(k,t,d,s=S):
    path=src[k]; f=sf.info(path).samplerate
    x,_=sf.read(path,start=round(t*f),frames=round(d*f),dtype='float32')
    g=np.gcd(f,s)
    return signal.resample_poly(x,s//g,f//g,axis=0) if f!=s else x
def lufs(x):
    r=sp.run(['ffmpeg','-hide_banner','-nostats','-f','f32le','-ar',str(S),'-ac','2','-i','pipe:0','-af','ebur128=framelog=verbose','-f','null','-'],input=x.astype('<f4').tobytes(),capture_output=True)
    return float(re.findall(rb'I:\s+(-?[\d.]+) LUFS',r.stderr)[-1])
def fade(y,d=.012):
    n=round(d*S);v=np.sin(np.linspace(0,np.pi/2,n))**2
    y=y.copy();y[:n]*=v[:,None];y[-n:]*=v[::-1,None];return y
def save(name,z):
    sf.write(root/(name+'.wav'),z,S,subtype='PCM_16')
def tab(name,h,data):
    with (root/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(h);w.writerows(data)
def match(clips,target=-21):
    lu=[lufs(x) for x in clips]
    target=min(target,min(l-20*np.log10(np.max(abs(x))/.88) for l,x in zip(lu,clips)))
    return [x*10**((target-l)/20) for l,x in zip(lu,clips)],lu,target
def panels():
    rng=np.random.default_rng(1258)
    data=[]
    for i,starts in enumerate([dict(P=47,O=15,T=2,K=2,M=2),dict(P=55,O=74,T=8,K=10,M=10),dict(P=163,O=99,T=16,K=20,M=23)]):
        keys=rng.permutation(list(starts))
        chunks,lu,target=match([fade(read(k,starts[k],6)) for k in keys])
        for j,(k,y,l) in enumerate(zip(keys,chunks,lu)):
            data.append((i+1,j+1,k,starts[k],l,round(target,2)))
        save('panel'+str(i+1),np.vstack([np.pad(y,((0,S//4),(0,0))) for y in chunks]))
    tab('key',['panel','index','work','start','input_LUFS','target'],data)
if __name__=='__main__':panels()
