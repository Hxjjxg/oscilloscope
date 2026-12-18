"""Recompile the local v4 audio section in a temporary directory, with switchable interventions."""
from library import *
from tempfile import TemporaryDirectory
from pathlib import Path
import hashlib
src['V']=root.parent/'Phase Shift v4.wav'
F=96000
def build(d):
    code=(root.parent/'make_phase_shift_v4.cpp').read_text(encoding='utf-8-sig').split('struct CRTScope')[0]
    code='int mode=0;\n'+code
    def swap(a,b):
        nonlocal code
        assert code.count(a)==1,a
        code=code.replace(a,b)
    # bit 1 disables audio kick/hat/snare, 2 bass AM, 4 beat-linked geometry
    swap('if (driving && beat_frac','if (!(mode&1) && driving && beat_frac')
    swap('if (driving) {','if (!(mode&1) && driving) {')
    swap('if (driving && beat2_frac','if (!(mode&1) && driving && beat2_frac')
    swap('if (!in_stars) {','if (!(mode&2) && !in_stars) {')
    for a in ['kick','snare']:
        swap('= '+a+'_env(t);','= (mode&4)?0:'+a+'_env(t);')
    swap('if (sym > 1) {','if (sym > 1 && !(mode&8)) {')
    swap('double scan_phase = 0.0;', 'bool reverse_pair=false; double scan_phase = 0.0;')
    swap('cycle_count++;','''cycle_count++;
                if ((mode&32) && cycle_count%6==0 && t>=58.0 && t<64.0) {
                    static constexpr int flags[48]={
                       0,0,1,0, 0,1,1,0, 0,0,1,1, 0,1,1,0,
                       0,0,1,0, 0,1,1,0, 1,0,1,0, 0,0,0,0,
                       1,1,1,1, 0,0,1,1, 0,1,0,1, 0,1,0,0};
                    reverse_pair=flags[int((t-58.)*8.)];
                }''')
    swap('xy = rot2(xy, ang);','''if ((mode & 16) || reverse_pair) {
                static constexpr int opp[6]={0,3,1,4,2,5};
                ang=TAU*opp[cycle_count%6]/6.;
                }
                xy = rot2(xy, ang);''')
    code+="""
int main(int argc,char** argv){
    mode=std::atoi(argv[1]);
    std::vector<float> L,R;
    synthesize_audio(L,R);
    write_wav_16bit("test.wav",L,R);
    std::ofstream f("pitch.csv");
    for(int i=0;i<576;i++)f<<get_scan_pitch((i+.5)/8.)<<"\\n";
}
"""
    (d/'probe.cpp').write_text(code,encoding='utf8')
    sp.run(['g++','-O3','-std=c++20','-march=native','-fopenmp','probe.cpp','-o','probe.exe'],cwd=d,check=True)
def run(d,i):
    sp.run([str(d/'probe.exe'),str(i)],cwd=d,check=True)
    y,s=sf.read(d/'test.wav',dtype='float32')
    assert s==F
    return y
def take(y,a,b):return y[round(a*F):round(b*F)]
def db(y):
    return 10*np.log10(1e-20+np.mean(y**2,dtype='float64'))
def down(y):return fade(signal.resample_poly(y,1,2,axis=0))
def render():
    with TemporaryDirectory(dir=root) as tmp:
        d=Path(tmp)
        build(d)
        x=run(d,0)
        actual=read('V',0,72,F)
        print('max error, unequal fraction, relative error dB',abs(x-actual).max(),(x!=actual).mean(),db(x-actual)-db(x),flush=True)
        print('source hash',hashlib.sha256(src['V'].read_bytes()).hexdigest(),flush=True)
        assert db(x-actual)-db(x)<-50
        del actual
        pitch=np.loadtxt(d/'pitch.csv')
        data=[]
        pool={0:take(x,58,64).copy()}
        for mode in [1,2,4,7,8,16]:
            y=run(d,mode)
            for a,b in [(8,14),(14,20),(20,28),(28,32),(32,40),(40,52),(52,58),(58,64)]:
                u=take(x,a,b)
                v=take(y,a,b)
                diff=u-v
                data.append([mode,a,b,round(db(u),2),round(db(diff)-db(u),2) if diff.any() else 'null',round(float(np.corrcoef(u.ravel(),v.ravel())[0,1]),6)])
            if mode in (1,4,7):
                for a in [8,32,58]:
                    pool[mode,a]=take(y,a,a+4).copy()
            if mode in (8,16):pool[mode]=take(y,58,64).copy()
            print(data[-1],flush=True)
        tab('v4_delta',['mode','start','end','RMS_dBFS','residual_dB_relative','corr'],data)
        chunks=[]
        for a in [8,32,58]:
            baseline=take(x,a,a+4)
            chunks.extend([down(w) for w in (baseline,pool[7,a],baseline-pool[1,a],baseline-pool[4,a])])
        parts,lu,target=match(chunks,-21)
        print('drum file target',target,lu)
        save('v4_parts',np.vstack(parts))
        tab('v4_parts',['start','raw_lufs','matched_lufs'],[[i*4,l,target] for i,l in enumerate(lu)])
        shots={}
        for mode in [0,8,16]:
            shots[mode]=down(pool[mode])
        show,lu,target=match(list(shots.values()),-21)
        save('v4_turn',np.vstack(show))
        phrase=down(take(run(d,32),58,64))
        save('v4_continuous',match([phrase],-21)[0][0])
        print('turn file target',target,lu)
        peaks=[]
        for i in range(48):
            n=pitch[464+i]; f=440*2**((n-69)/12)
            row=[round(58+i/8,3),int(n),round(f,2),round(f/6,2)]
            for mode in shots:
                # Joint stereo magnitude, 90 ms Hann after glide, 1 Hz bins
                z=take(pool[mode],i/8+.030,i/8+.120)
                w=np.linalg.norm(np.fft.rfft(z*np.hanning(len(z))[:,None],F,axis=0),axis=1)
                peak=w[12:3000].argmax()+12
                row.extend([peak,round(20*np.log10(max(w[round(f/6)],.0001)/w[peak]),2)])
            peaks.append(row)
        tab('v4_peaks',['time','note','scan','one_sixth','peak','sixth_dB','single_peak','single_sixth_dB','alternate_peak','alternate_sixth_dB'],peaks)
        print('median f/6 dB',np.median(np.array(peaks)[:,5::2],axis=0))
        print('matches',np.sum(abs(np.array(peaks)[:,4]-np.array(peaks)[:,3])<4))
if __name__=='__main__':render()
