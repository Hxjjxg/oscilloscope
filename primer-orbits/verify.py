from movie import *
import json,hashlib
from scipy.signal import correlate,resample_poly
def verify():
    wav,s=sf.read(ROOT/'Tide Dial.wav')
    assert s==96000 and wav.shape==(s*32,2)
    path=str(ROOT/'Tide Dial.mp4')
    streams=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=start_time,duration,codec_name,nb_frames,width,height,sample_rate,avg_frame_rate','-of','json',path]))['streams']
    assert streams[0]['nb_frames']=='1920' and all(float(z['duration'])==32 and float(z['start_time'])==0 for z in streams)
    dec=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',path,'-vn','-f','f32le','-']),np.float32).reshape(-1,2)
    ref=resample_poly(wav,1,2,axis=0)
    offsets=[];raw=[];scores=[]
    for t in [1,8,16,24,30]:
        i=t*48000
        q=dec[i-1000:i+49000].astype(float)
        r=ref[i:i+48000]
        rc=[correlate(q[:,k],r[:,k],mode='valid') for k in (0,1)]
        raw.append(int(np.argmax(rc[0])-1000))
        e=np.r_[0,np.cumsum(np.sum(q*q,axis=1))]
        score=sum(rc)/np.sqrt((e[48000:]-e[:-48000])*np.sum(r*r))
        offsets.append(int(np.argmax(score)-1000))
        scores.append([float(score[1000]),float(score[1000+raw[-1]])])
    cap=cv2.VideoCapture(path);err=[]
    for t in [.55,4.55,7.5,8.05,12.45,16.2,18.62,19.8,23.7,24.82,26.44,31.4]:
        frame=round(t*60)
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,got=cap.read()
        assert ok
        end=(frame+1)*s//60
        expect=screen(wav[end-round(.04*s):end])
        if t==26.44:cv2.imwrite(str(ROOT/'cover.png'),got)
        err.append(round(float(np.mean(cv2.absdiff(got,expect))),4))
    cap.release()
    print(raw,offsets,scores)
    assert max(map(abs,offsets))<=1 and max(err)<5
    report=dict(streams=streams,decoded_AAC_offset_samples=offsets,raw_X_lag=raw,correlation_zero_vs_raw=scores,BGR_MAE=err,peak=float(np.max(abs(wav))),outputs={})
    for p in sorted(ROOT.glob('*.wav')):
        if p.name=='audit.wav':continue
        z,s=sf.read(p)
        assert abs(z).max()<1 and np.isfinite(z).all()
        report['outputs'][p.name]=[s,len(z)/s,hashlib.sha256(p.read_bytes()).hexdigest()]
    (ROOT/'verify.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
if __name__=='__main__':verify()
