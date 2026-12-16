"""Two-channel WAV in, fixed-exposure point display out. No score imports."""
import argparse, json, subprocess as sp, re
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf
cv2.setNumThreads(1)
FPS=60
def frame(x,n=720):
    # Bilinear deposition of the raw samples. No lines drawn between jumps.
    p=x.astype('float32')*np.float32(.487*n)*np.array([1,-1],np.float32)+n*.5
    ix=p.astype(np.int32)
    u,v=(p-ix).T
    loc=ix[:,1]*n+ix[:,0]
    z=np.zeros(n*n,np.float32)
    for o,w in [(0,(1-u)*(1-v)),(1,u*(1-v)),(n,(1-u)*v),(n+1,u*v)]:
        np.add.at(z,loc+o,w)
    z=z.reshape(n,n)*(3200./len(x))
    a=cv2.GaussianBlur(z,(7,7),.88)
    b=cv2.resize(z,(n//4,n//4),interpolation=cv2.INTER_AREA)
    c=cv2.GaussianBlur(b,(7,7),1.2)
    d=cv2.GaussianBlur(c,(25,25),4.2)
    energy=cv2.sqrt(a)*1.63+cv2.resize(cv2.sqrt(c)*.63+cv2.sqrt(d)*.32,(n,n))
    return cv2.merge([cv2.convertScaleAbs(energy,alpha=231,beta=21),cv2.convertScaleAbs(energy,alpha=277,beta=12),cv2.convertScaleAbs(energy*energy,alpha=195,beta=4)])
def loudness(p):
    o=sp.run(['ffmpeg','-nostats','-i',str(p),'-af','ebur128=framelog=verbose','-f','null','-'],capture_output=True,check=True)
    return float(re.findall(rb'I:\s+(-?[0-9.]+) LUFS',o.stderr)[-1])
def render(folder,stills=False):
    p=Path(folder)
    path=p/'master.wav'
    x,s=sf.read(path,dtype='float32')
    assert x.shape[1]==2 and np.isfinite(x).all() and np.abs(x).max()<=1 and s%FPS==0
    f=s//FPS
    total=len(x)//f
    def screen(i,n):
        end=(i+1)*f
        return frame(x[max(end-f*2,0):end],n)
    board=np.vstack([np.hstack([screen(i,360) for i in row]) for row in np.linspace(9,total-14,48).round().astype(int).reshape(8,6)])
    cv2.imwrite(str(p/'frames.jpg'),cv2.resize(board,(1080,1440),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,94])
    if stills:return
    lu=loudness(path)
    gain=min(-18-lu,20*np.log10(.89/np.abs(x).max()))
    print(path,s,len(x)/s,lu,gain,flush=True)
    dest=p/'film.mp4'
    proc=sp.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','720x720','-r',str(FPS),'-i','-','-i',str(path),'-af',f'volume={gain}dB','-ar','48000','-c:a','aac','-b:a','256k','-c:v','libx264','-threads','4','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=sp.PIPE)
    for i in range(total):proc.stdin.write(screen(i,720).tobytes())
    proc.stdin.close()
    assert proc.wait()==0
    streams=json.loads(sp.check_output(['ffprobe','-loglevel','error','-show_entries','stream=duration,nb_frames,start_time,codec_name','-of','json',str(dest)]))['streams']
    assert int(streams[0]['nb_frames'])==total and all(abs(float(v['duration'])-len(x)/s)<.03 for v in streams)
    print(streams,loudness(dest))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',nargs='+')
    parser.add_argument('--stills',action='store_true')
    a=parser.parse_args()
    for folder in a.folder:render(folder,a.stills)
