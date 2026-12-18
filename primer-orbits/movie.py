"""Raw PCM samples with bilinear deposition, 40ms exposure and phosphor-like glow."""
from scope import *
import subprocess as sp, soundfile as sf
cv2.setNumThreads(2)
def screen(a,n=960):
    x,y=(a*[1,-1]).T*(.552*n)+n/2
    i,j=np.floor(x).astype(int),np.floor(y).astype(int)
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<n-1
    d=np.zeros(n*n,np.float32)
    u,v=x-i,y-j
    for k,w in [(0,(1-u)*(1-v)),(1,u*(1-v)),(n,(1-u)*v),(n+1,u*v)]:
        np.add.at(d,j*n+i+k,w)
    d=d.reshape(n,n)
    fine=cv2.GaussianBlur(d,(7,7),.92)
    mid=cv2.resize(d,(n//4,n//4),interpolation=cv2.INTER_AREA)
    halo=cv2.GaussianBlur(mid,(9,9),1.25)
    glow=cv2.GaussianBlur(mid,(33,33),5.2)
    f=cv2.sqrt(fine)*1.45+cv2.resize(cv2.sqrt(halo)*.79+cv2.sqrt(glow)*.29,(n,n))
    return cv2.merge([cv2.convertScaleAbs(f,alpha=296,beta=17),cv2.convertScaleAbs(f,alpha=254,beta=11),cv2.convertScaleAbs(f*f,alpha=139,beta=5)])
def render():
    name=ROOT/'Tide Dial.wav'
    a,s=sf.read(name);fps=60
    proc=sp.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x960','-r',str(fps),'-i','-','-i',str(name),'-c:v','libx264','-pix_fmt','yuv420p','-crf','15','-preset','veryfast','-threads','4','-c:a','aac','-ar','48000','-b:a','320k','-movflags','+faststart',str(ROOT/'Tide Dial.mp4')],stdin=sp.PIPE)
    for i in range(len(a)*fps//s):
        end=(i+1)*s//fps
        proc.stdin.write(screen(a[max(0,end-round(.04*s)):end]).tobytes())
    proc.stdin.close()
    assert proc.wait()==0
if __name__=='__main__':render()
