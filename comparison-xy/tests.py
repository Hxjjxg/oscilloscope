"""Two interventions. Source material for the first is the local Tide Dial FM voice."""
from library import *
import sys,cv2
sys.path.insert(0,str(root.parent/'primer-orbits'))
import tide
from breath import frame
tau=2*np.pi
def smooth(u):
    v=np.clip(u,0,1)
    return v*v*(3-2*v)
def turn(x,y,theta):
    return np.c_[x*np.cos(theta)-y*np.sin(theta),x*np.sin(theta)+y*np.cos(theta)]
def bell():
    t=np.arange(2*S)/S
    cells=[]
    for bar in [8,9]:
        y=tide.chimes(bar,t)[0]
        cells.append(y)
    return np.vstack(cells),np.array([j*2+b*.5 for j in range(2) for b,_,_ in tide.playable(8+j)])
def answers():
    front,on=bell()
    t=np.arange(len(front))/S
    def gates(lag):
        return sum(smooth((t-j-lag)/.004)*smooth((j+.123+lag-t)/.007) for j in on)
    lead=gates(0)
    late=gates(.111)
    # Responsive low voice, new material. Bends into a fifth, then turns over the bar.
    midi=np.interp(t,[0,.72,.75,1.48,1.52,1.94,2.,2.76,2.78,3.19,3.24,3.75,3.84,4],[41,41,48,48,45,45,36,36,43,43,48,48,36,36])
    ph=tau*np.cumsum(440*2**((midi-69)/12))/S
    depth=.65+.22*np.cos(tau*t*.5)
    r=.257*(1+.31*np.cos(3*ph+1.62*t)+.12*np.sin(7*ph-3*t))
    body=turn(r*np.cos(ph+.31*np.sin(2*ph)),depth*r*np.sin(ph)+.08*np.sin(4*ph+2*t),-.76*t)
    # A short, distinct downbeat and a syncopated high answer, both identical in the three backing versions
    beat=np.zeros_like(body)
    for j in (0,1.,1.75,2.,3.,3.75):
        u=np.maximum(t-j,0)
        v=tau*(48*u+1.75*(1-np.exp(-u/.018)))
        a=.45*smooth(u/.001)*np.exp(-u/.048)
        beat+=turn(a*np.cos(v),a*np.sin(v),0)
        body*=1-(.90*smooth(u/.001)*smooth((.1-u)/.065))[:,None]
    bed=body+beat
    # Add and trade use exactly the same foreground fragments.
    a=lead[:,None]*front
    return [front,bed,a+bed,a+(1-lead[:,None])*bed,late[:,None]*front+(1-late[:,None])*bed],on,lead
def radius(rate):
    t=np.arange(4*S)/S
    # Same relative phase at both endpoints, 12 beat cycles, matched carrier
    scan=246.94
    ph=scan*t
    v=ph*tau
    # offset of the radial gate modulates the individual partials
    r=.37+.124*np.cos(v)+.093*np.sin(3*v+.68)
    z=turn(r*np.cos(v)+.105*np.cos(2*v),r*np.sin(v)-.139*np.sin(2*v),.45*t)
    z-=z.mean(axis=0)
    u=(ph+.16+rate*t+.5*(3-rate)/2*t*t)%1
    return z*np.where(u<.5,1.23,.39)[:,None]
def movie(y,durations,labels,name):
    import movie as scope
    pipe=sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','672x720','-r','50','-i','-','-i',name+'.wav','-c:v','libx264','-threads','4','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','256k','-movflags','+faststart',name+'.mp4'],stdin=sp.PIPE)
    visual=y*(.81/np.max(abs(y)))
    for i in range(len(y)//960):
        end=(i+1)*960
        panel=scope.screen(visual[max(0,end-1920):end],672)
        out=np.pad(panel,((0,48),(0,0),(0,0)))
        k=np.searchsorted(np.cumsum(durations),i/50,side='right')
        cv2.putText(out,labels[k],(18,702),0,.55,(209,239,245),1,16)
        start=sum(durations[:k])
        cv2.line(out,(490,694),(490+int(162*((i-50*start)/(50*durations[k]))),694),(160,218,150),2)
        pipe.stdin.write(out.tobytes())
    pipe.stdin.close()
    assert pipe.wait()==0
def main():
    pieces,on,g=answers()
    # An intentional control on the late edits: keep the gates but cut from later inside the same notes.
    print('onsets',on)
    print('error at fully open attacks',np.max(abs((pieces[3]-pieces[0])[g==1.])))
    labels=['01   BELL    /    exposed','02   LOW PART    /    exposed','03   HEADS    +    low part','04   HEADS    /    alternate','05   LATER CUTS    /    alternate','06   RADIUS    /    fixed speed','07   RADIUS    /    accelerating']
    pieces.extend([radius(3),radius(1)])
    parts,lu,tgt=match([fade(x) for x in pieces],-20)
    z=np.vstack(parts)
    save('study',z)
    tab('study',['time','variant','before_lufs','after_lufs'],[[i*4,label,v,lufs(y)] for i,(label,v,y) in enumerate(zip(labels,lu,parts))])
    z,_=sf.read('study.wav')
    rows=[]
    for part in parts:
        row=[]
        for a in [.195,.41,.94,1.38,2.48,2.81]:
            row.append(frame(part[round(S*a):round(S*a)+1920],180))
        rows.append(np.hstack(row))
    cv2.imwrite('study.png',np.vstack(rows))
    movie(z,[4]*7,labels,'study')
if __name__=='__main__':main()
