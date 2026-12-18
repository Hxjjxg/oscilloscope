"""Matched v4 comparisons and a short arrangement using the two six-position orders."""
from tests import *
from v4_probe import src
import json
def panels():
    keys=[('V',32),('O',96),('T',8),('P',54),('M',18.75),('K',15.484),('V',58)]
    parts,lu,target=match([fade(read(k,t,4)) for k,t in keys])
    save('v4_mix',np.vstack(parts))
    tab('v4_mix',['pos','id','source_time','input_LUFS','LUFS'],[[i*4,k,t,l,target] for i,((k,t),l) in enumerate(zip(keys,lu))])
    cap=cv2.VideoCapture(str(src['V'].with_suffix('.mp4')))
    rows=[]
    for ts in [[2.2,4.1,5.4,7.3,8.5,10.34],[12.3,14.15,15.5,17.3,18.56,19.8],[20.1,21.4,23.8,25.7,28.25,31.55],[32.55,33.45,34.50,35.45,36.50,37.45],[39.6,40.5,43.7,46.8,49.4,51.7],[52.1,54.6,56.4,57.9,58.3,60.6],[62.02,63.65,64.12,65.25,68.5,70.3]]:
        row=[]
        for t in ts:
            cap.set(1,round(t*60)); ok,y=cap.read();assert ok
            x=cv2.resize(y,(202,202),interpolation=cv2.INTER_AREA)
            cv2.putText(x,'%.2f'%t,(7,18),0,.46,(224,220,189),1,16);row.append(x)
        rows.append(np.hstack(row))
    cap.release();cv2.imwrite('V.jpg',np.vstack(rows))
def video():
    z,s=sf.read('v4_turn.wav')
    assert s==S
    a,b,c=np.split(z,3)
    # Exchange the order on selected notes. Envelope and rests are intentional.
    t=np.arange(len(a))/S
    val=np.zeros(len(t)); env=val.copy()
    groups=[(0,2,0),(2,1,1),(3,2,0),(5,2,1),(7,1,0),(8,2,0),(10,1,1),(12,1,0),(13,2,1),
            (16,2,0),(18,1,1),(19,2,0),(21,2,1),(23,1,0),(24,1,1),(25,1,0),(26,1,1),(28,3,0),
            (32,4,1),(36,2,0),(38,2,1),(40,1,0),(41,1,1),(42,1,0),(43,1,1),(44,1,0),(45,1,1),(46,2,0)]
    for j,n,k in groups:
        u=t-j*.125; d=n*.125
        w=smooth(u/.003)*smooth((d-u)/(.024 if n==1 else .047))
        amp=(1.15 if k else 1.)*(.52+.48*np.exp(-np.maximum(u,0)/.056))
        if k:val+=w*amp
        else:env+=w*amp
    extra=env[:,None]*a+val[:,None]*c
    continuous,_=sf.read('v4_continuous.wav')
    pieces,lu,target=match([a,b,c,extra,continuous],-21)
    save('v4_order',np.vstack(pieces))
    z,s=sf.read('v4_order.wav')
    labels=['01   /   AROUND','02   /   ONE BLADE','03   /   ACROSS','04   /   EXCHANGE','05   /   CONTINUOUS']
    movie(z,[6]*5,labels,'v4_order')
    tab('v4_order',['case','t','LUFS'],[(k,i*6,lufs(q)) for i,(k,q) in enumerate(zip(labels,np.split(z,5)))])
    rows=[]
    for q in np.split(z,5):
        row=[]
        for t in [.06,.32,1.48,2.82,4.16,5.29]:
            img=frame(q[round(t*S):round(t*S)+1920]*1.45,175)
            cv2.putText(img,'%.2f'%t,(6,19),0,.43,(222,224,190),1,16)
            row.append(img)
        rows.append(np.hstack(row))
    cv2.imwrite('v4_order.png',np.vstack(rows))
    r=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=start_time,duration,nb_frames,codec_name','-of','json','v4_order.mp4']))['streams']
    assert r[0]['nb_frames']=='1500' and all(float(q['duration'])==30 for q in r)
    dec=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i','v4_order.mp4','-vn','-f','f32le','-']),np.float32).reshape(-1,2)[:len(z)]
    print([np.corrcoef(u.ravel(),v.ravel())[0,1] for u,v in zip(np.split(z,5),np.split(dec,5))])
if __name__=='__main__':
    panels()
    video()
