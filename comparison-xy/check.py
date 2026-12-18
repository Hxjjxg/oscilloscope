from library import *
from breath import frame
import cv2,json
def figures():
    rows=[]
    for k,m in [('P',57.16),('P',166.1),('O',97.44),('P',274.4)]:
        a=[]
        for ext in ['.mp4','.dot.mp4']:
            cap=cv2.VideoCapture(str(src[k].with_suffix(ext)));cap.set(1,round(m*60));ok,y=cap.read();cap.release();assert ok
            a.append(cv2.resize(y,(306,306),interpolation=cv2.INTER_AREA))
        rows.append(np.hstack(a))
    cv2.imwrite('render.png',np.vstack(rows))
    rows=[]
    for k,ts in [('P',[45.5,53.45,57.15,166.09,166.24,169.92]),('O',[17.59,18.2,72.31,96.31,96.48,142.2]),('K',[5.4,9.1,15.6,19.9,24.25,28.4]),('M',[5.4,11.48,17.45,18.8,32.6,36.4]),('T',[3.2,7.4,8.02,8.4,18.6,26.4])]:
        row=[]
        for t in ts:
            x=read(k,t,.04)
            y=frame(.51*x/np.max(np.abs(x)),210)
            cv2.putText(y,f'{k}   {t:.2f}',(9,17),0,.43,(234,213,190),1,16)
            row.append(y)
        rows.append(np.hstack(row))
    cv2.imwrite('equal.png',np.vstack(rows))
def verify():
    out={}
    for name,d in [('study',28),('kites6',24),('reply',24)]:
        wave,s=sf.read(name+'.wav'); assert s==S and len(wave)==S*d
        path=name+'.mp4'
        data=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=start_time,duration,nb_frames,codec_name,avg_frame_rate','-of','json',path]))['streams']
        assert data[0]['nb_frames']==str(50*d) and all(float(r['duration'])==d for r in data)
        dec=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',path,'-vn','-f','f32le','-']),np.float32).reshape(-1,2)[:len(wave)]
        cc=[np.corrcoef(a.ravel(),b.ravel())[0,1] for a,b in zip(np.split(wave,d//4),np.split(dec,d//4))]
        assert min(cc)>.96
        out[name]=dict(streams=data,correlation=cc)
    for name in ('panel1','panel2','panel3','gaps','demod','ears','study','kites6','reply'):
        x,s=sf.read(name+'.wav')
        assert abs(x).max()<1
        out[name+'.wav']=[len(x)/s,abs(x).max()]
    Path('verified.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(out)
if __name__=='__main__':
    figures();verify()
    if '--listening' in __import__('sys').argv:
        for k in ['O','P']:
            for pos in range(0,int(sf.info(src[k]).duration),60):
                x=read(k,pos,60,24000)
                sf.write(root/(k+str(pos)+'.wav'),x*.78,24000)
