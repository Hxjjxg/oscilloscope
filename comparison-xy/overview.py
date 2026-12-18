from library import *
import cv2
for k in src:
 cap=cv2.VideoCapture(str(src[k].with_suffix(".mp4")))
 n=int(cap.get(7))
 rows=[]
 for i in range(48):
  j=int(n*(i+.46)/48)
  cap.set(1,j);ok,m=cap.read();assert ok
  z=cv2.resize(m,(150,150),interpolation=cv2.INTER_AREA)
  cv2.putText(z,'%.2f'%(j/60),(3,14),0,.39,(255,233,215),1,16);rows.append(z)
 cv2.imwrite(k+'.jpg',np.vstack([np.hstack(rows[i:i+8]) for i in range(0,48,8)]))
 cap.release()
