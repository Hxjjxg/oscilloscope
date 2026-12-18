from pathlib import Path
import numpy as np, cv2
ROOT=Path(__file__).resolve().parent
def pane(a,title='',n=300,zoom=1, tint=0, dwell=1):
    x,y=(a*[1,-1]).T*(.477*n*zoom)+n/2
    i=np.floor(x).astype(int); j=np.floor(y).astype(int)
    v=(i>=0)&(i+1<n)&(j>=0)&(j+1<n)
    i,j,fx,fy=i[v],j[v],x[v]-i[v],y[v]-j[v]
    m=i+j*n
    d=sum(np.bincount(m+o,weights=w,minlength=n*n) for o,w in [(0,(1-fx)*(1-fy)),(1,fx*(1-fy)),(n,fy*(1-fx)),(n+1,fx*fy)]).astype('float32').reshape(n,n)
    d*=dwell
    g=cv2.GaussianBlur(d,(0,0),max(.58,n/1100))
    b=cv2.GaussianBlur(cv2.resize(g,(n//4,n//4),interpolation=cv2.INTER_AREA),(0,0),2.4)
    l=np.sqrt(np.minimum(g*0.46,4))+0.48*np.sqrt(cv2.resize(b,(n,n)))
    col=np.array([.95,.82,.29] if tint==0 else [.35,.68,1.],np.float32)
    img=np.minimum(255,(l[:,:,None]*col+np.maximum(l[:,:,None]-.75,0)*.57)*232+[18,12,6]).astype('uint8')
    if title: cv2.putText(img,title,(10,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(217,224,226),1,cv2.LINE_AA)
    return img
def sheet(path,rows):
    cv2.imwrite(str(ROOT/path),np.vstack([np.hstack(row) for row in rows]))
