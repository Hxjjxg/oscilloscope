"""Attempt to falsify the pulse model with the actual distribution of scan points."""
from probe import *
from scipy.spatial import cKDTree
def main():
    a=read()
    photos=[];table=[];energy=[]
    for t in [53.,57.05,57.98,59.3,62.8]:
        x=clip(a,t)
        q=[fit(x,k,f,t)[0][S//10:] for k,f in enumerate(anchors[t])]
        x=x[S//10:]; residual=x-sum(q)
        state=(q[0][:,0]>0).astype(int)
        if len(q)>1:state+=2*(q[1][:,1]>0)
        cells=[]
        for i in range(2 if len(q)==1 else 4):
            part=residual[state==i]
            dst=cKDTree(part).query(residual)[0]
            cover=[np.mean(dst<tol) for tol in [.005,.01,.02]]
            table.append([t,i,len(part)/len(x),*cover])
            cells.append(pane(part,f'{i}   {100*len(part)/len(x):.1f}%',238,1.96,0,.59))
        while len(cells)<4:cells.append(pane(x[:0],'',238))
        photos.append([pane(residual,f'{t+.1:.2f}   pooled',238,1.96,0,.59),*cells])
        w=x-sum(q[:2])
        def tail(z):return np.mean(np.hypot(*z.T)>.26)
        energy.append([t,tail(w),tail(residual),1-np.mean(residual**2)/np.mean(x**2)])
    sheet('allocation.png',photos)
    write('allocation.csv',['start','cell','fraction','within_005','within_010','within_020'],table)
    write('tails.csv',['start','outside_AB','outside_ABD','removed_energy'],energy)
    # Track the fast, diagonally negative event pair independently of the seeded fits.
    rows=[]
    for i in range(850):
        t=59+.01*i; d=deriv(clip(a,t,.04))
        p=find_peaks(-np.max(d,axis=1),height=.105,distance=15)[0]
        h=np.diff(p);h=h[(h>300)&(h<465)]
        if len(h)<7:continue
        g=abs(h[:,None]-h)<5
        h=h[g[np.argmax(g.sum(1))]]
        if len(h)>=7:rows.append([t+.02,S/h.mean(),len(h)])
    write('diagonal.csv',['midpoint','D_Hz','n_intervals'],rows)
    for t in (59.1,61.5,62.8,64.7,65.65,65.85,66.05,66.25,66.45,66.65,67.05):
        r=min(rows,key=lambda r:abs(r[0]-t));print(np.round(r,3))
if __name__=='__main__':main()
