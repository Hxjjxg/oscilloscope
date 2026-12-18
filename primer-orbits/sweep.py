"""Independent intervention using a new figure. No samples from Primer."""
from tide import *
from probe import write
def sweep():
    t=np.arange(8*S)/S
    # Fixed continuous drawing, no per-cell rescheduling.
    base=rot(*[.223*z for z in seal(t*444.2,.55,.44,.99)],.1)
    turn=.77*(1-smooth((t-1)/1.98))
    width=.03+.47*smooth((t-1)/2)
    u=((110.12*t%1)<width)-width
    A=rot(.596*u*smooth((t-.84)/.47),0,turn)
    d=.09+.41*smooth((t-3.9)/2)
    B=rot(.548*(((331.6*t%1)<d)-d)*smooth((t-3.08)/.64),0,np.pi/2)
    D=rot(.28*((((493.88*t)%1)<.06)-.06)*smooth((t-6.05)/.2),0,1.25*np.pi)
    out=base+A+B+D
    scale=.8/abs(out).max()
    m=out*scale
    m*=(smooth(t/.012)*smooth((8-t)/.035))[:,None]
    sf.write(ROOT/'sweep.wav',m,S,subtype='PCM_24')
    pics=[];stats=[]
    for a in (.6,1.4,2.2,3.,3.8,4.8,6.,6.8):
        idx=slice(round(S*a),round(S*(a+.05)))
        pics.append(pane(m[idx],str(a)+' s',304,1.25))
        c=(A[idx,0]>0).astype(int)+2*(B[idx,1]>0)
        stats.append([a,*list(np.bincount(c,minlength=4)/len(c)),np.mean(D[idx,0]<0),rms(out[idx]-base[idx])])
    sheet('sweep.png',[pics[:4],pics[4:]])
    write('sweep.csv',['start','cell0','cell1','cell2','cell3','D_on','offset_rms'],stats)
    print('gain',scale)
def rms(x):return np.sqrt(np.mean(x*x))
if __name__=='__main__':sweep()
