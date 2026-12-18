"""A 12 s phrase and a literal loop as a control. No input samples."""
from tests import *
t=np.arange(S*4)/S
hz=lambda n:440*2**((n-69)/12)
def folio():
    def petal(u,f,theta,v):
        p=tau*f*(u+.0018*(1-np.exp(-u/.025)))
        # An inward curl unfolds on the top note
        h=1+.13*np.exp(-u/.052)*np.sin(4*p)
        return turn(h*(np.cos(p)-.45*np.cos(2*p+v)),.76*np.sin(p)+.46*np.sin(2*p+v),theta+.47*np.sin(u*6))
    solo=np.zeros((len(t),2))
    mask=np.zeros(len(t))
    events=[(.125,62,-.95),(.5,65,-.47),(.875,69,.18),(1.125,72,.62),(1.75,69,.12),(2.375,67,-.26),(2.75,65,-.56),(3,64,-.87)]
    for j,n,rot in events:
        u=np.maximum(t-j,0)
        a=.38*smooth(u/.003)*np.exp(-u/.235)*smooth((.49-u)/.25)
        solo+=a[:,None]*petal(u,hz(n),rot,1.12*u)
        mask+=smooth((t-j+.009)/.009)*smooth((j+.163-t)/.045)
    quiet=np.zeros_like(solo)
    # A first reply, a low plucked pickup and a delayed high echo
    for j,n in [(0,38),(1.5,41),(2,36),(3.5,33)]:
        u=np.maximum(t-j,0)
        quiet+=petal(u,hz(n),.5,0)*(.247*smooth(u/.005)*np.exp(-u/.12))[:,None]
    a=solo+quiet+.18*np.roll(solo,round(.375*S),axis=0)
    b=np.zeros_like(a)
    rng=np.random.default_rng(125)
    for j,n,end in [(0,38,.47),(.69,50,.87),(1,38,1.25),(1.25,41,1.72),(1.74,45,2),(2,36,2.38),(2.5,48,2.77),(2.9,36,3.25),(3.25,33,3.72),(3.75,45,3.99)]:
        u=np.maximum(t-j,0)
        p=tau*hz(n)*(u+.007*(1-np.exp(-u/.023)))
        y=turn(np.cos(p)+.38*np.sin(3*p+6*u),np.sin(p)+.28*np.sin(6*p)*np.exp(-u/.25),1.3*t)
        b+=y*(.325*smooth(u/.006)*smooth((end-t)/.035)*np.exp(-u/.56))[:,None]
    for j in [0,.75,1.5,2,2.5,3.75]:
        u=np.maximum(t-j,0)
        p=tau*(49*u+2.1*(1-np.exp(-u/.019)))
        b+=turn(np.cos(p),np.sin(p),.1)*(.55*smooth(u/.001)*np.exp(-u/.067))[:,None]
    for j in [.25,.625,1,1.5,1.625,2.25,2.625,3,3.25,3.375,3.625,3.875]:
        u=np.maximum(t-j,0)
        noise=signal.sosfilt(signal.butter(2,5600,fs=S,btype='high',output='sos'),rng.normal(size=len(t)))
        sn=j in (1,3)
        y=.042*noise if not sn else .13*noise+.19*np.sin(tau*188*u)
        b+=turn(y,.34*y,-.74)*(smooth(u/.002)*np.exp(-u/(.05 if sn else .014)))[:,None]
    b+=.37*solo
    # Longer answer. Slow down on the final D.
    p=tau*np.cumsum(hz(np.interp(t,[0,1.29,1.46,2.22,2.35,3.13,3.24,3.32,4],[46,46,41,41,45,45,50,50,50])))/S
    phi=(p/tau+.14+t+2*t*t-t**3/3)%1
    v=smooth((3.5-t)/.35)*smooth(t/.7)
    r=1+.42*v*np.tanh(11*np.sin(tau*phi))
    c=turn(np.cos(p)-.45*np.cos(2*p),.76*np.sin(p)+.46*np.sin(2*p),t*1.54)
    c*=((.235+.12*smooth((t-3.18)/.1))*r*smooth((4-t)/.55))[:,None]
    c+=.55*solo
    def join(other):
        return fade(mask[:,None]*solo+(1-mask[:,None])*other)
    return [join(y) for y in (a,b,c)],mask
if __name__=='__main__':
    parts,mask=folio()
    control=np.vstack([parts[0]]*3)
    piece=np.vstack(parts)
    pair,lu,target=match([control,piece],-20)
    save('reply',np.vstack(pair))
    data,s=sf.read('reply.wav')
    z=data[12*S:].reshape(3,-1,2)
    rows=[]
    for i in [1,2]:
        for typ,m in [('held',mask==1),('free',mask==0)]:
            err=np.max(np.abs(z[i,m]-z[0,m]))
            rows.append([i*4,typ,m.mean(),err])
            if typ=='held':assert err==0
    tab('reply',['start','region','fraction','max_delta'],rows)
    print(lu,target,rows)
    movie(data,[4]*6,['A   /   LOOP   '+str(i) for i in (1,2,3)]+['A   /   SEED','B   /   BASS','C   /   RETURN'],'reply')
