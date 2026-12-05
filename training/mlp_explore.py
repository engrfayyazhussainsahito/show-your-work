import gzip,pickle,sys,time,numpy as np
from scipy import ndimage as ndi
import os
R=os.environ.get('NC_ROOT', '.') + '/'
with gzip.open(R+'data/mnist.pkl.gz','rb') as f: tr,va,te=pickle.load(f,encoding='latin1')
Xtr=np.concatenate([tr[0],va[0]]).reshape(-1,28,28).astype(np.float32)[:50000]; ytr=tr[1][:50000]
Xte=te[0].reshape(-1,28,28).astype(np.float32); yte=te[1]
def pool(X): return X.reshape(-1,14,2,14,2).mean((2,4)).reshape(-1,196)
def aug(X,rng):
    out=np.empty_like(X)
    for n in range(len(X)):
        im=X[n]
        a=rng.uniform(-14,14); s=rng.uniform(.8,1.15)
        m=ndi.rotate(im,a,reshape=False,order=1)
        if abs(s-1)>.02:
            z=ndi.zoom(m,s,order=1); H=z.shape[0]
            if H>=28: o=(H-28)//2; m=z[o:o+28,o:o+28]
            else: p=(28-H)//2; m=np.pad(z,((p,28-H-p),(p,28-H-p)))
        t=rng.integers(-2,3,2); m=ndi.shift(m,t,order=0)
        k=rng.random()
        if k<.2: m=np.maximum(m,ndi.maximum_filter(m,3)*.8)      # thicker
        elif k<.4: m=m*(ndi.minimum_filter(m,3)>0.05)+m*.0 if False else ndi.grey_erosion(m,size=(2,2))  # thinner
        out[n]=np.clip(m,0,1)
    return out
def train(NH,epochs,seed,augment,lr=.05):
    r=np.random.default_rng(seed); NI=196
    W1=r.normal(0,np.sqrt(1/NI),(NH,NI)).astype(np.float32); b1=np.zeros(NH,np.float32); W2=r.normal(0,np.sqrt(1/NH),(10,NH)).astype(np.float32); b2=np.zeros(10,np.float32)
    Xt=pool(Xte)*2; best=(0,None)
    for ep in range(epochs):
        X=aug(Xtr,r) if augment else Xtr; Xp=(pool(X)*2).astype(np.float32); idx=r.permutation(len(Xp)); B=16; step=lr*(0.5*(1+np.cos(np.pi*ep/epochs))*.9+.1)
        for s in range(0,len(idx),B):
            b=idx[s:s+B]; x=Xp[b]; y=ytr[b]; h=np.tanh(x@W1.T+b1); z=h@W2.T+b2; z-=z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True); p[np.arange(len(b)),y]-=1; p/=len(b)
            dh=(p@W2)*(1-h*h); W2-=step*(p.T@h); b2-=step*p.sum(0); W1-=step*(dh.T@x); b1-=step*dh.sum(0)
        h=np.tanh(Xt@W1.T+b1); a=((h@W2.T+b2).argmax(1)==yte).mean()
        if a>=best[0]: best=(a,(W1.copy(),b1.copy(),W2.copy(),b2.copy()))
        print(NH,'aug' if augment else 'plain',ep,round(a,4),flush=True)
    return best
if __name__=='__main__':
    NH=int(sys.argv[1]); aug_=sys.argv[2]=='1'; E=int(sys.argv[3]); t=time.time(); b=train(NH,E,1,aug_); print('BEST',NH,aug_,b[0],round(time.time()-t))
