import sys,io,base64,zlib,os,json,numpy as np
sys.path.insert(0,"../build")
from scipy.ndimage import gaussian_filter,map_coordinates,maximum_filter
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
b64=lambda b:base64.b64encode(b).decode()
def font(src,w,chars,feats):
    f=instancer.instantiateVariableFont(TTFont(src),{"wght":w,"wdth":100})
    o=subset.Options();o.layout_features=feats;o.flavor="woff2"
    s=subset.Subsetter(o);s.populate(unicodes=chars);s.subset(f)
    f.flavor="woff2";b=io.BytesIO();f.save(b);return b64(b.getvalue())
lat=list(range(32,127))+[0x2019,0x2018,0x201c,0x201d,0x2026,0xe9,0x2013,0xa0]
N=512
if not os.path.exists("terrain.npz"):
    h=np.load("../dem/rajgad-torna.npy")
    # calm sensor noise in flat ground, keep ridges
    s1=gaussian_filter(h,.9);s3=gaussian_filter(h,3.2)
    gy,gx=np.gradient(gaussian_filter(h,2));sl=np.hypot(gx,gy)/(16000/700)
    k=np.clip((sl-.12)/.3,0,1);k=k*k*(3-2*k);h=s3*(1-k)+s1*k
    c=np.linspace(0,h.shape[0]-1,N);Y,X=np.meshgrid(c,c,indexing="ij");h=map_coordinates(h,[Y,X],order=3)
    # sky visibility from horizon angles, 24 directions
    cell=16000/N;ao=np.zeros_like(h)
    for a in np.linspace(0,2*np.pi,24,endpoint=False):
        hz=np.zeros_like(h)
        for r in (1,2,3,4,6,8,11,15,20,27,36,48):
            yy,xx=np.meshgrid(np.arange(N)+np.sin(a)*r,np.arange(N)+np.cos(a)*r,indexing="ij")
            hz=np.maximum(hz,(map_coordinates(h,[yy,xx],order=1,mode="nearest")-h)*2.1/(r*cell))
        ao+=1-np.sin(np.arctan(hz))
    np.savez("terrain.npz",h=h,ao=ao/24)
z=np.load("terrain.npz");h,ao=z["h"],z["ao"];lo,hi=h.min(),h.max()
q=np.round((h-lo)/(hi-lo)*8191).astype(np.int32)
d=np.diff(np.diff(q,axis=1,prepend=0),axis=0,prepend=0).astype(np.int16)
a8=np.round(ao[::2,::2]*255).astype(np.int16);ad=np.diff(a8,axis=1,prepend=0).astype(np.int8)
u=d.view(np.uint8).reshape(-1,2)
raw=zlib.compress(u[:,0].tobytes()+u[:,1].tobytes()+ad.tobytes(),9)
pk={}
for n,la,lo_ in(("rajgad",18.24599,73.68219),("torna",18.27607,73.62272)):
    x=(lo_-73.647)*105.72/8;y=(18.262-la)*110.65/8;i,j=int((y+1)/2*N),int((x+1)/2*N)
    w=h[i-14:i+15,j-14:j+15];m=np.unravel_index(w.argmax(),w.shape);i,j=i-14+m[0],j-14+m[1]
    pk[n]=[round((j+.5)/N*2-1,4),round((i+.5)/N*2-1,4)];print(n,pk[n],h[i,j])
t=open("../build/template7.html",encoding="utf-8").read()
poster=b64(open("poster.webp","rb").read()) if os.path.exists("poster.webp") else ""
dv=[ord(c) for c in set("राजगडतोरणा")]
R={"F4":font("../fonts/Anek.ttf",410,lat,["kern","liga"]),"F6":font("../fonts/Anek.ttf",560,lat,["kern","liga"]),
 "FD":font("../fonts/AnekDeva.ttf",500,dv,["*"]),"DATA":b64(raw),"LO":str(round(float(lo),2)),"HI":str(round(float(hi),2)),"PEAKS":json.dumps(pk),"POSTER":poster}
for k,v in R.items():t=t.replace("{{"+k+"}}",v);print(k,len(v))
open("index.html","w",encoding="utf-8").write(t);print(len(t))
