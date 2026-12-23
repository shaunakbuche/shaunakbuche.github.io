import sys,io,base64,zlib,os,json,re,numpy as np
from PIL import Image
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
# five high points for the five projects, west to east. Torna and Rajgad are two of them
dem=np.load("../dem/rajgad-torna.npy");sc=dem.shape[0]/N;pj=[];el=[]
for x,y in((-.482,-.068),(-.326,-.189),(-.104,-.221),(.025,.205),(.467,.225)):
    i,j=int((y+1)/2*N),int((x+1)/2*N);w=h[i-8:i+9,j-8:j+9];m=np.unravel_index(w.argmax(),w.shape);i,j=i-8+m[0],j-8+m[1]
    pj.append([round((j+.5)/N*2-1,4),round((i+.5)/N*2-1,4)]);r=dem[int(i*sc)-20:int(i*sc)+21,int(j*sc)-20:int(j*sc)+21]
    el.append(f"{int(round(float(r.max())/10)*10):,} m")
pj[1],pj[4]=pk["torna"],pk["rajgad"];el[1],el[4]="Torna, 1,403 m","Rajgad, 1,376 m";print(pj,el)
# one trail through the five points. Between two points it takes the cheapest way over the ground, and low ground costs more, so it keeps to the ridges
import heapq
G=256;hg=h.reshape(G,2,G,2).mean(axis=(1,3));en=(hg-hg.min())/(hg.max()-hg.min());cost=(1+14*(1-en)**2).tolist()
cell=lambda p:(min(G-1,int((p[1]+1)/2*G)),min(G-1,int((p[0]+1)/2*G)))
def leg(a,b):
    s_,t_=cell(a),cell(b);best={s_:0.0};prev={};pq=[(0.0,s_)]
    while pq:
        d,u=heapq.heappop(pq)
        if u==t_:break
        if d>best.get(u,1e18):continue
        for di in(-1,0,1):
            for dj in(-1,0,1):
                v=(u[0]+di,u[1]+dj)
                if v==u or not(0<=v[0]<G and 0<=v[1]<G):continue
                nd=d+(1.4142 if di and dj else 1.0)*(cost[u[0]][u[1]]+cost[v[0]][v[1]])/2
                if nd<best.get(v,1e18):best[v]=nd;prev[v]=u;heapq.heappush(pq,(nd,v))
    path=[t_]
    while path[-1]!=s_:path.append(prev[path[-1]])
    path.reverse();pts=np.array([[(c+.5)/G*2-1,(r+.5)/G*2-1] for r,c in path],float);pts[0]=a;pts[-1]=b
    for _ in range(8):pts[1:-1]=(pts[:-2]+2*pts[1:-1]+pts[2:])/4
    L=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(pts,axis=0).T))]);n=max(2,int(round(L[-1]/.012))+1);q=np.linspace(0,L[-1],n)
    return np.stack([np.interp(q,L,pts[:,0]),np.interp(q,L,pts[:,1])],1)
rp=[];rs=[0]
for i in range(len(pj)-1):
    g=leg(pj[i],pj[i+1]);rp+=[[round(float(x),4),round(float(y),4)] for x,y in (g if i==0 else g[1:])];rs.append(len(rp)-1)
print("route",len(rp),rs)
t=open("../build/template13.html",encoding="utf-8").read()
poster=b64(open("poster.webp","rb").read()) if os.path.exists("poster.webp") else ""
dv=[ord(c) for c in set("राजगडतोरणा१२३४५")]
R={"F4":font("../fonts/Anek.ttf",410,lat,["kern","liga"]),"F6":font("../fonts/Anek.ttf",560,lat,["kern","liga"]),
 "FD":font("../fonts/AnekDeva.ttf",500,dv,["*"]),"DATA":b64(raw),"LO":str(round(float(lo),2)),"HI":str(round(float(hi),2)),"PEAKS":json.dumps(pk),"PJ":json.dumps(pj),"ROUTE":json.dumps({"p":rp,"s":rs},separators=(",",":")),"POSTER":poster}
for i,e in enumerate(el):R[f"E{i}"]=e
for k,v in R.items():t=t.replace("{{"+k+"}}",v);print(k,len(v))
t=re.sub(r"\{\{T:([\w-]+)\}\}",lambda m:b64(open(f"img/t/{m.group(1)}.webp","rb").read()),t)
def pic(m,embed):
    p=f"img/{m.group(1)}.webp";W,H=Image.open(p).size
    return f'src="{"data:image/webp;base64,"+b64(open(p,"rb").read()) if embed else p}" width="{W}" height="{H}"'
# index.html loads the project pictures from img/; one.html carries them inside, for a copy that has to stand alone
for name,embed in(("index.html",False),("one.html",True)):
    o=re.sub(r"\{\{I:([\w-]+)\}\}",lambda m:pic(m,embed),t);assert "{{" not in o.split("<script type=\"module\">")[0],"unfilled";open(name,"w",encoding="utf-8").write(o);print(name,len(o))
