import math,io,urllib.request,numpy as np,sys
from PIL import Image,ImageDraw
Z=13
def tile(lat,lon,z):
    n=2**z;return (lon+180)/360*n,(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n
def grab(lat,lon,km,N=700):
    x,y=tile(lat,lon,Z);res=40075.017*math.cos(math.radians(lat))/2**Z/256 # km/px
    half=km/2/res; px,py=x*256,y*256
    x0,x1=int((px-half)//256),int((px+half)//256);y0,y1=int((py-half)//256),int((py+half)//256)
    M=np.zeros(((y1-y0+1)*256,(x1-x0+1)*256))
    for ty in range(y0,y1+1):
        for tx in range(x0,x1+1):
            d=urllib.request.urlopen(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{tx}/{ty}.png",timeout=40).read()
            a=np.asarray(Image.open(io.BytesIO(d)).convert("RGB")).astype(float)
            M[(ty-y0)*256:(ty-y0+1)*256,(tx-x0)*256:(tx-x0+1)*256]=a[...,0]*256+a[...,1]+a[...,2]/256-32768
    ox,oy=px-half-x0*256,py-half-y0*256
    im=Image.fromarray(M.astype(np.float32)).transform((N,N),Image.EXTENT,(ox,oy,ox+2*half,oy+2*half),Image.BICUBIC)
    return np.asarray(im).astype(float)
if __name__=="__main__":
    S=[]
    for name,lat,lon,km in [("rajgad-torna",18.262,73.647,16),("harishchandragad",19.388,73.777,14),("raigad",18.234,73.441,12),("kalsubai-ratangad",19.55,73.71,20)]:
        h=grab(lat,lon,km);np.save(name+".npy",h)
        d=km*1000/700;gy,gx=np.gradient(h,d);z=1.6
        n=np.stack([-gx*z,-gy*z,np.ones_like(h)],-1);n/=np.linalg.norm(n,axis=-1,keepdims=True)
        s=np.clip(n@np.array([-.6,-.55,.58]),0,1)
        im=Image.fromarray((s*255).astype("uint8"));print(name,h.min(),h.max());S.append(im)
    W=Image.new("L",(1410,1410),255)
    for i,im in enumerate(S): W.paste(im,((i%2)*710,(i//2)*710))
    W.save("shade.jpg",quality=88)
