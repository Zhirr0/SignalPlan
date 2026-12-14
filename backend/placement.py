"""A cell at row r and column c means an installation at (c+.5, r+.5) m."""
import numpy as np
from .simulation import MATERIALS,inside

def mesh(n):
    axis=(np.arange(n)+.5)*16/n
    return np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)

CELLS=mesh(16)
PIXELS=mesh(32)

def distance(points,a,b):
    a=np.array(a);v=np.array(b)-a
    t=np.clip(((points-a)*v).sum(1)/max(v@v,1e-12),0,1)
    return np.linalg.norm(points-a-t[:,None]*v,axis=1)

def allowed(p,points=CELLS):
    ok=inside(points,p["boundary"])
    for wall in p["walls"]:
        ok &= distance(points,wall["a"],wall["b"])>max(.18,wall["thickness"]/2)
    for poly in p.get("excluded",[]):
        ok &= ~inside(points,poly)
        for a,b in zip(poly,poly[1:]+poly[:1]):
            ok &= distance(points,a,b)>1e-6
    return ok

def encode(p):
    x=np.zeros((11,1024),np.float32)
    x[0]=inside(PIXELS,p["boundary"])
    for w in p["walls"]:
        hit=distance(PIXELS,w["a"],w["b"])<=max(.36,w["thickness"]/2)
        x[1+list(MATERIALS).index(w["material"]),hit]=1
        x[5,hit]=np.maximum(x[5,hit],w["thickness"])
    mask=allowed(p)
    x[6]=np.repeat(np.repeat(mask.reshape(16,16),2,0),2,1).ravel()
    x[7]=x[0]*inside(PIXELS,p["priority"]) if p.get("priority") else x[0]
    x[8:]=np.array([(p["tx_power"]-10)/20,(p["frequency"]-2.4)/3.6,p["gain"]/10])[:,None]
    return x.reshape(11,32,32),mask

def rank(scores,mask):
    result=[]
    for i in np.argsort(-np.asarray(scores),kind="stable"):
        if mask[i] and all(np.linalg.norm(CELLS[i]-CELLS[j])>=2 for j in result):
            result.append(int(i))
        if len(result)==3:break
    return result
