"""Documented 2D simulation. No measured RF or internet-speed claims."""
import numpy as np

MATERIALS = {"concrete": 18., "brick": 10., "glass": 3., "wood": 5.}
FEATURES = ["log10_distance", "frequency_ghz", "tx_dbm", "gain_dbi",
            "concrete_count", "brick_count", "glass_count", "wood_count",
            "crossed_thickness_m", "line_of_sight"]

def inside(points, polygon):
    points=np.asarray(points); x,y=points.T; result=np.zeros(len(points),dtype=bool)
    for i in range(len(polygon)):
        a,b=polygon[i],polygon[i-1]
        if abs(b[1]-a[1])<1e-12: continue
        result ^= ((a[1]>y)!=(b[1]>y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
    return result

def feature_rows(plan, router, points):
    points=np.asarray(points,dtype=float); start=np.array(router)
    d=points-start; distance=np.linalg.norm(d,axis=1)
    counts=np.zeros((len(points),4)); thickness=np.zeros(len(points))
    for wall in plan["walls"]:
        a=np.array(wall["a"]); v=np.array(wall["b"])-a
        denom=d[:,0]*v[1]-d[:,1]*v[0]
        safe=np.where(abs(denom)>1e-9,denom,1)
        rel=a-start
        t=(rel[0]*v[1]-rel[1]*v[0])/safe
        u=(rel[0]*d[:,1]-rel[1]*d[:,0])/safe
        hit=(abs(denom)>1e-9)&(t>1e-7)&(t<1-1e-7)&(u>=0)&(u<1)
        counts[:,list(MATERIALS).index(wall["material"])]+=hit
        thickness+=hit*wall["thickness"]
    return np.column_stack([np.log10(np.maximum(distance,1)),np.full(len(points),plan["frequency"]),
        np.full(len(points),plan["tx_power"]),np.full(len(points),plan["gain"]),counts,thickness,(counts.sum(axis=1)==0).astype(float)]).astype(np.float32)

def baseline(x):
    reference=32.44+20*np.log10(x[:,1]) # one-metre free-space loss, frequency GHz
    return x[:,2]+x[:,3]-reference-25*x[:,0]-x[:,4:8]@np.array(list(MATERIALS.values()))

def reference(x):
    # Richer synthetic teacher. This is a simulated thickness/frequency relationship.
    return baseline(x)-x[:,8]*(3+0.8*x[:,1])-1.8*np.maximum(x[:,4:8].sum(axis=1)-1,0)

def grid(plan, size):
    xx,yy=np.meshgrid((np.arange(size)+.5)*plan["width"]/size,(np.arange(size)+.5)*plan["height"]/size)
    pts=np.column_stack([xx.ravel(),yy.ravel()])
    return pts,inside(pts,plan["boundary"])

def feasible(plan,p):
    if not inside(np.array([p]),plan["boundary"])[0]:return False
    p=np.array(p)
    for w in plan["walls"]:
        a=np.array(w["a"]);v=np.array(w["b"])-a
        t=np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-9),0,1)
        if np.linalg.norm(p-(a+t*v))<max(.18,w["thickness"]/2):return False
    return True

def score(values,mask,pts,plan):
    good=float(np.mean(values[mask]>=-67));nondead=float(np.mean(values[mask]>=-80))
    room=plan.get("priority",[])
    rm=inside(pts,room)&mask if len(room)>=3 else mask
    priority=float(np.mean(values[rm]>=-67)) if rm.any() else good
    return {"coverage":round(100*good,2),"dead_zones":round(100*(1-nondead),2),
        "priority_coverage":round(100*priority,2),"mean_rssi":round(float(values[mask].mean()),2),
        "score":round(.5*good+.3*priority+.2*nondead,6)}
