"""Evidence-gated corrections after trajectory filtering, before rasterization."""
from collections import defaultdict
from itertools import combinations
import json
import numpy as np

from ..collision_constraints import bodies, overlap
from .v15_position import collisions


def clipped_tail(times, xy, samples):
    """Reject runaway depth from a shrinking *visible fraction* of a truncated box."""
    if len(times)<12 or np.max(np.diff(times))>.15:
        return
    seen = sorted((s for s in samples if times[0]-.04<=s["time_s"]<=times[-1]+.04
                   and s.get("support")=="detector_observation" and s.get("bbox_xyxy")),
                  key=lambda s:s["time_s"])
    if len(seen)<6 or abs(seen[-1]["time_s"]-times[-1])>.35:
        return
    tail = []
    for s in reversed(seen):
        x,y,r,b = s["bbox_xyxy"]
        width = s.get("image_width") or 0
        if not width or s.get("camera_id")!="front" or min(x,width-r)>.008*width:
            break
        side = x<width-r
        if tail and (tail[-1][1]!=side or tail[-1][0]-s["time_s"]>.45):
            break
        tail.append((s["time_s"],side,r-x,b))
    if len(tail)<5 or len(tail)==len(seen):
        return
    t,_,w,b = np.asarray(tail[::-1]).T
    if t[-1]-t[0]<.8 or np.median(w[-2:])>.62*np.median(w[:2]):
        return
    velocity = np.diff(xy,axis=0)/np.diff(times)[:,None]
    speed = np.linalg.norm(velocity,axis=1)
    for i in np.flatnonzero((times>=t[0]) & (times<=t[-1]-.65)):
        prev = (times[:-1]>=times[i]-.65)&(times[:-1]<times[i])
        ahead = (times[:-1]>=times[i])&(times[:-1]<times[i]+.6)
        if prev.sum()<5 or ahead.sum()<5:
            continue
        v = np.median(velocity[prev],axis=0)
        baseline = np.linalg.norm(v)
        if baseline<.4 or np.median(speed[ahead])<baseline+1.7:
            continue
        if np.percentile(speed[i:],85)<baseline+10. or times[-1]-times[i]>3.:
            continue
        # A stable or descending contact pixel contradicts the apparent rapid recession.
        if np.max(b[t>=times[i]])<.94*np.median(b[:2]):
            continue
        candidate = xy.copy()
        candidate[i:] = xy[i]+(times[i:]-times[i])[:,None]*v
        return candidate


def _contacts(states, dims):
    result = defaultdict(list)
    for index,frame in enumerate(states):
        actors = sorted((a for a in bodies(frame) if a["model"] in dims),key=lambda a:a["id"])
        for a,b in combinations(actors,2):
            hit = overlap(a,b,dims)
            if hit and hit[0]>.01:
                result[a["id"],b["id"]].append((index,*hit))
    return result


def _score(contacts):
    z = [depth for events in contacts.values() for _,depth,_ in events]
    return (max(z,default=0.),sum(z))


def _safe(previous, trial):
    if not trial.keys()<=previous.keys():
        return False
    for key,events in trial.items():
        prior = {i:d for i,d,_ in previous[key]}
        if any(depth>prior.get(i,0.)+.01 for i,depth,_ in events):
            return False
    return _score(trial)<_score(previous)


def correct_contacts(states, dims, path, stops, edge_error):
    """Treat the whole event together. Never push a parked actor or a confirmed stop."""
    tracks = defaultdict(list)
    for i,state in enumerate(states):
        for a in state["actors"]:
            if a.get("v13_parked_fallback") or a["id"] in (stops or {}):
                continue
            tracks[a["id"]].append((i,state["time_s"],a))
    before = collisions(states,dims)
    events = _contacts(states,dims)
    report = dict(before=before, clipped=[], separated=[])
    if not events:
        return report
    samples = {a["id"]:a.get("samples",[]) for a in json.loads(path.read_text(encoding="utf8"))} if path.is_file() else {}

    def try_update(updates):
        nonlocal events
        saved = []
        for actor,xy in updates:
            old = actor["position_W"]
            new = [float(xy[0]),float(xy[1]),old[2]]
            if edge_error:
                e0 = edge_error(actor)
                e1 = edge_error(dict(actor,position_W=new))
                if e1 is not None and e1>(e0 or 0.)+.025:
                    return False
            saved.append((actor,old,new))
        for a,_,p in saved:
            a["position_W"] = p
        trial = _contacts(states,dims)
        if _safe(events,trial):
            events = trial
            return True
        for a,p,_ in saved:
            a["position_W"] = p
        return False

    for aid in sorted({k for pair in events for k in pair} & tracks.keys()):
        _,times,actors = zip(*tracks[aid])
        xy = np.array([a["position_W"][:2] for a in actors],float)
        candidate = clipped_tail(np.asarray(times),xy,samples.get(aid,[]))
        if candidate is not None and try_update(zip(actors,candidate)):
            report["clipped"].append(aid)
    for pair in sorted(events):
        hits = events.get(pair)
        if not hits:
            continue
        index,depth,axis = max(hits,key=lambda x:x[1])
        if depth>.7 or any(n@axis<.8 for _,_,n in hits):
            continue
        first,last = (states[j]["time_s"] for j in (hits[0][0],hits[-1][0]))
        shares = (.5,1.,0.) if all(k in tracks for k in pair) else ((1.,) if pair[0] in tracks else (0.,))
        for share in shares:
            updates = []
            for aid,factor in zip(pair,(-share,1.-share)):
                shift = axis*factor*(depth+.015)
                if np.linalg.norm(shift)>.36:
                    continue
                for _,t,a in tracks.get(aid,[]):
                    u = max(first-t,t-last,0.)/.75
                    if u<1. and factor:
                        weight = .5*(1.+np.cos(np.pi*u))
                        updates.append((a,np.array(a["position_W"][:2])+shift*weight))
            if updates and try_update(updates):
                report["separated"].append(list(pair))
                break
    return report


def speed_evidence(t, xy, views):
    """Cross-check high world speeds against independent apparent-scale changes.

    The box ratio cancels the unknown object height. A broad noise envelope
    makes this a diagnostic only, never a reason to freeze a moving actor.
    """
    if len(t)<3 or not np.any(np.linalg.norm(np.diff(xy,axis=0),axis=1)>30*np.diff(t)):
        return
    data=[]
    for now,q,camera,view in views:
        if camera!="front":
            continue
        _,_,eye,yaw,box,_=view
        height=box[0,3]-box[0,1]
        direction=np.array([np.cos(yaw[0]),np.sin(yaw[0])])
        pos=np.array([np.interp(now,t,a) for a in xy.T])
        distance=(pos-eye[0,:2])@direction
        if height>20 and distance>5:
            data.append((now,distance,height,yaw[0]))
    residuals=[]
    data.sort()
    for i,(time,z,h,yaw) in enumerate(data):
        for end,depth,height,angle in data[i+1:]:
            if 1.<=end-time<=2. and abs(angle-yaw)<.10:
                residuals.append(abs(depth-z*h/height)/(end-time))
    if residuals:
        return dict(pairs=len(residuals), median_range_rate_disagreement_mps=float(np.median(residuals)),
                    p95_range_rate_disagreement_mps=float(np.percentile(residuals,95)))
    return dict(pairs=0)


def tire_support(states, dimensions, layer):
    """Sample actual rendered ground support at tire locations in the common frame."""
    from .v14_ground import vehicle_samples
    if not layer.is_file():
        return
    with np.load(layer) as data:
        bounds,center,rotation,support,origin = (data[k] for k in ("bounds","center","rotation","support","origin"))
    u0,u1,v0,v1=bounds
    height,width=support.shape
    results={}
    for state in states:
        for actor in state["actors"]:
            if actor["model"] not in dimensions:
                continue
            tires,_=vehicle_samples(dict(actor,dims_m=dimensions[actor["model"]]))
            uv=(tires-origin[:2]-center)@rotation.T
            col=np.rint((uv[:,0]-u0)/(u1-u0)*(width-1)).astype(int)
            row=np.rint((uv[:,1]-v0)/(v1-v0)*(height-1)).astype(int)
            valid=(row>=0)&(row<height)&(col>=0)&(col<width)
            hits=int((support[row[valid],col[valid]]>=128).sum())
            item=results.setdefault(actor["id"],dict(sites=0,supported=0,off_grid=0))
            item["sites"]+=len(tires)
            item["supported"]+=hits
            item["off_grid"]+=int((~valid).sum())
    return dict(sites=sum(v["sites"] for v in results.values()),
                supported=sum(v["supported"] for v in results.values()),actors=results)


def final_motion(states):
    from .v13_trajectory import _metrics, _pair_rows, _poses
    previous={}
    pairs=[]
    for i,frame in enumerate(states):
        for a in frame["actors"]:
            if a.get("v13_parked_fallback"):
                continue
            aid=a["id"]
            if aid in previous:
                j,t,p=previous[aid]
                if i==j+1 and frame["time_s"]>t:
                    pairs.append(_pair_rows(_poses([p,a]),np.array([t,frame["time_s"]])))
            previous[aid]=(i,frame["time_s"],a)
    return _metrics(pairs)
