"""Bound the display footprint using the exact v13 render's edge profile."""
from collections import defaultdict
import copy
import numpy as np
from ..collision_constraints import audit, axes, bodies, overlap
from ..junctions import inside


class ObservedEdges:
    def __init__(self, path, road):
        rows = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
        self.s, self.right, self.left = (rows[k] for k in ("station","right","left"))
        self.initial = np.c_[rows["v12_right"], rows["v12_left"]]
        self.slopes = np.column_stack([np.gradient(edge,self.s) for edge in (self.right,self.left)])
        reference = road["reference_line"]
        vertices = np.asarray(reference["points_W_xy"], float)
        s = reference.get("station_origin_m", 0.) + np.r_[0., np.cumsum(
            np.linalg.norm(np.diff(vertices,axis=0),axis=1)
        )]
        if (self.s.size < 2 or np.any(np.diff(self.s)<=0) or not np.isfinite(
            np.c_[self.s,self.left,self.right]).all() or np.any(self.right>=self.left)
                or self.s[0] < s[0]-.01 or self.s[-1] > s[-1]+.01):
            raise ValueError("Incompatible v13 edge profile and road reference")
        self.points = np.column_stack([np.interp(self.s,s,column) for column in vertices.T])
        self.segments = np.diff(self.points,axis=0)
        self.length2 = np.maximum(np.sum(self.segments**2,axis=1),1e-12)
        tangents = np.gradient(self.points,axis=0)
        self.tangents = tangents/np.maximum(np.linalg.norm(tangents,axis=1,keepdims=True),1e-8)

    def locate(self, xy):
        delta = np.asarray(xy)-self.points[:-1]
        progress = np.sum(delta*self.segments,axis=1)/self.length2
        u = np.clip(progress,0,1)
        residual = delta-u[:,None]*self.segments
        i = int(np.argmin(np.sum(residual**2,axis=1)))
        if (i==0 and progress[i]<0) or (i==len(u)-1 and progress[i]>1):
            return None
        mix = u[i]
        tangent = (1-mix)*self.tangents[i]+mix*self.tangents[i+1]
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1],tangent[0]])
        d = float(residual[i] @ normal)
        right = (1-mix)*self.right[i]+mix*self.right[i+1]
        left = (1-mix)*self.left[i]+mix*self.left[i+1]
        prior = (1-mix)*self.initial[i]+mix*self.initial[i+1]
        slope = (1-mix)*self.slopes[i]+mix*self.slopes[i+1]
        return d, right, left, tangent, normal, prior, slope


def footprint(actor, edges, dimensions):
    point = edges.locate(actor["position_W"][:2])
    if point is None:
        return None
    d, right, left, tangent, normal, prior, slope = point
    half = float(np.abs(axes(actor["yaw_rad"]) @ normal)
                 @ (np.asarray(dimensions[actor["model"]][:2])/2))
    return d, right, left, half, tangent, normal, prior, slope


def _smooth(values, times):
    dt = np.abs(times[:,None]-times)
    weights = np.exp(-.5*(dt/.23)**2)*(dt<=.72)
    return (weights @ values)/weights.sum(axis=1)[:,None]


def _worse_overlap(old, new, other, dimensions):
    initial = overlap(old,other,dimensions)
    final = overlap(new,other,dimensions)
    return bool(final and final[0] > max(.10,(initial[0]+.01) if initial else .10))


def constrain_to_edges(states, road, edges_path, dimensions):
    edges = ObservedEdges(edges_path,road)
    result = copy.deepcopy(states)
    tracks = defaultdict(list)
    for i, frame in enumerate(result):
        for actor in frame["actors"]:
            tracks[actor["id"]].append((i,actor))
    adjusted = []
    evaluations = []
    blocked = 0
    for aid, rows in tracks.items():
        if any(a.get("frozen_lead") for _,a in rows):
            continue
        for group in np.split(np.arange(len(rows)),
                              np.flatnonzero(np.diff([i for i,_ in rows])>1)+1):
            if group.size<3:
                continue
            section = [rows[j] for j in group]
            times = np.array([result[i]["time_s"] for i,_ in section])
            positions = np.asarray([a["position_W"][:2] for _,a in section])
            proposals = np.zeros((len(section),3))
            modes = [None]*len(section)
            for k,(i,a) in enumerate(section):
                point = footprint(a,edges,dimensions)
                if point is None or inside(road,a["position_W"]):
                    continue
                d,right,left,half,tangent,normal,prior,slope = point
                if left-right < 2*half+.3:
                    continue
                side = 1 if abs(d-left) < abs(d-right) else -1
                edge = left if side==1 else right
                fallback_edge = abs(edge-prior[1 if side==1 else 0]) < .04
                nearby = abs(times-times[k]) <= .65
                sample = positions[nearby]
                duration = np.ptp(times[nearby])
                span = np.linalg.norm(np.ptp(sample,axis=0))
                curb_tangent = tangent+normal*slope[1 if side==1 else 0]
                alignment = np.arctan2(curb_tangent[1],curb_tangent[0])-a["yaw_rad"]
                alignment = (alignment+np.pi/2)%np.pi-np.pi/2
                parked = (duration>=.85 and span<.62 and abs(alignment)<np.radians(38)
                          and (a.get("parked_pose_supported") or side*(d-edge)>-.25)
                          and abs(d-edge)<2.65)
                if parked:
                    # Keep the parked footprint on the supported side of the curb.
                    target = edge-side*(dimensions[a["model"]][1]/2+.12)
                    shift = np.clip(target-d,-1.05,1.05)*(.58 if fallback_edge else .82)
                    proposals[k,2] = np.clip(alignment,-.24,.24)*.70
                    modes[k] = "parked"
                else:
                    target = np.clip(d,right+half+.07,left-half-.07)
                    error = target-d
                    gain = np.clip((abs(error)-.06)/.55,0,1)
                    shift = np.clip(error,-1.45,1.45)*gain*(.72 if fallback_edge else .90)
                    modes[k] = "moving"
                proposals[k,:2] = normal*shift
            offsets = _smooth(proposals,times)
            limits = np.ones(len(section))

            def candidate(actor, offset):
                return dict(actor,
                            position_W=(np.asarray(actor["position_W"])+np.r_[offset[:2],0.]).tolist(),
                            yaw_rad=float(actor["yaw_rad"]+offset[2]))

            def error(point, mode, actor):
                d,r,l,h,*_ = point
                if mode=="moving":
                    return max(0.,r-d+h,d+h-l)
                curb = l if abs(d-l)<abs(d-r) else r
                outward = 1 if curb==l else -1
                return abs(outward*(d-curb)+dimensions[actor["model"]][1]/2+.12)

            def accepted(k, offset):
                i,actor = section[k]
                mode = modes[k]
                if mode is None:
                    return np.linalg.norm(offset) < 1e-8
                new = candidate(actor,offset)
                point = footprint(new,edges,dimensions)
                return (point is not None and error(point,mode,actor)
                        <= error(footprint(actor,edges,dimensions),mode,actor)+.003
                        and not any(_worse_overlap(actor,new,b,dimensions)
                                    for b in bodies(result[i]) if b["id"]!=aid))

            for k,mode in enumerate(modes):
                if mode!="parked":
                    offsets[k,2] = 0.
                for gain in (1.,.75,.5,.25,0.):
                    if accepted(k,offsets[k]*gain):
                        limits[k] = gain
                        break
                else:
                    limits[k] = 0.
                if limits[k]<1. and np.any(abs(offsets[k])>.005):
                    blocked += 1
            # Reduce the entire neighborhood of a rejected frame. Per-frame
            # rejection otherwise appears as a sharp lateral displacement.
            dt = abs(times[:,None]-times)
            taper = np.clip(dt/.50,0,1)
            taper = taper*taper*(3-2*taper)
            limits = np.min(limits[None,:]+(1-limits[None,:])*taper,axis=1)
            offsets *= limits[:,None]
            changes = np.linalg.norm(np.diff(offsets[:,:2],n=2,axis=0),axis=1)
            max_change = float(np.max(changes))
            if max_change > .033:
                offsets *= .033/max_change
            for gain in (1.,.75,.5,.25,0.):
                if all(accepted(k,offset*gain) for k,offset in enumerate(offsets)):
                    break
            for k,(i,a) in enumerate(section):
                mode = modes[k]
                if mode is None:
                    continue
                old = dict(a)
                new = candidate(a,offsets[k]*gain)
                before_error = error(footprint(old,edges,dimensions),mode,old)
                after_error = error(footprint(new,edges,dimensions),mode,old)
                evaluations.append((mode,before_error,after_error))
                if np.linalg.norm(np.asarray(new["position_W"])-old["position_W"])>.001 or abs(new["yaw_rad"]-old["yaw_rad"])>.001:
                    a.update(new,position_before_v13_edges_W=old["position_W"],v13_edge_mode=mode)
                    adjusted.append(dict(time_s=float(times[k]),id=aid,mode=mode,
                                         position_shift_m=float(np.linalg.norm(np.asarray(new["position_W"])-old["position_W"]))))
    metrics = {}
    for mode in ("moving","parked"):
        rows = [(a,b) for cat,a,b in evaluations if cat==mode]
        metrics[mode] = dict(evaluated=len(rows), above_25cm=[sum(int(v[k]>.25) for v in rows) for k in (0,1)],
                             mean_error_m=np.mean(rows,axis=0).tolist() if rows else [0.,0.])
    return result, dict(**metrics, changed_samples=adjusted, limited_by_overlap_or_edge_fit=blocked,
                        overlap_before=audit(states,dimensions)["overlapping_pair_frames"],
                        overlap_after=audit(result,dimensions)["overlapping_pair_frames"])
