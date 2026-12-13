"""Bounded corrections in the common world frame using observed vehicle boxes."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .v13_parked_pose import ParkedPoseEstimator, _occluded


def speed_limits(t, xy, default=30.):
    """Only relax the urban guard for sustained, directional travel."""
    velocity = np.diff(xy, axis=0) / np.diff(t)[:, None]
    caps = np.full(len(velocity), float(default))
    if np.linalg.norm(xy[-1]-xy[0]) <= default*(t[-1]-t[0]) and np.median(np.linalg.norm(velocity,axis=1)) <= default:
        return caps
    for i in np.flatnonzero(np.linalg.norm(velocity, axis=1) > default):
        lo, hi = np.searchsorted(t[:-1], [t[i]-.95, t[i]+.951])
        local = velocity[lo:hi]
        if len(local) < 5 or t[hi]-t[lo] < .85:
            continue
        median = np.median(local, axis=0)
        speed = np.linalg.norm(median)
        if default < speed <= 60 and np.linalg.norm(xy[hi]-xy[lo]) > default*(t[hi]-t[lo]) and np.mean(np.linalg.norm(local-median, axis=1) < 3.) >= .8:
            caps[i] = speed + 3.
    return caps


def reliability(box, size, camera, distance, score):
    w, h = box[2:]-box[:2]
    border = min(*box[:2], *(np.asarray(size)-box[2:]))
    if min(w, h) < 22 or border < 5:
        return 0.
    relative = abs((box[0]+box[2])/size[0]-1)
    return (min(1., h/115.) * min(1., 25./max(distance, 1.)) *
            (1.-.45*relative**2) * (1. if camera == "front" else .72) *
            np.clip(score, .1, 1.))


def observations(states, path, dimensions):
    if not dimensions or not path.is_file() or len(states) < 2:
        return {}
    config = Path(__file__).resolve().parents[3]/"configs"
    if not (config/"multicam-optical-candidates.json").exists():
        return {}
    times = [s["time_s"] for s in states]
    ego = [s["ego_position_W"] for s in states]
    fit = ParkedPoseEstimator(config, times, ego, [s["ego_yaw_rad"] for s in states], {})
    tracks = json.loads(path.read_text(encoding="utf8"))
    by_frame = defaultdict(list)
    for track in tracks:
        for s in track.get("samples", []):
            if s.get("frame_id") and times[0] <= s["time_s"] <= times[-1]:
                by_frame[s["frame_id"]].append(dict(s, local_track_id=track["id"]))
    result = defaultdict(list)
    for track in tracks:
        for s in track.get("samples", []):
            cam, t = s.get("camera_id"), s["time_s"]
            if (cam not in fit.calibration or not times[0] <= t <= times[-1]
                    or s.get("support") != "detector_observation" or not s.get("bbox_xyxy")):
                continue
            size = fit.calibration[cam][-1]
            box = np.asarray(s["bbox_xyxy"], float)
            if [s.get("image_width"), s.get("image_height")] != size or _occluded(
                    box, by_frame[s.get("frame_id")], {track["id"]}):
                continue
            idx = np.argmin(np.abs(fit.times-t))
            p = np.asarray(s["position_W"][:2])
            q = reliability(box, size, cam, np.linalg.norm(p-fit.positions[idx,:2]), s.get("quality") or .5)
            if q:
                result[track["id"]].append((t, q, cam, fit._view_group(cam, [(t, box)])))
    return result


def confidence(t, rows):
    if not rows:
        return np.ones(len(t))
    return .35 + np.maximum.reduce([q*np.exp(-.5*((t-now)/.115)**2) for now,q,_,_ in rows])


def refine(t, poses, actors, rows, dims, edge_error, diagnostics):
    """One robust translation per contiguous section. Preserve velocities and heading."""
    if not rows or not dims:
        return
    data = []
    for now, q, cam, view in rows:
        if not t[0] <= now <= t[-1]:
            continue
        x, y, yaw = [np.interp(now, t, a) for a in poses.T]
        p = np.array([x, y, actors[np.argmin(abs(t-now))]["position_W"][2]])
        def residual(offset):
            return ParkedPoseEstimator._error(p+offset, yaw, dims, {cam:view})[0][0,:2]
        err = residual(0.)
        jac = np.column_stack([(residual(axis*.05)-err)/.05 for axis in np.eye(3)[:2]])
        data.append((err, jac, q, cam))
    if not data:
        return
    e, j, q, cams = zip(*data)
    e, j, q = map(np.asarray, (e, j, q))
    r = np.linalg.norm(e, axis=1)
    diagnostics["before"].extend(r.tolist())
    shift = np.zeros(2)
    if len(e) >= 4 and q.sum() > 1. and np.median(r) < .7:
        w = q / (1.+(r/.24)**2)
        a = j.reshape(-1,2)
        h = a.T * w.repeat(2)
        delta = -np.linalg.solve(h@a + np.eye(2)*.015*w.sum(), h@e.ravel())
        delta *= min(1., .35/max(np.linalg.norm(delta), 1e-8))
        trial = np.linalg.norm(e+j@delta, axis=1)
        if (np.median(trial) < np.median(r) and all(
                np.mean(trial[np.array(cams)==c]) <= np.mean(r[np.array(cams)==c])+.005 for c in set(cams))):
            shift = delta
            if edge_error:
                for actor, pose in zip(actors, poses):
                    z = actor["position_W"][2]
                    old = edge_error(dict(actor, position_W=[*pose[:2],z], yaw_rad=pose[2]))
                    new = edge_error(dict(actor, position_W=[*(pose[:2]+shift),z], yaw_rad=pose[2]))
                    if new is not None and new > (old or 0.)+.01:
                        shift = np.zeros(2)
                        break
    poses[:,:2] += shift
    diagnostics["linearized_after"].extend(np.linalg.norm(e+j@shift, axis=1).tolist())
    diagnostics["shift_m"].append(float(np.linalg.norm(shift)))


def collisions(states, dimensions):
    from itertools import combinations
    from ..collision_constraints import bodies, overlap
    depths = []
    for state in states:
        known = [a for a in bodies(state) if a["model"] in dimensions]
        depths.append(max((hit[0] for a,b in combinations(known, 2)
                           if (hit := overlap(a,b,dimensions))), default=0.))
    return dict(frames=sum(int(d > .1) for d in depths), max_m=float(max(depths,default=0.)))
