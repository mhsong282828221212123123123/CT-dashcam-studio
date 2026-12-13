"""Stabilize world-space GLB tracks after road-edge placement."""
from collections import Counter, defaultdict
from copy import deepcopy
import json

import numpy as np

from .v15_position import observations, confidence, refine, speed_limits


MAX_SPEED = 30.0
MAX_MISSING_S = 0.30
MAX_HANDOFF_YAW = np.radians(45)
BURST_EXIT_SPEED = 17.0


def _handoffs(path, active):
    switches = defaultdict(list)
    if not path.is_file():
        return switches
    for track in json.loads(path.read_text(encoding="utf-8")):
        if track["id"] not in active:
            continue
        samples = sorted(track.get("samples") or [], key=lambda s: s["time_s"])
        for a, b in zip(samples, samples[1:]):
            cameras = {a.get("camera_id"), b.get("camera_id")}
            if cameras & {"front", "back"} and cameras & {"left_repeater", "right_repeater"} and b["time_s"]-a["time_s"] <= .85:
                switches[track["id"]].append((a["time_s"] + b["time_s"]) / 2)
    return switches


def bridge_parked_handoffs(frames, actors_path, parked):
    """Keep fixed GLBs visible across short, same-ID camera switches."""
    times = list(frames)
    for aid, switches in _handoffs(actors_path, parked).items():
        seen = [i for i, t in enumerate(times) if aid in frames[t]]
        for i, j in zip(seen, seen[1:]):
            if j == i + 1 or times[j] - times[i + 1] > MAX_MISSING_S + 1e-6:
                continue
            if not any(times[i] - .15 <= t <= times[j] + .15 for t in switches):
                continue
            first, last = frames[times[i]][aid], frames[times[j]][aid]
            if first.get("model") != last.get("model"):
                continue
            for k in range(i + 1, j):
                frames[times[k]][aid] = dict(first, v13_interpolated=True)


def _poses(actors):
    return np.column_stack(([a["position_W"][:2] for a in actors],
                            np.unwrap([a["yaw_rad"] for a in actors])))


def _edge_velocity(times, xy):
    return np.median(np.diff(xy, axis=0) / np.diff(times)[:, None], axis=0)


def _gap_reason(frames, times, actors, poses, i, cadence, handoff):
    a, b = actors[i:i + 2]
    duration = times[i + 1] - times[i]
    if duration > MAX_MISSING_S + cadence + 1e-6:
        return "duration"
    if a.get("model") != b.get("model") or abs(a["position_W"][2] - b["position_W"][2]) > 0.6:
        return "model_or_height"
    if abs(poses[i + 1, 2] - poses[i, 2]) > MAX_HANDOFF_YAW:
        return "heading"
    chord = (poses[i + 1, :2] - poses[i, :2]) / duration
    if np.linalg.norm(chord) > speed_limits(times, poses[:, :2])[i]:
        return "speed"
    velocities = []
    for candidates in (range(i, max(-1, i - 4), -1), range(i + 1, min(i + 5, len(times)))):
        section = [candidates.start]
        for j in list(candidates)[1:]:
            if abs(frames[j] - frames[section[-1]]) != 1:
                break
            section.append(j)
        if len(section) >= 2:
            section = sorted(section)
            velocities.append(_edge_velocity(times[section], poses[section, :2]))
    if len(velocities) < (1 if handoff else 2):
        return "insufficient_motion"
    for velocity in velocities:
        error = np.linalg.norm(chord - velocity)
        if error > (3.0 if handoff else 2.0) + 6.0 * duration:
            return "velocity"
        if min(np.linalg.norm(chord), np.linalg.norm(velocity)) > 1.5 and chord @ velocity < 0:
            return "velocity_direction"
    return None


def _smooth(t, values, quality=None):
    # A robust local affine fit preserves a supported constant velocity.
    out = values.copy()
    for i, now in enumerate(t):
        lo, hi = np.searchsorted(t, [now - 0.65, now + 0.651])
        dt = t[lo:hi] - now
        samples = values[lo:hi]
        w = np.exp(-0.5 * (dt / 0.16) ** 2)
        if quality is not None:
            w *= quality[lo:hi]
        xy = samples[:, :2]
        design = np.column_stack((np.ones_like(dt), dt))
        for _ in range(2):
            root = np.sqrt(w)
            fit = np.linalg.lstsq(design * root[:, None], xy * root[:, None], rcond=None)[0]
            residual = np.linalg.norm(design @ fit - xy, axis=1)
            w *= np.minimum(1., 0.35 / np.maximum(residual, 1e-6))
        out[i, :2] = np.clip(fit[0], xy.min(axis=0), xy.max(axis=0))
    return out


def _smooth_yaw(t, yaw, original):
    # Smooth observed heading on each side before interpolating across a gap.
    # Otherwise an unobserved turn can bleed into many observed frames.
    out = yaw.copy()
    sections = np.split(original, np.flatnonzero(np.diff(original) > 1) + 1)
    for i, section in enumerate(sections):
        dt = t[section, None] - t[section]
        w = np.exp(-0.5 * (dt / 0.40) ** 2) * (np.abs(dt) <= .8)
        smooth = (w @ yaw[section]) / w.sum(axis=1)
        boundary = np.zeros(len(section))
        if i:
            boundary = np.maximum(boundary, 1. - (t[section] - t[section[0]]) / .10)
        if i + 1 < len(sections):
            boundary = np.maximum(boundary, 1. - (t[section[-1]] - t[section]) / .10)
        out[section] = smooth + boundary * (yaw[section] - smooth)
    return np.interp(t, t[original], out[original])


def _repair_fast_prefix(t, xy):
    # A clipped track can begin in an unresolved velocity burst. Its first
    # pose is a poor anchor. Work back from reliable motion after the burst.
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t)
    if speed[0] <= MAX_SPEED or len(speed) < 4:
        return
    exit_index = int(np.argmax(speed <= BURST_EXIT_SPEED))
    if exit_index < 2 or not np.any(speed <= BURST_EXIT_SPEED):
        return
    following = min(len(t), np.searchsorted(t, t[exit_index] + .32, side="right"))
    if following - exit_index < 2:
        return
    velocity = _edge_velocity(t[exit_index:following], xy[exit_index:following])
    if np.linalg.norm(velocity) <= BURST_EXIT_SPEED:
        xy[:exit_index] = xy[exit_index] + (t[:exit_index] - t[exit_index])[:, None] * velocity


def _filter(t, poses, switches, original, quality=None):
    dt = np.diff(t)
    steps = np.diff(poses[:, :2], axis=0)
    bad = np.zeros(len(t), dtype=bool)
    # A displacement followed by its reversal can be below the speed limit.
    bad[1:-1] = ((steps[1:] * steps[:-1]).sum(axis=1) < 0) & (
        np.linalg.norm(np.diff(steps, axis=0), axis=1) > 0.55)
    for switch in switches:
        if t[0] < switch < t[-1]:
            bad |= np.abs(t - switch) < 0.15
    bad[[0, -1]] = False
    repaired = poses.copy()
    for column in repaired.T:
        column[bad] = np.interp(t[bad], t[~bad], column[~bad])
    caps = speed_limits(t, repaired[:, :2])
    if caps[0] <= MAX_SPEED:
        _repair_fast_prefix(t, repaired[:, :2])
    filtered = _smooth(t, repaired, quality)
    filtered[:, 2] = _smooth_yaw(t, repaired[:, 2], original)
    for i, interval in enumerate(dt):
        offset = filtered[i + 1, :2] - filtered[i, :2]
        distance = np.linalg.norm(offset)
        limit = caps[i] * interval
        if distance > limit:
            filtered[i + 1, :2] = filtered[i, :2] + offset * ((limit - 1e-9) / distance)
    return filtered


def _pair_rows(poses, t):
    delta = np.diff(poses, axis=0)
    jump = np.linalg.norm(delta[:, :2], axis=1)
    return np.column_stack((jump, jump / np.diff(t), np.abs(np.degrees(delta[:, 2]))))


def _metrics(rows):
    if not rows:
        return {"pairs": 0}
    jump, speed, yaw = np.concatenate(rows).T
    return dict(pairs=len(speed), max_jump_m=float(jump.max()),
                p95_speed_mps=float(np.percentile(speed, 95)), max_speed_mps=float(speed.max()),
                p95_yaw_delta_deg=float(np.percentile(yaw, 95)))


def _set_pose(actor, pose):
    actor["position_W"][:2] = pose[:2].tolist()
    actor["yaw_rad"] = float(pose[2])


def stabilize_vehicles(states, actors_path, *, edge_error=None, dimensions=None):
    tracks = defaultdict(list)
    state_times = np.asarray([state["time_s"] for state in states], dtype=float)
    cadence = float(np.median(np.diff(state_times))) if len(states) > 1 else 0.
    for index, state in enumerate(states):
        for actor in state["actors"]:
            tracks[actor["id"]].append((index, state_times[index], actor))
    evidence = observations(states, actors_path, dimensions)
    stats = defaultdict(list)
    speed_checks = {}
    switches = _handoffs(actors_path, tracks)
    before, after, rendered, handoff_pairs = [], [], [], []
    gap_events = []
    missing_before = missing_after = 0
    edge_before, edge_after = [], []
    for aid, rows in tracks.items():
        frames, times, actors = zip(*rows)
        times = np.asarray(times)
        poses = _poses(actors)
        cuts = []
        for i, (a, b) in enumerate(zip(frames, frames[1:])):
            if b == a + 1 and 0 < times[i + 1] - times[i] <= 0.30:
                continue
            if b <= a + 1 or np.any(np.diff(state_times[a:b + 1]) <= 0):
                cuts.append(i + 1)
                continue
            missing = b - a - 1
            missing_before += missing
            at_handoff = any(times[i] - 0.15 <= s <= times[i + 1] + 0.15 for s in switches[aid])
            reason = _gap_reason(frames, times, actors, poses, i, cadence, at_handoff)
            gap_events.append(dict(actor_id=aid, from_s=times[i], to_s=times[i + 1],
                                   missing_frames=missing, handoff=at_handoff, rejection=reason,
                                   restored_times_s=state_times[a + 1:b].tolist() if reason is None else []))
            if reason:
                cuts.append(i + 1)
                missing_after += missing
                continue
            for j in range(a + 1, b):
                mix = (state_times[j] - times[i]) / (times[i + 1] - times[i])
                actor = deepcopy(actors[i + int(mix >= .5)])
                _set_pose(actor, poses[i] + mix * (poses[i + 1] - poses[i]))
                actor["position_W"][2] = float((1 - mix) * actors[i]["position_W"][2] +
                                               mix * actors[i + 1]["position_W"][2])
                actor["v13_interpolated"] = True
                states[j]["actors"].append(actor)
        for indices in np.split(np.arange(len(rows)), cuts):
            if len(indices) < 2:
                continue
            f0, f1 = frames[indices[0]], frames[indices[-1]]
            t = state_times[f0:f1 + 1]
            section = [next(a for a in st["actors"] if a["id"] == aid) for st in states[f0:f1 + 1]]
            raw = _poses(section)
            original = np.array([frames[i] - f0 for i in indices])
            views = [row for row in evidence.get(aid, ()) if t[0] <= row[0] <= t[-1]]
            filtered = _filter(t, raw, switches[aid], original, confidence(t, views))
            if views:
                refine(t, filtered, section, views, dimensions.get(section[0]["model"]), edge_error, stats)
            from .v155_contact import speed_evidence
            check = speed_evidence(t,filtered[:,:2],views)
            if check is not None:
                speed_checks.setdefault(aid,[]).append(check)
            adjacent = np.diff(original) == 1
            if adjacent.any():
                before.append(_pair_rows(raw[original], t[original])[adjacent])
                after.append(_pair_rows(filtered[original], t[original])[adjacent])
            pairs = _pair_rows(filtered, t)
            rendered.append(pairs)
            interpolated = np.array([a.get("v13_interpolated", False) for a in section])
            across = interpolated[:-1] | interpolated[1:]
            if across.any():
                handoff_pairs.append(pairs[across])
            for actor, pose in zip(section, filtered):
                if edge_error:
                    edge_before.append(edge_error(actor))
                _set_pose(actor, pose)
                if edge_error:
                    edge_after.append(edge_error(actor))
    edge_deltas = [b - a for a, b in zip(edge_before, edge_after) if a is not None and b is not None]
    return {
        "speed_checks": speed_checks,
        "position_fit": {"samples": len(stats["before"]),
                         **{k: float(np.median(v)) for k,v in stats.items() if v}},
        "before": _metrics(before), "after": _metrics(after), "all_rendered": _metrics(rendered),
        "gaps": dict(missing_before=missing_before, missing_after=missing_after,
                     restored=missing_before - missing_after, transitions=_metrics(handoff_pairs),
                     rejections=dict(Counter(e["rejection"] for e in gap_events if e["rejection"])),
                     events=gap_events),
        "road_edge": dict(compared=len(edge_deltas),
                          worsened_over_0_1m=int(sum(d > 0.1 for d in edge_deltas)),
                          max_increase_m=float(max([0., *edge_deltas]))),
    }
