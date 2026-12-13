"""Associate calibrated source observations with a fixed parked-vehicle anchor."""
from collections import Counter, defaultdict
import json

import cv2
import numpy as np

from ..affine_probe import camera_matrix
from ..prototype_front import rotation
from ..tracking import appearance, appearance_distance, family


OPTICAL_AXES = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])


def load_source_views(run, root):
    frames = json.loads((run / "source/frames.json").read_text(encoding="utf8"))
    lenses = json.loads((root / "configs/multicam-optical-candidates.json").read_text(encoding="utf8"))["cameras"]
    config = json.loads((root / "configs/surrounding-prototype.json").read_text(encoding="utf8"))
    mounts = config["cameras"]
    side = config.get("side_yaw_prior", {}).get("cameras", {})
    angles = {"left_repeater": (145., 2.5),
              "right_repeater": (side.get("right_repeater", mounts.get("right_repeater", {})).get("yaw_deg", 0.), 0.)}
    cameras = {}
    for name in sorted(lenses.keys() & mounts.keys()):
        mount = mounts[name]
        if not all(key in mount for key in ("height_m", "offset_W_ego_m", "yaw_deg")):
            continue
        yaw, pitch = np.radians(angles.get(name, (mount["yaw_deg"], mount.get("pitch_deg", 0.))))
        c, s = np.cos(pitch), np.sin(pitch)
        pitch_axes = np.array([[1., 0., 0.], [0., c, s], [0., -s, c]])
        offset = np.array([*mount["offset_W_ego_m"][:2], mount["height_m"]])
        cameras[name] = (*camera_matrix(lenses[name]), pitch_axes @ OPTICAL_AXES @ rotation(-yaw),
                         offset, tuple(lenses[name]["resolution"]))
    states = []
    with (run / "scene/render-states.jsonl").open(encoding="utf8") as stream:
        states = [json.loads(line) for line in stream if line.strip()]
    times = np.array([s["time_s"] for s in states])
    positions = np.array([s["ego_position_W"] for s in states])
    yaws = np.unwrap([s["ego_yaw_rad"] for s in states])
    return frames, cameras, (times, positions, yaws)


def world_camera(time, rig, mount):
    times, positions, yaws = rig
    _, _, axes, offset, _ = mount
    yaw = np.interp(time, times, yaws)
    eye = np.array([np.interp(time, times, axis) for axis in positions.T]) + rotation(yaw) @ offset
    return eye, axes @ rotation(-yaw)


def box_iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    overlap = np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap
    return float(overlap / union) if union > 0 else 0.


def track_support(candidates):
    """Return a continuous part of one camera's geometrically consistent matches."""
    if len(candidates) < 4:
        return []
    groups = [[]]
    for sample in sorted(candidates, key=lambda row: row["time_s"]):
        if groups[-1] and sample["time_s"] - groups[-1][-1]["time_s"] > .65:
            groups.append([])
        groups[-1].append(sample)
    supported = max(groups, key=len)
    if len(supported) < 4 or supported[-1]["time_s"] - supported[0]["time_s"] < .5:
        return []
    return supported


def secondary_observations(run, actor, actors, box, vertices, frames, cameras, rig, start, end):
    rejected = defaultdict(Counter)
    owned = defaultdict(list)
    for other in actors:
        for sample in other["samples"]:
            if sample.get("support") == "detector_observation" and sample.get("bbox_xyxy"):
                owned[sample.get("frame_id")].append((other["id"], sample))
    available = {f["frame_id"]: f for f in frames if f["camera_id"] != actor["camera_id"]
                 and start - 2 <= f["camera_time_s"] <= end + 5}
    candidates = defaultdict(list)
    hypotheses = np.unique(vertices[:, :3], axis=0) @ rotation(box["yaw_rad"]).T + box["position_W"]
    references = [view["histogram"] for view in actor.get("clear_appearance_views", ()) if "histogram" in view]
    if not references and actor.get("appearance"):
        references = [actor["appearance"]]
    for line in (run / "detections/observations.jsonl").open(encoding="utf8"):
        row = json.loads(line)
        frame = available.get(row["frame_id"])
        if frame is None:
            continue
        camera = frame["camera_id"]
        mount = cameras.get(camera)
        time = frame["session_time_s"] if frame.get("session_time_s") is not None else frame["camera_time_s"]
        if mount is None or tuple([frame["width"], frame["height"]]) != mount[-1]:
            rejected[camera]["uncalibrated"] += 1
            continue
        if not rig[0][0] - .05 <= time <= rig[0][-1] + .05:
            rejected[camera]["outside_pose_timeline"] += 1
            continue
        eye, axes = world_camera(time, rig, mount)
        xyz = (hypotheses - eye) @ axes.T
        if xyz[:, 2].min() < 1.:
            rejected[camera]["outside_frustum"] += 1
            continue
        pixels = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), mount[0], mount[1])[0][:, 0]
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        width, height = mount[-1]
        if min(*low, width - high[0], height - high[1]) < 5 or min(high - low) < 45:
            rejected[camera]["clipped_or_small_projection"] += 1
            continue
        projection = np.r_[low, high]
        tracks = owned[frame["frame_id"]]
        matches = [(box_iou(projection, d["bbox_xyxy"]), d) for d in row["detections"]
                   if family(d.get("class_id")) == "four_wheeler" and d.get("score", 0.) >= .30]
        matches.sort(key=lambda match: match[0], reverse=True)
        if not matches:
            rejected[camera]["no_detection"] += 1
            continue
        iou, detected = matches[0]
        bounds = detected["bbox_xyxy"]
        known = any(aid == actor["id"] and box_iou(bounds, sample["bbox_xyxy"]) > .70
                    and abs(sample["time_s"] - frame["camera_time_s"]) < .12 for aid, sample in tracks)
        if iou < (.42 if known else .58):
            rejected[camera]["projection_mismatch"] += 1
            continue
        if any(aid != actor["id"] and box_iou(bounds, sample["bbox_xyxy"]) > .55 for aid, sample in tracks):
            rejected[camera]["different_tracked_identity"] += 1
            continue
        if any(.12 < box_iou(bounds, other["bbox_xyxy"]) < .72
               and other["bbox_xyxy"][3] > bounds[3] for _, other in matches[1:]):
            rejected[camera]["foreground_occlusion"] += 1
            continue
        if len(matches) > 1 and matches[1][0] > iou - .12:
            rejected[camera]["ambiguous_detection"] += 1
            continue
        image = cv2.imread(str(run / "source" / frame["image"]))
        if image is None or not references:
            rejected[camera]["missing_appearance"] += 1
            continue
        hist = appearance(image[:, :, ::-1], bounds)
        if min(appearance_distance(hist, reference) for reference in references) > (.70 if known else .47):
            rejected[camera]["appearance_mismatch"] += 1
            continue
        candidates[camera].append(dict(frame_id=frame["frame_id"], time_s=time, bbox_xyxy=bounds,
                                       camera_id=camera, support="detector_observation",
                                       projected_iou=iou, tracked_identity=known))
    accepted = []
    for camera, rows in candidates.items():
        continuous = track_support(rows)
        rejected[camera]["insufficient_continuity"] += len(rows) - len(continuous)
        accepted.extend(continuous)
    return accepted, {camera: dict(counts) for camera, counts in rejected.items()}
