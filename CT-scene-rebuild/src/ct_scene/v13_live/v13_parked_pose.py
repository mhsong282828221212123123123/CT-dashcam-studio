"""Fit and render a single road-grounded pose for independently parked tracks."""

from collections import defaultdict
import json

import cv2
import numpy as np

from ..affine_probe import camera_matrix
from ..collision_constraints import overlap
from ..road_frame import coordinates, world


def fit_stationary_face(intrinsic, positions, yaw, boxes):
    """Two-view height hypotheses, scored on the entire front-camera sequence."""
    direction = np.column_stack((np.cos(yaw), np.sin(yaw)))
    right = direction[:, ::-1] * [1., -1.]
    scale = intrinsic[0, 0] / (boxes[:, 3] - boxes[:, 1])
    bearing = (boxes[:, 0] + boxes[:, 2] - 2*intrinsic[0, 2]) / (2*intrinsic[0, 0])
    # For a static rear face, camera position + height * ray is invariant.
    rays = (direction + right * bearing[:, None]) * scale[:, None]
    i, j = np.triu_indices(len(boxes), 1)
    delta = positions[j] - positions[i]
    diff = rays[i] - rays[j]
    heights = (delta*diff).sum(axis=1) / np.maximum((diff**2).sum(axis=1), 1e-8)
    valid = ((scale[j] < .77*scale[i]) & (np.linalg.norm(delta, axis=1) > 4.)
             & (heights > 1.2) & (heights < 2.5))
    if not valid.any():
        return None
    h = heights[valid]
    faces = positions[i[valid]] + rays[i[valid]]*h[:, None]
    offsets = faces[:, None, :] - positions
    depth = (offsets * direction).sum(axis=2)
    lateral = (offsets * right).sum(axis=2)
    # Allow for perspective, partial boxes and uncertainty in the camera yaw.
    error = np.hypot((depth/scale - h[:, None])/.18, (lateral - bearing*depth)/.65)
    best = np.argmax(np.maximum(0., 1.-error**2).sum(axis=1))
    good = error[best] < 1.
    if good.sum() < 9 or good.mean() < .55:
        return None
    baseline = np.ptp(depth[best, good])
    if baseline < 6. or abs(np.median(lateral[best, good])) < 1.75:
        return None
    return faces[best], dict(inlier_fraction=round(float(good.mean()), 4),
                             views=len(boxes), baseline_m=round(float(baseline), 3),
                             apparent_height_m=round(float(h[best]), 3))


def _angle_delta(value, reference):
    return (value-reference+np.pi) % (2*np.pi)-np.pi


def _cuboid(position, yaw, size):
    length, width, height = size
    points = np.array([(x, y, z) for x in (-length/2, length/2)
                       for y in (-width/2, width/2) for z in (0., height)])
    c, s = np.cos(yaw), np.sin(yaw)
    points[:, :2] = points[:, :2] @ np.array([[c, s], [-s, c]])
    return points + position


def _huber(errors, threshold=.14):
    errors = np.abs(errors)
    return np.where(errors < threshold, .5*errors**2, threshold*(errors-.5*threshold))


def _occluded(box, rows, local_ids):
    span = box[2:]-box[:2]
    for row in rows:
        if row.get("local_track_id") in local_ids or row.get("bbox_xyxy") is None:
            continue
        other = np.asarray(row["bbox_xyxy"])
        shared = np.maximum(0., np.minimum(box[2:], other[2:])-np.maximum(box[:2], other[:2]))
        if other[3] > box[3]+.035*span[1] and np.prod(shared) > .34*np.prod(span):
            return True
    return False


class ParkedPoseEstimator:
    def __init__(self, config, times, positions, yaws, road, detections=None):
        self.times = np.asarray(times)
        self.positions = np.asarray(positions)
        self.yaws = np.unwrap(yaws)
        self.road = road
        self.detections = detections or {}
        profiles = json.loads((config / "multicam-optical-candidates.json").read_text(encoding="utf-8"))["cameras"]
        mounts = json.loads((config / "surrounding-prototype.json").read_text(encoding="utf-8"))["cameras"]
        self.calibration = {camera: (*camera_matrix(profile), mounts[camera], profile["resolution"])
                            for camera, profile in profiles.items()
                            if camera in mounts and "height_m" in mounts[camera]}

    def roadside_anchor(self, samples, image, dimensions, start, end):
        """Fit one roadside face from independent changes in bearing and apparent scale."""
        if not image or image.get("departure_s") is not None or image["dynamic_evidence"] >= .35:
            return None
        front = image["by_camera"].get("front", {})
        if front.get("stationary_pairs", 0) < 1 or "front" not in self.calibration:
            return None
        width, height = self.calibration["front"][3]
        rows = []
        for sample in samples:
            box = sample.get("bbox_xyxy")
            if sample.get("camera_id") != "front" or not box:
                continue
            if sample.get("support") not in (None, "detector_observation"):
                continue
            if min(*box[:2], width-box[2], height-box[3]) >= 6 and box[3]-box[1] >= 24:
                rows.append((sample["time_s"], box))
        if len(rows) < 10 or sum(start <= t <= end for t, _ in rows) < 4:
            return None
        intrinsic, _, origins, yaw, boxes, _ = self._view_group("front", rows)
        fit = fit_stationary_face(intrinsic, origins[:, :2], yaw, boxes)
        if fit is None:
            return None
        face, support = fit
        # Weak contact evidence needs strong geometry or several corroborating pairs.
        if support["inlier_fraction"] < .8 and front.get("stationary_pairs", 0) < 4:
            return None
        if not self.road.get("reference_line", {}).get("points_W_xy"):
            return None
        station, lateral, _ = coordinates(self.road, face)
        # A curved road reference need not coincide with the driven path.
        distance_to_path = np.linalg.norm(self.positions[:, :2] - face, axis=1).min()
        if abs(lateral) < 1.0 or abs(lateral) > 10 or distance_to_path < 1.65:
            return None
        tangent = world(self.road, station+1., 0.) - world(self.road, station-1., 0.)
        angle = np.arctan2(tangent[1], tangent[0])
        center = face + .5*dimensions[0]*np.array([np.cos(angle), np.sin(angle)])
        return center, float(angle), support

    def _views(self, samples, local_ids, start, end):
        if not len(self.times):
            return {}
        usable = defaultdict(list)
        for sample in samples:
            camera = sample.get("camera_id")
            if camera not in self.calibration or not start <= sample["time_s"] <= end:
                continue
            if sample.get("support") not in (None, "detector_observation") or sample.get("bbox_xyxy") is None:
                continue
            box = np.asarray(sample["bbox_xyxy"], float)
            _, _, _, resolution = self.calibration[camera]
            if [sample.get("image_width"), sample.get("image_height")] != resolution:
                continue
            w, h = box[2:]-box[:2]
            if min(w, h) < 28 or min(*box[:2], *(np.asarray(resolution)-box[2:])) < 6:
                continue
            if _occluded(box, self.detections.get(sample.get("frame_id"), ()), local_ids):
                continue
            usable[camera].append((sample["time_s"], box))
        return {cam: self._view_group(cam, values) for cam, values in usable.items() if len(values) >= 4}

    def _view_group(self, camera, values):
        values = sorted(values, key=lambda v: v[0])
        if len(values) > 30:
            values = [values[i] for i in np.linspace(0, len(values)-1, 30, dtype=int)]
        t = [v[0] for v in values]
        boxes = np.asarray([v[1] for v in values])
        origins = np.column_stack([np.interp(t, self.times, axis) for axis in self.positions.T])
        ego_yaw = np.interp(t, self.times, self.yaws)
        intrinsic, distortion, mount, _ = self.calibration[camera]
        x, y, _ = mount["offset_W_ego_m"]
        c, s = np.cos(ego_yaw), np.sin(ego_yaw)
        origins += np.column_stack((x*c-y*s, x*s+y*c, np.full(len(origins), mount["height_m"])))
        yaw = ego_yaw+np.radians(mount["yaw_deg"])
        # Near observations constrain ground placement more strongly. Balance
        # cameras by reliability without letting a dense far view dominate.
        heights = boxes[:, 3]-boxes[:, 1]
        weight = np.clip(heights/np.median(heights), .45, 2.2) * (1. if camera == "front" else .70)
        return intrinsic, distortion, origins, yaw, boxes, weight

    @staticmethod
    def _error(position, heading, dimensions, views):
        corners = _cuboid(position, heading, dimensions)
        residuals, weights = [], []
        for intrinsic, distortion, origins, yaw, boxes, weight in views.values():
            delta = corners[None, :, :]-origins[:, None, :]
            c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
            depth = c*delta[:, :, 0]+s*delta[:, :, 1]
            points = np.stack((s*delta[:, :, 0]-c*delta[:, :, 1], -delta[:, :, 2], np.maximum(.4, depth)), axis=2)
            pixels = cv2.projectPoints(points.reshape(-1, 3), np.zeros(3), np.zeros(3),
                                       intrinsic, distortion)[0].reshape(len(origins), len(corners), 2)
            pmin, pmax = pixels.min(axis=1), pixels.max(axis=1)
            predicted = np.column_stack(((pmin[:, 0]+pmax[:, 0])*.5, pmax[:, 1], pmax-pmin))
            actual = np.column_stack(((boxes[:, 0]+boxes[:, 2])*.5, boxes[:, 3], boxes[:, 2:]-boxes[:, :2]))
            scale = np.maximum(actual[:, 3], 30.)
            error = (predicted-actual)/scale[:, None]
            error[depth.min(axis=1) < .4] = 3.
            residuals.append(error)
            weights.append(weight)
        return np.concatenate(residuals), np.concatenate(weights)

    def estimate(self, position, heading, dimensions, samples, local_ids, start, end, neighbors=()):
        views = self._views(samples, local_ids, start, end)
        origins = np.concatenate([view[2] for view in views.values()]) if views else np.empty((0, 3))
        report = {"anchor_method": "world_cluster", "anchor_observations": len(origins),
                  "anchor_reprojection_error": None, "world_cluster_reprojection_error": None,
                  "anchor_reprojection_by_camera": {}}
        if len(origins) < 6 or np.linalg.norm(np.ptp(origins[:, :2], axis=0)) < 1.15:
            return position, heading, report
        prior = np.asarray(position, float)
        # The existing road and actor render states share a ground frame.
        # Constrain Z to the existing supported ground height.
        reference_heading = heading
        if self.road.get("reference_line", {}).get("points_W_xy"):
            station, _, _ = coordinates(self.road, prior[:2])
            behind = world(self.road, station-.8, 0.)
            ahead = world(self.road, station+.8, 0.)
            tangent = ahead-behind
            if np.linalg.norm(tangent) > .5:
                reference_heading = np.arctan2(tangent[1], tangent[0])
                if abs(_angle_delta(reference_heading, heading)) > np.pi/2:
                    reference_heading += np.pi

        dims = {i: neighbor["dims_m"] for i, neighbor in enumerate(neighbors)}
        dims[-1] = dimensions
        bodies = [dict(row, model=i) for i, row in enumerate(neighbors)]

        def collision(p, yaw):
            actor = dict(position_W=p, yaw_rad=yaw, model=-1)
            penetrations = [result[0] for body in bodies if (result := overlap(actor, body, dims))]
            return max(penetrations, default=0.)

        initial_collision = collision(prior, heading)

        def cost(p, yaw):
            penetration = collision(p, yaw)
            if penetration > max(.1, initial_collision+.02):
                return float("inf")
            error, weights = self._error(p, yaw, dimensions, views)
            per_sample = _huber(error) @ np.array([1., 1., .32, .36])
            return (np.average(per_sample, weights=weights) + .0011*np.linalg.norm(p[:2]-prior[:2])**2
                    + .002*_angle_delta(yaw, reference_heading)**2 + .002*_angle_delta(yaw, heading)**2
                    + .045*penetration**2)

        initial = self._error(prior, heading, dimensions, views)[0]
        best, yaw, score = prior, heading, cost(prior, heading)
        # Small deterministic search avoids depending on an extra numerical
        # package and bounds changes when calibration is weak.
        for radius, step in ((1.15, .18), (.55, .10), (.24, .055), (.10, .025)):
            center, center_yaw = best.copy(), yaw
            for dx in (-radius, 0., radius):
                for dy in (-radius, 0., radius):
                    candidate = center+np.array([dx, dy, 0.])
                    for theta in (-step, 0., step):
                        angle = center_yaw+theta
                        value = cost(candidate, angle)
                        if value < score:
                            best, yaw, score = candidate, angle, value
        final = self._error(best, yaw, dimensions, views)[0]
        distance = lambda errors: np.linalg.norm(errors[:, :2], axis=1)
        initial_error, final_error = (float(np.median(distance(e))) for e in (initial, final))
        initial_p90, final_p90 = (float(np.percentile(distance(e), 90)) for e in (initial, final))
        report["world_cluster_reprojection_error"] = round(initial_error, 4)
        accepted = final_error <= .31 and final_error <= .95*initial_error and final_p90 <= initial_p90+.05
        collision_improved = collision(best, yaw) <= max(.1, initial_collision-.20)
        accepted |= initial_collision > .20 and collision_improved and final_error <= initial_error+.03
        report["anchor_method"] = "grounded_multiframe_reprojection" if accepted else "world_cluster"
        chosen, chosen_heading = (best, yaw) if accepted else (prior, heading)
        residual = final if accepted else initial
        report["anchor_reprojection_error"] = round(float(np.median(distance(residual))), 4)
        report["anchor_reprojection_p90"] = round(float(np.percentile(distance(residual), 90)), 4)
        report["anchor_reprojection_by_camera"] = {
            cam: round(float(np.median(distance(self._error(chosen, chosen_heading, dimensions, {cam: view})[0]))), 4)
            for cam, view in views.items()
        }
        report["anchor_offset_m"] = round(float(np.linalg.norm(chosen-prior)), 3)
        report["overlap_with_other_parked_m"] = round(collision(chosen, chosen_heading), 3)
        return chosen.tolist(), float(_angle_delta(chosen_heading, 0.)), report


def apply_confirmed_stops(states, stops):
    """Hold the supported stop and smoothly rejoin the stabilized moving path."""
    for state in states:
        time = state["time_s"]
        for actor in state["actors"]:
            stop = stops.get(actor["id"])
            if stop is None:
                continue
            begin, departure = stop["start_s"], stop["end_s"]
            pose = np.asarray(stop["position_W"])
            original = np.asarray(actor["position_W"])
            if begin <= time <= departure:
                blend = 0.
            elif departure < time < departure+stop["transition_s"]:
                mix = (time-departure)/stop["transition_s"]
                blend = mix*mix*(3.-2.*mix)
            else:
                continue
            actor["position_W"] = (pose+(original-pose)*blend).tolist()
            actor["yaw_rad"] = float(stop["yaw_rad"]+_angle_delta(actor["yaw_rad"], stop["yaw_rad"])*blend)
