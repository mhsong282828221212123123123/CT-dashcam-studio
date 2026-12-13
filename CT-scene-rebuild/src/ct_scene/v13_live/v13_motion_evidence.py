"""Independent vehicle motion from calibrated, same-camera image observations."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from ..affine_probe import camera_matrix


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _paint(mask, box, value, pad=0):
    x0, y0, x1, y1 = np.rint(box).astype(int)
    h, w = mask.shape
    mask[max(0, y0-pad):min(h, y1+pad), max(0, x0-pad):min(w, x1+pad)] = value


def _warp(points, homography):
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), homography).reshape(-1, 2)


def _flow(first, second, mask, count, spacing):
    if np.count_nonzero(mask) == 0:
        return np.empty((0, 2)), np.empty((0, 2))
    points = cv2.goodFeaturesToTrack(first, count, .008, spacing, mask=mask, blockSize=5)
    if points is None:
        return np.empty((0, 2)), np.empty((0, 2))
    options = dict(winSize=(23, 23), maxLevel=4)
    moved, valid, error = cv2.calcOpticalFlowPyrLK(first, second, points, None, **options)
    reversed_points, backward, _ = cv2.calcOpticalFlowPyrLK(second, first, moved, None, **options)
    keep = valid.ravel().astype(bool) & backward.ravel().astype(bool)
    keep &= error.ravel() < 27
    keep &= np.linalg.norm((points-reversed_points)[:, 0], axis=1) < 1.3
    return points[keep, 0], moved[keep, 0]


def _road_model(source, target, intrinsic):
    """Fit road motion, then recover its rotation and ground translation.

    The ground normal in native optical coordinates is approximately down.
    A model that implies a vertical wall or a wildly tilted road cannot make
    a stationary vehicle claim.
    """
    if len(source) < 12:
        return None
    homography, mask = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 2.2, maxIters=700)
    if homography is None or not np.isfinite(homography).all() or abs(np.linalg.det(homography)) < 1e-7:
        return None
    keep = mask.ravel().astype(bool)
    if keep.sum() < 11 or keep.mean() < .53:
        return None
    source, target = source[keep], target[keep]
    spread = np.linalg.svd(source-source.mean(axis=0), compute_uv=False)
    if spread[1] / np.sqrt(len(source)) < 5:
        return None
    error = float(np.percentile(np.linalg.norm(target-_warp(source, homography), axis=1), 80))
    _, rotations, translations, normals = cv2.decomposeHomographyMat(homography, intrinsic)
    candidates = []
    for rotation, translation, normal in zip(rotations, translations, normals):
        if normal[1, 0] > .84 and abs(translation[1, 0]) < .45*np.linalg.norm(translation)+.02:
            normalized_rotation = intrinsic @ rotation @ np.linalg.inv(intrinsic)
            candidates.append((float(normal[1, 0]), normalized_rotation))
    rotation_ground = max(candidates, default=(0., None), key=lambda item: item[0])
    return homography, rotation_ground[1], error, source


def _contact_residual(first, second, road, rotation, height_fraction):
    """Measure distance from the stationary projection at admissible heights.

    A feature above the contact patch moves along the parallax direction,
    between the road prediction and a translated prediction for its height.
    Motion transverse to that interval cannot be explained by height.
    """
    ground = _warp(first, road)
    rotation_only = _warp(first, rotation)
    parallax = ground-rotation_only
    delta = second-ground
    along = np.sum(delta*parallax, axis=1) / np.maximum(np.sum(parallax**2, axis=1), 1e-6)
    fraction = np.clip(along, -.035, height_fraction / (1.-height_fraction))
    return delta-parallax*fraction[:, None], ground, np.linalg.norm(parallax, axis=1)


def _round(number):
    return round(float(number), 4)


def _episodes(rows):
    """Require repeated time bins so many overlapping pairs cannot outvote a departure."""
    groups = defaultdict(list)
    for row in rows:
        groups[int((row["start_s"]+row["end_s"])*.5/.65)].append(row)
    activity = []
    for group in groups.values():
        score = float(np.median([r["motion_score"] for r in group]))
        velocity = float(np.median([r["residual_body_per_s"] for r in group]))
        kind = "unknown"
        if score <= 1.05 and velocity < .09:
            kind = "stationary"
        if score >= 2.15 and velocity >= .12:
            vectors = np.asarray([r["residual_vector_body"] for r in group])
            length = np.linalg.norm(vectors, axis=1).sum()
            coherence = np.linalg.norm(vectors.sum(axis=0)) / max(length, 1e-6)
            competing = any(r["motion_score"] <= 1.05 for r in group)
            if coherence >= .67 and not competing:
                kind = "moving"
        activity.append(dict(start_s=min(r["start_s"] for r in group),
                             end_s=max(r["end_s"] for r in group),
                             kind=kind, pairs=len(group), score=_round(score)))
    return sorted(activity, key=lambda item: item["start_s"])


def summarize_motion(by_camera, rejected, spans):
    """Summarize independent camera support without comparing pixels across cameras."""
    camera_results = {}
    stationary = moving = 0.
    all_rows = []
    stop_segments = []
    departure_s = None
    for camera, rows in by_camera.items():
        if not rows:
            continue
        all_rows.extend(rows)
        bins = _episodes(rows)
        still = [part for part in bins if part["kind"] == "stationary"]
        active = [part for part in bins if part["kind"] == "moving"]
        span = spans[camera]
        duration = max(span[1]-span[0], .01)
        still_duration = sum(part["end_s"]-part["start_s"] for part in still)
        covered = min(1., still_duration/duration)
        first, last = min(r["start_s"] for r in rows), max(r["end_s"] for r in rows)
        supporting = sum(part["pairs"] for part in still)
        stationarity = min(1., len(still)/5., supporting/10., still_duration/2.)
        stationary_score = (stationarity * min(1., covered/.53)
                            * (1.-min(.6, len(active)/max(1, len(still)))))
        moving_score = min(1., len(active)/3., sum(part["pairs"] for part in active)/6.)
        if len(active) < 3:
            moving_score = min(moving_score, .35)
        stationary = max(stationary, stationary_score)
        moving = max(moving, moving_score)
        camera_results[camera] = dict(
            pair_count=len(rows), stationary_bins=len(still), moving_bins=len(active),
            start_s=first, end_s=last, stationary_coverage=_round(covered),
            stationary_support=_round(stationarity), stationary_pairs=supporting,
            stationary_score=_round(stationary_score), dynamic_score=_round(moving_score),
            median_residual_px=_round(np.median([r["residual_px"] for r in rows])),
        )
        # A temporal label needs continuous evidence in the same camera.
        for i, part in enumerate(bins):
            if part["kind"] != "stationary" or (i and bins[i-1]["kind"] == "stationary"):
                continue
            j = i+1
            while j < len(bins) and bins[j]["kind"] == "stationary" and bins[j]["start_s"] <= bins[j-1]["end_s"]+.45:
                j += 1
            stop_start, stop_end = part["start_s"], bins[j-1]["end_s"]
            if j-i >= 3 and stop_end-stop_start >= 1.35:
                stop_segments.append([stop_start, stop_end])
                if (j+1 < len(bins) and bins[j]["kind"] == bins[j+1]["kind"] == "moving"
                        and bins[j]["start_s"] <= stop_end+.6
                        and bins[j+1]["start_s"] <= bins[j]["end_s"]+.6):
                    t = max(stop_start, min(stop_end, bins[j]["start_s"]))
                    departure_s = t if departure_s is None else min(t, departure_s)
    # A camera with no usable data has no vote. Record its uncovered time so a
    # short successful front segment cannot freeze a subsequent side segment.
    intervals = [(p["start_s"], p["end_s"]) for p in all_rows]
    start = min((span[0] for span in spans.values()), default=0.)
    end = max((span[1] for span in spans.values()), default=start)
    if intervals and end > start:
        intervals.sort()
        covered_start, covered_end = intervals[0]
        gaps = [covered_start-start]
        for a, b in intervals[1:]:
            if a > covered_end:
                gaps.append(a-covered_end)
            covered_end = max(covered_end, b)
        gaps.append(end-covered_end)
        longest_gap = max(gaps)
        stationary *= min(1., 2.6/max(2.6, longest_gap))
    else:
        longest_gap = end-start
    median = lambda key: _round(np.median([r[key] for r in all_rows])) if all_rows else None
    reason = None
    if not all_rows:
        reason = "no_reliable_same_camera_image_pairs"
    elif stationary < .65 and moving < .65:
        reason = "insufficient_or_conflicting_image_support"
    return dict(
        stationary_evidence=_round(stationary), dynamic_evidence=_round(moving),
        valid_observation_count=len(all_rows), rejected_observation_count=sum(rejected.values()),
        image_motion_residual=median("residual_px"), reprojection_error=median("road_error_px"),
        uncovered_span_s=_round(longest_gap), uncertainty_reason=reason,
        by_camera=camera_results, rejected=dict(rejected),
        confirmed_stop_spans=stop_segments, departure_s=departure_s,
    )


class ImageMotionEstimator:
    """Read existing source and detections, caching only in-memory frame/pair features."""

    def __init__(self, run: Path, config: Path):
        self.run = Path(run)
        self.frames = {row["frame_id"]: row for row in _json(self.run / "source/frames.json")}
        road = self.run / "road-masks/frames.json"
        self.road_masks = {row["frame_id"]: row for row in _json(road)} if road.is_file() else {}
        self.tracks = defaultdict(list)
        for row in _rows(self.run / "tracks/observations.jsonl"):
            self.tracks[row["frame_id"]].append(row)
        self.detections = defaultdict(list)
        for row in _rows(self.run / "detections/observations.jsonl"):
            if row.get("bbox_xyxy") is not None:
                self.detections[row["frame_id"]].append(row["bbox_xyxy"])
        profiles = _json(config / "multicam-optical-candidates.json")["cameras"]
        mounts = _json(config / "surrounding-prototype.json")["cameras"]
        self.calibration = {
            camera: (*camera_matrix(profile), tuple(profile["resolution"]), mounts[camera]["height_m"])
            for camera, profile in profiles.items()
            if profile.get("model") in {"SIMPLE_RADIAL", "RADIAL"} and camera in mounts
            and mounts[camera].get("height_m", 0.) > 0
        }
        self._gray = lru_cache(24)(self._read_image)
        self._road_mask = lru_cache(24)(self._read_road_mask)
        self._road_flow = lru_cache(140)(self._compute_road_flow)

    def _read_image(self, frame):
        return cv2.imread(str(self.run / "source" / self.frames[frame]["image"]), cv2.IMREAD_GRAYSCALE)

    def _read_road_mask(self, frame):
        mask = np.zeros_like(self._gray(frame))
        if frame in self.road_masks:
            for kind in ("road", "lane"):
                img = cv2.imread(str(self.run / "road-masks" / self.road_masks[frame][kind]), cv2.IMREAD_GRAYSCALE)
                if img is not None and img.shape == mask.shape:
                    mask[img > 127] = 255
        else:
            camera = self.frames[frame]["camera_id"]
            h, w = mask.shape
            # The inner edge of each repeater sees the ego body. Its nearly
            # stationary reflections otherwise win RANSAC on texture-poor roads.
            bounds = {"left_repeater": (.26, .96), "right_repeater": (.04, .74), "back": (.04, .96)}
            if camera in bounds:
                left, right = bounds[camera]
                mask[int(h*.53):int(h*.97), int(w*left):int(w*right)] = 255
        for box in self.detections[frame]:
            _paint(mask, box, 0, 12)
        for row in self.tracks[frame]:
            if row.get("bbox_xyxy") is not None:
                _paint(mask, row["bbox_xyxy"], 0, 12)
        return mask

    def _compute_road_flow(self, first, second):
        src, dst = _flow(self._gray(first), self._gray(second), self._road_mask(first), 600, 9)
        if len(dst):
            mask = self._road_mask(second)
            h, w = mask.shape
            x, y = np.rint(dst).astype(int).T
            keep = mask[np.clip(y, 0, h-1), np.clip(x, 0, w-1)] != 0
            src, dst = src[keep], dst[keep]
        return src, dst

    def _wheel_matches(self, first, second, box0, box1, ids):
        a, b = self._gray(first), self._gray(second)
        w0, h0 = box0[2:]-box0[:2]
        w1, h1 = box1[2:]-box1[:2]
        band = [box0[0]+.055*w0, box0[3]-.27*h0, box0[2]-.055*w0, box0[3]-.02*h0]
        roi = np.zeros_like(a)
        _paint(roi, band, 255)
        for row in self.tracks[first]:
            if row.get("local_track_id") not in ids and row.get("bbox_xyxy") is not None:
                _paint(roi, row["bbox_xyxy"], 0, 3)
        if np.count_nonzero(roi) < .075*w0*h0:
            return None, "occluded_contact"
        if np.percentile(a[roi > 0], 85)-np.percentile(a[roi > 0], 15) < 9:
            return None, "low_contact_contrast"
        src, dst = _flow(a, b, roi, 80, max(4, int(w0*.022)))
        margin = min(3.5, .045*h1)
        keep = ((dst >= box1[:2]-margin) & (dst <= box1[2:]+margin)).all(axis=1)
        keep &= dst[:, 1] >= box1[3]-.34*h1
        for row in self.tracks[second]:
            if row.get("local_track_id") not in ids and row.get("bbox_xyxy") is not None:
                other = np.asarray(row["bbox_xyxy"])
                keep &= ~((dst >= other[:2]) & (dst <= other[2:])).all(axis=1)
        src, dst = src[keep], dst[keep]
        low = (src[:, 1] >= box0[3]-.17*h0) & (dst[:, 1] >= box1[3]-.22*h1)
        if low.sum() >= 4:
            src, dst = src[low], dst[low]
        if len(src) < 4 or np.ptp(src[:, 0]) < .12*w0:
            return None, "insufficient_contact_matches"
        return (src, dst), None

    def measure_pair(self, earlier, later, ids, body_height):
        camera = earlier["camera_id"]
        first, second = earlier["frame_id"], later["frame_id"]
        if camera != later["camera_id"] or camera not in self.calibration:
            return "unsupported_camera_calibration"
        if first not in self.frames or second not in self.frames or any(
            self.frames[f]["camera_id"] != camera for f in (first, second)
        ):
            return "unmatched_source_frame"
        a, b = self._gray(first), self._gray(second)
        k, d, resolution, height = self.calibration[camera]
        if a is None or b is None:
            return "missing_source_image"
        if a.shape[::-1] != resolution or b.shape != a.shape:
            return "source_calibration_resolution_mismatch"
        box0, box1 = (np.asarray(s["bbox_xyxy"], float) for s in (earlier, later))
        w0, h0 = box0[2:]-box0[:2]
        w1, h1 = box1[2:]-box1[:2]
        size = (h0+h1)*.5
        dt = later["time_s"]-earlier["time_s"]
        if not .15 <= dt <= 1.02:
            return "unsupported_pair_interval"
        if min(w0, h0, w1, h1) < 22 or max(box0[3], box1[3]) >= a.shape[0]-5:
            return "small_or_truncated_contact"
        if max(h1/h0, h0/h1) > 1.65:
            return "unstable_contact_scale"
        contacts, reason = self._wheel_matches(first, second, box0, box1, ids)
        if reason:
            return reason
        x, y = contacts
        u0, u1 = self._road_flow(first, second)
        center = np.array([np.median(x[:, 0]), box0[3]])
        distances = np.linalg.norm((u0-center)*[1., 2.], axis=1)
        idx = np.argsort(distances)[:155]
        idx = idx[distances[idx] < min(a.shape[1]*.61, max(240, 3.0*w0))]

        def undistort(pixels):
            if not len(pixels):
                return pixels
            return cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, d, P=k).reshape(-1, 2)

        road = _road_model(undistort(u0[idx]), undistort(u1[idx]), k)
        if road is None:
            return "unreliable_local_road_model"
        model, rotation, error, inliers = road
        u, v = undistort(x), undistort(y)
        target = np.median(u, axis=0)
        nearest = np.sort(np.linalg.norm((inliers-target)*[1., 1.7], axis=1))
        supported_distance = float(nearest[min(5, len(nearest)-1)]/size)
        if supported_distance > 2.4 or error > max(2.3, size*.035):
            return "road_model_extrapolation"
        relative_height = np.maximum((box0[3]-x[:, 1])/h0, (box1[3]-y[:, 1])/h1)
        if rotation is None:
            # Without a ground-normal solution only true low contact features
            # may use the plane; higher body features have unknown parallax.
            low = relative_height <= .105
            if low.sum() < 4 or np.ptp(x[low, 0]) < .12*w0:
                return "unresolved_body_parallax"
            u, v = u[low], v[low]
            predicted = _warp(u, model)
            delta = v-predicted
            parallax = np.linalg.norm(predicted-u, axis=1)
        else:
            height_fraction = np.clip((relative_height+.025)*body_height/height, .02, .52)
            delta, predicted, parallax = _contact_residual(u, v, model, rotation, height_fraction)
        motion = np.linalg.norm(np.median(delta, axis=0))
        ego_excitation = float(np.median(parallax))
        # Image scale approximates distance through apparent body height.
        # Extrapolation and weak matches widen the confidence interval.
        uncertainty = max(.95, error) * (1.+.42*supported_distance)
        uncertainty += size*.011 + ego_excitation*(.035 if rotation is not None else .095)
        uncertainty *= 1. + max(0, 7-len(u))*.08
        if ego_excitation < max(2.2, .026*size) and motion < 2.*uncertainty:
            return "low_ego_excitation"
        return dict(start_s=_round(earlier["time_s"]), end_s=_round(later["time_s"]),
                    residual_px=_round(motion), road_error_px=_round(error),
                    residual_body_per_s=_round(motion/(size*dt)),
                    residual_vector_body=[_round(v) for v in np.median(delta, axis=0)/size],
                    motion_score=_round(motion/uncertainty), features=len(u),
                    raw_motion_px=_round(np.linalg.norm(np.median(v-u, axis=0))),
                    road_motion_px=_round(np.linalg.norm(np.median(predicted-u, axis=0))))

    def estimate(self, actor, body_height=1.6):
        tracks = defaultdict(list)
        for sample in actor.get("samples", []):
            if sample.get("frame_id") and sample.get("bbox_xyxy") is not None and sample.get("time_s") is not None:
                tracks[sample["camera_id"]].append(sample)
        spans = {}
        by_camera = defaultdict(list)
        rejected = Counter()
        ids = set(actor.get("local_ids") or ()) | {actor["id"]}
        for camera, samples in tracks.items():
            samples.sort(key=lambda row: row["time_s"])
            spans[camera] = (samples[0]["time_s"], samples[-1]["time_s"])
            if camera not in self.calibration:
                rejected["unsupported_camera_calibration"] += len(samples)
                continue
            times = np.asarray([r["time_s"] for r in samples])
            for i in range(len(samples)-1):
                # Most overlap is redundant. A longer baseline can reveal
                # slow motion, while a short baseline survives proximity and blur.
                choices = set()
                for delta in (.24, .62):
                    j = int(np.searchsorted(times, times[i]+delta))
                    if j < len(times) and times[j]-times[i] <= delta+.23:
                        choices.add(j)
                for j in sorted(choices):
                    result = self.measure_pair(samples[i], samples[j], ids, body_height)
                    if isinstance(result, str):
                        rejected[result] += 1
                    else:
                        by_camera[camera].append(result)
        return summarize_motion(by_camera, rejected, spans)
