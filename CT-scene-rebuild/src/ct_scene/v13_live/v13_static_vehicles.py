"""Classify parked (static) vs moving (dynamic) vehicles and provide 2D/3D static-box geometry."""
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np


MIN_STATIC_SAMPLES = 6
MIN_STATIC_DURATION_S = 0.45

STATIC_MAX_END_TO_END_M = 2.5
STATIC_MAX_NET_SPEED_MPS = 0.8
STATIC_MAX_MEDIAN_SPEED_MPS = 1.2

SIDE_REPEATER_MAX_END_TO_END_M = 3.0
SIDE_REPEATER_MAX_NET_SPEED_MPS = 1.2
SIDE_REPEATER_MAX_MEDIAN_SPEED_MPS = 1.6

LONG_TRACK_STATIC = {
    "min_duration_s": 5.0,
    "min_count": 30,
    "max_net_speed_mps": 0.80,
    "max_median_speed_mps": 2.3,
    "max_full_net_speed_mps": 0.85,
}

HARD_DYNAMIC_END_TO_END_M = 3.5
HARD_DYNAMIC_MEDIAN_SPEED_MPS = 2.0

_SIDE_REPEATER_CAMS = ("left_repeater", "right_repeater")

DEFAULT_DIMS_M: dict[str, tuple[float, float, float]] = {
    "sedan": (4.7, 1.9, 1.55),
    "suv": (4.8, 2.0, 1.80),
    "van": (5.2, 2.0, 2.00),
    "box_truck": (6.2, 2.2, 2.90),
    "small_truck": (5.4, 2.0, 2.30),
    "truck": (5.8, 2.1, 2.50),
    "heavy_truck": (8.5, 2.5, 3.30),
    "bus": (10.5, 2.5, 3.20),
}
DEFAULT_FALLBACK_DIMS_M: tuple[float, float, float] = (5.0, 2.0, 1.90)


def _track_motion_metrics(pts: list[tuple[float, list[float], float, str]]) -> dict:
    """Compute displacement and outlier-resistant speed/jitter metrics for one trajectory."""
    if not pts:
        return {
            "count": 0,
            "duration_s": 0.0,
            "end_to_end_m": 0.0,
            "bbox_diag_m": 0.0,
            "max_disp_m": 0.0,
            "max_speed_mps": 0.0,
            "net_speed_mps": 0.0,
            "median_speed_mps": 0.0,
            "p90_disp_m": 0.0,
        }
    ts = [p[0] for p in pts]
    xs = [float(p[1][0]) for p in pts]
    ys = [float(p[1][1]) for p in pts]
    duration_s = max(0.0, ts[-1] - ts[0])
    end_to_end_m = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
    bbox_diag_m = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    max_disp_m = max(end_to_end_m, bbox_diag_m)
    net_speed_mps = (end_to_end_m / max(duration_s, 1e-6)) if len(pts) >= 2 else 0.0

    speeds: list[float] = []
    for i in range(1, len(pts)):
        dt = pts[i][0] - pts[i - 1][0]
        if dt > 1e-3:
            speeds.append(math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / dt)
    max_speed_mps = max(speeds) if speeds else 0.0
    median_speed_mps = float(np.median(speeds)) if speeds else 0.0

    med_x = float(np.median(xs))
    med_y = float(np.median(ys))
    dists = [math.hypot(x - med_x, y - med_y) for x, y in zip(xs, ys)]
    p90_disp_m = float(np.percentile(dists, 90))

    return {
        "count": len(pts),
        "duration_s": round(duration_s, 3),
        "end_to_end_m": round(end_to_end_m, 3),
        "bbox_diag_m": round(bbox_diag_m, 3),
        "max_disp_m": round(max_disp_m, 3),
        "max_speed_mps": round(max_speed_mps, 3),
        "net_speed_mps": round(net_speed_mps, 3),
        "median_speed_mps": round(median_speed_mps, 3),
        "p90_disp_m": round(p90_disp_m, 3),
    }



def _motion_evidence(points):
    t = np.asarray([p[0] for p in points])
    xy = np.asarray([p[1][:2] for p in points])
    yaw = np.asarray([p[2] for p in points])
    bins = np.floor((t - t[0]) / .7).astype(int)
    groups = [part for part in np.split(np.arange(len(t)), np.flatnonzero(np.diff(bins)) + 1)
              if len(part) >= 2]
    centers = np.array([np.median(xy[g], axis=0) for g in groups])
    times = np.array([np.median(t[g]) for g in groups])
    headings = np.array([_circular_median_yaw(yaw[g]) for g in groups])
    motion = dict(net_m=0., cumulative_m=0., net_fraction=0., forward_run_m=0.,
                  longest_stop_s=0., departure_m=0., reliable_steps=0)
    if len(centers) < 2:
        return motion
    dt = np.diff(times)
    offsets = np.diff(centers, axis=0)
    ds = np.linalg.norm(offsets, axis=1)
    along = np.sum(offsets * np.column_stack((np.cos(headings[:-1]), np.sin(headings[:-1]))), axis=1)
    net = np.linalg.norm(centers[-1] - centers[0])
    cumulative = ds.sum()
    reliable = (dt <= 1.10) & (ds < 5.0 * dt)
    moving = reliable & (along >= np.maximum(.24, .72 * ds))
    stopped = reliable & (ds < .28)
    forward = stop = departure = longest_stop = run = 0.
    wait = False
    run_count = 0
    for i in range(len(ds)):
        if stopped[i]:
            stop += dt[i]
            longest_stop = max(stop, longest_stop)
            wait = wait or stop >= 1.15
        else:
            stop = 0.
        if moving[i]:
            run += along[i]
            run_count += 1
            if run_count >= 3:
                forward = max(forward, run)
                if wait:
                    departure = max(departure, run)
        else:
            run = 0.
            run_count = 0
            if not stopped[i] and not reliable[i]:
                wait = False
    return dict(net_m=round(float(net), 3), cumulative_m=round(float(cumulative), 3),
                net_fraction=round(float(net / max(cumulative, 1e-6)), 3),
                forward_run_m=round(float(forward), 3), longest_stop_s=round(float(longest_stop), 3),
                departure_m=round(float(departure), 3), reliable_steps=int(reliable.sum()))


def _legacy_motion_veto(window, full, window_m, full_m, camera_motion):
    # Full-track checks catch slow traversal even if the trim contains a stop.
    for evidence in (window, full):
        if (evidence["net_m"] >= 3.0 and evidence["net_fraction"] >= .83
                and evidence["reliable_steps"] >= 4 and evidence["forward_run_m"] >= 1.6):
            return "sustained_world_motion"
        if evidence["departure_m"] >= 3.8 and evidence["net_fraction"] >= .48:
            return "stop_then_departure"
    if (window_m["duration_s"] >= 5.0 and full_m["p90_disp_m"] >= 3.4
            and window["net_fraction"] >= .22 and window["forward_run_m"] >= 4.5
            and max((e["forward_run_m"] for e in camera_motion.values()), default=0.) >= 3.5):
        return "sustained_motion_in_observed_window"
    return None


def _ego_motion_correlation(points, ego_times, ego_xy):
    if len(points) < 6 or len(ego_times) < 2:
        return None
    times = np.asarray([p[0] for p in points])
    ego = np.column_stack([np.interp(times, ego_times, axis) for axis in np.asarray(ego_xy).T])
    direction = ego[-1]-ego[0]
    if np.linalg.norm(direction) < 1.:
        return None
    vehicle_progress = np.asarray([p[1][:2] for p in points]) @ direction
    ego_progress = ego @ direction
    if np.std(vehicle_progress) < 1e-6 or np.std(ego_progress) < 1e-6:
        return None
    return round(float(np.corrcoef(vehicle_progress, ego_progress)[0, 1]), 3)


def _fuse_motion(original_status, original_reason, original_confidence, image, cameras, corr):
    """Decide motion independently of the restoration representation."""
    if image is None:
        return original_status, original_status, original_reason, original_confidence, None
    still, moving = image["stationary_evidence"], image["dynamic_evidence"]
    departure = image.get("departure_s")
    camera_drives = [
        (evidence, metrics) for evidence, metrics in cameras.values()
        if metrics["duration_s"] >= 1.3 and metrics["count"] >= 8
    ]
    fast = any(m["net_speed_mps"] >= 4. and e["net_fraction"] >= .86
               and m["median_speed_mps"] >= 2.5 for e, m in camera_drives)
    camera_departure = any(e["departure_m"] >= 2.5 and e["net_fraction"] >= .55 for e, _ in camera_drives)
    camera_sustained = any(e["forward_run_m"] >= 2.6 and e["net_fraction"] >= .77
                           and m["net_speed_mps"] >= 1.1 for e, m in camera_drives)
    if departure is not None and moving >= .60:
        beginning = min((part["start_s"] for part in image["by_camera"].values()), default=departure)
        stop_start = min((entry[0] for entry in image["confirmed_stop_spans"]), default=departure)
        motion = "parked_then_departed" if stop_start <= beginning+.4 else "temporarily_stopped"
        return "dynamic", motion, "image_supported_stop_and_departure", round(max(.77, moving*.94), 3), None
    # An image-stationary lead vehicle can be travelling with the ego.
    # Conversely, a bad ground intersection can drift despite a still image.
    if fast and still >= .75 and moving < .25 and not camera_departure:
        return "dynamic", "uncertain", "conflicting_world_and_image_motion", .5, "motion_conflict"
    if moving >= .67 or fast:
        reason = "sustained_road_relative_motion" if moving >= .67 else "coherent_observed_world_travel"
        return "dynamic", "dynamic", reason, round(max(.76, moving*.94), 3), None
    if still >= .75 and moving < .5 and not camera_departure:
        reason = "stationary_image_overrides_world_drift" if original_status == "dynamic" else "stationary_image_and_world"
        return "static", "static", reason, round(.60+.32*still, 3), None

    # With partial optical coverage a single direct camera must also rule out
    # the integrated stop/departure hypothesis. Keep several seconds of
    # unverified history, or a handoff into another view, explicitly uncertain.
    camera_image = next(iter(image["by_camera"].values()), {})
    corroborated = (
        len(camera_drives) == len(cameras) == 1 and still >= .34 and moving < .15
        and image["uncovered_span_s"] <= 3.2 and camera_image.get("stationary_support", 0.) >= .75
        and camera_drives[0][1]["net_speed_mps"] <= 1.05
        and not camera_departure and not camera_sustained
    )
    if corroborated:
        return "static", "static", "stationary_image_with_single_camera_world_support", .73, "partial_image_coverage"
    if original_status == "static" and not camera_departure:
        if original_confidence >= .7 or still >= .55:
            return "static", "static", original_reason, original_confidence, image["uncertainty_reason"]
        return "static", "uncertain", original_reason, original_confidence, "legacy_stationary_pose_weak_image_support"
    reason = "unresolved_image_world_disagreement" if still >= .30 or moving >= .25 else image["uncertainty_reason"]
    if not reason:
        reason = "insufficient_independent_motion_evidence"
    return "dynamic", "uncertain", original_reason, .45 if corr is None else .50, reason


def _restoration_evidence(points, samples, ego_times, ego_xy, confidence):
    # Prefer the densest stationary cluster when the rest of the track drifts
    # longitudinally with view-dependent depth uncertainty.
    xyz = np.asarray([p[1] for p in points], dtype=float)
    xy = xyz[:, :2]
    candidates = xy[np.linspace(0, len(points) - 1, min(len(points), 128), dtype=int)]
    within = np.linalg.norm(candidates[:, None, :] - xy[None, :, :], axis=-1) <= 1.
    central = int(np.argmax(within.sum(axis=1)))
    cluster = np.flatnonzero(within[central])
    position = np.median(xyz[cluster], axis=0).tolist()
    yaw = _circular_median_yaw([points[i][2] for i in cluster])

    visible = []
    for sample in samples:
        if not sample.get("frame_id") or not sample.get("image_height") or not sample.get("bbox_xyxy"):
            continue
        t = sample["time_s"]
        box = sample["bbox_xyxy"]
        if (points[0][0] <= t <= points[-1][0]
                and (box[3] - box[1]) / sample["image_height"] >= .045
                and np.linalg.norm(np.asarray(sample["position_W"][:2]) - position[:2]) <= 1.25):
            visible.append(sample)
    camera_count = len({s["camera_id"] for s in visible})
    frame_count = len({s["frame_id"] for s in visible})
    angle_span = 0.
    baseline = 0.
    if ego_times and visible:
        ts = [v["time_s"] for v in visible]
        centers = np.column_stack([np.interp(ts, ego_times, axis) for axis in np.asarray(ego_xy).T])
        vectors = centers - np.asarray(position[:2])
        bearings = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
        baseline = float(np.linalg.norm(np.ptp(centers, axis=0)))
        angle_span = float(np.degrees(np.ptp(bearings)))
    fraction = len(cluster) / len(points)
    supported = (confidence >= .7 and fraction >= .73 and frame_count >= 6
                 and baseline >= 1.5 and (camera_count >= 2 or angle_span >= 22.))
    evidence = dict(mode="background" if supported else "glb",
                    reason="consistent_multiview_pose" if supported else "limited_multiview_pose_support",
                    pose_cluster_fraction=round(fraction, 3), fitting_frames=frame_count,
                    cameras=camera_count, view_angle_span_deg=round(angle_span, 2),
                    camera_baseline_m=round(baseline, 2), single_camera_min_angle_deg=22.)
    return position, yaw, evidence


def _circular_median_yaw(yaws: list[float]) -> float:
    arr = np.asarray(yaws, dtype=np.float64)
    return float(math.atan2(float(np.median(np.sin(arr))), float(np.median(np.cos(arr)))))


def _is_side_repeater_only(aid: str, actor_meta: dict | None) -> bool:
    """Return True only when all camera observations of the track come from side repeaters."""
    if isinstance(actor_meta, dict):
        samples = actor_meta.get("samples") or ()
        obs_cams = {
            str(s.get("camera_id"))
            for s in samples
            if s.get("camera_id") and str(s.get("camera_id")) != "reconstructed"
        }
        if obs_cams:
            return obs_cams.issubset(_SIDE_REPEATER_CAMS)
        local_ids = [str(x) for x in (actor_meta.get("local_ids") or ()) if x]
        if local_ids:
            return all(lid.startswith(_SIDE_REPEATER_CAMS) for lid in local_ids)
    return str(aid).startswith(_SIDE_REPEATER_CAMS)


def _long_track_static(window: dict, full: dict) -> str | None:
    limits = LONG_TRACK_STATIC
    # Tracks entering near the trim boundary may have only a short prefix.
    # Use the complete trajectory only when the window lacks enough history.
    source = "window"
    motion = window
    if window["duration_s"] < limits["min_duration_s"] or window["count"] < limits["min_count"]:
        source = "full"
        motion = full
    if (motion["duration_s"] >= limits["min_duration_s"]
            and motion["count"] >= limits["min_count"]
            and motion["net_speed_mps"] <= limits["max_net_speed_mps"]
            and motion["median_speed_mps"] <= limits["max_median_speed_mps"]
            and full["net_speed_mps"] <= limits["max_full_net_speed_mps"]):
        return source
    return None


def _is_motion_static(
    m: dict,
    *,
    side_repeater_only: bool = False,
    max_end_to_end_m: float = STATIC_MAX_END_TO_END_M,
    max_net_speed_mps: float = STATIC_MAX_NET_SPEED_MPS,
    max_median_speed_mps: float = STATIC_MAX_MEDIAN_SPEED_MPS,
    side_max_end_to_end_m: float = SIDE_REPEATER_MAX_END_TO_END_M,
    side_max_net_speed_mps: float = SIDE_REPEATER_MAX_NET_SPEED_MPS,
    side_max_median_speed_mps: float = SIDE_REPEATER_MAX_MEDIAN_SPEED_MPS,
    hard_dynamic_end_to_end_m: float = HARD_DYNAMIC_END_TO_END_M,
    hard_dynamic_median_speed_mps: float = HARD_DYNAMIC_MEDIAN_SPEED_MPS,
) -> bool:
    if m["count"] < MIN_STATIC_SAMPLES or m["duration_s"] < MIN_STATIC_DURATION_S:
        return False
    if m["end_to_end_m"] > hard_dynamic_end_to_end_m or m["median_speed_mps"] > hard_dynamic_median_speed_mps:
        return False
    if side_repeater_only:
        return (
            m["end_to_end_m"] <= side_max_end_to_end_m
            and m["net_speed_mps"] <= side_max_net_speed_mps
            and m["median_speed_mps"] <= side_max_median_speed_mps
        )
    return (
        m["end_to_end_m"] <= max_end_to_end_m
        and m["net_speed_mps"] <= max_net_speed_mps
        and m["median_speed_mps"] <= max_median_speed_mps
    )


def _resolve_dims(model_name: str, report_dims: dict) -> list[float]:
    if isinstance(report_dims.get(model_name), (list, tuple)) and len(report_dims[model_name]) >= 3:
        vals = [float(x) for x in report_dims[model_name][:3]]
        return vals
    return list(DEFAULT_DIMS_M.get(model_name, DEFAULT_FALLBACK_DIMS_M))


def classify_vehicle_tracks(
    states_path: Path,
    *,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    actors_path: Path | None = None,
    static_mesh_review_path: Path | None = None,
    report_path: Path | None = None,
    image_estimator=None,
    pose_config: Path | None = None,
    max_end_to_end_m: float = STATIC_MAX_END_TO_END_M,
    max_net_speed_mps: float = STATIC_MAX_NET_SPEED_MPS,
    max_median_speed_mps: float = STATIC_MAX_MEDIAN_SPEED_MPS,
    side_max_end_to_end_m: float = SIDE_REPEATER_MAX_END_TO_END_M,
    side_max_net_speed_mps: float = SIDE_REPEATER_MAX_NET_SPEED_MPS,
    side_max_median_speed_mps: float = SIDE_REPEATER_MAX_MEDIAN_SPEED_MPS,
    hard_dynamic_end_to_end_m: float = HARD_DYNAMIC_END_TO_END_M,
    hard_dynamic_median_speed_mps: float = HARD_DYNAMIC_MEDIAN_SPEED_MPS,
) -> dict:
    """Classify vehicles in render-states.jsonl conservatively into static vs dynamic tracks."""
    states_path = Path(states_path)
    if actors_path is None:
        actors_path = states_path.with_name("actors.json")
    if static_mesh_review_path is None:
        static_mesh_review_path = states_path.with_name("static-mesh-pose-review.json")
    if report_path is None:
        report_path = states_path.with_name("report.json")

    full_pts: dict[str, list[tuple[float, list[float], float, str]]] = defaultdict(list)
    win_pts: dict[str, list[tuple[float, list[float], float, str]]] = defaultdict(list)

    ego_times, ego_xy, ego_xyz, ego_yaws = [], [], [], []
    with states_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            st = json.loads(line)
            t = float(st["time_s"])
            if st.get("ego_position_W") is not None:
                ego_times.append(t)
                ego_xy.append(st["ego_position_W"][:2])
                ego_xyz.append(st["ego_position_W"])
                ego_yaws.append(st.get("ego_yaw_rad", 0.))
            in_win = (
                (window_start_s is None or t >= window_start_s - 1e-6)
                and (window_end_s is None or t <= window_end_s + 1e-6)
            )
            for actor in st.get("actors", []):
                aid = actor.get("id")
                pos = actor.get("position_W")
                if not aid or pos is None:
                    continue
                item = (t, [float(pos[0]), float(pos[1]), float(pos[2])], float(actor.get("yaw_rad", 0.0)), str(actor.get("model", "sedan")))
                full_pts[aid].append(item)
                if in_win:
                    win_pts[aid].append(item)

    actors_meta: dict[str, dict] = {}
    if actors_path is not None and Path(actors_path).is_file():
        raw_actors = json.loads(Path(actors_path).read_text(encoding="utf-8"))
        if isinstance(raw_actors, list):
            for a in raw_actors:
                if isinstance(a, dict) and a.get("id"):
                    actors_meta[a["id"]] = a

    accepted_static_mesh: set[str] = set()
    if static_mesh_review_path is not None and Path(static_mesh_review_path).is_file():
        sm_raw = json.loads(Path(static_mesh_review_path).read_text(encoding="utf-8"))
        if isinstance(sm_raw, dict):
            accepted_static_mesh = {k for k, v in sm_raw.items() if isinstance(v, dict) and v.get("accepted") is True}

    report_dims, road = {}, {}
    if report_path is not None and Path(report_path).is_file():
        rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if isinstance(rep.get("vehicle_dimensions_m"), dict):
            report_dims = rep["vehicle_dimensions_m"]
        road = rep.get("road") or {}

    pose_estimator = None
    if pose_config is not None and ego_times:
        from .v13_parked_pose import ParkedPoseEstimator

        pose_estimator = ParkedPoseEstimator(pose_config, ego_times, ego_xyz, ego_yaws, road,
                                            getattr(image_estimator, "tracks", None))

    static_ids: list[str] = []
    dynamic_ids: list[str] = []
    static_local_ids: list[str] = []
    seen_local_ids: set[str] = set()
    static_boxes_W: list[dict] = []
    static_frame_bboxes: dict[str, list[list[float]]] = defaultdict(list)
    tracks_summary: dict[str, dict] = {}
    fallback_boxes_W = []
    fallback_local_ids = []
    fallback_frame_bboxes = defaultdict(list)
    static_pose_support = {}
    roadside_anchors = {}
    confirmed_stops = {}

    for aid in sorted(win_pts.keys()):
        w_pts = win_pts[aid]
        f_pts = full_pts[aid]
        win_m = _track_motion_metrics(w_pts)
        full_m = _track_motion_metrics(f_pts)
        mesh_accepted = aid in accepted_static_mesh
        side_only = _is_side_repeater_only(aid, actors_meta.get(aid))

        static_kwargs = dict(
            side_repeater_only=side_only,
            max_end_to_end_m=max_end_to_end_m,
            max_net_speed_mps=max_net_speed_mps,
            max_median_speed_mps=max_median_speed_mps,
            side_max_end_to_end_m=side_max_end_to_end_m,
            side_max_net_speed_mps=side_max_net_speed_mps,
            side_max_median_speed_mps=side_max_median_speed_mps,
            hard_dynamic_end_to_end_m=hard_dynamic_end_to_end_m,
            hard_dynamic_median_speed_mps=hard_dynamic_median_speed_mps,
        )
        long_track_source = _long_track_static(win_m, full_m)
        if long_track_source:
            is_static = True
        else:
            win_ok = _is_motion_static(win_m, **static_kwargs)
            if mesh_accepted:
                post_pts = [p for p in f_pts if window_start_s is None or p[0] >= window_start_s - 1e-6]
                post_m = _track_motion_metrics(post_pts)
                tail_ok = _is_motion_static(post_m, **static_kwargs)
            else:
                tail_ok = _is_motion_static(full_m, **static_kwargs)

            is_static = bool(win_ok and tail_ok)
        meta = actors_meta.get(aid, {})
        samples = sorted((a for a in meta.get("samples", []) if a.get("position_W")
                          and a.get("camera_id") not in (None, "reconstructed")),
                         key=lambda a: a["time_s"])
        by_camera = defaultdict(list)
        for sample in samples:
            t = sample["time_s"]
            if w_pts[0][0] - .12 <= t <= w_pts[-1][0] + .12:
                by_camera[sample["camera_id"]].append(
                    (t, sample["position_W"], sample.get("yaw_rad", 0.)))
        camera_motion = {camera: _motion_evidence(rows) for camera, rows in by_camera.items()}
        motion_window, motion_full = _motion_evidence(w_pts), _motion_evidence(f_pts)
        motion_veto = _legacy_motion_veto(motion_window, motion_full, win_m, full_m, camera_motion)
        is_static = is_static and not motion_veto
        status = "static" if is_static else "dynamic"
        confidence = .9 if motion_veto else .7
        reason = motion_veto or "motion_thresholds"
        if is_static:
            ambiguous = max(win_m["p90_disp_m"], full_m["p90_disp_m"]) >= 2.
            confidence = .48 if ambiguous else .8
            reason = "long_track_static" if long_track_source else "stationary_world_cluster"
            if ambiguous:
                reason += "_uncertain_pose"
        original_status, original_reason = status, reason
        samples_by_camera = defaultdict(list)
        for sample in samples:
            samples_by_camera[sample["camera_id"]].append(
                (sample["time_s"], sample["position_W"], sample.get("yaw_rad", 0.), w_pts[0][3]))
        observed_motion = {camera: (_motion_evidence(rows), _track_motion_metrics(rows))
                           for camera, rows in samples_by_camera.items()}
        dims = _resolve_dims(w_pts[0][3], report_dims)
        image_motion = (image_estimator.estimate(dict(meta, id=aid), dims[2])
                        if image_estimator is not None else None)
        correlation = _ego_motion_correlation(f_pts, ego_times, ego_xy)
        status, motion_status, reason, confidence, uncertainty = _fuse_motion(
            original_status, original_reason, confidence, image_motion, observed_motion, correlation)
        if (pose_estimator is not None and status == "dynamic" and motion_status == "uncertain"
                and win_m["net_speed_mps"] < 4. and full_m["net_speed_mps"] < 4.):
            anchor = pose_estimator.roadside_anchor(samples, image_motion, dims, w_pts[0][0], w_pts[-1][0])
            if anchor is not None:
                roadside_anchors[aid] = anchor
                status = "static"
                reason = "stationary_roadside_reprojection"
                confidence = .65
        is_static = status == "static"
        tracks_summary[aid] = {
            "status": status,
            "reason": reason,
            "confidence": confidence,
            "original_status": original_status,
            "original_reason": original_reason,
            "final_status": motion_status,
            "classification_reason": reason,
            "stationary_evidence": image_motion["stationary_evidence"] if image_motion else None,
            "dynamic_evidence": image_motion["dynamic_evidence"] if image_motion else None,
            "ego_motion_correlation": correlation,
            "image_motion_residual": image_motion["image_motion_residual"] if image_motion else None,
            "reprojection_error": image_motion["reprojection_error"] if image_motion else None,
            "valid_observation_count": image_motion["valid_observation_count"] if image_motion else 0,
            "rejected_observation_count": image_motion["rejected_observation_count"] if image_motion else 0,
            "uncertainty_reason": uncertainty,
            "position_uncertainty_m": max(win_m["p90_disp_m"], full_m["p90_disp_m"]),
            "motion_evidence": {"window": motion_window, "full": motion_full,
                                "by_camera": camera_motion, "handoffs": len(meta.get("handoff_gaps") or [])},
            "long_track_static_source": long_track_source,
            "model": w_pts[0][3],
            "side_repeater_only": side_only,
            "static_mesh_accepted": mesh_accepted,
            "window": win_m,
            "full": full_m,
        }
        if image_motion is not None:
            tracks_summary[aid]["independent_motion"] = {
                "by_camera": image_motion["by_camera"], "uncovered_span_s": image_motion["uncovered_span_s"],
                "rejected": image_motion["rejected"], "confirmed_stop_spans": image_motion["confirmed_stop_spans"],
                "departure_s": image_motion["departure_s"],
            }

        if is_static:
            static_ids.append(aid)
            if aid not in seen_local_ids:
                seen_local_ids.add(aid)
                static_local_ids.append(aid)
            meta = actors_meta.get(aid, {})
            for lid in meta.get("local_ids") or ():
                if lid not in seen_local_ids:
                    seen_local_ids.add(lid)
                    static_local_ids.append(lid)
            pts_for_pose = [p for p in f_pts if window_start_s is None or p[0] >= window_start_s - 1e-6] if mesh_accepted else w_pts
            pose, yaw, restoration = _restoration_evidence(pts_for_pose, samples, ego_times, ego_xy, confidence)
            if aid in roadside_anchors:
                center, angle, fit = roadside_anchors[aid]
                pose = [float(center[0]), float(center[1]), pose[2]]
                yaw = float(angle + np.pi if np.cos(yaw-angle) < 0 else angle)
                restoration.update(mode="glb", reason=reason, roadside_fit=fit)
            tracks_summary[aid]["restoration"] = restoration
            box = dict(id=aid, model=w_pts[0][3], position_W=pose, yaw_rad=yaw,
                       dims_m=dims)
            static_boxes_W.append(box)
            frame_boxes = static_frame_bboxes
            if restoration["mode"] == "glb":
                fallback_boxes_W.append(box)
                fallback_local_ids.extend([aid, *(meta.get("local_ids") or ())])
                frame_boxes = fallback_frame_bboxes
                static_pose_support[aid] = (pts_for_pose[0][0], pts_for_pose[-1][0], samples,
                                            set(meta.get("local_ids") or ()) | {aid})
            for sample in meta.get("samples") or ():
                fid, bbox = sample.get("frame_id"), sample.get("bbox_xyxy")
                if fid and bbox is not None and len(bbox) == 4:
                    frame_boxes[fid].append([float(x) for x in bbox])
        else:
            dynamic_ids.append(aid)
            if pose_estimator is not None and motion_status == "parked_then_departed":
                departure = image_motion["departure_s"]
                spans = [p for p in image_motion["confirmed_stop_spans"] if p[0] < departure <= p[1]+.15]
                if not spans:
                    continue
                begin = min(p[0] for p in spans)
                parked_points = [p for p in f_pts if begin <= p[0] <= departure]
                if len(parked_points) < MIN_STATIC_SAMPLES:
                    continue
                pose, yaw, support = _restoration_evidence(parked_points, samples, ego_times, ego_xy, confidence)
                pose, yaw, reprojection = pose_estimator.estimate(
                    pose, yaw, dims, samples, set(meta.get("local_ids") or ()) | {aid}, begin, departure)
                support.update(reprojection)
                confirmed_stops[aid] = {
                    "position_W": pose, "yaw_rad": yaw, "start_s": begin, "end_s": departure,
                    "transition_s": max(.8, .25*np.linalg.norm(np.asarray(pose)-parked_points[-1][1])),
                }
                tracks_summary[aid]["confirmed_stop_anchor"] = support

    if pose_estimator is not None:
        for box in sorted(fallback_boxes_W, key=lambda row: tracks_summary[row["id"]]["confidence"], reverse=True):
            aid = box["id"]
            begin, end, samples, local_ids = static_pose_support[aid]
            center = np.asarray(box["position_W"][:2])
            neighbors = [other for other in static_boxes_W
                         if other["id"] != aid
                         and full_pts[other["id"]][0][0] <= end
                         and full_pts[other["id"]][-1][0] >= begin
                         and np.linalg.norm(np.asarray(other["position_W"][:2])-center) < 12.]
            for i in range(0, len(ego_times), 4):
                if begin <= ego_times[i] <= end and np.linalg.norm(np.asarray(ego_xy[i])-center) < 9.:
                    yaw = ego_yaws[i]
                    xyz = np.asarray(ego_xyz[i])-1.2*np.array([np.cos(yaw), np.sin(yaw), 0.])
                    neighbors.append(dict(position_W=xyz, yaw_rad=yaw, dims_m=_resolve_dims("ego", report_dims)))
            position, yaw, reprojection = pose_estimator.estimate(
                box["position_W"], box["yaw_rad"], box["dims_m"], samples, local_ids, begin, end, neighbors)
            box.update(position_W=position, yaw_rad=yaw)
            tracks_summary[aid]["restoration"].update(reprojection)
            tracks_summary[aid]["restoration"]["world_anchor_W"] = [round(x, 4) for x in position]
            tracks_summary[aid]["restoration"]["yaw_rad"] = round(yaw, 5)

    return {
        "thresholds": {
            "min_samples": MIN_STATIC_SAMPLES,
            "min_duration_s": MIN_STATIC_DURATION_S,
            "general": {
                "max_end_to_end_m": max_end_to_end_m,
                "max_net_speed_mps": max_net_speed_mps,
                "max_median_speed_mps": max_median_speed_mps,
            },
            "side_repeater_only": {
                "max_end_to_end_m": side_max_end_to_end_m,
                "max_net_speed_mps": side_max_net_speed_mps,
                "max_median_speed_mps": side_max_median_speed_mps,
            },
            "long_track_static": LONG_TRACK_STATIC.copy(),
            "hard_dynamic_guard": {
                "end_to_end_m_gt": hard_dynamic_end_to_end_m,
                "median_speed_mps_gt": hard_dynamic_median_speed_mps,
            },
        },
        "window_s": [window_start_s, window_end_s],
        "total_tracks": len(win_pts),
        "static_count": len(static_ids),
        "dynamic_count": len(dynamic_ids),
        "static_ids": static_ids,
        "dynamic_ids": dynamic_ids,
        "static_local_ids": static_local_ids,
        "static_boxes_W": static_boxes_W,
        "static_frame_bboxes": dict(static_frame_bboxes),
        "fallback_boxes_W": fallback_boxes_W,
        "fallback_local_ids": sorted(set(fallback_local_ids)),
        "fallback_frame_bboxes": dict(fallback_frame_bboxes),
        "confirmed_stop_poses_W": confirmed_stops,
        "tracks": tracks_summary,
    }


def strip_heavy_fields(summary: dict) -> dict:
    """Return compact classification summary suitable for metrics.json without per-frame bboxes."""
    return {
        "thresholds": summary.get("thresholds"),
        "window_s": summary.get("window_s"),
        "total_tracks": summary.get("total_tracks", 0),
        "static_count": summary.get("static_count", 0),
        "dynamic_count": summary.get("dynamic_count", 0),
        "static_ids": summary.get("static_ids", []),
        "dynamic_ids": summary.get("dynamic_ids", []),
        "static_local_ids": summary.get("static_local_ids", []),
        "fallback_ids": [box["id"] for box in summary.get("fallback_boxes_W", [])],
        "tracks": summary.get("tracks", {}),
    }


def format_classification_log(summary: dict) -> str:
    return (
        f"[v13_vehicles] total={summary['total_tracks']} "
        f"static={summary['static_count']} {summary['static_ids']} | "
        f"dynamic={summary['dynamic_count']} {summary['dynamic_ids']}"
    )


def box_iou_and_cover(box_a: list[float], box_b: list[float]) -> tuple[float, float]:
    """Return (IoU, intersection / area(box_a)) for [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1e-6, max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1))
    area_b = max(1e-6, max(0.0, bx2 - bx1) * max(0.0, by2 - by1))
    iou = inter / max(1e-6, area_a + area_b - inter)
    return iou, inter / area_a


def shift_boxes_to_local(static_boxes_W: list[dict], origin_W: np.ndarray) -> list[dict]:
    ox, oy = float(origin_W[0]), float(origin_W[1])
    out = []
    for box in static_boxes_W:
        p = box["position_W"]
        out.append({
            **box,
            "position_W": [float(p[0]) - ox, float(p[1]) - oy, float(p[2])],
        })
    return out


def project_static_boxes_2d(
    static_boxes_local: list[dict],
    C_W: np.ndarray,
    R_w2c: np.ndarray,
    K: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    pad_xy: float = 0.25,
    pad_z: float = 0.20,
) -> list[list[float]]:
    """Project local 3D oriented vehicle boxes to undistorted image [x1, y1, x2, y2] bboxes."""
    if not static_boxes_local:
        return []
    out: list[list[float]] = []
    for box in static_boxes_local:
        px, py, pz = box["position_W"]
        yaw = float(box["yaw_rad"])
        length, width, height = box["dims_m"]
        hl = 0.5 * float(length) + pad_xy
        hw = 0.5 * float(width) + pad_xy
        z0 = float(pz) - 0.15
        z1 = float(pz) + float(height) + pad_z
        corners_local = np.array(
            [[sx * hl, sy * hw, z] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for z in (z0, z1)],
            dtype=np.float64,
        )
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        corners_w = corners_local.copy()
        corners_w[:, :2] = corners_local[:, :2] @ rot.T + np.array([px, py], dtype=np.float64)
        cam = (corners_w - C_W[None, :]) @ R_w2c.T
        front = cam[:, 2] > 1.2
        if int(front.sum()) < 2:
            continue
        uv = cam[front] @ K.T
        us = uv[:, 0] / uv[:, 2]
        vs = uv[:, 1] / uv[:, 2]
        x1, x2 = float(np.min(us)), float(np.max(us))
        y1, y2 = float(np.min(vs)), float(np.max(vs))
        if x2 <= 0.0 or x1 >= img_w or y2 <= 0.0 or y1 >= img_h:
            continue
        out.append([
            max(0.0, x1),
            max(0.0, y1),
            min(float(img_w), x2),
            min(float(img_h), y2),
        ])
    return out


def points_in_static_boxes_np(
    xyz: np.ndarray,
    static_boxes_local: list[dict],
    *,
    pad_xy: float = 0.50,
    pad_z: float = 0.40,
) -> np.ndarray:
    """Return boolean mask for 3D points falling inside any static vehicle's padded OBB."""
    mask = np.zeros(len(xyz), dtype=bool)
    if not static_boxes_local or len(xyz) == 0:
        return mask
    pts = np.asarray(xyz, dtype=np.float32)
    for box in static_boxes_local:
        px, py, pz = box["position_W"]
        yaw = float(box["yaw_rad"])
        length, width, height = box["dims_m"]
        hl = 0.5 * float(length) + pad_xy
        hw = 0.5 * float(width) + pad_xy
        z_lo = float(pz) - 0.30
        z_hi = float(pz) + float(height) + pad_z
        dx = pts[:, 0] - np.float32(px)
        dy = pts[:, 1] - np.float32(py)
        c, s = np.float32(math.cos(yaw)), np.float32(math.sin(yaw))
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        z = pts[:, 2]
        mask |= (np.abs(lx) <= hl) & (np.abs(ly) <= hw) & (z >= z_lo) & (z <= z_hi)
    return mask


def points_in_static_boxes_torch(
    xyz,
    static_boxes_local: list[dict],
    *,
    pad_xy: float = 0.55,
    pad_z: float = 0.45,
):
    """Torch equivalent of points_in_static_boxes_np matching xyz's device."""
    import torch

    mask = torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
    if not static_boxes_local or len(xyz) == 0:
        return mask
    for box in static_boxes_local:
        px, py, pz = box["position_W"]
        yaw = float(box["yaw_rad"])
        length, width, height = box["dims_m"]
        hl = 0.5 * float(length) + pad_xy
        hw = 0.5 * float(width) + pad_xy
        z_lo = float(pz) - 0.30
        z_hi = float(pz) + float(height) + pad_z
        dx = xyz[:, 0] - float(px)
        dy = xyz[:, 1] - float(py)
        c, s = math.cos(yaw), math.sin(yaw)
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        z = xyz[:, 2]
        mask |= (lx.abs() <= hl) & (ly.abs() <= hw) & (z >= z_lo) & (z <= z_hi)
    return mask
