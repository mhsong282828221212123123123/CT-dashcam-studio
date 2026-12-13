"""Selection and atomic storage of independently trained parked-object models."""
import hashlib
import json
import os
from zipfile import BadZipFile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


MODEL_ARRAYS = {"means": 3, "quats": 4, "scales": 3, "opacities": None, "colors": 3}
ALGORITHM_REVISION = "v14.4-1"


def object_key(data, *, steps, revision, source, mesh):
    digest = hashlib.sha256()
    digest.update(json.dumps([ALGORITHM_REVISION, revision, source, mesh, steps]).encode("utf8"))
    for name in sorted(set(data) - {"glb", "chase_k", "chase_views", "association"}):
        values = np.ascontiguousarray(data[name])
        digest.update(json.dumps([name, values.dtype.str, values.shape]).encode("utf8"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def read_model(path, expected_key):
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["cache_key"]) != expected_key:
                return None
            report = json.loads(str(data["model_report"]))
            model = {name: data[name] for name in MODEL_ARRAYS}
            count = report["gaussians"]
            if not report["accepted"] or not 8000 <= count <= 25000:
                return None
            if any(value.shape != ((count, width) if width else (count,))
                   or value.dtype.kind != "f" or not np.all(np.isfinite(value))
                   for (name, width), value in zip(MODEL_ARRAYS.items(), model.values(), strict=True)):
                return None
            if (np.any(model["scales"] <= 0) or np.any((model["opacities"] < 0) | (model["opacities"] > 1))
                    or np.any(np.linalg.norm(model["quats"], axis=1) < .5)
                    or np.any((model["colors"] < 0) | (model["colors"] > 1))):
                return None
            if not report["source_cameras"] or not report["validation_indices"] or not report["trained"]:
                return None
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError):
        return None
    return model, report


def write_model(path, cache_key, model, report, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=path.stem, suffix=".tmp", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez_compressed(stream, **model, cache_key=cache_key,
                                model_report=json.dumps(report, allow_nan=False),
                                center=data["center"], yaw=data["yaw"], actor_id=data["actor_id"])
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def rank_candidates(actors, boxes, classification, start, end):
    scores = {}
    fallback = {}
    for box in boxes:
        actor_id = box["id"]
        track = classification["tracks"][actor_id]
        actor = actors.get(actor_id, {})
        rows = [sample for sample in actor.get("samples", ())
                if sample.get("support") == "detector_observation" and sample.get("bbox_xyxy")
                and start-2 <= sample["time_s"] <= end+5]
        widths = [min(b[2]-b[0], b[3]-b[1]) for row in rows for b in [row["bbox_xyxy"]]]
        useful = [width for width in widths if width >= 50]
        restoration = track.get("restoration", {})
        anchored = (restoration.get("anchor_method") == "grounded_multiframe_reprojection"
                    and (restoration.get("anchor_reprojection_error") or 0) <= .20
                    and restoration.get("anchor_observations", 0) >= 6)
        if track["final_status"] == "dynamic" or not (track["confidence"] >= .55 and track["final_status"] == "static" or anchored):
            fallback[actor_id] = "insufficient_stationary_pose_confidence"
        elif len(useful) < 8:
            fallback[actor_id] = "insufficient_source_observations"
        else:
            baseline = min(float(restoration.get("camera_baseline_m") or 0), 12.)
            view_span = min(float(restoration.get("view_angle_span_deg") or 0), 70.)
            error = min(float(restoration.get("anchor_reprojection_error") or 0), 1.)
            cameras = len({row.get("camera_id") for row in rows})
            scores[actor_id] = (track["confidence"] * np.log1p(len(useful)) * np.median(useful)**.5
                                * (1 + .025*baseline + .006*view_span + .1*(cameras-1)) / (1 + error))
    ranked = sorted(scores, key=lambda actor_id: (-scores[actor_id], actor_id))
    return ranked, fallback
