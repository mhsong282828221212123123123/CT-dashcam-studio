"""Object-local Gaussian preparation and composition without torch."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from ..prototype_front import Renderer, model_vertices, rotation
from .v14_views import load_source_views, secondary_observations, world_camera


def instance_mask(session, image, box):
    """Match a YOLO segmentation instance to the tracked vehicle in a square crop."""
    x0, y0, x1, y1 = box
    side = 1.65 * max(x1-x0, y1-y0)
    ratio = 640 / side
    origin = np.array([(x0+x1-side)/2, (y0+y1-side)/2])
    affine = np.column_stack((np.eye(2)*ratio, -origin*ratio))
    crop = cv2.warpAffine(image, affine, (640, 640), borderValue=(114, 114, 114))
    tensor = cv2.dnn.blobFromImage(crop, 1/255, swapRB=True)
    output, prototypes = session.run(None, {session.get_inputs()[0].name: tensor})
    rows = output[0].T
    scores = rows[:, [6, 9, 11]].max(axis=1)  # COCO car, bus and truck
    keep = scores >= .25
    if not keep.any():
        return None
    rows, scores = rows[keep], scores[keep]
    low = rows[:, :2] - rows[:, 2:4]/2
    high = low + rows[:, 2:4]
    target = (np.reshape(box, (2, 2))-origin)*ratio
    intersection = np.maximum(0, np.minimum(high, target[1])-np.maximum(low, target[0])).prod(axis=1)
    iou = intersection / (rows[:, 2:4].prod(axis=1) + np.prod(target[1]-target[0]) - intersection)
    idx = np.argmax(iou * np.sqrt(scores))
    if iou[idx] < .55:
        return None
    logits = np.tensordot(rows[idx, -32:], prototypes[0], axes=1)
    mask = cv2.resize(logits, (640, 640)) > 0
    y, x = np.ogrid[:640, :640]
    mask &= (x >= low[idx, 0]) & (x < high[idx, 0]) & (y >= low[idx, 1]) & (y < high[idx, 1])
    if mask.sum() < .32*np.prod(target[1]-target[0]):
        return None
    return cv2.warpAffine(mask.astype(np.uint8), affine, image.shape[1::-1],
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)


def surface_seeds(vertices, count=18000):
    """Initialize local Gaussians by triangle area, retaining a prior for unseen faces."""
    triangles = vertices.reshape(-1, 3, 9)
    a, b, c = triangles[:, :, :3].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    rng = np.random.default_rng(14)
    faces = triangles[rng.choice(len(area), count, p=area/area.sum())]
    weights = rng.dirichlet(np.ones(3), count)
    return np.einsum("ij,ijk->ik", weights, faces).astype(np.float32)


def camera_view(center, angle, eye, axes):
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = axes @ rotation(angle)
    view[:3, 3] = axes @ (center - eye)
    return view


def chase_cameras(states, style, center, angle):
    eye = np.array(style["camera_eye"])
    forward = np.asarray(style["camera_target"], float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    axes = np.array([right, np.cross(forward, right), forward])
    focal = style["camera_zoom"] * 360 / np.tan(np.radians(26))
    intrinsic = np.array([[focal, 0, 640], [0, focal, 360], [0, 0, 1]], np.float32)
    views = []
    for frame in states:
        info = frame.get("camera_view", {})
        yaw = info.get("yaw_rad", frame["ego_yaw_rad"])
        origin = np.asarray(info.get("position_W", frame["ego_position_W"])) + rotation(yaw) @ eye
        views.append(camera_view(center, angle, origin, axes @ rotation(-yaw)))
    return intrinsic, np.stack(views)


def training_data(run, root, actor, box, vertices, start, end, *, actors=None, context=None, session=None):
    import onnxruntime as ort

    if session is None:
        weights = root.parent / "scene-models/model-review/yolo26m-seg.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
    frames, cameras, rig = context or load_source_views(run, root)
    primary = actor["camera_id"]
    paths = {f["frame_id"]: f for f in frames if f["camera_id"] in cameras}
    samples = [s for s in actor["samples"] if s.get("frame_id") in paths
               and paths[s["frame_id"]]["camera_id"] == primary and s.get("bbox_xyxy")
               and s.get("support") == "detector_observation" and start-2 <= s["time_s"] <= end+3]
    secondary, rejected = secondary_observations(
        run, actor, actors or [actor], box, vertices, frames, cameras, rig, start, end)
    groups = {primary: samples}
    for sample in secondary:
        groups.setdefault(sample["camera_id"], []).append(sample)
    data = []
    selected = {}
    for camera, samples in groups.items():
        selected[camera] = []
        rejections = rejected.setdefault(camera, {})
        limit = 28 if camera == primary else 16
        for i in np.linspace(0, len(samples)-1, min(len(samples), limit), dtype=int):
            sample = samples[i]
            frame = paths[sample["frame_id"]]
            result, reason = source_crop(run, frame, sample, cameras[camera], rig, session, box, vertices)
            if result is None:
                rejections[reason] = rejections.get(reason, 0) + 1
            else:
                selected[camera].append(result)
        count = len(selected[camera])
        if camera != primary and count < 4:
            rejections["insufficient_mask_views"] = count
            continue
        data.extend(selected[camera])
    if len(data) < 8:
        raise ValueError(f"Insufficient vehicle masks for {actor['id']}: {len(data)}; {rejected}")
    fields = ("views", "intrinsics", "fixed_intrinsics", "rgb", "masks", "times", "cameras", "source_ids")
    arrays = dict(zip(fields, map(np.stack, zip(*data))))
    arrays["association"] = np.asarray(json.dumps(rejected, sort_keys=True))
    return arrays


def source_crop(run, frame, sample, mount, rig, session, box, vertices):
    image = cv2.imread(str(run / "source" / frame["image"]))
    if image is None:
        return None, "unreadable_image"
    x0, y0, x1, y1 = sample["bbox_xyxy"]
    camera = frame["camera_id"]
    if min(x0, y0, image.shape[1]-x1, image.shape[0]-y1) < 5 or min(x1-x0, y1-y0) < (70 if camera == "front" else 50):
        return None, "small_or_clipped_detection"
    mask = instance_mask(session, image, sample["bbox_xyxy"])
    if mask is None:
        return None, "instance_mask_mismatch"
    time = sample["time_s"]
    eye, axes = world_camera(time, rig, mount)
    view = camera_view(np.asarray(box["position_W"]), box["yaw_rad"], eye, axes)
    xyz = vertices[::4, :3] @ view[:3, :3].T + view[:3, 3]
    if xyz[:, 2].min() < 1:
        return None, "behind_camera"
    uv = xyz[:, :2] / xyz[:, 2:]
    intrinsic, distortion = mount[:2]
    bounds = cv2.undistortPoints(np.array([[[x0, y0]], [[x1, y1]]]), intrinsic, distortion)[:, 0]
    size = 256
    zoom = .82 * size / np.max(bounds[1] - bounds[0])
    crop_k = np.eye(3, dtype=np.float32)
    crop_k[0, 0] = crop_k[1, 1] = zoom
    crop_k[:2, 2] = size / 2 - zoom * bounds.mean(axis=0)
    maps = cv2.initUndistortRectifyMap(intrinsic, distortion, None, crop_k, (size, size), cv2.CV_32FC1)
    rgb = cv2.remap(image, *maps, cv2.INTER_LINEAR)[:, :, ::-1]
    matte = cv2.remap(mask, *maps, cv2.INTER_NEAREST)
    if matte.sum() < 3500:
        return None, "small_instance_mask"
    # Keep the legacy front appearance score comparable. Secondary views train
    # with the unchanged physical projection, expressed in crop coordinates.
    k = crop_k.copy()
    if camera == "front":
        focal = zoom * (bounds[1] - bounds[0]) / np.ptp(uv, axis=0)
        k[0, 0], k[1, 1] = focal
        k[:2, 2] = size/2 - focal*(uv.min(axis=0)+uv.max(axis=0))/2
    return (view, k, crop_k, rgb, matte, time, camera, frame["frame_id"]), None



def render_glb_crops(asset, views, intrinsics, size):
    renderer = Renderer(str(asset), str(asset))
    ctx = renderer.ctx
    framebuffer = ctx.simple_framebuffer((size, size), components=4)
    out = []
    # Convert CV pixels and positive camera depth directly to clip coordinates.
    try:
        framebuffer.use()
        ctx.enable(renderer.gl.DEPTH_TEST)
        for view, k in zip(views, intrinsics, strict=True):
            transform = np.array([
                [2*k[0, 0]/size, 0, 2*k[0, 2]/size-1, 0],
                [0, -2*k[1, 1]/size, 1-2*k[1, 2]/size, 0],
                [0, 0, 300.2/299.8, -120/299.8],
                [0, 0, 1, 0],
            ])
            renderer.program["mvp"].write((transform @ view).T.astype("f4").tobytes())
            framebuffer.clear(0, 0, 0, 0, depth=1.)
            renderer.draw(renderer.models[1])
            crop = np.frombuffer(framebuffer.read(components=4, alignment=1), np.uint8).reshape(size, size, 4)
            out.append(crop[::-1].copy())
    finally:
        framebuffer.release()
        ctx.release()
    return np.stack(out)



def build_objects(run, root, output, boxes, classification, assets, start, end, python, env,
                  *, mode, ids, limit, steps, cache):
    import hashlib

    from .v13_composite_range import _build_assets
    from .v14_cache import object_key, rank_candidates

    all_actors = json.loads((run / "scene/actors.json").read_text(encoding="utf8"))
    actors = {actor["id"]: actor for actor in all_actors}
    boxes = {box["id"]: box for box in boxes}
    model_assets = _build_assets(assets)
    ranked, ineligible = rank_candidates(actors, boxes.values(), classification, start, end)
    selected = ids if mode == "selected" else ranked
    cache = Path(cache)
    context = load_source_views(run, root)
    revision = hashlib.sha256()
    for name in ("v14_object.py", "v14_object_train.py", "v14_views.py"):
        revision.update((Path(__file__).parent / name).read_bytes())
    for name in ("surrounding-prototype.json", "multicam-optical-candidates.json"):
        revision.update((root / "configs" / name).read_bytes())
    with (root.parent / "scene-models/model-review/yolo26m-seg.onnx").open("rb") as weights:
        revision.update(hashlib.file_digest(weights, "sha256").digest() if hasattr(hashlib, "file_digest")
                        else hashlib.sha256(weights.read()).digest())
    reports, directories = {}, {}
    for aid, track in classification["tracks"].items():
        physical = track["final_status"]
        backing = "fixed_glb" if aid in boxes else "background_gs" if physical == "static" else "dynamic_glb"
        reports[aid] = dict(actor_id=aid, physical_motion=physical, rendering_mode=backing,
                            accepted=False, fallback_reason=ineligible.get(aid))
        if aid in boxes:
            reports[aid].update(world_anchor_W=boxes[aid]["position_W"], yaw_rad=boxes[aid]["yaw_rad"])
            if mode == "selected" and aid not in ids:
                reports[aid]["fallback_reason"] = "not_selected"
    if not selected:
        return reports, directories
    for index, aid in enumerate(selected):
        box = boxes[aid]
        summary = reports[aid]
        if len(directories) >= limit:
            summary["fallback_reason"] = "object_limit"
            continue
        work = output / f"object-work-{index}"
        work.mkdir()
        try:
            asset = Path(model_assets[box["model"]])
            vertices = model_vertices(str(asset))
            data = training_data(run, root, actors[aid], box, vertices, start, end,
                                 actors=all_actors, context=context)
            include_glb = render_glb_crops(asset, data["views"], data["intrinsics"], data["rgb"].shape[1])
            states = [json.loads(line) for line in (output / "fixed-camera-states.jsonl").read_text(
                encoding="utf8").splitlines() if line.strip()]
            style = json.loads((output / "camera.json").read_text(encoding="utf8"))["render_style"]
            intrinsic, views = chase_cameras(states, style, np.asarray(box["position_W"]), box["yaw_rad"])
            budget = 18000 if len(data["times"]) >= 15 else 12000
            arrays = dict(**data, glb=include_glb, actor_id=np.asarray(aid),
                          center=np.asarray(box["position_W"]), yaw=np.asarray(box["yaw_rad"]),
                          seeds=surface_seeds(vertices, budget), chase_k=intrinsic, chase_views=views)
            key = object_key(arrays, steps=steps, revision=revision.hexdigest(), source=str(run.resolve()),
                             mesh=hashlib.sha256(asset.read_bytes()).hexdigest())
            model_path = cache / (key + ".npz")
            np.savez(work / "object-input.npz", **arrays)
            subprocess.run([str(python), "-u", "-m", "ct_scene.v13_live.v14_object_train",
                            str(work), str(steps), str(model_path), key], cwd=root, env=env, check=True)
            report = json.loads((work / "object-report.json").read_text(encoding="utf8"))
        except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
            summary["fallback_reason"] = str(exc)
            continue
        summary.update(report, world_anchor_W=box["position_W"], yaw_rad=box["yaw_rad"])
        if report["accepted"] and report["patch_count"]:
            summary.update(rendering_mode="object_gs", model_path=str(model_path))
            directories[aid] = work
        else:
            summary.update(accepted=False, fallback_reason=report.get("fallback_reason") or "no_chase_coverage")
    return reports, directories



def composite_object(canvas, gl_depth, path):
    with np.load(path) as patch:
        left, top = patch["origin"]
        rgb, alpha, depth = patch["rgb"], patch["alpha"], patch["depth"]
    h, w = alpha.shape
    region = canvas[top:top+h, left:left+w]
    z = gl_depth[top:top+h, left:left+w]
    # Match the OpenGL projection in prototype_front.Renderer.
    metric_depth = .2 * 300 / (300 - z*(300-.2))
    visible = (alpha > .005) & (depth > 0) & (depth < metric_depth)
    blended = rgb*255 + region*(1-alpha[..., None])
    region[visible] = np.clip(blended[visible], 0, 255).astype(np.uint8)


def composite_objects(background, gl_rgb, gl_depth, patches):
    """Blend per-pixel depth-sorted premultiplied object patches over opaque GLB and scene RGB."""
    metric_depth = .2 * 300 / (300 - gl_depth*(300-.2))
    output = np.where((gl_depth < 1.)[..., None], gl_rgb, background).astype(np.float32)
    counts = {}
    if not patches:
        return np.clip(output, 0, 255).astype(np.uint8), counts
    x0 = min(p["origin"][0] for p in patches.values())
    y0 = min(p["origin"][1] for p in patches.values())
    x1 = max(p["origin"][0]+p["alpha"].shape[1] for p in patches.values())
    y1 = max(p["origin"][1]+p["alpha"].shape[0] for p in patches.values())
    shape = (len(patches), y1-y0, x1-x0)
    layers = np.zeros((*shape, 4), np.float32)
    depths = np.full(shape, np.inf, np.float32)
    for index, patch in enumerate(patches.values()):
        left, top = patch["origin"]
        h, w = patch["alpha"].shape
        screen = np.s_[top:top+h, left:left+w]
        region = np.s_[index, top-y0:top-y0+h, left-x0:left-x0+w]
        alpha, depth = patch["alpha"], patch["depth"]
        visible = np.isfinite(depth) & (depth >= .2) & (alpha > .005) & (depth < metric_depth[screen])
        depths[region] = np.where(visible, depth, np.inf)
        layers[region][..., :3] = np.where(visible[..., None], patch["rgb"]*255, 0.)
        layers[region][..., 3] = np.where(visible, alpha, 0.)
    order = np.argsort(depths, axis=0, kind="stable")
    region = output[y0:y1, x0:x1]
    transmission = np.ones(region.shape[:2], np.float32)
    colors = np.zeros_like(region)
    visible_pixels = np.zeros(len(patches), dtype=bool)
    for plane in order:
        rgba = np.take_along_axis(layers, plane[None, ..., None], axis=0)[0]
        meaningful = (rgba[..., 3] * transmission) > .015
        visible_pixels[plane[meaningful]] = True
        colors += rgba[..., :3] * transmission[..., None]
        transmission *= 1-rgba[..., 3]
    region[:] = colors + region * transmission[..., None]
    counts.update(zip(patches, visible_pixels.tolist(), strict=True))
    return np.clip(output, 0, 255).astype(np.uint8), counts


def load_patch(path):
    try:
        with np.load(path, allow_pickle=False) as patch:
            result = {key: patch[key] for key in ("origin", "rgb", "alpha", "depth")}
        x, y = result["origin"]
        h, w = result["alpha"].shape
        if (x < 0 or y < 0 or x+w > 1280 or y+h > 720 or result["rgb"].shape != (h, w, 3)
                or result["depth"].shape != (h, w) or not np.isfinite(result["alpha"]).all()
                or not np.isfinite(result["rgb"]).all() or np.count_nonzero(result["alpha"] >= .25) < 4):
            return None
    except (OSError, ValueError, KeyError):
        return None
    return result
