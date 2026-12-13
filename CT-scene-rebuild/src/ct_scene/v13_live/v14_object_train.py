"""CUDA-only object reconstruction, separate from the background optimizer."""
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import gsplat
import numpy as np
import torch


def raster(model, view, k, size, depth=False):
    height, width = (size, size) if isinstance(size, int) else size
    rgb, alpha, _ = gsplat.rasterization(
        **model, viewmats=view[None].contiguous(), Ks=k[None].contiguous(),
        width=width, height=height, near_plane=.2, far_plane=300.,
        render_mode="RGB+ED" if depth else "RGB", packed=False)
    return rgb[0], alpha[0]


def silhouette_iou(a, b):
    return ((a & b).sum() / (a | b).sum().clamp(min=1)).item()


@torch.no_grad()
def evaluate(model, views, indices, fixed=None):
    errors, ious, centers = [], [], []
    for i in indices:
        view, k, target, mask = views[i]
        rgb, alpha = raster(model, view, k if fixed is None else fixed[i], len(mask))
        inside = mask[..., 0] > .5
        silhouette = alpha[..., 0] >= .5
        errors.append((rgb[inside]-target[inside]).square().mean().item())
        ious.append(silhouette_iou(inside, silhouette))
        center = inside.nonzero().float().mean(dim=0)
        centers.append((silhouette.nonzero().float().mean(dim=0)-center).norm().item()
                       if silhouette.any() else float(len(mask)))
    return dict(masked_psnr_db=round(-10*math.log10(max(1e-10, np.mean(errors))), 3),
                mask_iou=round(float(np.mean(ious)), 4),
                centroid_error_px=round(float(np.mean(centers)), 3))


def split_views(cameras, times):
    training, validation = [], []
    for camera in dict.fromkeys(cameras):
        indices = np.flatnonzero(cameras == camera)
        held = indices[2::5] if len(indices) >= 5 else indices[-1:]
        validation.extend(held.tolist())
        training.extend(i for i in indices if np.min(np.abs(times[i]-times[held])) >= .14)
    return training, validation


@torch.no_grad()
def surface_visibility(xyz, normals, view, k, mask):
    camera = xyz @ view[:3, :3].T + view[:3, 3]
    depth = camera[:, 2]
    pixels = (camera @ k.T)[:, :2] / depth.clamp(min=.01)[:, None]
    x, y = pixels.round().long().T
    h, w = mask.shape
    index = y.clamp(0, h-1)*w + x.clamp(0, w-1)
    valid = (depth > .2) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    zbuffer = torch.full((w*h,), torch.inf, device=depth.device)
    zbuffer.scatter_reduce_(0, index[valid], depth[valid], reduce="amin")
    eye = -view[:3, :3].T @ view[:3, 3]
    incidence = (normals*torch.nn.functional.normalize(eye-xyz)).sum(dim=1)
    return (valid & (depth <= zbuffer[index]+.14) & (mask.flatten()[index] > .5) & (incidence > .15))


@torch.no_grad()
def check_novel(model, initial, data):
    if "chase_views" not in data:
        return {}
    device = model["means"].device
    views = data["chase_views"]
    center_depth = views[:, 2, 3]
    indices = np.flatnonzero((center_depth > 9.) & (center_depth < 24.))
    if not len(indices):
        return {}
    start = indices[len(indices)//2]
    indices = range(max(0, start-2), min(len(views), start+3))
    k = torch.tensor(data["chase_k"], device=device)
    agreement, stability = [], []
    previous = None
    for i in indices:
        view = torch.tensor(views[i], device=device)
        centered = k.clone()
        centered[:2, 2] = 96 - k.diag()[:2] * view[:2, 3] / view[2, 3]
        _, before = raster(initial, view, centered, 192)
        _, after = raster(model, view, centered, 192)
        silhouette = after[..., 0] >= .5
        agreement.append(silhouette_iou(before[..., 0] >= .5, silhouette))
        if previous is not None:
            stability.append(silhouette_iou(silhouette, previous))
        previous = silhouette
    return {"elevated_prior_silhouette_iou": round(float(np.mean(agreement)), 4),
            "adjacent_centered_silhouette_iou": round(float(np.mean(stability)), 4) if stability else None,
            "frames": len(agreement)}


@torch.no_grad()
def write_comparison(model, data, report, output):
    from PIL import Image, ImageDraw

    if "glb" not in data:
        return
    target, mattes, glb, views, intrinsics, cameras = (
        data[k] for k in ("rgb", "masks", "glb", "views", "intrinsics", "cameras"))
    indices = report["validation_indices"]
    indices = list(dict.fromkeys([next(i for i in indices if cameras[i] == camera)
                                  for camera in dict.fromkeys(cameras)] + indices[:3]))[:4]
    width, height = 192, 160
    sheet = Image.new("RGB", (width*3, height*len(indices)+20))
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(("Original camera crop", "Existing GLB", "Object GS")):
        draw.text((width*col+5, 3), label, fill="white")
    for row, i in enumerate(indices):
        device = model["means"].device
        rgb, _ = raster(model, torch.tensor(views[i], device=device),
                        torch.tensor(intrinsics[i], device=device), len(mattes[i]))
        rgb = np.rint(np.clip(rgb.cpu().numpy(), 0., 1.)*255).astype(np.uint8)
        panels = (target[i] * mattes[i][..., None], glb[i, ..., :3], rgb)
        for col, panel in enumerate(panels):
            sheet.paste(Image.fromarray(panel).resize((height, height), Image.Resampling.LANCZOS),
                        (width*col+(width-height)//2, 20+height*row))
        draw.text((3, 22+height*row), str(cameras[i]), fill="white")
    sheet.save(output / "object-comparison.jpg", quality=91)



def train(data, steps=600):
    def tensor(key):
        return torch.as_tensor(data[key], device="cuda", dtype=torch.float32)

    views = list(zip(tensor("views"), tensor("intrinsics"), tensor("rgb")/255.,
                     tensor("masks")[..., None]))
    cameras = data["cameras"] if "cameras" in data else np.repeat("front", len(views))
    training, validation = split_views(cameras, data["times"])
    fixed = tensor("fixed_intrinsics") if "fixed_intrinsics" in data else tensor("intrinsics")
    if not training or not validation:
        raise ValueError("The source views have no independent temporal split")
    seeds = tensor("seeds")
    xyz = seeds[:, :3].contiguous()
    base = seeds[:, 6:9].clamp(.05, .95)
    # Front-only masks can erase the roof and far side when another car occludes
    # the silhouette. Estimate per-facet support from training cameras only.
    normals = torch.nn.functional.normalize(seeds[:, 3:6])
    support = torch.zeros(len(xyz), device=xyz.device)
    visible_by_camera = {camera: torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
                         for camera in dict.fromkeys(cameras)}
    for i in training:
        view = views[i][0]
        visible_by_camera[cameras[i]] |= surface_visibility(xyz, normals, view, fixed[i], views[i][3][..., 0])
        eye = -view[:3, :3].T @ view[:3, 3]
        toward_camera = torch.nn.functional.normalize(eye-xyz)
        support = torch.maximum(support, (normals*toward_camera).sum(dim=1))
    # Concentrate protection on the upper shell. Side silhouettes still
    # need to contract when the mesh prior is wider than the tracked car.
    grazing = (1.-support/.22).clamp(0., 1.)
    roof = ((normals[:, 2]-.55)/.3).clamp(0., 1.) * (xyz[:, 2] > .75*xyz[:, 2].max())
    observed = torch.stack(list(visible_by_camera.values())).any(dim=0)
    # A rear observation at grazing incidence cannot rewrite the upper shell.
    influence = (1.-torch.maximum(grazing, (~observed)*.90)*roof)[:, None]
    offset = torch.zeros_like(xyz, requires_grad=True)
    color = torch.logit(base).requires_grad_()
    radius = torch.zeros_like(xyz, requires_grad=True)
    opacity = torch.full_like(xyz[:, 0], 1., requires_grad=True)
    quats = torch.zeros((len(xyz), 4), device="cuda")
    quats[:, 0] = 1.
    quats.requires_grad_()
    optimizer = torch.optim.Adam([
        dict(params=[color], lr=.065), dict(params=[radius, opacity], lr=.025),
        dict(params=[offset], lr=.002), dict(params=[quats], lr=.008)])

    def parameters():
        scales = .022*(radius.clamp(-1.1, .85)*influence).exp()
        return dict(means=xyz+offset*influence, quats=torch.nn.functional.normalize(quats),
                    scales=scales, opacities=(1.+(opacity-1.)*influence[:, 0]).sigmoid(),
                    colors=torch.lerp(base, color.sigmoid(), influence))

    initial_model = {key: value.detach().clone() for key, value in parameters().items()}
    initial = evaluate(initial_model, views, validation)
    camera_indices = {str(camera): [i for i in validation if cameras[i] == camera]
                      for camera in dict.fromkeys(cameras)}
    train_seconds = perf_counter()
    rng = np.random.default_rng(14)
    for step in range(steps):
        if step % len(training) == 0:
            rng.shuffle(training)
        view, k, target, mask = views[training[step % len(training)]]
        optimizer.zero_grad(set_to_none=True)
        rgb, alpha = raster(parameters(), view, k, len(mask))
        loss = ((rgb-target*mask).abs().mean() + .32*(alpha-mask).abs().mean()
                + .35*offset.square().mean() + .0003*radius.square().mean()
                + .1*((offset*normals).sum(dim=1).square()*roof).mean())
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            offset.clamp_(-.09, .09)
        if step == steps*3//4:
            for group in optimizer.param_groups:
                group["lr"] *= .25
    model = {k: v.detach() for k, v in parameters().items()}
    report = dict(actor_id=str(data["actor_id"]), seed="vehicle_mesh_surface", steps=steps,
                  gaussians=len(xyz), prior_only=int((influence == 0).sum()),
                  training_masks=len(training), validation_masks=len(validation),
                  validation_times_s=data["times"][validation].tolist(),
                  initial=initial, trained=evaluate(model, views, validation),
                  validation_indices=validation,
                  training_seconds=round(perf_counter()-train_seconds, 2),
                  source_cameras=[str(camera) for camera in camera_indices],
                  accepted_observations={str(camera): int((cameras == camera).sum()) for camera in camera_indices},
                  rejected_observations=json.loads(str(data["association"])) if "association" in data else {},
                  unsupported_surface_fraction=round(float((~observed).float().mean()), 4),
                  surface_coverage_by_camera={str(camera): round(float(mask.float().mean()), 4)
                                             for camera, mask in visible_by_camera.items()},
                  trained_fixed=evaluate(model, views, validation, fixed=fixed),
                  registered_by_camera={camera: evaluate(model, views, indices) for camera, indices in camera_indices.items()},
                  calibrated_by_camera={camera: evaluate(model, views, indices, fixed=fixed)
                                       for camera, indices in camera_indices.items()},
                  novel_view=check_novel(model, initial_model, data))
    if "glb" in data:
        residuals, glb_iou = [], []
        glb = data["glb"]
        rgb, masks = data["rgb"], data["masks"].astype(bool)
        for i in validation:
            residuals.append(np.mean(((glb[i, ..., :3][masks[i]].astype(float) - rgb[i][masks[i]])/255.)**2))
            silhouette = glb[i, ..., 3] > 0
            glb_iou.append(np.sum(silhouette & masks[i]) / np.sum(silhouette | masks[i]))
        report["glb"] = {"masked_psnr_db": round(-10*math.log10(max(1e-10, np.mean(residuals))), 3),
                         "mask_iou": round(float(np.mean(glb_iou)), 4)}
    return model, report


@torch.no_grad()
def render_patches(model, data, output):
    k = torch.tensor(data["chase_k"], device="cuda")
    xyz = model["means"].cpu().numpy()
    centers = []
    for i, view in enumerate(data["chase_views"]):
        camera_xyz = xyz @ view[:3, :3].T + view[:3, 3]
        visible = camera_xyz[:, 2] >= .25
        if not visible.any():
            continue
        camera_xyz = camera_xyz[visible]
        pixels = (camera_xyz @ data["chase_k"].T)[:, :2] / camera_xyz[:, 2:]
        pad = min(128, int(12 + 100/max(.5, float(camera_xyz[:, 2].min()))))
        left, top = np.maximum(0, np.floor(pixels.min(axis=0)-pad)).astype(int)
        right, bottom = np.minimum([1280, 720], np.ceil(pixels.max(axis=0)+pad)).astype(int)
        if right-left < 3 or bottom-top < 3:
            continue
        patch_k = k.clone()
        patch_k[0, 2] -= left
        patch_k[1, 2] -= top
        result, alpha = raster(model, torch.tensor(view, device="cuda"), patch_k, (bottom-top, right-left), depth=True)
        rgba = torch.cat([result, alpha], dim=-1).cpu().numpy()
        if np.count_nonzero(rgba[..., 4] >= .25) < 4:
            continue
        np.savez_compressed(output/f"object-{i}.npz", origin=[left, top],
                            rgb=rgba[..., :3].astype(np.float16), alpha=rgba[..., 4].astype(np.float16),
                            depth=rgba[..., 3].astype(np.float32))
        centers.append(((left+right)//2, (top+bottom)//2))
    return centers


def assess_quality(report):
    trained = report["trained"]
    baseline = report.get("glb", report["initial"])
    if trained["mask_iou"] < .78:
        return "heldout_silhouette"
    if trained["masked_psnr_db"] < max(18., baseline["masked_psnr_db"] + 1.):
        return "heldout_appearance"
    if len(report["source_cameras"]) > 1:
        calibrated = report["calibrated_by_camera"].values()
        if any(item["mask_iou"] < .50 for item in calibrated):
            return "cross_camera_fixed_calibration"
        if any(item["masked_psnr_db"] < 17. for item in report["calibrated_by_camera"].values()):
            return "cross_camera_appearance"
    return None


def main(output, steps=600, cache_path=None, cache_key=None):
    from .v14_cache import read_model, write_model

    started = perf_counter()
    cached = read_model(cache_path, cache_key) if cache_path and cache_path.is_file() else None
    with np.load(output/"object-input.npz", allow_pickle=False) as data:
        if cached:
            params, report = cached
            model = {key: torch.as_tensor(value, device="cuda") for key, value in params.items()}
        else:
            model, report = train(data, steps=steps)
            report["fallback_reason"] = assess_quality(report)
            report["accepted"] = report["fallback_reason"] is None
            params = {key: value.cpu().numpy() for key, value in model.items()}
            report["training_vram_peak_mb"] = round(torch.cuda.max_memory_allocated()/1024**2, 1)
            if report["accepted"] and cache_path:
                write_model(cache_path, cache_key, params, report, data)
            if report["accepted"] and not cache_path:
                np.savez_compressed(output/"object.npz", **params, center=data["center"],
                                    yaw=data["yaw"], actor_id=data["actor_id"])
        centers = render_patches(model, data, output) if report["accepted"] else []
        write_comparison(model, data, report, output)
        report["patch_count"] = len(centers)
        report["vram_peak_mb"] = round(torch.cuda.max_memory_allocated()/1024**2, 1)
        report["vram_reserved_mb"] = round(torch.cuda.max_memory_reserved()/1024**2, 1)
        report["camera"] = report["source_cameras"][0]
        report["cache_hit"] = bool(cached)
        report["current_worker_seconds"] = round(perf_counter()-started, 2)
        (output/"object-report.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 600,
         Path(sys.argv[3]) if len(sys.argv) > 3 else None, sys.argv[4] if len(sys.argv) > 4 else None)
