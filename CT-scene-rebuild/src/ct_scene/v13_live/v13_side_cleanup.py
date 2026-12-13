"""Conservative trimming of the two roadside Gaussian layers."""
import json
from pathlib import Path
import numpy as np


def unit(x, lo, hi):
    t=((x-lo)/(hi-lo)).clamp(0,1)
    return t*t*(3-2*t)


def repeated_road_support(hits, variance, directly_observed, corridor):
    """Require separated ray samples and stronger consensus outside mapped road."""
    agreeing = np.isfinite(variance) & (variance <= .038)
    measured = directly_observed & (hits >= 2)
    geometric = corridor & (hits >= 5) & (variance <= .022)
    return agreeing & (measured | geometric)


def road_coverage(supported, visible, regions, cell_area):
    """Count observed and unsupported road texels in the same world regions."""
    results = {}
    for name, region in regions.items():
        ref = int(np.count_nonzero(region))
        vis = int(np.count_nonzero(visible & region))
        valid = int(np.count_nonzero(supported & visible & region))
        rows = region.any(axis=1)
        row_coverage = (supported & visible & region).sum(axis=1) / np.maximum(region.sum(axis=1), 1)
        continuous = rows & (row_coverage >= .40)
        results[name] = dict(reference_m2=round(ref * cell_area, 2),
                             connected_row_ratio=round(float(continuous.sum() / rows.sum()), 4) if rows.any() else None,
                             valid_m2=round(valid * cell_area, 2),
                             visible_m2=round(vis * cell_area, 2),
                             coverage=round(valid / ref, 4) if ref else None,
                             unsupported_ratio=round((vis - valid) / vis, 4) if vis else None)
    return results


def within_road_psnr_budget(reference_db, candidate_db):
    return reference_db is None or (candidate_db is not None and candidate_db + .2 >= reference_db - 1e-6)


def splat_neighborhood(xyz, supported):
    """Count nearby centers and measure distance to independently supported geometry."""
    import cv2

    points = np.ascontiguousarray(xyz, dtype=np.float32)
    if not len(points):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
    params = dict(algorithm=1, trees=4)
    index = cv2.flann_Index(points, params)
    count = min(8, len(points))
    _, local_distance2 = index.knnSearch(points, count, params=dict(checks=40))
    local = np.maximum((local_distance2 < .48 ** 2).sum(axis=1) - 1, 0)
    reference = np.ascontiguousarray(points[supported])
    nearest = np.full(len(points), np.inf, dtype=np.float32)
    if len(reference):
        index = cv2.flann_Index(reference, params)
        _, distance2 = index.knnSearch(points, 1, params=dict(checks=40))
        nearest = np.sqrt(distance2[:, 0])
    return local, nearest


def floater_candidates(multiview, temporal, neighbors, distance, scale, anisotropy,
                       height, opacity, hits, visible, protected, *, cutoff=.52):
    """Evaluate weak support together with geometry and masked surface evidence."""
    neighborhood = np.clip(neighbors / 5., 0., 1.)
    surface = np.clip((1.00 - distance) / .75, 0., 1.)
    confidence = .40 * multiview + .26 * temporal + .19 * neighborhood + .15 * surface
    dynamic = (hits >= 2) & (hits >= .22 * visible)
    weak = confidence < cutoff
    unsupported = (distance >= .50) & (neighbors < 4)
    floating = (height >= .55) & (scale >= .15)
    stretched = (scale >= .29) | ((anisotropy >= 1.8) & (scale >= .17))
    doubtful = (weak & (unsupported | (temporal < .30)) & (floating | stretched))
    candidates = (dynamic | doubtful) & ~protected & (opacity > .003)
    remove = candidates & (dynamic | (confidence < cutoff - .07) | (distance > .85))
    return confidence, candidates, remove


def compact(checkpoint, keep):
    """Remove splats while preserving the Base/Detail split and road data."""
    n = checkpoint["base_count"]
    out = dict(checkpoint)
    for name in ("means", "quats", "scales", "colors", "opacity"):
        out[name] = checkpoint[name][keep]
    out["base_count"] = int(keep[:n].sum())
    out["detail_weight"] = checkpoint["detail_weight"][keep[n:]]
    if "temporal_agreement" in checkpoint:
        out["temporal_agreement"] = checkpoint["temporal_agreement"][keep]
    if "base_view_count" in checkpoint:
        out["base_view_count"] = checkpoint["base_view_count"][keep[:n]]
    return out


def trim(checkpoint, bounds, *, opposing_lane_prior=True, residual_views=(), protection_scale=1.):
    """Remove unsupported splats and retain the prior result for comparison."""
    import torch
    from .v13_background import map_xy_to_sd_torch

    lateral_range = (1.1, 3.0) if opposing_lane_prior else (0.8, 2.5)
    left_range = (2.0, 4.5) if opposing_lane_prior else lateral_range
    height_range = (1.2, 2.8)
    one = checkpoint["opacity"]
    xyz = checkpoint["means"]
    scales = checkpoint["scales"]
    s, xy, norm, left, right = (bounds[k] for k in ("s", "xy", "norm", "left", "right"))
    seg = xy[1:] - xy[:-1]
    station, lateral, _ = map_xy_to_sd_torch(
        xyz[:, :2], xy, seg, seg.square().sum(-1).clamp_min(1e-8), s, norm,
    )
    left_at = torch.from_numpy(np.interp(station.numpy(), s.numpy(), left.numpy())).to(lateral)
    right_at = torch.from_numpy(np.interp(station.numpy(), s.numpy(), right.numpy())).to(lateral)
    outside = torch.maximum(lateral-left_at, right_at-lateral).clamp_min(0)
    height = xyz[:, 2]
    n = checkpoint["base_count"]
    base = torch.arange(len(one)) < n
    observations = checkpoint.get("base_view_count")
    base_conf = unit(observations.float(), 0., 8.) if observations is not None else torch.full((n,), .5)
    detail_conf = ((checkpoint["detail_weight"]-.15)/.85).clamp(0, 1)
    confidence = torch.cat([base_conf, detail_conf])
    big = scales.max(dim=1).values
    ratio = big / scales.min(dim=1).values.clamp_min(1e-6)
    weak = 1 - unit(confidence, .25, .72)
    needle = unit(ratio, 1.35, 2.15)
    haze = unit(big, .25, .52) * (1 - unit(one, .06, .32))
    # Widen the road band near ground level. Fade elevated roadside
    # splats sooner to avoid bright halos beyond the curb.
    elevated_range = (.65, 2.0) if opposing_lane_prior else lateral_range
    side_fade = unit(outside, *lateral_range)
    if opposing_lane_prior:
        road_fade = torch.where(lateral > left_at, unit(outside, *left_range), side_fade)
        side_fade = torch.lerp(road_fade, unit(outside, *elevated_range), unit(height, .35, .95))
    tail = 1 - (1 - side_fade) * (1 - unit(height, *height_range))
    curb = (outside <= .55) & (height <= .38)
    static_boxes = bounds.get("static_boxes") or []
    static_veh = torch.zeros_like(curb)
    if static_boxes:
        from .v13_static_vehicles import points_in_static_boxes_torch

        static_veh = points_in_static_boxes_torch(xyz, static_boxes, pad_xy=0.55, pad_z=0.45)
        static_halo = points_in_static_boxes_torch(xyz, static_boxes, pad_xy=2.20, pad_z=1.50) & (~static_veh)
        if torch.any(static_halo):
            halo_tail = 1 - (
                (1 - unit(outside, lateral_range[0] + 2.2, lateral_range[1] + 2.2))
                * (1 - unit(height, height_range[0] + 1.5, height_range[1] + 1.5))
            )
            tail = torch.where(static_halo, halo_tail, tail)
        tail = torch.where(static_veh, torch.zeros_like(tail), tail)

    legacy_protected = curb | static_veh
    quality_fade = (1-.76*needle) * (1-.82*haze) * (1-.68*weak)
    factor = quality_fade * (1-.995*tail)
    factor = torch.where(curb, torch.maximum(factor, torch.full_like(factor, .80)), factor)
    if static_boxes:
        factor = torch.where(static_veh, torch.maximum(factor, torch.full_like(factor, .88)), factor)
    risk = (1.15*needle + 1.05*haze + 1.40*weak
            + .65*tail + .30*(1-unit(one, .03, .35)))
    legacy_removed = torch.zeros_like(base)
    for layer in (base, ~base):
        eligible = torch.where(layer & ~legacy_protected)[0]
        quota = min(int(np.ceil(.28 * int(layer.sum()))), len(eligible))
        order = torch.argsort(risk[eligible], descending=True, stable=True)
        legacy_removed[eligible[order[:quota]]] = True

    temporal = checkpoint.get("temporal_agreement", confidence).numpy()
    plausible = ((confidence.numpy() >= .58) & (temporal >= .45)
                 & (big.numpy() <= .55) & (one.numpy() >= .025))
    neighbors, distance = splat_neighborhood(xyz.numpy(), plausible | legacy_protected.numpy())
    if residual_views:
        mask_hits, visible_hits = object_surface_votes(xyz.numpy(), residual_views)
    else:
        mask_hits = visible_hits = np.zeros(len(xyz), dtype=np.uint16)
    reliable_stationary = (plausible & (neighbors >= 3) & (mask_hits < 2)
                           & (ratio.numpy() < 2.5))
    # The base lattice starts beyond the configured roadside offset. Its
    # lower supported splats can still project across the curb.
    radius = max(map(abs, bounds.get("side_pad", (0., 0.)))) + .50 + big.numpy()
    physical_support = (confidence.numpy() >= .15) | (neighbors >= 2)
    road_edge = ((outside.numpy() <= radius * protection_scale)
                 & (height.numpy() <= (.70 + big.numpy()) * protection_scale)
                 & (temporal >= .32) & physical_support & (mask_hits < 2))
    protected = legacy_protected.numpy() | reliable_stationary | road_edge
    combined, candidates, remove = floater_candidates(
        confidence.numpy(), temporal, neighbors, distance, big.numpy(), ratio.numpy(),
        height.numpy(), one.numpy(), mask_hits, visible_hits, protected,
    )
    # Leave weakly localized surface haze partially transparent. Repeated
    # dynamic residuals and isolated off-surface points still get removed.
    removed = torch.from_numpy(remove & ((combined < .42) | (distance > .85) | (mask_hits >= 2)))
    adaptive_opacity = one * factor
    # Change opacity only where independent evidence flags a suspect splat.
    adaptive_opacity[torch.from_numpy(candidates) & ~removed] *= .33
    layers = {}
    quantiles = (0., .25, .5, .75, 1.0)
    footprint = scales.sort(dim=1).values[:, -2:].prod(dim=1).clamp(.015, .65)
    candidate_t = torch.from_numpy(candidates)
    protected_t = torch.from_numpy(protected)
    for name, layer in (("base", base), ("detail", ~base)):
        total = int(layer.sum())
        selected = layer & removed
        quota = int(selected.sum())
        suspects = layer & candidate_t
        relevant = layer.numpy()
        layers[name] = dict(
            total_splats=total, candidate_floaters=int(suspects.sum()), removed_splats=quota,
            retained_splats=total-quota, removed_pct=round(100*quota/max(1, total), 3),
            fixed_quota_removed=int((layer & legacy_removed).sum()),
            curb_protected=int((layer & curb).sum()),
            static_vehicle_protected=int((layer & static_veh).sum()),
            road_edge_protected=int(np.count_nonzero(relevant & road_edge)),
            stationary_protected=int(np.count_nonzero(relevant & reliable_stationary)),
            protected_total=int((layer & protected_t).sum()),
            protected_retained=int((layer & protected_t & ~removed).sum()),
            confidence_quantiles=np.round(np.quantile(combined[relevant], quantiles), 3).tolist() if total else [],
            removed_high_anisotropy=int((selected & (needle > .5)).sum()),
            removed_large_low_opacity=int((selected & (haze > .25)).sum()),
            removed_low_support=int((selected & (weak > .5)).sum()),
            removed_mask_residual=int((selected & torch.from_numpy(mask_hits >= 2)).sum()),
            opacity_sum_before=round(float(one[layer].sum()), 3),
            opacity_sum_after=round(float(adaptive_opacity[layer & ~removed].sum()), 3),
            unsupported_opacity_area=dict(
                untrimmed=round(float((one * footprint)[suspects].sum()), 5),
                fixed_quota=round(float((one * factor * footprint)[suspects & ~legacy_removed].sum()), 5),
                adaptive=round(float((adaptive_opacity * footprint)[suspects & ~removed].sum()), 5),
            ),
        )
    out = compact(dict(checkpoint, opacity=adaptive_opacity), ~removed)
    legacy = compact(dict(checkpoint, opacity=one*factor), ~legacy_removed)
    return out, dict(layers=layers, lateral_fade_m=list(lateral_range),
                     opposing_lateral_fade_m=list(left_range), elevated_lateral_fade_m=list(elevated_range),
                     height_fade_m=list(height_range), confidence_quantile_levels=list(quantiles),
                     road_edge_protection_scale=protection_scale,
                     curb_protection_m={"outside": .55, "height": .38}), legacy


def object_seed_mask(xyz, views):
    """Reject seeds on a detected object's depth surface in multiple views.

    An image-space box alone does not veto a point behind the object.
    """
    hits, _ = object_surface_votes(xyz, views, stop_after=2)
    return hits >= 2


def object_surface_votes(xyz, views, *, stop_after=None):
    hits = np.zeros(len(xyz), dtype=np.uint16)
    visible = np.zeros_like(hits)
    for view in views:
        mask = view["gs_exclude_np"]
        if stop_after is not None and not mask.any():
            continue
        rotation = view["R_w2c_np"]
        camera = xyz @ rotation.T - view["C_W"] @ rotation.T
        z = camera[:, 2]
        eligible = (z >= 2.0) & (z <= 30.0)
        if stop_after is not None:
            eligible &= hits < stop_after
        ids = np.flatnonzero(eligible)
        if not ids.size:
            continue
        uv = camera[ids] @ view["K_np"].T
        u, v = np.floor(uv[:, :2] / uv[:, 2:]).astype(int).T
        h, w = mask.shape
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ids, u, v = ids[inside], u[inside], v[inside]
        if stop_after is not None:
            in_mask = mask[v, u] != 0
            ids, u, v = ids[in_mask], u[in_mask], v[in_mask]
        observed_depth = view["depth_metric_f16"][v, u].astype(np.float32)
        on_surface = abs(observed_depth-z[ids]) <= np.maximum(.65, .10*observed_depth)
        visible[ids[on_surface]] += 1
        hits[ids[on_surface & (mask[v, u] != 0)]] += 1
    return hits, visible


def write_mask(rows, shape, *, static_bboxes=None, dynamic_bboxes=None,
               undistort_fn=None, static_undist_bboxes=None, fallback_bboxes=()):
    """Exclude moving objects and parked actors assigned to GLB restoration."""
    import cv2
    from .v13_static_vehicles import box_iou_and_cover

    mask=np.zeros(shape,np.uint8)
    count=0
    vehicle_classes = {2, 5, 7}
    stat_raw = static_bboxes or ()
    stat_undist = static_undist_bboxes or ()
    dyn_raw = [*(dynamic_bboxes or ()), *fallback_bboxes]
    excluded = [list(box) for box in fallback_bboxes]
    for detection in rows:
        cls=detection.get("class_id")
        if cls not in {0,1,2,3,5,7} or detection.get("score",1.)<.18:
            continue
        x0,y0,x1,y1=map(float,detection["bbox_xyxy"])
        if cls in vehicle_classes and (stat_raw or stat_undist):
            det_box = [x0, y0, x1, y1]
            overlaps_dyn = any(box_iou_and_cover(det_box, db)[0] >= 0.25 for db in dyn_raw)
            if not overlaps_dyn:
                matches_stat = any(
                    (iou := box_iou_and_cover(det_box, sb)[0]) >= 0.30 or box_iou_and_cover(det_box, sb)[1] >= 0.60
                    for sb in stat_raw
                )
                if not matches_stat and stat_undist and undistort_fn is not None:
                    u_box = undistort_fn(det_box)
                    if u_box is not None:
                        matches_stat = any(
                            box_iou_and_cover(u_box, usb)[0] >= 0.30 or box_iou_and_cover(u_box, usb)[1] >= 0.60
                            for usb in stat_undist
                        )
                if matches_stat:
                    continue
        excluded.append([x0, y0, x1, y1])
    for x0, y0, x1, y1 in excluded:
        xpad=max(18,.20*(x1-x0))
        ypad=max(14,.17*(y1-y0))
        cv2.rectangle(mask,(math_floor(x0-xpad),math_floor(y0-ypad)),
                     (int(np.ceil(x1+xpad)),int(np.ceil(y1+ypad*1.6))),1,-1)
        count+=1
    return mask,count


def math_floor(v):
    return int(np.floor(v))


def load_detections(path):
    with Path(path).open(encoding="utf-8") as f:
        rows=(json.loads(line) for line in f)
        return {r["frame_id"]:r["detections"] for r in rows}
