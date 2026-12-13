"""Ground support from consistent source observations, with bounded under-car filling."""
from collections import defaultdict

import cv2
import numpy as np


def vehicle_samples(box):
    length, width, _ = box["dims_m"]
    yaw = box["yaw_rad"]
    c, s = np.cos(yaw), np.sin(yaw)
    rotate = np.array([[c, s], [-s, c]])
    tires = np.array([(x * length, y * width) for x in (-.31, .31) for y in (-.41, .41)])
    footprint = np.array([(x * length, y * width) for x in np.linspace(-.45, .45, 9)
                          for y in np.linspace(-.45, .45, 5)])
    return [local @ rotate + np.asarray(box["position_W"][:2]) for local in (tires, footprint)]


def supported_ground(observed, road, footprint, resolution):
    radius = max(1, round(.48 / resolution))
    index = np.arange(-radius, radius + 1)
    disk = np.hypot(index[:, None], index) <= radius
    support = observed | road
    closed = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_CLOSE, disk.astype(np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
    bracketed = closed.astype(bool) & ~support
    if not observed.any():
        return np.zeros_like(observed)
    distance = cv2.distanceTransform((~observed).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * resolution
    return bracketed & footprint & (distance <= .48)


def _independent_pixels(views, xy, color_transforms):
    count = np.zeros(len(xy), np.int16)
    semantic = np.zeros_like(count)
    votes = defaultdict(int)
    color = np.zeros((len(xy), 3), np.float32)
    squared = np.zeros_like(color)
    height = np.zeros(len(xy), np.float32)
    last_xy = np.full((len(xy), 2), np.inf)
    xyz = np.c_[xy.astype(np.float32), np.zeros(len(xy), np.float32)]
    for v in sorted(views, key=lambda view: view["time_s"]):
        optical = xyz @ v["R_w2c_np"].T + v["viewmat_np"][:3, 3]
        depth = optical[:, 2]
        projected = optical @ v["K_np"].T
        u, y = np.rint(projected[:, :2] / depth[:, None].clip(.1)).astype(int).T
        h, w = v["mask_np"].shape
        ids = np.flatnonzero((depth > 2.2) & (depth < 27.) & (u > 2) & (u < w-3)
                             & (y > .51*h) & (y < h*.91))
        if not len(ids):
            continue
        pixels = (y[ids], u[ids])
        evidence = v["mask_np"][pixels] & ~v["sky_canopy_np"][pixels]
        if "gs_exclude_np" in v:
            evidence &= ~v["gs_exclude_np"][pixels]
        image = v["img_exp_f32"][pixels]
        evidence &= ~((image[:, 1] > image[:, 0] + .045) & (image[:, 1] > image[:, 2] + .055))
        road = v["is_road_sem_np"][pixels]
        if "depth_metric_f16" in v:
            metric = v["depth_metric_f16"][pixels].astype(np.float32)
            residual = v["C_W"][2] * (1-metric/depth[ids])
            evidence &= road | (np.isfinite(residual) & (np.abs(residual) <= .19))
            residual = np.where(road, 0., residual)
        else:
            # Earlier calibrated front frames can contribute only where the
            # existing semantic model detected road.
            evidence &= road
            residual = np.zeros_like(road, dtype=np.float32)
        position = v["C_W"][:2]
        evidence &= (np.linalg.norm(last_xy[ids]-position, axis=1) >= .48)
        accepted = ids[evidence]
        if not len(accepted):
            continue
        last_xy[accepted] = position
        gain, bias = color_transforms.get(v["camera_id"], (1., 0.))
        rgb = np.clip(image[evidence]*gain+bias, 0., 1.)
        color[accepted] += rgb
        squared[accepted] += np.square(rgb)
        height[accepted] += residual[evidence]
        count[accepted] += 1
        semantic[accepted] += road[evidence]
        votes[v["camera_id"]] += len(accepted)
    n = np.maximum(count, 1)
    mean = color/n[:, None]
    variance = np.maximum(0., squared/n[:, None]-mean**2).mean(axis=1)
    return count, semantic, mean, variance, height/n, dict(votes)


def build_ground(views, xy, road_alpha, edge_distance, boxes, color_transforms, resolution, bounds, transform):
    shape = road_alpha.shape
    road = road_alpha >= .50
    footprint = np.zeros(shape, dtype=bool)
    u0, u1, v0, v1 = bounds
    center, rotation = transform

    def grid_indices(points):
        uv = (points-center) @ rotation.T
        column = np.rint((uv[:, 0]-u0)/(u1-u0)*(shape[1]-1)).astype(int)
        row = np.rint((uv[:, 1]-v0)/(v1-v0)*(shape[0]-1)).astype(int)
        valid = (column >= 0) & (column < shape[1]) & (row >= 0) & (row < shape[0])
        return np.clip(row, 0, shape[0]-1), np.clip(column, 0, shape[1]-1), valid

    for box in boxes:
        _, points = vehicle_samples(box)
        rows, cols, valid = grid_indices(points)
        footprint[rows[valid], cols[valid]] = True
    if footprint.any():
        near = cv2.distanceTransform((~footprint).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * resolution
    else:
        near = np.full(shape, np.inf)
    candidate = (road_alpha < .52) & ((edge_distance <= 2.6) | (near < 1.2))
    count, sem, color, variance, z, votes = _independent_pixels(views, xy[candidate], color_transforms)
    repeated = (count >= 2) & (variance < .012) & ((sem >= 2) | (np.abs(z) <= .13))
    observed = np.zeros(shape, bool)
    observed[candidate] = repeated
    _, components, stats, _ = cv2.connectedComponentsWithStats(observed.astype(np.uint8), connectivity=4)
    observed &= stats[components, cv2.CC_STAT_AREA] >= max(7, round(.20 / resolution**2))

    semantic = np.zeros(shape, bool)
    semantic[candidate] = sem >= 2
    z_map = np.zeros(shape, np.float32)
    z_map[candidate] = z
    inferred = supported_ground(observed, road, near < .32, resolution)
    rgb = np.zeros((*shape, 3), np.float32)
    rgb[candidate] = color
    rgb[~observed] = 0.
    if inferred.any():
        _, nearest = cv2.distanceTransformWithLabels((~observed).astype(np.uint8), cv2.DIST_L2,
                                                     cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
        smooth = cv2.blur(rgb, (3, 3))
        kernel = cv2.blur(observed.astype(np.float32), (3, 3))[..., None]
        palette = np.zeros((int(nearest.max())+1, 3), dtype=np.float32)
        palette[nearest[observed]] = (smooth / np.maximum(kernel, 1e-4))[observed]
        rgb[inferred] = palette[nearest[inferred]]
    measured = road | observed
    supported = measured | inferred
    metrics = dict(roadside_observed_area_m2=round(float(observed.sum()*resolution**2), 3),
                   roadside_inferred_area_m2=round(float(inferred.sum()*resolution**2), 3),
                   observed_road_semantic_outside_core_m2=round(float((observed & semantic).sum()*resolution**2), 3),
                   parking_grade_area_m2=round(float((observed & ~semantic & (near < .8)).sum()*resolution**2), 3),
                   unclassified_roadside_area_m2=round(float((observed & ~semantic & (near >= .8)).sum()*resolution**2), 3),
                   votes_by_camera=votes, vehicles={})
    contact_before = contact_after = contacts = 0
    for box in boxes:
        tires, points = vehicle_samples(box)
        row, col, inside = grid_indices(tires)
        before = road[row, col] & inside
        after = supported[row, col] & inside
        vertical = observed[row, col] & inside
        # The baseline anchor is retained. Report supported depth estimates only.
        errors = np.abs(box["position_W"][2]-z_map[row, col][vertical])
        rr, cc, valid = grid_indices(points)
        metrics["vehicles"][box["id"]] = dict(
            tire_sites=len(tires), supported_tires_before=int(before.sum()), supported_tires_after=int(after.sum()),
            inferred_tires=int((inferred[row, col] & inside).sum()),
            footprint_before=float(np.mean(road[rr, cc] & valid)),
            footprint_after=float(np.mean(supported[rr, cc] & valid)),
            observed_contact_vertical_mae_m=round(float(errors.mean()), 4) if errors.size else None)
        contact_before += int(before.sum())
        contact_after += int(after.sum())
        contacts += len(tires)
    metrics.update(tire_sites=contacts, supported_tires_before=contact_before, supported_tires_after=contact_after,
                   unsupported_tire_fraction_before=round(1-contact_before/contacts, 4) if contacts else None,
                   unsupported_tire_fraction_after=round(1-contact_after/contacts, 4) if contacts else None)
    edge = cv2.distanceTransform(observed.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    confidence = np.clip((edge*resolution-.08)/.53, 0., 1.)
    # Near the edge of observations let the existing scene show through.
    # The measured support mask and conservative fill remain independent.
    alpha = np.where(observed, .56+.28*confidence, np.where(inferred, .66, 0.)).astype(np.float32)
    return np.concatenate((rgb*alpha[..., None], alpha[..., None]), axis=2), metrics
