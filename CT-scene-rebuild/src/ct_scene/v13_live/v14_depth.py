"""Depth-limited composition of source-supported background and solid actors."""
import numpy as np


def load_background(path):
    with np.load(path, allow_pickle=False) as packet:
        return {key: packet[key] for key in ("rgba", "depth", "sigma", "support", "ground_depth")}


def ground_visibility(background, depth):
    if background is None:
        return np.ones_like(depth, dtype=bool)
    return ~((background["support"] >= 189) & (background["ground_depth"] > 0)
             & (depth > background["ground_depth"].astype(np.float32)+.16))


def composite_depth(background_rgb, gl_rgb, gl_depth, patches, background=None):
    # Invert the display composition only at pixels where the sampled
    # background splats describe a coherent layer.
    depth = .2 * 300 / (300 - gl_depth*(300-.2))
    glb = (gl_depth < 1.) & ground_visibility(background, depth)
    metric = np.where(glb, depth, np.inf)
    canvas = np.where(glb[..., None], gl_rgb, background_rgb).astype(np.float32)
    stats = dict(background_over_glb_pixels=0, background_over_object_pixels=0,
                 below_ground_gs_pixels=0, below_ground_glb_pixels=int(np.count_nonzero((gl_depth < 1.) & ~glb)))
    if background is not None:
        rgba = background["rgba"]
        bg_alpha = rgba[..., 3].astype(np.float32) / 255.
        bg_depth = background["depth"].astype(np.float32)
        sigma = background["sigma"].astype(np.float32)
        confidence = ((bg_alpha >= .16) & np.isfinite(bg_depth) & np.isfinite(sigma)
                      & (bg_depth >= .5) & (sigma <= .29+.027*bg_depth))
        margin = .17 + 1.7*sigma
        foreground = glb & confidence & (bg_depth+margin < metric)
        stats["background_over_glb_pixels"] = int(foreground.sum())
        canvas[foreground] = rgba[foreground, :3] + (1-bg_alpha[foreground, None])*canvas[foreground]
    if not patches:
        return np.clip(canvas, 0, 255).astype(np.uint8), {}, stats

    x0 = min(p["origin"][0] for p in patches.values())
    y0 = min(p["origin"][1] for p in patches.values())
    x1 = max(p["origin"][0]+p["alpha"].shape[1] for p in patches.values())
    y1 = max(p["origin"][1]+p["alpha"].shape[0] for p in patches.values())
    area = np.s_[y0:y1, x0:x1]
    h, w = y1-y0, x1-x0
    # All accepted object samples are ordered per pixel. The background
    # joins this order only where its depth distribution clears the margin.
    layers = np.zeros((len(patches)+1, h, w, 4), np.float32)
    depths = np.full((len(patches)+1, h, w), np.inf, np.float32)
    active = np.zeros((h, w), dtype=bool)
    if background is not None:
        ground_support = background["support"]
        ground_depth = background["ground_depth"].astype(np.float32)
    for index, patch in enumerate(patches.values()):
        left, top = patch["origin"]
        ph, pw = patch["alpha"].shape
        screen = np.s_[top:top+ph, left:left+pw]
        region = np.s_[index, top-y0:top-y0+ph, left-x0:left-x0+pw]
        alpha, z = patch["alpha"], patch["depth"]
        visible = np.isfinite(z) & (z >= .2) & (alpha > .005) & (z < metric[screen])
        if background is not None:
            clipped = (ground_support[screen] >= 189) & (ground_depth[screen] > 0) & (z > ground_depth[screen]+.16)
            stats["below_ground_gs_pixels"] += int(np.count_nonzero(visible & clipped))
            visible &= ~clipped
        depths[region] = np.where(visible, z, np.inf)
        layers[region][..., :3] = np.where(visible[..., None], patch["rgb"]*255, 0.)
        layers[region][..., 3] = np.where(visible, alpha, 0.)
        active[region[1:]] |= visible

    base = canvas[area].copy()
    if background is not None:
        candidates = confidence[area] & (bg_depth[area]+margin[area] < metric[area])
        behind = (depths[:-1] > (bg_depth[area]+margin[area])) & np.isfinite(depths[:-1])
        use_bg = active & candidates & (behind.any(axis=0) | foreground[area])
        stats["background_over_object_pixels"] = int(np.count_nonzero(candidates & behind.any(axis=0)))
        premult = rgba[area][..., :3].astype(np.float32)
        transmission = 1-bg_alpha[area]
        reconstructed = np.clip((background_rgb[area]-premult) / np.maximum(transmission[..., None], .03), 0, 255)
        base[use_bg] = reconstructed[use_bg]
        on_glb = use_bg & glb[area]
        base[on_glb] = gl_rgb[area][on_glb]
        # The uncertainty margin lets a nearby actor win an ambiguous tie.
        depths[-1] = np.where(use_bg, bg_depth[area]+margin[area], np.inf)
        layers[-1, ..., :3] = np.where(use_bg[..., None], premult, 0.)
        layers[-1, ..., 3] = np.where(use_bg, bg_alpha[area], 0.)
    order = np.argsort(depths, axis=0, kind="stable")
    transmission = np.ones((h, w), np.float32)
    colors = np.zeros_like(base)
    seen = np.zeros(len(layers), dtype=bool)
    for plane in order:
        rgba_plane = np.take_along_axis(layers, plane[None, ..., None], axis=0)[0]
        visible = rgba_plane[..., 3]*transmission > .015
        seen[plane[visible]] = True
        colors += rgba_plane[..., :3] * transmission[..., None]
        transmission *= 1-rgba_plane[..., 3]
    canvas[area] = colors + base*transmission[..., None]
    return np.clip(canvas, 0, 255).astype(np.uint8), dict(zip(patches, seen[:-1].tolist(), strict=True)), stats
