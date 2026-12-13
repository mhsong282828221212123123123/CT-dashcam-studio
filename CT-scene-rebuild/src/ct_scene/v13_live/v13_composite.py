"""Vehicle shadows and frame selection for Studio's embedded exporter."""
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageFilter

from ..prototype_front import rotation


def shadow_offsets_for_model(model: str) -> tuple[float, ...]:
    if model in ("bus", "heavy_truck"):
        return (-2.6, 0.0, 2.6)
    if model in ("box_truck", "small_truck", "truck", "van"):
        return (-1.1, 1.1)
    return (0.0,)


def draw_dual_shadows(
    renderer,
    shadow_fbo,
    actors,
    ego_position,
    ego_yaw,
    view_position,
    view_yaw,
) -> tuple[np.ndarray, np.ndarray]:
    shadow_fbo.use()
    renderer.ctx.enable(renderer.gl.DEPTH_TEST)
    shadow_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

    ego_angle = ego_yaw - view_yaw
    ego_relative = (
        rotation(-view_yaw) @ (np.asarray(ego_position) - view_position)
        + rotation(ego_angle) @ np.array([-1.2, 0.0, 0.0])
    )
    renderer.draw(renderer.shadow, ego_relative, ego_angle)
    for actor in actors:
        if actor.get("ghost"):
            continue
        base_rel = rotation(-view_yaw) @ (np.asarray(actor["position_W"]) - view_position)
        rel_yaw = actor["yaw_rad"] - view_yaw
        rot_a = rotation(rel_yaw)
        for dx in shadow_offsets_for_model(actor["model"]):
            pos = base_rel + rot_a @ np.array([dx, 0.0, 0.0])
            renderer.draw(renderer.shadow, pos, rel_yaw)

    raw = shadow_fbo.read(components=4, alignment=1)
    rgba = np.frombuffer(raw, np.uint8).reshape(720, 1280, 4)[::-1]
    mask_u8 = np.where(rgba[:, :, 3] > 0, 255, 0).astype(np.uint8)
    mask_pil = Image.fromarray(mask_u8, mode="L")
    core_sh = (np.asarray(mask_pil.filter(ImageFilter.GaussianBlur(radius=3)), dtype=np.float32) / 255.0)[:, :, None]
    soft_sh = (np.asarray(mask_pil.filter(ImageFilter.GaussianBlur(radius=13)), dtype=np.float32) / 255.0)[:, :, None]
    return core_sh, soft_sh


def decode_selected(video_path: Path, want_idx: set[int]) -> dict[int, Image.Image]:
    out = {}
    max_i = max(want_idx)
    with av.open(str(video_path)) as cont:
        for idx, fr in enumerate(cont.decode(video=0)):
            if idx in want_idx:
                out[idx] = fr.to_image()
            if idx >= max_i:
                break
    return out
