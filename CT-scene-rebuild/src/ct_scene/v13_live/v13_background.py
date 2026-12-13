"""Unified v13 Static Background Engine:
Dual-Layer Depth-Guided SH0 (0.04 m/px GPU BEV 3x3 SSAA + Continuous TV Hillside Base
+ Edge-Filtered Isotropic Depth-Anything-V2 Detail Layer at Full 1280x960).
"""
import argparse
from fractions import Fraction
import json
import math
import time
from pathlib import Path

import av
import cv2
import gsplat
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


LENS_CFG = Path(r"G:\3d\gemini\CT-scene-rebuild\configs\multicam-optical-candidates.json")
PROTO_CFG = Path(r"G:\3d\gemini\CT-scene-rebuild\configs\surrounding-prototype.json")

SCENES = {
    "highway": {
        "desc": "curb-steering-highway-002 (0..10s render, 0..12.2s train, v13 Dual-Layer Depth SH0)",
        "source_dir": Path(r"G:\3d\CT-scene-rebuild\runs\fresh-nov01-highway-001\source"),
        "tracks_path": Path(r"G:\3d\CT-scene-rebuild\runs\fresh-nov01-highway-001\tracks\observations.jsonl"),
        "road_masks_dir": Path(r"G:\3d\CT-scene-rebuild\runs\fresh-nov01-highway-001\road-masks"),
        "states_path": Path(r"G:\3d\gemini\CT-scene-rebuild\runs\gemini-3d-step4e-highway-001\render-states.jsonl"),
        "report_path": Path(r"G:\3d\gemini\CT-scene-rebuild\runs\gemini-3d-step4e-highway-001\report.json"),
        "train_start_s": 0.0,
        "train_end_s": 12.2,
        "render_start_s": 0.0,
        "render_end_s": 10.0,
        "d_min": -6.0,
        "d_max": 12.0,
        "bev_pad": (-2.20, 1.15),
        "core_pad": (-1.25, 0.35),
        "side_pad": (-2.05, 1.15),
        "fence_pad": (-1.90, 1.00),
        "floor_bounds": None,
        "slope_r": 0.10,
        "z_max": 8.6,
        "use_boundary_profile": True,
        "use_gap_occupancy": False,
        "d_offsets_r": [0.0, -1.0, -2.2, -3.8, -5.8, -8.4, -11.8, -16.2],
        "d_offsets_l": [0.0, 1.1, 2.4, 4.1, 6.3, 9.1, 12.6, 17.0],
        "z_base_r": [0.25, 0.85, 1.60, 2.50, 3.60, 4.90, 6.40],
        "z_base_l": [0.25, 0.85, 1.60, 2.50, 3.60, 4.90, 6.40],
    },
    "junction": {
        "desc": "fresh-oct18-junction-002 (20..30s render, 18.5..32.5s train, v13 Dual-Layer Depth SH0)",
        "source_dir": Path(r"G:\3d\CT-scene-rebuild\runs\fresh-oct18-junction-002\source"),
        "tracks_path": Path(r"G:\3d\CT-scene-rebuild\runs\fresh-oct18-junction-002\tracks\observations.jsonl"),
        "road_masks_dir": Path(r"G:\3d\CT-scene-rebuild\runs\fresh-oct18-junction-002\road-masks"),
        "states_path": Path(r"G:\3d\gemini\CT-scene-rebuild\runs\gemini-3d-step4e-junction-001\render-states.jsonl"),
        "report_path": Path(r"G:\3d\gemini\CT-scene-rebuild\runs\gemini-3d-step4e-junction-001\report.json"),
        "train_start_s": 18.5,
        "train_end_s": 32.5,
        "render_start_s": 20.0,
        "render_end_s": 30.0,
        "d_min": -8.0,
        "d_max": 12.0,
        "bev_pad": (-1.50, 1.50),
        "core_pad": (-0.50, 0.50),
        "side_pad": (-1.65, 1.65),
        "fence_pad": (-1.50, 1.50),
        "floor_bounds": (-3.2, 6.2),
        "slope_r": 0.0,
        "z_max": 9.2,
        "use_boundary_profile": False,
        "use_gap_occupancy": True,
        "d_offsets_r": [0.0, -1.1, -2.4, -4.0, -6.0, -8.6, -12.0, -16.5],
        "d_offsets_l": [0.0, 1.1, 2.4, 4.0, 6.0, 8.6, 12.0, 16.5],
        "z_base_r": [0.25, 0.90, 1.75, 2.80, 4.10, 5.70, 7.60],
        "z_base_l": [0.25, 0.90, 1.75, 2.80, 4.10, 5.70, 7.60],
    },
}


CITY_SOURCE = Path(r"G:\3d\CT-scene-rebuild\runs\practical-fresh-aug25-pipeline-001")
CITY_RUN = Path(r"G:\3d\gemini\CT-scene-rebuild\runs\gemini-3d-w2-aug25-001")
for scene_id, start in (("city", 7.0), ("city-parking", 28.0)):
    SCENES[scene_id] = {
        **SCENES["junction"],
        "source_dir": CITY_SOURCE / "source",
        "step4e_dir": CITY_RUN,
        "render_start_s": start,
        "render_end_s": start + 10,
        "desc": f"Aug25 {scene_id} {start:g}..{start + 10:g}s, v13",
        "tracks_path": CITY_SOURCE / "tracks/observations.jsonl",
        "road_masks_dir": CITY_SOURCE / "road-masks",
        "states_path": CITY_RUN / "render-states.jsonl",
        "report_path": CITY_RUN / "report.json",
        "train_start_s": start - 1.5,
        "train_end_s": start + 12.5,
        "floor_bounds": (-2.8, 4.0),
        "use_gap_occupancy": False,
    }

TRAIN_CAMS = ("front", "left_repeater", "right_repeater")
W_IMG, H_IMG = 1280, 960
W_RENDER, H_RENDER = 1280, 720
STEPS = 3000
MAX_DET_GS = 60000
SEED = 20261212
DS = DD = 0.03


def rz_np(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rx_np(pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def yaw_to_quat_wxyz(yaws: np.ndarray) -> np.ndarray:
    half = 0.5 * yaws
    q = np.zeros((len(yaws), 4), dtype=np.float32)
    q[:, 0] = np.cos(half)
    q[:, 3] = np.sin(half)
    return q


def camera_matrix(profile: dict) -> tuple[np.ndarray, np.ndarray]:
    f, cx, cy = profile["params"][:3]
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = list(profile["params"][3:])
    D = np.array([d[0] if len(d) > 0 else 0.0, d[1] if len(d) > 1 else 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return K, D


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, win_size: int = 11,
              valid: torch.Tensor | None = None) -> torch.Tensor:
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = win_size // 2
    mu1 = F.avg_pool2d(pred, win_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(target, win_size, stride=1, padding=pad)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.avg_pool2d(pred * pred, win_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(target * target, win_size, stride=1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool2d(pred * target, win_size, stride=1, padding=pad) - mu1_mu2
    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    if valid is None:
        return 1.0 - ssim_map.mean()
    keep = F.avg_pool2d(valid.float(), win_size, stride=1, padding=pad) >= .999
    return ((1.0 - ssim_map)*keep).sum() / (keep.sum()*pred.shape[1]).clamp_min(1)


def detect_sky_masks(img_undist: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img_undist.shape[:2]
    hsv = cv2.cvtColor(img_undist, cv2.COLOR_RGB2HSV)
    sky_cand = np.zeros((h, w), dtype=np.uint8)
    upper_h = int(h * 0.52)
    sky_cand[:upper_h, :] = ((hsv[:upper_h, :, 1] < 52) & (hsv[:upper_h, :, 2] > 108)).astype(np.uint8)
    _, labels = cv2.connectedComponents(sky_cand, connectivity=4)
    top_labels = np.unique(labels[:max(6, int(h * 0.012)), :])
    top_labels = top_labels[top_labels > 0]
    sky_conn = np.isin(labels, top_labels) if len(top_labels) > 0 else np.zeros((h, w), dtype=bool)

    canopy_holes = np.zeros((h, w), dtype=bool)
    up_c = int(h * 0.50)
    canopy_holes[:up_c, :] = (hsv[:up_c, :, 1] < 48) & (hsv[:up_c, :, 2] > 112)
    return sky_conn, sky_conn | canopy_holes, hsv


def _bilinear_sample(arr: np.ndarray, uf: np.ndarray, vf: np.ndarray) -> np.ndarray:
    u0 = np.floor(uf).astype(np.int32)
    v0 = np.floor(vf).astype(np.int32)
    du = (uf - u0).astype(np.float32)
    dv = (vf - v0).astype(np.float32)
    w00 = (1.0 - du) * (1.0 - dv)
    w10 = du * (1.0 - dv)
    w01 = (1.0 - du) * dv
    w11 = du * dv
    if arr.ndim == 2:
        return arr[v0, u0] * w00 + arr[v0, u0 + 1] * w10 + arr[v0 + 1, u0] * w01 + arr[v0 + 1, u0 + 1] * w11
    return (
        arr[v0, u0] * w00[:, None]
        + arr[v0, u0 + 1] * w10[:, None]
        + arr[v0 + 1, u0] * w01[:, None]
        + arr[v0 + 1, u0 + 1] * w11[:, None]
    )


def map_xy_to_sd_torch(
    xy_flat: torch.Tensor,
    spine_xy_t: torch.Tensor,
    spine_seg_t: torch.Tensor,
    spine_len2_t: torch.Tensor,
    spine_s_t: torch.Tensor,
    spine_norm_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coarse-to-fine projection onto road spine."""
    device = xy_flat.device
    M = len(xy_flat)
    s_vals = torch.empty((M,), device=device, dtype=torch.float32)
    d_vals = torch.empty((M,), device=device, dtype=torch.float32)
    norm_vals = torch.empty((M, 2), device=device, dtype=torch.float32)
    n_v = len(spine_xy_t)
    n_seg = len(spine_seg_t)
    stride = 10
    coarse_idx = torch.arange(0, n_v, stride, device=device)
    coarse_xy = spine_xy_t[coarse_idx]
    rel_offsets = torch.arange(-stride - 2, stride + 3, device=device, dtype=torch.long)
    chunk = 131072

    for start in range(0, M, chunk):
        qc = xy_flat[start:start + chunk]
        cdiff = qc[:, None, :] - coarse_xy[None, :, :]
        c_nn = torch.argmin((cdiff * cdiff).sum(dim=-1), dim=1)
        base_v = coarse_idx[c_nn]
        cand_v = (base_v[:, None] + rel_offsets[None, :]).clamp(0, n_v - 1)
        fdiff = qc[:, None, :] - spine_xy_t[cand_v]
        f_pos = torch.argmin((fdiff * fdiff).sum(dim=-1), dim=1)
        nn = cand_v.gather(1, f_pos[:, None]).squeeze(1)

        seg0 = (nn - 1).clamp(0, n_seg - 1)
        seg1 = nn.clamp(0, n_seg - 1)

        def _proj(seg_idx):
            a = spine_xy_t[seg_idx]
            ab = spine_seg_t[seg_idx]
            l2 = spine_len2_t[seg_idx]
            ap = qc - a
            t = ((ap * ab).sum(dim=-1) / l2).clamp(0.0, 1.0)
            closest = a + t[:, None] * ab
            err2 = ((qc - closest) ** 2).sum(dim=-1)
            s_c = spine_s_t[seg_idx] + t * (spine_s_t[seg_idx + 1] - spine_s_t[seg_idx])
            n_c = F.normalize((1.0 - t[:, None]) * spine_norm_t[seg_idx] + t[:, None] * spine_norm_t[seg_idx + 1], dim=-1)
            d_c = ((qc - closest) * n_c).sum(dim=-1)
            return err2, s_c, d_c, n_c

        e0, s0, d0, n0 = _proj(seg0)
        e1, s1, d1, n1 = _proj(seg1)
        pick0 = e0 < e1
        s_vals[start:start + chunk] = torch.where(pick0, s0, s1)
        d_vals[start:start + chunk] = torch.where(pick0, d0, d1)
        norm_vals[start:start + chunk] = torch.where(pick0[:, None], n0, n1)

    return s_vals, d_vals, norm_vals


def sample_bev_rectilinear(
    rect_tex_t: torch.Tensor,
    C_W_t: torch.Tensor,
    R_w2c_t: torch.Tensor,
    K_t: torch.Tensor,
    width: int,
    height: int,
    mu_t: torch.Tensor,
    R_pca_t: torch.Tensor,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    bg_rgb_t: torch.Tensor,
    *, geometry: bool = False, fine=None,
) -> tuple[torch.Tensor, ...]:
    device = C_W_t.device
    us = torch.arange(width, device=device, dtype=torch.float32) + 0.5
    vs = torch.arange(height, device=device, dtype=torch.float32) + 0.5
    vv, uu = torch.meshgrid(vs, us, indexing="ij")
    fx, fy = K_t[0, 0], K_t[1, 1]
    cx, cy = K_t[0, 2], K_t[1, 2]
    dirs_c = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)], dim=-1)
    rays_w = dirs_c @ R_w2c_t
    rz = rays_w[:, :, 2]
    valid_ray = rz < -1e-4
    t_hit = torch.where(valid_ray, -C_W_t[2] / rz.clamp_max(-1e-4), torch.zeros_like(rz))
    valid_hit = valid_ray & (t_hit > 0.5) & (t_hit < 320.0)

    pts_xy = C_W_t[:2].view(1, 1, 2) + t_hit.unsqueeze(-1) * rays_w[:, :, :2]
    uv = (pts_xy - mu_t.view(1, 1, 2)) @ R_pca_t.transpose(0, 1)
    u_c, v_c = uv[:, :, 0], uv[:, :, 1]
    in_rect = valid_hit & (u_c >= u_min) & (u_c <= u_max) & (v_c >= v_min) & (v_c <= v_max)

    gx = 2.0 * (u_c - u_min) / (u_max - u_min) - 1.0
    gy = 2.0 * (v_c - v_min) / (v_max - v_min) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(rect_tex_t.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    road_rgb = sampled[:3].permute(1, 2, 0)
    if fine is not None:
        detail = F.grid_sample(fine, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        road_rgb = (road_rgb+detail[0,0,:,:,None]).clamp(0.,1.)
    road_a = sampled[3] * in_rect.float()
    comp = bg_rgb_t.view(1, 1, 3) * (1.0 - road_a.unsqueeze(-1)) + road_rgb * road_a.unsqueeze(-1)
    if geometry:
        return comp, sampled[4]*in_rect, torch.where(in_rect, t_hit, 0.)
    return comp, road_a


def sin2_bell_torch(z: torch.Tensor, z_min: float, z_max: float) -> torch.Tensor:
    u = (z - z_min) / max(z_max - z_min, 1e-6)
    inside = (u > 0.0) & (u < 1.0)
    return torch.where(inside, torch.sin(math.pi * u.clamp(0.0, 1.0)) ** 2, torch.zeros_like(z))


def fuse_bev_views_gpu(
    views: list[dict],
    bev_xy_t: torch.Tensor,
    bev_valid_t: torch.Tensor,
    n_s: int,
    n_d: int,
    s_min: float,
    cam_weights: dict[str, float],
    depth_ranges: dict[str, tuple[float, float]],
    color_xfms: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ref_rgb_t: torch.Tensor | None = None,
    tau_irls: float = 0.045,
    use_far_fallback: bool = True,
    return_sem_w: bool = False,
    return_evidence: bool = False,
    detail=None,
) -> tuple[np.ndarray, ...]:
    """GPU-accelerated 0.04 m/px BEV fusion via F.grid_sample + index_add_."""
    device = bev_xy_t.device
    N_tot = n_s * n_d
    bev_mat_t = bev_xy_t.view(n_s, n_d, 2)
    valid_mat_t = bev_valid_t.view(n_s, n_d)

    rgb_sum = torch.zeros((N_tot, 3), device=device, dtype=torch.float32)
    w_sum = torch.zeros((N_tot,), device=device, dtype=torch.float32)
    fall_sum = torch.zeros((N_tot, 3), device=device, dtype=torch.float32)
    fall_w = torch.zeros((N_tot,), device=device, dtype=torch.float32)
    sem_w_acc = torch.zeros((N_tot,), device=device, dtype=torch.float32) if return_sem_w else None

    if return_evidence:
        hits = torch.zeros((N_tot,), device=device)
        squared_sum = torch.zeros((N_tot,), device=device)

    if detail is not None:
        from .v15_road import source_quality
        quality_sum = torch.zeros_like(rgb_sum)
        quality_weight = torch.zeros_like(w_sum)
        votes = torch.zeros_like(w_sum)
    for v_item in views:
        cam = v_item["camera_id"]
        cw = cam_weights.get(cam, 0.0)
        if cw <= 0.0:
            continue
        z_lo, z_hi = depth_ranges[cam]
        s_ego = v_item["ego_s"]
        i_s0 = max(0, int((s_ego - 32.0 - s_min) / DS))
        i_s1 = min(n_s, int((s_ego + 78.0 - s_min) / DS) + 1)
        if i_s1 <= i_s0:
            continue

        valid_sub = valid_mat_t[i_s0:i_s1].reshape(-1)
        sub_idx_local = torch.nonzero(valid_sub, as_tuple=False).squeeze(1)
        if len(sub_idx_local) == 0:
            continue
        xy_v = bev_mat_t[i_s0:i_s1].reshape(-1, 2)[sub_idx_local]
        pts_v = torch.cat([xy_v, torch.zeros((len(xy_v), 1), device=device), torch.ones((len(xy_v), 1), device=device)], dim=1)

        vm_t = torch.from_numpy(v_item.get("road_view",v_item["viewmat_np"])).to(device)
        K_t = torch.from_numpy(v_item["K_np"]).to(device)
        P_c = (vm_t @ pts_v.T)[:3, :]
        zc = P_c[2]
        front_m = (zc > min(2.5, z_lo)) & (zc < 74.0)
        if not torch.any(front_m):
            continue

        f_idx = sub_idx_local[front_m]
        zc_f = zc[front_m]
        uv_h = K_t @ P_c[:, front_m]
        uf = uv_h[0] / zc_f
        vf = uv_h[1] / zc_f
        in_b = (uf >= 1.0) & (uf < W_IMG - 2.0) & (vf >= 1.0) & (vf < H_IMG - 2.0)
        if not torch.any(in_b):
            continue

        uf_v = uf[in_b]
        vf_v = vf[in_b]
        zc_v = zc_f[in_b]
        glob_idx = i_s0 * n_d + f_idx[in_b]

        gx = (2.0 * uf_v / (W_IMG - 1.0) - 1.0).view(1, 1, -1, 1)
        gy = (2.0 * vf_v / (H_IMG - 1.0) - 1.0).view(1, 1, -1, 1)
        grid = torch.cat([gx, gy], dim=-1)

        mask = v_item["bev_mask_f32"]
        if return_evidence:
            if cam.endswith("_repeater"):
                img = v_item["img_exp_f32"]
                vegetation = (img[..., 1] > img[..., 0] + .025) & (img[..., 1] > img[..., 2] + .035)
                lower = np.arange(H_IMG)[:, None] >= int(H_IMG * .50)
                mask = (v_item["mask_np"] & lower & ~v_item["sky_canopy_np"] & ~vegetation).astype(np.float32)
            else:
                mask = v_item.get("sem_road_f32", mask)
            mask = mask * ~v_item.get("gs_exclude_np", np.zeros((), dtype=bool))
        bmask_tex = torch.from_numpy(mask).to(device).view(1, 1, H_IMG, W_IMG)
        m_grid = F.grid_sample(bmask_tex, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(-1)
        ok = m_grid > 0.99
        if not torch.any(ok):
            continue

        grid_ok = grid[:, :, ok, :]
        zc_ok = zc_v[ok]
        idx_ok = glob_idx[ok]

        img_tex = torch.from_numpy(v_item["img_exp_f32"]).to(device).permute(2, 0, 1).unsqueeze(0)
        sampled_rgb = F.grid_sample(img_tex, grid_ok, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
        if color_xfms is not None and cam in color_xfms:
            g_t = torch.from_numpy(color_xfms[cam][0]).to(device).view(1, 3)
            b_t = torch.from_numpy(color_xfms[cam][1]).to(device).view(1, 3)
            sampled_rgb = (sampled_rgb * g_t + b_t).clamp(0.0, 1.0)

        cam_z = abs(float(v_item["C_W"][2]))
        sin_inc = (cam_z / zc_ok.clamp_min(1.0)).clamp(0.04, 1.0)
        w_eff = sin2_bell_torch(zc_ok, z_lo, z_hi) * cw * (sin_inc ** 0.90)

        if v_item["urban"] and cam == "front" and not return_evidence:
            # Favor close-range observations to reduce smearing of painted crossings.
            blend = v_item.get("near_blend", 0.)
            center, width = 7.5 + 3.5 * blend, 2.0 + 1.8 * blend
            near = torch.exp(-0.5 * ((zc_ok - center) / width).square())
            if blend:
                edge = torch.from_numpy(v_item["near_feather"]).to(device)[None, None]
                fade = F.grid_sample(edge, grid_ok, align_corners=True).reshape(-1)
                near *= 1. - blend * (1. - fade)
            w_eff = cw * sin_inc * near + 0.025 * w_eff

        if ref_rgb_t is not None:
            diff2 = ((sampled_rgb - ref_rgb_t[idx_ok]) ** 2).mean(dim=1)
            w_eff = w_eff / (1.0 + diff2 / (tau_irls ** 2))

        pos = w_eff > 1e-6
        if torch.any(pos):
            i_p = idx_ok[pos]
            w_p = w_eff[pos]
            rgb_sum.index_add_(0, i_p, sampled_rgb[pos] * w_p[:, None])
            w_sum.index_add_(0, i_p, w_p)
            if detail is not None:
                # Keep the original support weights and the robust colour estimate.
                # Parallel accumulation only affects observed high frequencies.
                quality = source_quality(v_item["img_exp_f32"], mask)
                tex = torch.from_numpy(quality).to(device)[None,None]
                q = F.grid_sample(tex, grid_ok, align_corners=True).reshape(-1)[pos]
                sampling = (sin_inc[pos] * float(v_item["K_np"][0,0]) / zc_ok[pos]).clamp(.2, 2.)
                # A bell centred on a good forward range still admits the
                # very bottom of the windshield. Taper that edge and prefer
                # semantic support, without removing any original observations.
                if cam == "front":
                    fringe = ((1.-grid_ok[0,0,pos,1])/.38).clamp(.02,1.)
                    q *= fringe * ((zc_ok[pos]-3.)/3.).clamp(.05,1.)
                    if "sem_road_f32" in v_item:
                        sem = torch.from_numpy(v_item["sem_road_f32"]).to(device)[None,None]
                        q *= .15 + .85*F.grid_sample(sem,grid_ok,align_corners=True).reshape(-1)[pos]
                reliable = w_p * q.square() * sampling.sqrt()
                quality_sum.index_add_(0, i_p, sampled_rgb[pos]*reliable[:,None])
                quality_weight.index_add_(0, i_p, reliable)
                votes.index_add_(0, i_p, (w_p > .0001).float())
            if return_evidence:
                hits.index_add_(0, i_p, torch.ones_like(w_p))
                squared_sum.index_add_(0, i_p, sampled_rgb[pos].square().mean(dim=1) * w_p)
            if return_sem_w and cam == "front" and ("sem_road_f32" in v_item):
                s_tex = torch.from_numpy(v_item["sem_road_f32"]).to(device).view(1, 1, H_IMG, W_IMG)
                sm = F.grid_sample(s_tex, grid_ok[:, :, pos, :], mode="bilinear", padding_mode="zeros", align_corners=True).view(-1) > 0.5
                if torch.any(sm):
                    sem_w_acc.index_add_(0, i_p[sm], w_p[sm])

        if use_far_fallback and cam == "front":
            far_m = (zc_ok >= 46.0) & (zc_ok < 74.0)
            if torch.any(far_m):
                i_f = idx_ok[far_m]
                w_f = 0.08 * sin2_bell_torch(zc_ok[far_m], 46.0, 74.0) * (sin_inc[far_m] ** 0.90)
                pos_f = w_f > 1e-6
                if torch.any(pos_f):
                    fall_sum.index_add_(0, i_f[pos_f], sampled_rgb[far_m][pos_f] * w_f[pos_f, None])
                    fall_w.index_add_(0, i_f[pos_f], w_f[pos_f])

    blend_f = (w_sum < 0.006) & (fall_w > 1e-6)
    alpha_b = ((0.006 - w_sum[blend_f]) / 0.006).clamp(0.0, 1.0)
    rgb_sum[blend_f] += fall_sum[blend_f] * alpha_b[:, None]
    w_sum[blend_f] += fall_w[blend_f] * alpha_b

    out_rgb = torch.zeros((N_tot, 3), device=device, dtype=torch.float32)
    cov = w_sum > 1e-6
    out_rgb[cov] = rgb_sum[cov] / w_sum[cov, None]
    rgb_np = out_rgb.view(n_s, n_d, 3).cpu().numpy()
    w_np = w_sum.view(n_s, n_d).cpu().numpy()
    if detail is not None:
        detail.update(rgb=quality_sum.view(n_s,n_d,3).cpu().numpy(),
                      weight=quality_weight.view(n_s,n_d).cpu().numpy(),
                      votes=votes.view(n_s,n_d).cpu().numpy())
    if return_evidence:
        variance = (squared_sum / w_sum.clamp_min(1e-6) - out_rgb.square().mean(dim=1)).clamp_min(0)
        return rgb_np, w_np, hits.view(n_s, n_d).cpu().numpy(), variance.view(n_s, n_d).cpu().numpy()
    if return_sem_w:
        return rgb_np, w_np, sem_w_acc.view(n_s, n_d).cpu().numpy()
    return rgb_np, w_np


def refine_front_pitch_per_frame(
    train_all: list[dict],
    front_ref_rgb: np.ndarray,
    front_ref_w: np.ndarray,
    bev_xy: np.ndarray,
    n_s: int,
    n_d: int,
    s_min: float,
    R_opt_to_ego: np.ndarray,
) -> tuple[float, float]:
    front_views = [v for v in train_all if v["camera_id"] == "front"]
    front_views.sort(key=lambda v: v["time_s"])
    bev_pts_h = np.column_stack([bev_xy, np.zeros(len(bev_xy), dtype=np.float32), np.ones(len(bev_xy), dtype=np.float32)])
    bev_pts_mat = bev_pts_h.reshape(n_s, n_d, 4)
    ref_mat = front_ref_rgb.reshape(n_s, n_d, 3)
    ref_w_mat = front_ref_w.reshape(n_s, n_d)

    dpitches = np.zeros(len(front_views), dtype=np.float64)
    coarse_grid = np.linspace(-1.8, 1.8, 9)
    step_sub = max(1, int(round(0.32 / DS)))

    for i, v_item in enumerate(front_views):
        s_ego = v_item["ego_s"]
        i_s0 = max(0, int((s_ego + 5.0 - s_min) / DS))
        i_s1 = min(n_s, int((s_ego + 32.0 - s_min) / DS) + 1)
        if i_s1 <= i_s0:
            continue
        pts_sub = bev_pts_mat[i_s0:i_s1:step_sub, ::step_sub].reshape(-1, 4)
        ref_sub = ref_mat[i_s0:i_s1:step_sub, ::step_sub].reshape(-1, 3)
        rw_sub = ref_w_mat[i_s0:i_s1:step_sub, ::step_sub].reshape(-1)
        ok_ref = rw_sub > 0.15
        if np.count_nonzero(ok_ref) < 200:
            continue
        pts_v = pts_sub[ok_ref]
        ref_v = ref_sub[ok_ref]
        eyaw = v_item["eyaw"]
        base_yaw = v_item["spec_yaw_rad"]
        base_pitch = v_item["spec_pitch_rad"]
        C_W = v_item["C_W"]
        K_np = v_item["K_np"]

        def _err(dp_deg: float):
            R_c2w = rz_np(eyaw) @ rz_np(base_yaw) @ R_opt_to_ego @ rx_np(base_pitch + math.radians(dp_deg))
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ C_W
            vm = np.eye(4, dtype=np.float64)
            vm[:3, :3], vm[:3, 3] = R_w2c, t_w2c
            Pc = (vm @ pts_v.T)[:3, :]
            zc = Pc[2]
            m = (zc > 7.0) & (zc < 28.0)
            if np.count_nonzero(m) < 150:
                return 1e9
            uv = K_np @ Pc[:, m]
            uf = (uv[0] / zc[m]).astype(np.float32)
            vf = (uv[1] / zc[m]).astype(np.float32)
            inb = (uf >= 1.0) & (uf < W_IMG - 2.0) & (vf >= 1.0) & (vf < H_IMG - 2.0)
            if np.count_nonzero(inb) < 150:
                return 1e9
            uf_b, vf_b = uf[inb], vf[inb]
            m_ok = _bilinear_sample(v_item["bev_mask_f32"], uf_b, vf_b) > 0.99
            if np.count_nonzero(m_ok) < 150:
                return 1e9
            pred = _bilinear_sample(v_item["img_exp_f32"], uf_b[m_ok], vf_b[m_ok])
            gt = ref_v[m][inb][m_ok]
            return float(np.mean(np.abs(pred - gt)))

        b_dp, b_e = 0.0, _err(0.0)
        for dp in coarse_grid:
            e = _err(float(dp))
            if e < b_e:
                b_e, b_dp = e, float(dp)
        for off in (-0.30, -0.15, 0.15, 0.30):
            dp = float(np.clip(b_dp + off, -1.8, 1.8))
            e = _err(dp)
            if e < b_e:
                b_e, b_dp = e, dp
        dpitches[i] = b_dp

    sm = dpitches.copy()
    if len(sm) >= 3:
        for _ in range(2):
            nxt = sm.copy()
            nxt[1:-1] = 0.25 * sm[:-2] + 0.50 * sm[1:-1] + 0.25 * sm[2:]
            sm = nxt

    for v_item, dp_deg in zip(front_views, sm):
        R_c2w = rz_np(v_item["eyaw"]) @ rz_np(v_item["spec_yaw_rad"]) @ R_opt_to_ego @ rx_np(v_item["spec_pitch_rad"] + math.radians(float(dp_deg)))
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ v_item["C_W"]
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3], vm[:3, 3] = R_w2c, t_w2c
        v_item["R_w2c_np"] = R_w2c.astype(np.float32)
        v_item["viewmat_np"] = vm
        v_item["dpitch_deg"] = float(dp_deg)

    return float(np.mean(np.abs(sm))), float(np.max(np.abs(sm)))


def fill_bev_anisotropic(
    bev_rgb: np.ndarray,
    cov_mask: np.ndarray,
    valid_corridor: np.ndarray,
    s_i_min: int,
    s_i_max: int,
    max_gap: int = 700,
    bounded_rows: int = 0,
) -> tuple[np.ndarray, int, int]:
    out = bev_rgb.copy()
    filled = cov_mask.copy()
    long_filled_cnt = 0

    for di in range(out.shape[1]):
        act_col = valid_corridor[s_i_min:s_i_max + 1, di]
        if not np.any(act_col):
            continue
        obs_col = cov_mask[s_i_min:s_i_max + 1, di]
        v_idx = np.flatnonzero(obs_col)
        if len(v_idx) < 2:
            continue
        for k in range(len(v_idx) - 1):
            a, b = int(v_idx[k]), int(v_idx[k + 1])
            gap = b - a - 1
            if 0 < gap <= max_gap:
                if s_i_min + a < bounded_rows and gap * DS > 5.:
                    continue
                g_rows = np.arange(a + 1, b)
                ok_rows = g_rows[act_col[g_rows]]
                if len(ok_rows) > 0:
                    t = ((ok_rows - a) / float(b - a)).astype(np.float32)[:, None]
                    c_a = out[s_i_min + a, di][None, :]
                    c_b = out[s_i_min + b, di][None, :]
                    out[s_i_min + ok_rows, di] = (1.0 - t) * c_a + t * c_b
                    filled[s_i_min + ok_rows, di] = True
                    long_filled_cnt += len(ok_rows)

    rem_hole = np.zeros(out.shape[:2], dtype=np.uint8)
    rem_region = valid_corridor & (~filled)
    rem_region[:s_i_min, :] = False
    rem_region[s_i_max + 1:, :] = False
    rem_hole[rem_region] = 255
    n_rem = int(np.count_nonzero(rem_hole))
    u8 = (np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if n_rem > 0:
        u8 = cv2.inpaint(u8, rem_hole, 4, cv2.INPAINT_TELEA)
    return u8, long_filled_cnt, n_rem


def compute_metric_depths(
    dataset: list[dict],
    spine_xy_t: torch.Tensor,
    spine_seg_t: torch.Tensor,
    spine_len2_t: torch.Tensor,
    spine_s_t: torch.Tensor,
    spine_norm_t: torch.Tensor,
    spine_s_grid: np.ndarray,
    spine_right: np.ndarray,
    spine_left: np.ndarray,
) -> float:
    """Run Depth-Anything-V2-Base (fp16), align inverse depth to Z=0 road, and compute Sobel edge filter."""
    t0 = time.perf_counter()
    model_id = "depth-anything/Depth-Anything-V2-Base-hf"
    processor = AutoImageProcessor.from_pretrained(model_id)
    depth_model = AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    device = torch.device("cuda")

    us_sub = np.arange(0, W_IMG, 4, dtype=np.float32) + 0.5
    vs_sub = np.arange(int(H_IMG * 0.44), H_IMG, 4, dtype=np.float32) + 0.5
    vv, uu = np.meshgrid(vs_sub, us_sub, indexing="ij")
    vi_flat = vv.astype(int).ravel()
    ui_flat = uu.astype(int).ravel()
    uu_f, vv_f = uu.ravel(), vv.ravel()

    cam_coefs: dict[str, list[tuple[float, float]]] = {c: [] for c in TRAIN_CAMS}
    rel_errs = []

    bs = 4
    disps = []
    with torch.no_grad():
        for start in range(0, len(dataset), bs):
            batch_imgs = [Image.fromarray((d["img_f32"] * 255.0).round().astype(np.uint8)) for d in dataset[start:start + bs]]
            pv = processor(images=batch_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=torch.float16)
            preds = depth_model(pixel_values=pv).predicted_depth
            disp_full = F.interpolate(preds.unsqueeze(1).float(), size=(H_IMG, W_IMG), mode="bilinear", align_corners=False)[:, 0]
            disps.extend([disp_full[k].cpu().numpy() for k in range(len(batch_imgs))])

    del depth_model, processor
    torch.cuda.empty_cache()

    frame_fits = []
    for d_item, disp in zip(dataset, disps):
        cam = d_item["camera_id"]
        K_np = d_item["K_np"]
        R_w2c = d_item["R_w2c_np"]
        C_W = d_item["C_W"]
        dirs_c = np.stack([(uu_f - K_np[0, 2]) / K_np[0, 0], (vv_f - K_np[1, 2]) / K_np[1, 1], np.ones_like(uu_f)], axis=-1)
        rays_w = dirs_c @ R_w2c
        rz = rays_w[:, 2]
        ok_r = rz < -0.02
        th = np.where(ok_r, -C_W[2] / np.minimum(rz, -0.02), -1.0)
        z_hi_fit = 42.0 if cam == "front" else 26.0
        z_lo_fit = 4.0 if cam == "front" else 2.5
        ok_z = ok_r & (th >= z_lo_fit) & (th <= z_hi_fit)
        ok_m = d_item["bev_mask_f32"][vi_flat, ui_flat] > 0.5
        if cam == "front":
            ok_m &= d_item["road_mask_np"][vi_flat, ui_flat]
        sel = ok_z & ok_m

        coef = None
        if np.count_nonzero(sel) >= 400:
            pts_xy = C_W[:2][None, :] + th[sel, None] * rays_w[sel, :2]
            if cam != "front":
                s_v, d_v, _ = map_xy_to_sd_torch(
                    torch.from_numpy(pts_xy.astype(np.float32)).to(device),
                    spine_xy_t, spine_seg_t, spine_len2_t, spine_s_t, spine_norm_t,
                )
                s_np, d_np = s_v.cpu().numpy(), d_v.cpu().numpy()
                re_p = np.interp(s_np, spine_s_grid, spine_right)
                le_p = np.interp(s_np, spine_s_grid, spine_left)
                in_cw = (d_np >= re_p + 0.1) & (d_np <= le_p - 0.1)
            else:
                in_cw = np.ones(len(pts_xy), dtype=bool)

            if np.count_nonzero(in_cw) >= 300:
                idx_fit = np.flatnonzero(sel)[in_cw]
                d_obs = disp[vi_flat[idx_fit], ui_flat[idx_fit]]
                z_gt = th[idx_fit]
                inv_z_gt = 1.0 / z_gt
                A = np.column_stack([d_obs, np.ones_like(d_obs)])
                c, _, _, _ = np.linalg.lstsq(A, inv_z_gt, rcond=None)
                for _ in range(2):
                    res = np.abs(A @ c - inv_z_gt)
                    w = 1.0 / np.maximum(res / 0.012, 1.0)
                    c, _, _, _ = np.linalg.lstsq(A * w[:, None], inv_z_gt * w, rcond=None)
                if c[0] > 1e-4:
                    coef = (float(c[0]), float(c[1]))
                    cam_coefs[cam].append(coef)
                    z_pred = 1.0 / np.clip(coef[0] * d_obs + coef[1], 1.0 / 120.0, 1.0 / 0.8)
                    rel_errs.append(float(np.median(np.abs(z_pred - z_gt) / z_gt) * 100.0))

        frame_fits.append(coef)

    fallback = {
        c: (float(np.median([x[0] for x in vs])), float(np.median([x[1] for x in vs])))
        if vs else (0.012, 0.0)
        for c, vs in cam_coefs.items()
    }
    for d_item, disp, coef in zip(dataset, disps, frame_fits):
        a, b = coef if coef is not None else fallback[d_item["camera_id"]]
        inv_z = np.clip(a * disp + b, 1.0 / 120.0, 1.0 / 0.8)
        d_item["depth_metric_f16"] = (1.0 / inv_z).astype(np.float16)
        gx = cv2.Sobel(disp, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(disp, cv2.CV_32F, 0, 1, ksize=3)
        grad_rel = np.hypot(gx, gy) / np.maximum(disp, 1e-3)
        d_item["depth_edge_ok_np"] = grad_rel <= 0.25

    med_rel_err = float(np.median(rel_errs)) if rel_errs else 0.0
    print(f"Depth-Anything-V2 metric alignment on {len(dataset)} frames in {time.perf_counter() - t0:.1f}s | median road rel err={med_rel_err:.2f}%", flush=True)
    print("V13_PROGRESS 48 Depth 정렬 완료", flush=True)
    return med_rel_err


def observed_road_cells(path):
    if not path.is_file():
        return np.empty((0, 2), dtype=np.int32), 0.5
    surface = json.loads(path.read_text(encoding="utf-8"))
    cells = [c["grid_xy"] for c in surface["cells"] if c["directly_observed_frames"] >= 2]
    return np.asarray(cells, dtype=np.int32).reshape(-1, 2), float(surface["cell_m"])


def measured_road_grid(path, world_xy, shape):
    cells, size = observed_road_cells(path)
    direct = np.zeros(len(world_xy), dtype=bool)
    if len(cells):
        lower = cells.min(axis=0)
        index = cells - lower
        bounds = index.max(axis=0) + 1
        occupied = np.zeros(tuple(bounds), dtype=bool)
        occupied[tuple(index.T)] = True
        xy = np.floor(world_xy / size).astype(np.int32) - lower
        inside = ((xy >= 0) & (xy < bounds)).all(axis=1)
        direct[inside] = occupied[tuple(xy[inside].T)]
    return direct.reshape(shape)


def separate_view_times(views, separation_s=.36):
    """Thin repeated views before counting independent texture observations."""
    selected = []
    last = {}
    for view in sorted(views, key=lambda v: v["time_s"]):
        camera, t = view["camera_id"], view["time_s"]
        if t - last.get(camera, -np.inf) >= separation_s:
            selected.append(view)
            last[camera] = t
    return selected


def active_road_rows(coverage, resolution, low, high):
    fade = np.zeros(len(coverage), dtype=np.float32)
    fade[low:high + 1] = 1.
    fade_len = min(int(4.0 / resolution), (high - low) // 2)
    if fade_len > 1:
        ramp = np.sin(np.linspace(0., np.pi / 2, fade_len, dtype=np.float32)) ** 2
        fade[low:low + fade_len] = ramp
        fade[high - fade_len + 1:high + 1] = ramp[::-1]
    return fade


def observed_edges(path, origin, xy, tangent, normal, right, left):
    """Grow the corridor only along connected, repeatedly observed road cells."""
    cells, step = observed_road_cells(path)
    points = (cells + 0.5) * step - origin[:2]
    limits = np.column_stack((right, left))
    for i, center in enumerate(xy):
        relative = points - center
        local = relative[np.abs(relative @ tangent[i]) <= 1.5] @ normal[i]
        for side, sign in enumerate((-1, 1)):
            edge = sign * limits[i, side]
            distances = np.sort(local * sign)
            beyond = distances[distances > edge]
            breaks = np.flatnonzero(np.diff(np.r_[edge, beyond]) > 1.1)
            if len(breaks):
                beyond = beyond[:breaks[0]]
            if len(beyond) >= 3:
                limits[i, side] = sign * (beyond[-3] + step / 2)
    smooth = cv2.GaussianBlur(limits, (1, 7), 1.2)
    return np.minimum(right, smooth[:, 0]), np.maximum(left, smooth[:, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=sorted(SCENES.keys()), required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument(
        "--detail-opacity", type=float, nargs="+",
        help="Chase detail opacity ratios (defaults to 0.5 for junction and 1.0 for highway).",
    )
    parser.add_argument("--opposing-lane-prior", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--standard-bev", action="store_true", help="Use the original long-range road fusion on urban scenes")
    parser.add_argument("--checkpoint", type=Path, help="Render from a saved chase.pt")
    parser.add_argument("--gs-cleanup", action="store_true", help="Mask raw detections and trim weak roadside splats")
    parser.add_argument("--fixed-bev", type=Path, help="Use the road tensor and chase camera from this aligned checkpoint")
    parser.add_argument("--roadside-ground-depth", action="store_true")
    parser.add_argument("--static-vehicles", type=Path, help="JSON classification of static vs dynamic vehicles")
    parser.add_argument("--gs-steps", type=int, default=STEPS, help="3DGS optimization iterations (1000..10000)")
    parser.add_argument("--bev-resolution", type=float, default=0.03, help="BEV road grid resolution in m/px (0.02..0.06)")
    parser.add_argument(
        "--near-weighted-bev",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Favor near-range front observations during BEV road fusion",
    )
    args = parser.parse_args()
    gs_steps = max(1000, min(10000, int(args.gs_steps)))
    bev_res = max(0.02, min(0.06, float(args.bev_resolution)))
    global DS, DD
    DS = DD = bev_res
    if args.near_weighted_bev is not None:
        near_weighted_bev = bool(args.near_weighted_bev)
    elif args.standard_bev:
        near_weighted_bev = False
    else:
        near_weighted_bev = True
    if args.checkpoint and (args.gs_cleanup or args.fixed_bev):
        parser.error("--gs-cleanup and --fixed-bev apply to training, not checkpoint replay")
    detail_levels = args.detail_opacity or [0.5 if args.scene == "junction" else 1.0]
    if not all(0.0 <= value <= 1.0 for value in detail_levels):
        parser.error("--detail-opacity values must be between 0 and 1")
    if len(set(detail_levels)) != len(detail_levels):
        parser.error("--detail-opacity values must be unique")
    cfg = SCENES[args.scene]

    if args.checkpoint:
        if args.standard_bev:
            parser.error("BEV fusion is fixed in a saved checkpoint")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["scene"] != args.scene:
            parser.error("checkpoint scene mismatch")
        render_chase(checkpoint, args.out_dir, detail_levels, {"scene": cfg["desc"], "checkpoint": str(args.checkpoint)})
        return

    t_start = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    from .v13_static_vehicles import (
        classify_vehicle_tracks,
        format_classification_log,
        points_in_static_boxes_np,
        points_in_static_boxes_torch,
        project_static_boxes_2d,
        shift_boxes_to_local,
        strip_heavy_fields,
    )

    raw_detections = {}
    excluded = {}
    if args.gs_cleanup:
        from .v13_side_cleanup import (
            compact, load_detections, object_seed_mask, trim, within_road_psnr_budget, write_mask,
        )
        raw_detections=load_detections(cfg["source_dir"].parent/"detections/observations.jsonl")
    fixed = torch.load(args.fixed_bev, weights_only=True,map_location="cpu") if args.fixed_bev else None
    frames_all = json.loads((cfg["source_dir"] / "frames.json").read_text(encoding="utf-8"))
    obs_by_fid = {}
    with cfg["tracks_path"].open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            obs_by_fid.setdefault(r["frame_id"], []).append(r)

    rm_by_fid = {
        r["frame_id"]: r
        for r in json.loads((cfg["road_masks_dir"] / "frames.json").read_text(encoding="utf-8"))
    }

    states = [json.loads(l) for l in cfg["states_path"].read_text(encoding="utf-8").splitlines()]
    report = json.loads(cfg["report_path"].read_text(encoding="utf-8"))
    road = report["road"]

    ego_ts = np.array([s["time_s"] for s in states], dtype=np.float64)
    ego_pos = np.array([s["ego_position_W"] for s in states], dtype=np.float64)
    ego_yaw = np.unwrap(np.array([s["ego_yaw_rad"] for s in states], dtype=np.float64))

    t_tr0, t_tr1 = cfg["train_start_s"], cfg["train_end_s"]
    train_mask_states = (ego_ts >= t_tr0) & (ego_ts <= t_tr1)
    origin_W = np.mean(ego_pos[train_mask_states], axis=0)
    origin_W[2] = 0.0

    if args.static_vehicles and args.static_vehicles.is_file():
        veh_class = json.loads(args.static_vehicles.read_text(encoding="utf-8"))
    else:
        veh_class = classify_vehicle_tracks(
            cfg["states_path"],
            window_start_s=t_tr0,
            window_end_s=t_tr1,
            report_path=cfg["report_path"],
        )
        print(format_classification_log(veh_class), flush=True)
    static_local_ids = set(veh_class.get("static_local_ids", ())) - set(veh_class.get("fallback_local_ids", ()))
    static_frame_bboxes = veh_class.get("static_frame_bboxes", {})
    fallback_frame_bboxes = veh_class.get("fallback_frame_bboxes", {})
    fallback_ids = {box["id"] for box in veh_class.get("fallback_boxes_W", ())}
    static_boxes_local = shift_boxes_to_local(
        [box for box in veh_class.get("static_boxes_W", []) if box["id"] not in fallback_ids], origin_W,
    )

    ref_line = road["reference_line"]
    ref_pts = np.asarray(ref_line["points_W_xy"], dtype=np.float64) - origin_W[:2]
    s_origin = float(ref_line.get("station_origin_m", 0.0))
    ref_s = s_origin + np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ref_pts, axis=0), axis=1))]

    ep_tr_xy = ego_pos[train_mask_states, :2] - origin_W[:2]
    ego_s_samples = [float(ref_s[int(np.argmin(np.sum((ref_pts - p) ** 2, axis=1)))]) for p in ep_tr_xy]
    ego_s_min, ego_s_max = min(ego_s_samples), max(ego_s_samples)

    spine_s0 = max(float(ref_s[0]), ego_s_min - 45.0)
    spine_s1 = min(float(ref_s[-1]), ego_s_max + 70.0)
    spine_s_grid = np.arange(spine_s0, spine_s1, 1.0, dtype=np.float64)
    spine_xy = np.column_stack([
        np.interp(spine_s_grid, ref_s, ref_pts[:, 0]),
        np.interp(spine_s_grid, ref_s, ref_pts[:, 1]),
    ])
    spine_tang = np.gradient(spine_xy, axis=0)
    spine_tang /= np.maximum(np.linalg.norm(spine_tang, axis=1, keepdims=True), 1e-6)
    spine_norm = np.column_stack([-spine_tang[:, 1], spine_tang[:, 0]])

    if cfg["use_boundary_profile"]:
        knots = road["lane_sections"][0]["boundary_profile"]
        k_s = np.array([k["station_m"] for k in knots], dtype=np.float64)
        k_left = np.array([k["boundaries_y"][0] for k in knots], dtype=np.float64)
        k_right = np.array([k["boundaries_y"][-1] for k in knots], dtype=np.float64)
    else:
        k_pts = []
        for ls in road.get("lane_sections") or [road]:
            sr = ls.get("station_range_m", [spine_s0, spine_s1])
            by = ls.get("boundaries_y", [5.0, -3.0])
            k_pts.append((float(sr[0]), float(by[0]), float(by[-1])))
            k_pts.append((float(sr[1]), float(by[0]), float(by[-1])))
        k_pts.sort(key=lambda x: x[0])
        k_s = np.array([p[0] for p in k_pts], dtype=np.float64)
        k_left = np.array([p[1] for p in k_pts], dtype=np.float64)
        k_right = np.array([p[2] for p in k_pts], dtype=np.float64)

    spine_left = np.interp(spine_s_grid, k_s, k_left)
    spine_right = np.interp(spine_s_grid, k_s, k_right)
    if cfg["floor_bounds"] is not None:
        r_floor, l_floor = cfg["floor_bounds"]
        spine_right = np.minimum(spine_right, r_floor)
        spine_left = np.maximum(spine_left, l_floor)

    from .v13_side_cleanup import repeated_road_support, road_coverage

    adaptive = args.scene != "highway"
    observed_road_path = cfg["report_path"].with_name("observed-road-surface.json")
    mapped_divider = "observed_yellow_divider" in (road.get("left_boundary_role") or "")
    confirmed_divider = None
    initial_left, initial_right = spine_left.copy(), spine_right.copy()
    if adaptive:
        spine_right, spine_left = observed_edges(
            observed_road_path,
            origin_W, spine_xy, spine_tang, spine_norm, spine_right, spine_left,
        )
        spine_right = np.minimum(initial_right, np.maximum(spine_right, -10.0))
        spine_left = np.maximum(initial_left, np.minimum(spine_left, 10.0))
    # A confirmed centerline can sit closer than 1.5 m on a narrow lane.
    # Use the mapped divider across gaps in local paint observations.
    if args.opposing_lane_prior:
        lane_width = float(road.get("lane_width_m_prior", 3.5))
        if mapped_divider:
            confirmed_divider = initial_left.copy()
            spine_left = np.maximum(spine_left, initial_left + lane_width)
        paint_path = cfg["report_path"].with_name("road-paint-segments.json")
        paint = json.loads(paint_path.read_text(encoding="utf-8")) if paint_path.is_file() else []
        yellow = np.array([np.mean(seg["points_W_xy"], axis=0) for seg in paint
                           if seg["kind"] == "yellow" and t_tr0 <= seg["time_s"] <= t_tr1])
        if yellow.size:
            samples = np.full(len(spine_xy), np.nan)
            for i, center in enumerate(spine_xy):
                offsets = yellow - origin_W[:2] - center
                d = offsets[np.abs(offsets @ spine_tang[i]) <= 4] @ spine_norm[i]
                stripe = d[(d >= 1.5) & (d <= 3.8)]
                if len(stripe) >= 3:
                    samples[i] = np.median(stripe)
            valid = np.isfinite(samples)
            if valid.any():
                stations = spine_s_grid[valid]
                divider = np.interp(spine_s_grid, stations, samples[valid])
                distance = np.abs(spine_s_grid[:, None] - stations).min(axis=1)
                blend = np.clip((8 - distance) / 5, 0, 1)
                if confirmed_divider is None and len(stations) >= 4:
                    confirmed_divider = np.where(distance <= 4, divider, np.nan)
                edge = divider + lane_width
                spine_left += blend * np.maximum(edge - spine_left, 0)
    if args.scene == "city-parking":
        # Keep occluded parking bays out of the road texture.
        spine_right = np.maximum(spine_right, initial_right - 0.55)
    np.savetxt(out_dir / "edges.csv", np.column_stack((
        spine_s_grid, initial_right, initial_left, spine_right, spine_left,
    )), fmt="%.3f", delimiter=",", header="station,v12_right,v12_left,right,left", comments="")
    S_MIN = max(float(ref_s[0]), ego_s_min - 35.0)
    S_MAX = min(float(ref_s[-1]), ego_s_max + 55.0)
    D_MIN, D_MAX = cfg["d_min"], cfg["d_max"]

    if adaptive:
        D_MIN = min(D_MIN, math.floor(spine_right.min() + cfg["bev_pad"][0]))
        D_MAX = max(D_MAX, math.ceil(spine_left.max() + cfg["bev_pad"][1]))
    spine_xy_t = torch.from_numpy(spine_xy.astype(np.float32)).to(device)
    spine_seg_t = torch.from_numpy((spine_xy[1:] - spine_xy[:-1]).astype(np.float32)).to(device)
    spine_len2_t = (spine_seg_t ** 2).sum(dim=-1).clamp_min(1e-8)
    spine_s_t = torch.from_numpy(spine_s_grid.astype(np.float32)).to(device)
    spine_norm_t = torch.from_numpy(spine_norm.astype(np.float32)).to(device)

    lens_cfg = json.loads(LENS_CFG.read_text(encoding="utf-8"))["cameras"]
    proto_cfg = json.loads(PROTO_CFG.read_text(encoding="utf-8"))
    if "camera_eye" in cfg:
        proto_cfg["render_style"]["camera_eye"] = cfg["camera_eye"]
        (out_dir / "camera.json").write_text(json.dumps(proto_cfg,indent=2),encoding="utf-8")
    side_yaws = proto_cfg.get("side_yaw_prior", {}).get("cameras", {})
    cal_angles_deg = {
        "front": (0.0, 0.0),
        "left_repeater": (145.0, 2.5),
        "right_repeater": (float(side_yaws.get("right_repeater",proto_cfg["cameras"]["right_repeater"])["yaw_deg"]), 0.0),
    }

    cam_specs = {}
    R_opt_to_ego = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    for cam in TRAIN_CAMS:
        K, D = camera_matrix(lens_cfg[cam])
        mx, my = cv2.initUndistortRectifyMap(K, D, None, K, (W_IMG, H_IMG), cv2.CV_32FC1)
        c_cfg = proto_cfg["cameras"][cam]
        yaw_deg, pitch_deg = cal_angles_deg[cam]
        cam_specs[cam] = {
            "K": K, "D": D, "mx": mx, "my": my,
            "yaw_rad": math.radians(yaw_deg), "pitch_rad": math.radians(pitch_deg),
            "offset": np.array([c_cfg["offset_W_ego_m"][0], c_cfg["offset_W_ego_m"][1], c_cfg["height_m"]], dtype=np.float64),
        }

    sel_frames = [
        f for f in frames_all
        if f["camera_id"] in TRAIN_CAMS and t_tr0 <= float(f["camera_time_s"]) <= t_tr1
    ]
    sel_frames.sort(key=lambda f: (float(f["camera_time_s"]), TRAIN_CAMS.index(f["camera_id"])))
    # Calibrated frames before the training window can observe road later
    # behind the ego vehicle. Keep them out of the GS training/validation split.
    before = [dict(f, bev_only=True) for f in frames_all
              if adaptive and f["camera_id"] == "front" and f["frame_id"] in rm_by_fid
              and t_tr0 - 8.0 <= float(f["camera_time_s"]) < t_tr0]
    # Late views observe the far end at better incidence. They never enter GS training.
    later = [dict(f, bev_only=True) for f in frames_all
             if adaptive and fixed is None and f["camera_id"] == "front" and f["frame_id"] in rm_by_fid
             and t_tr1 < float(f["camera_time_s"]) <= t_tr1+4.]
    last_time = -np.inf
    for frame in sorted(before+later, key=lambda f: f["camera_time_s"]):
        t = float(frame["camera_time_s"])
        if t - last_time >= .36:
            sel_frames.append(frame)
            last_time = t

    ker_111 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (111, 111))
    ker_51 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    ker_15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dataset = []
    bev_only_views = []
    front_lums = []

    def _undistort_bbox(box_raw, K_cam, D_cam):
        x0, y0, x1, y1 = map(float, box_raw)
        pts = np.array([[[x0, y0]], [[x1, y1]], [[x0, y1]], [[x1, y0]]], dtype=np.float32)
        up = cv2.undistortPoints(pts, K_cam, D_cam, P=K_cam).reshape(-1, 2)
        return [
            max(0.0, float(up[:, 0].min())),
            max(0.0, float(up[:, 1].min())),
            min(float(W_IMG), float(up[:, 0].max())),
            min(float(H_IMG), float(up[:, 1].max())),
        ]

    for idx, f in enumerate(sel_frames):
        cam = f["camera_id"]
        bev_only = f.get("bev_only", False)
        spec = cam_specs[cam]
        img_raw = np.asarray(Image.open(cfg["source_dir"] / f["image"]).convert("RGB"), dtype=np.uint8)
        h0, w0 = img_raw.shape[:2]

        t_cam = float(f["camera_time_s"])
        ep = np.array([np.interp(t_cam, ego_ts, ego_pos[:, k]) for k in range(3)], dtype=np.float64) - origin_W
        eyaw = float(np.interp(t_cam, ego_ts, ego_yaw))
        ego_s = float(np.interp(np.argmin(np.sum((spine_xy - ep[:2]) ** 2, axis=1)), np.arange(len(spine_s_grid)), spine_s_grid))
        R_c2w = rz_np(eyaw) @ rz_np(spec["yaw_rad"]) @ R_opt_to_ego @ rx_np(spec["pitch_rad"])
        C_W = ep + rz_np(eyaw) @ spec["offset"]
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ C_W
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3], vm[:3, 3] = R_w2c, t_w2c

        fid = f["frame_id"]
        obs_rows = obs_by_fid.get(fid, [])
        dyn_rows = [row for row in obs_rows if row.get("local_track_id") not in static_local_ids]
        fallback_bboxes = fallback_frame_bboxes.get(fid, ())
        dyn_obs_bboxes = [row["bbox_xyxy"] for row in dyn_rows]
        stat_obs_bboxes = [row["bbox_xyxy"] for row in obs_rows if row.get("local_track_id") in static_local_ids]
        stat_raw_bboxes = stat_obs_bboxes + list(static_frame_bboxes.get(fid, ()))

        m_raw = np.full((h0, w0), 255, dtype=np.uint8)
        px_l, px_r, px_t, px_b = (40, 40, 22, 55) if cam == "left_repeater" else (32, 32, 20, 45)
        for bbox in (*dyn_obs_bboxes, *fallback_bboxes):
            x1, y1, x2, y2 = np.rint(bbox).astype(int)
            m_raw[max(0, y1 - px_t):min(h0, y2 + px_b), max(0, x1 - px_l):min(w0, x2 + px_r)] = 0
        if cam == "front":
            m_raw[int(h0 * 0.93):, :] = 0
        elif cam == "left_repeater":
            m_raw[:, :int(w0 * 0.14)] = 0
            m_raw[:int(h0 * 0.18), :int(w0 * 0.36)] = 0
            m_raw[int(h0 * 0.92):, :] = 0
        elif cam == "right_repeater":
            m_raw[:, int(w0 * 0.86):] = 0
            m_raw[:int(h0 * 0.18), int(w0 * 0.64):] = 0
            m_raw[int(h0 * 0.92):, :] = 0

        img_undist = cv2.remap(img_raw, spec["mx"], spec["my"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        m_undist = cv2.remap(m_raw, spec["mx"], spec["my"], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid_u = (spec["mx"] >= 1.0) & (spec["mx"] <= w0 - 2.0) & (spec["my"] >= 1.0) & (spec["my"] <= h0 - 2.0)
        sky_conn, sky_canopy, hsv = detect_sky_masks(img_undist)
        sky_canopy_dil15 = cv2.dilate(sky_canopy.astype(np.uint8) * 255, ker_15) > 128
        static_mask = (m_undist > 128) & valid_u & (~sky_conn)
        roadside_train_mask = (m_undist > 128) & valid_u & (~sky_canopy)

        object_exclusion = None
        if args.gs_cleanup:
            proj_stat_undist = (
                project_static_boxes_2d(static_boxes_local, C_W, R_w2c, spec["K"], W_IMG, H_IMG)
                if static_boxes_local
                else None
            )
            raw_exclusion, count = write_mask(
                raw_detections.get(fid, []),
                (h0, w0),
                static_bboxes=stat_raw_bboxes,
                dynamic_bboxes=dyn_obs_bboxes,
                fallback_bboxes=fallback_bboxes,
                undistort_fn=lambda b, _k=spec["K"], _d=spec["D"]: _undistort_bbox(b, _k, _d),
                static_undist_bboxes=proj_stat_undist,
            )
            object_exclusion = cv2.remap(raw_exclusion,spec["mx"],spec["my"],cv2.INTER_NEAREST)>0
            stats = excluded.setdefault(cam,{"frames":0,"boxes":0,"additional_training_pixels":0})
            stats["frames"] += 1
            stats["boxes"] += count
            stats["additional_training_pixels"] += int((roadside_train_mask&object_exclusion).sum())
            roadside_train_mask &= ~object_exclusion

        img_f32 = img_undist.astype(np.float32) / 255.0
        green_veg = (img_f32[:, :, 1] > img_f32[:, :, 0] + 0.020) & (img_f32[:, :, 1] > img_f32[:, :, 2] + 0.025) & (hsv[:, :, 1] > 38)

        road_eval_mask = np.zeros((H_IMG, W_IMG), dtype=bool)
        bev_mask = static_mask & (~green_veg)
        is_road_sem = np.zeros((H_IMG, W_IMG), dtype=bool)
        sem_road_f32 = None

        if cam == "front":
            horizon_band = np.zeros((H_IMG, W_IMG), dtype=bool)
            horizon_band[int(H_IMG * 0.44):, :] = True
            bev_mask = static_mask & horizon_band & (~green_veg)
            if f["frame_id"] in rm_by_fid:
                rm_rec = rm_by_fid[f["frame_id"]]
                rm_road_raw = np.asarray(Image.open(cfg["road_masks_dir"] / rm_rec["road"]), dtype=np.uint8)
                rm_lane_raw = np.asarray(Image.open(cfg["road_masks_dir"] / rm_rec["lane"]), dtype=np.uint8)
                rm_road = cv2.remap(rm_road_raw, spec["mx"], spec["my"], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 128
                rm_lane = cv2.remap(rm_lane_raw, spec["mx"], spec["my"], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 128
                is_road_sem = rm_road | rm_lane
                road_eval_mask = static_mask & is_road_sem
                road_dil = cv2.dilate(is_road_sem.astype(np.uint8) * 255, ker_111) > 128
                bev_mask = bev_mask & road_dil
                road_occ = cv2.dilate(is_road_sem.astype(np.uint8) * 255, ker_51) > 128
                sem_road_f32 = (static_mask & horizon_band & road_occ & (~green_veg)).astype(np.float32)
        elif cam in ("left_repeater", "right_repeater"):
            lower_band = np.zeros((H_IMG, W_IMG), dtype=bool)
            lower_band[int(H_IMG * 0.56):, :] = True
            road_eval_mask = static_mask & lower_band
            bev_mask = road_eval_mask & (~green_veg)

        if args.scene == "city-parking":
            # A windshield-wiper artifact appears magenta in the source.
            purple = (img_f32[..., 2] - img_f32[..., 1] > 0.09) & (img_f32[..., 0] - img_f32[..., 1] > 0.045)
            bev_mask &= cv2.dilate(purple.astype(np.uint8), ker_15) == 0

        if cam == "front":
            lum_band = road_eval_mask.copy()
            lum_band[:int(H_IMG * 0.58), :] = False
            med_l = float(np.median(img_f32[lum_band].mean(axis=1))) if np.count_nonzero(lum_band) > 500 else 0.25
            if not bev_only:
                front_lums.append(med_l)
        else:
            med_l = 0.25

        sky_rgb = np.median(img_f32[sky_conn], axis=0).astype(np.float32) if np.count_nonzero(sky_conn) > 200 else np.array([0.55, 0.57, 0.60], dtype=np.float32)

        rec = {
            "urban": near_weighted_bev, "idx": idx, "camera_id": cam, "time_s": t_cam, "ego_s": ego_s,
            "ep": ep, "eyaw": eyaw, "spec_yaw_rad": spec["yaw_rad"], "spec_pitch_rad": spec["pitch_rad"],
            "C_W": C_W, "R_w2c_np": R_w2c.astype(np.float32), "img_f32": img_f32, "front_lum": med_l,
            "sky_conn_np": sky_conn, "sky_canopy_np": sky_canopy, "sky_canopy_dil15_np": sky_canopy_dil15,
            "mask_np": static_mask, "roadside_train_mask_np": roadside_train_mask,
            "bev_mask_f32": bev_mask.astype(np.float32), "road_mask_np": road_eval_mask,
            "road_clear_np": static_mask & is_road_sem, "is_road_sem_np": is_road_sem,
            "sky_rgb_np": sky_rgb, "viewmat_np": vm, "K_np": spec["K"].astype(np.float32),
            "is_val": (idx % 10 == 5),
        }
        if object_exclusion is not None:
            rec["gs_exclude_np"] = object_exclusion
        if sem_road_f32 is not None:
            rec["sem_road_f32"] = sem_road_f32
        (bev_only_views if bev_only else dataset).append(rec)

    global_front_lum = float(np.median(front_lums)) if front_lums else 0.25
    for d_item in [*dataset, *bev_only_views]:
        if d_item["camera_id"] == "front":
            exp_g = float(np.clip(global_front_lum / max(d_item["front_lum"], 1e-4), 0.88, 1.12))
            d_item["img_exp_f32"] = np.clip(d_item["img_f32"] * exp_g, 0.0, 1.0).astype(np.float32)
        else:
            d_item["img_exp_f32"] = d_item["img_f32"]

    paired = [[], []]
    sheet_pixels = 0
    train_all = [d for d in dataset if not d["is_val"]]
    val_set = [d for d in dataset if d["is_val"]]
    print(f"[{args.scene}] Dataset ready in {time.perf_counter() - t_start:.1f}s: train={len(train_all)}, val={len(val_set)}", flush=True)
    print("V13_PROGRESS 38 데이터셋 준비 및 색상 보정 완료", flush=True)

    # Ultra-HD 0.04 m/px BEV Grid on GPU
    t_bev0 = time.perf_counter()
    bev_s_1d = np.arange(S_MIN, S_MAX + 1e-6, DS, dtype=np.float64)
    bev_d_1d = np.arange(D_MIN, D_MAX + 1e-6, DD, dtype=np.float64)
    n_s, n_d = len(bev_s_1d), len(bev_d_1d)
    _, dd_grid = np.meshgrid(bev_s_1d, bev_d_1d, indexing="ij")

    sp_x = np.interp(bev_s_1d, spine_s_grid, spine_xy[:, 0])[:, None]
    sp_y = np.interp(bev_s_1d, spine_s_grid, spine_xy[:, 1])[:, None]
    sp_nx = np.interp(bev_s_1d, spine_s_grid, spine_norm[:, 0])[:, None]
    sp_ny = np.interp(bev_s_1d, spine_s_grid, spine_norm[:, 1])[:, None]
    n_len = np.maximum(np.hypot(sp_nx, sp_ny), 1e-6)
    sp_nx /= n_len
    sp_ny /= n_len

    bev_xy = np.stack([sp_x + dd_grid * sp_nx, sp_y + dd_grid * sp_ny], axis=-1).reshape(-1, 2).astype(np.float32)
    bev_xy_t = torch.from_numpy(bev_xy).to(device)
    re_1d = np.interp(bev_s_1d, spine_s_grid, spine_right)[:, None]
    le_1d = np.interp(bev_s_1d, spine_s_grid, spine_left)[:, None]
    bp_r, bp_l = cfg["bev_pad"]
    cp_r, cp_l = cfg["core_pad"]
    bev_valid_road = (dd_grid >= (re_1d + bp_r)) & (dd_grid <= (le_1d + bp_l))
    left_valid_road = (dd_grid >= (re_1d + 0.25)) & (dd_grid <= (le_1d + min(bp_l, 0.80)))
    if adaptive:
        left_valid_road = bev_valid_road & (dd_grid >= re_1d + 0.25)
    bev_valid_t = torch.from_numpy(bev_valid_road.reshape(-1)).to(device)
    left_valid_t = torch.from_numpy(left_valid_road.reshape(-1)).to(device)

    depth_ranges = {"front": (6.0, 56.0), "left_repeater": (5.0, 20.0), "right_repeater": (4.5, 22.0)}

    front_ref_rgb0, front_ref_w0 = fuse_bev_views_gpu(
        train_all, bev_xy_t, bev_valid_t, n_s, n_d, S_MIN,
        cam_weights={"front": 1.0}, depth_ranges=depth_ranges,
        color_xfms=None, ref_rgb_t=None, use_far_fallback=True,
    )
    mean_dp, max_dp = refine_front_pitch_per_frame(
        train_all, front_ref_rgb0, front_ref_w0, bev_xy, n_s, n_d, S_MIN, R_opt_to_ego,
    )
    # Keep the pitch reference unchanged. Only feather the subsequent colour passes.
    if near_weighted_bev:
        from .v15_road import near_blend, mask_feather
        front = [v for v in train_all if v["camera_id"] == "front"]
        blend = near_blend([v["ego_s"] for v in front])
        if blend:
            for v in front:
                v["near_blend"] = blend
                v["near_feather"] = mask_feather(v["bev_mask_f32"])
    front_ref_rgb, front_ref_w, sem_w = fuse_bev_views_gpu(
        train_all, bev_xy_t, bev_valid_t, n_s, n_d, S_MIN,
        cam_weights={"front": 1.0}, depth_ranges=depth_ranges,
        color_xfms=None, ref_rgb_t=None, use_far_fallback=True, return_sem_w=True,
    )

    from .v153_geometry import calibrate_road, rectify_grid, sample_extent
    geometry = {}
    if fixed is None and near_weighted_bev:
        geometry = calibrate_road(train_all, bev_xy, front_ref_rgb, front_ref_w, DS, S_MIN)

    # Keep the original camera balance in the ego lane.
    outer_left = dd_grid > np.interp(bev_s_1d, spine_s_grid, initial_left)[:, None] - 0.5
    left_gain = np.where(outer_left & adaptive, 4.0, 1.0).astype(np.float32)
    strict_road = {
        "left_repeater": (dd_grid >= (re_1d + 0.3)) & (dd_grid <= (le_1d + 0.4)) & (front_ref_w > 0.08),
        "right_repeater": (dd_grid >= (re_1d + bp_r + 0.1)) & (dd_grid <= (le_1d - 0.3)) & (front_ref_w > 0.08),
    }
    color_xfms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for side_cam in ("left_repeater", "right_repeater"):
        s_mask = strict_road[side_cam]
        side_rgb, side_w = fuse_bev_views_gpu(
            train_all, bev_xy_t, torch.from_numpy(s_mask.reshape(-1)).to(device), n_s, n_d, S_MIN,
            cam_weights={side_cam: 1.0}, depth_ranges=depth_ranges,
            color_xfms=None, ref_rgb_t=None, use_far_fallback=False,
        )
        overlap = s_mask & (side_w > 0.05)
        n_ov = int(np.count_nonzero(overlap))
        if n_ov >= 300:
            src, dst = side_rgb[overlap], front_ref_rgb[overlap]
            gain, bias = np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
            for ch in range(3):
                s_ch, d_ch = src[:, ch], dst[:, ch]
                s_lo, s_hi = np.percentile(s_ch, [15, 85])
                d_lo, d_hi = np.percentile(d_ch, [15, 85])
                g = float(np.clip((d_hi - d_lo) / max(s_hi - s_lo, 0.02), 0.78, 1.28))
                b = float(np.clip(np.median(d_ch) - g * np.median(s_ch), -0.14, 0.14))
                gain[ch], bias[ch] = g, b
            color_xfms[side_cam] = (gain, bias)
        else:
            color_xfms[side_cam] = (np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
        print(
            f"Color match {side_cam} -> front ({n_ov} px): "
            f"gain={[round(float(x), 3) for x in color_xfms[side_cam][0]]}, "
            f"bias={[round(float(x), 3) for x in color_xfms[side_cam][1]]}",
            flush=True,
        )

    fr_p1_rgb, fr_p1_w = fuse_bev_views_gpu(
        train_all, bev_xy_t, bev_valid_t, n_s, n_d, S_MIN,
        cam_weights={"front": 1.0, "right_repeater": 0.60}, depth_ranges=depth_ranges,
        color_xfms=color_xfms, ref_rgb_t=None, use_far_fallback=True,
    )
    lf_p1_rgb, lf_p1_w = fuse_bev_views_gpu(
        train_all, bev_xy_t, left_valid_t, n_s, n_d, S_MIN,
        cam_weights={"left_repeater": 0.15}, depth_ranges=depth_ranges,
        color_xfms=color_xfms, ref_rgb_t=None, use_far_fallback=False,
    )
    lf_p1_w *= left_gain
    tot_p1_w = fr_p1_w + lf_p1_w
    p1_rgb = np.where(
        tot_p1_w[:, :, None] > 1e-6,
        (fr_p1_rgb * fr_p1_w[:, :, None] + lf_p1_rgb * lf_p1_w[:, :, None]) / np.maximum(tot_p1_w[:, :, None], 1e-8),
        0.0,
    ).astype(np.float32)
    p1_rgb_t = torch.from_numpy(p1_rgb.reshape(-1, 3)).to(device)

    use_detail = fixed is None and near_weighted_bev
    front_detail, side_detail = {}, {}
    fr_p2_rgb, fr_p2_w = fuse_bev_views_gpu(
        train_all, bev_xy_t, bev_valid_t, n_s, n_d, S_MIN,
        cam_weights={"front": 1.0, "right_repeater": 0.60}, depth_ranges=depth_ranges,
        color_xfms=color_xfms, ref_rgb_t=p1_rgb_t, tau_irls=0.045, use_far_fallback=True, detail=front_detail if use_detail else None,
    )
    lf_p2_rgb, lf_p2_w = fuse_bev_views_gpu(
        train_all, bev_xy_t, left_valid_t, n_s, n_d, S_MIN,
        cam_weights={"left_repeater": 0.15}, depth_ranges=depth_ranges,
        color_xfms=color_xfms, ref_rgb_t=p1_rgb_t, tau_irls=0.045, use_far_fallback=False, detail=side_detail if use_detail else None,
    )
    lf_p2_w *= left_gain
    bev_pass2_w = fr_p2_w + lf_p2_w
    bev_pass2_rgb = np.where(
        bev_pass2_w[:, :, None] > 1e-6,
        (fr_p2_rgb * fr_p2_w[:, :, None] + lf_p2_rgb * lf_p2_w[:, :, None]) / np.maximum(bev_pass2_w[:, :, None], 1e-8),
        0.0,
    ).astype(np.float32)
    legacy_supported = (bev_pass2_w > 1e-6) & bev_valid_road
    row_width = np.maximum(np.sum(bev_valid_road, axis=1), 1)
    legacy_rows = np.flatnonzero(legacy_supported.sum(axis=1) / row_width >= .35)
    if not legacy_rows.size:
        legacy_rows = np.flatnonzero(legacy_supported.any(axis=1))
    if not legacy_rows.size:
        raise ValueError("No observed road texels for the selected interval")
    legacy_lo, legacy_hi = int(legacy_rows[0]), int(legacy_rows[-1])
    reference_corridor = bev_valid_road.copy()
    new_support = np.zeros_like(legacy_supported)
    supplement_views = []
    if adaptive and fixed is None:
        direct = measured_road_grid(observed_road_path, bev_xy + origin_W[:2], (n_s, n_d))
        shoulder = direct & (dd_grid >= re_1d + bp_r - 1.05) & (dd_grid <= le_1d + bp_l + 1.05)
        reference_corridor |= shoulder
        # Supplement thinly observed regions without changing the primary
        # front texture, crossing paint, or the evaluation split.
        repair_mask = reference_corridor & ((bev_pass2_w < .025) |
                      (np.arange(n_s)[:, None] < legacy_lo + int(3.0 / DS)))
        supplement_views = separate_view_times([*train_all, *bev_only_views], .18)
        extra_rgb, extra_w, hits, variance = fuse_bev_views_gpu(
            supplement_views, bev_xy_t, torch.from_numpy(repair_mask.ravel()).to(device),
            n_s, n_d, S_MIN, cam_weights={"front": 1., "left_repeater": .70, "right_repeater": .70},
            depth_ranges={"front": (4.5, 42.0), "left_repeater": (2.45, 36.),
                          "right_repeater": (2.45, 36.)},
            color_xfms=color_xfms, use_far_fallback=False, return_evidence=True,
        )
        new_support = repair_mask & (extra_w >= .012) & repeated_road_support(
            hits, variance, direct, bev_valid_road,
        )
        mix = np.clip((.025 - bev_pass2_w[new_support]) / .025, 0., 1.)
        bev_pass2_rgb[new_support] = (bev_pass2_rgb[new_support] * (1 - mix[:, None])
                                    + extra_rgb[new_support] * mix[:, None])
        bev_pass2_w[new_support] = np.maximum(bev_pass2_w[new_support], extra_w[new_support])
        del extra_rgb, extra_w, hits, variance
    del bev_xy_t, bev_valid_t, left_valid_t, p1_rgb_t
    torch.cuda.empty_cache()

    observed = legacy_supported | new_support
    bev_valid_road |= new_support
    continuous = (observed.sum(axis=1) >= .25 * row_width).astype(np.float32)
    continuous = cv2.blur(continuous[:, None], (1, max(3, int(.8 / DS)))).ravel()
    rear_rows = np.flatnonzero(continuous >= .82) if adaptive and fixed is None else legacy_rows
    s_i_min = min(legacy_lo, int(rear_rows[0])) if rear_rows.size else legacy_lo
    s_i_max = max(legacy_hi, int(rear_rows[-1])) if rear_rows.size else legacy_hi

    bev_u8, n_long_filled, n_telea = fill_bev_anisotropic(
        bev_pass2_rgb, observed, bev_valid_road, s_i_min, s_i_max,
        max_gap=max(200, int(round(28.0 / DS))),
        bounded_rows=legacy_lo + int(6.0 / DS) if adaptive and fixed is None else 0,
    )

    bev_filled_f32 = bev_u8.astype(np.float32) / 255.0
    pad_rgb = bev_filled_f32.copy()
    valid_or_filled = bev_valid_road.copy()
    valid_or_filled[:s_i_min, :] = False
    valid_or_filled[s_i_max + 1:, :] = False
    for si_r in range(s_i_min, s_i_max + 1):
        cols_ok = np.flatnonzero(valid_or_filled[si_r])
        if len(cols_ok) > 0:
            c0, c1 = int(cols_ok[0]), int(cols_ok[-1])
            pad_rgb[si_r, :c0] = pad_rgb[si_r, c0]
            pad_rgb[si_r, c1 + 1:] = pad_rgb[si_r, c1]
    blur_rgb = cv2.GaussianBlur(pad_rgb, (0, 0), 3.0)
    bev_rgb_clean = np.where(
        valid_or_filled[:, :, None],
        np.clip(pad_rgb + 0.26 * (pad_rgb - blur_rgb), 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    reference_texture = None
    texture_stats = dict(direct_m2=float(observed.sum()*DS*DD),
                         filled_m2=float((valid_or_filled & ~observed).sum()*DS*DD),
                         unsupported_m2=float((reference_corridor & ~observed).sum()*DS*DD))
    if use_detail:
        from .v15_road import selective_detail
        total = front_detail["weight"] + side_detail["weight"]*left_gain
        candidate = (front_detail["rgb"] + side_detail["rgb"]*np.asarray(left_gain)[...,None])
        candidate /= np.maximum(total[...,None], 1e-7)
        repeated = (front_detail["votes"] + side_detail["votes"] >= 2) & (total > .0005)
        texture_stats["repeated_m2"] = float((repeated & observed).sum()*DS*DD)
        reference_texture = bev_rgb_clean.copy()
        fused = selective_detail(bev_pass2_rgb, candidate, repeated, legacy_supported & ~new_support)
        bev_rgb_clean = np.clip(bev_rgb_clean + (fused-bev_pass2_rgb), 0., 1.)
        del candidate, fused, front_detail, side_detail, total, repeated

    alpha_bev = np.zeros((n_s, n_d), dtype=np.float32)
    in_core = (dd_grid >= (re_1d + cp_r)) & (dd_grid <= (le_1d + cp_l))
    alpha_bev[in_core] = 1.0
    right_sh = (dd_grid >= (re_1d + bp_r)) & (dd_grid < (re_1d + cp_r))
    left_sh = (dd_grid > (le_1d + cp_l)) & (dd_grid <= (le_1d + bp_l))
    u_r = np.clip((dd_grid - (re_1d + bp_r)) / max(cp_r - bp_r, 1e-4), 0.0, 1.0)
    u_l = np.clip(((le_1d + bp_l) - dd_grid) / max(bp_l - cp_l, 1e-4), 0.0, 1.0)
    alpha_bev[right_sh] = (np.sin(0.5 * math.pi * u_r[right_sh]) ** 2).astype(np.float32)
    alpha_bev[left_sh] = (np.sin(0.5 * math.pi * u_l[left_sh]) ** 2).astype(np.float32)

    old_l = np.interp(bev_s_1d, spine_s_grid, initial_left)[:, None]
    old_r = np.interp(bev_s_1d, spine_s_grid, initial_right)[:, None]
    added = in_core & ((dd_grid > old_l + cp_l) | (dd_grid < old_r + cp_r))
    within = (bev_s_1d >= ego_s_min) & (bev_s_1d <= ego_s_max)
    extension = added & within[:, None]
    alpha_legacy = alpha_bev.copy()
    if np.any(new_support):
        shoulder_distance = cv2.distanceTransform(reference_corridor.astype(np.uint8), cv2.DIST_L2, 5) * DD
        t_shoulder = np.clip(shoulder_distance / .60, 0., 1.)
        added_alpha = (t_shoulder * t_shoulder * (3 - 2 * t_shoulder)) * new_support
        alpha_bev = np.maximum(alpha_bev, added_alpha.astype(np.float32))
    if adaptive:
        # Avoid stretching inpainted pixels into unobserved side streets.
        distance = cv2.distanceTransform((~observed).astype(np.uint8), cv2.DIST_L2, 5) * DS
        confidence = np.clip((1.5 - distance) / 1.25, 0, 1)
        outside = (dd_grid > old_l + cp_l) | (dd_grid < old_r + cp_r)
        alpha_bev[outside] *= confidence[outside]
    if cfg["use_gap_occupancy"]:
        in_declared = np.zeros(n_s, dtype=np.float32)
        for ls in road.get("lane_sections") or [road]:
            sr = ls.get("station_range_m")
            if sr and len(sr) == 2:
                in_declared[(bev_s_1d >= float(sr[0])) & (bev_s_1d <= float(sr[1]))] = 1.0
        in_declared = cv2.GaussianBlur(in_declared[:, None], (1, 151), 0).ravel()
        sem_occ = (sem_w > 0.02).astype(np.float32)
        sem_occ = cv2.dilate(sem_occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 41)))
        sem_occ = cv2.GaussianBlur(sem_occ, (41, 41), 0)
        alpha_bev *= (in_declared[:, None] + (1.0 - in_declared[:, None]) * sem_occ).clip(0.0, 1.0)

    s_fade = active_road_rows(bev_s_1d, DS, s_i_min, s_i_max)
    alpha_bev *= s_fade[:, None]
    legacy_fade = active_road_rows(bev_s_1d, DS, legacy_lo, legacy_hi)
    legacy_alpha = alpha_legacy * legacy_fade[:, None]
    if adaptive:
        prior_distance = cv2.distanceTransform((~legacy_supported).astype(np.uint8), cv2.DIST_L2, 5) * DS
        legacy_alpha[outside] *= np.clip((1.5 - prior_distance[outside]) / 1.25, 0, 1)
        # Dampen only long unsupported extrapolations in the expanded rear
        # band. Bounded occlusions in the supported core still get filled.
        rear_extension = (bev_s_1d < bev_s_1d[legacy_lo] + 5.0)[:, None]
        rear_fade = np.clip((2.0 - distance) / 1.3, 0., 1.)
        alpha_bev *= np.where(rear_extension & ~observed, rear_fade, 1.).astype(np.float32)
    clip_mid = (cfg["render_start_s"] + cfg["render_end_s"]) / 2
    ego_mid = np.array([np.interp(clip_mid, ego_ts, x) for x in ego_pos.T])[:2] - origin_W[:2]
    midpoint_s = spine_s_grid[np.argmin(np.linalg.norm(spine_xy - ego_mid, axis=1))]
    offset_s = bev_s_1d[:, None] - midpoint_s
    road_regions = dict(total=reference_corridor,
                        front=reference_corridor & (offset_s >= 0.) & (offset_s <= 35.),
                        rear=reference_corridor & (offset_s < 0.) & (offset_s >= -30.))
    if confirmed_divider is not None:
        divider_1d = np.interp(bev_s_1d, spine_s_grid, confirmed_divider)[:, None]
        road_regions["opposing"] = reference_corridor & (dd_grid > divider_1d + .2) & (
            dd_grid < divider_1d + float(road.get("lane_width_m_prior", 3.5)))
    else:
        road_regions["opposing"] = np.zeros_like(reference_corridor)
    coverage_metrics = dict(
        before=road_coverage(legacy_supported, legacy_alpha >= .1, road_regions, DS * DD),
        after=road_coverage(observed, alpha_bev >= .1, road_regions, DS * DD),
        supplemental_area_m2=round(float(np.count_nonzero(new_support & ~legacy_supported) * DS * DD), 2),
        supplement_views={c: sum(v["camera_id"] == c for v in supplement_views) for c in TRAIN_CAMS},
        earlier_front_views=sum(v["time_s"]<t_tr0 for v in bev_only_views),
        later_front_views=sum(v["time_s"]>t_tr1 for v in bev_only_views),
        rear_camera_used=False,
        divider_confirmed=confirmed_divider is not None,
        median_observed_width_m=round(float(np.median((le_1d - re_1d)[legacy_rows])), 2),
    )

    # Save Ultra-HD BEV preview (stride 4 -> 0.16 m/px in preview strip)
    bev_sharp_u8 = (np.clip(bev_rgb_clean, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    d_min_crop = max(0, int((float(np.min(spine_right)) + bp_r - 0.4 - D_MIN) / DD))
    d_max_crop = min(n_d, int((float(np.max(spine_left)) + bp_l + 0.5 - D_MIN) / DD))
    preview_chunk = bev_sharp_u8[s_i_min:s_i_max + 1:4, d_max_crop - 1:d_min_crop:-2, :]
    strip_img = np.transpose(preview_chunk, (1, 0, 2))
    mid_col = strip_img.shape[1] // 2
    pad_w = max(strip_img[:, :mid_col].shape[1], strip_img[:, mid_col:].shape[1])
    prev_canvas = Image.new("RGB", (pad_w + 40, strip_img.shape[0] * 2 + 120), (16, 20, 24))
    prev_canvas.paste(Image.fromarray(strip_img[:, :mid_col]), (20, 48))
    prev_canvas.paste(Image.fromarray(strip_img[:, mid_col:]), (20, 92 + strip_img.shape[0]))
    f_prev = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    dp = ImageDraw.Draw(prev_canvas)
    dp.text(
        (20, 14),
        f"v13 {args.scene.upper()} Ultra-HD BEV ({DS:g} m/px) | Part 1: s={bev_s_1d[s_i_min]:.0f}..{bev_s_1d[(s_i_min + s_i_max)//2]:.0f}m | long={n_long_filled}, telea={n_telea}",
        font=f_prev, fill=(235, 240, 245),
    )
    dp.text(
        (20, 58 + strip_img.shape[0]),
        f"Part 2: s={bev_s_1d[(s_i_min + s_i_max)//2]:.0f}..{bev_s_1d[s_i_max]:.0f}m | GPU {DS:g}m/px + pitch cal (mean={mean_dp:.2f}deg)",
        font=f_prev, fill=(140, 235, 175),
    )
    prev_canvas.save(str(out_dir / "bev-road-preview.jpg"), quality=92)
    print(f"Ultra-HD {DS:g} m/px BEV mosaic built in {time.perf_counter() - t_bev0:.1f}s: grid={n_s}x{n_d}", flush=True)
    print("V13_PROGRESS 43 BEV 모자이크 생성 완료", flush=True)

    # Bake Rectilinear PCA-aligned GPU RGBA textures in float16 (0.04 m/px)
    pca_pts = spine_xy[(spine_s_grid >= S_MIN) & (spine_s_grid <= S_MAX)]
    mu_pca = pca_pts.mean(axis=0)
    _, eigvecs = np.linalg.eigh(np.cov((pca_pts - mu_pca).T))
    R_pca = eigvecs[:, ::-1].T.astype(np.float64)
    if np.dot(pca_pts[-1] - pca_pts[0], R_pca[0]) < 0:
        R_pca[0] *= -1.0
    if np.linalg.det(R_pca) < 0:
        R_pca[1] *= -1.0
    proj_pca = (pca_pts - mu_pca) @ R_pca.T
    u_min = float(proj_pca[:, 0].min() - 12.0)
    u_max = float(proj_pca[:, 0].max() + 14.0)
    v_min = float(proj_pca[:, 1].min() - 24.0)
    v_max = float(proj_pca[:, 1].max() + 24.0)

    us_r = np.arange(u_min, u_max + 1e-6, DS, dtype=np.float64)
    vs_r = np.arange(v_min, v_max + 1e-6, DS, dtype=np.float64)
    N_u, N_v = len(us_r), len(vs_r)
    vv_r, uu_r = np.meshgrid(vs_r, us_r, indexing="ij")
    xy_rect = (mu_pca[None, :] + uu_r.reshape(-1, 1) * R_pca[0:1, :] + vv_r.reshape(-1, 1) * R_pca[1:2, :]).astype(np.float32)

    xy_rect_t = torch.from_numpy(xy_rect).to(device)
    s_rect_t, d_rect_t, _ = map_xy_to_sd_torch(xy_rect_t, spine_xy_t, spine_seg_t, spine_len2_t, spine_s_t, spine_norm_t)
    s_last,d_last = S_MAX,D_MAX
    if fixed is None:
        rectify_grid(xy_rect_t, s_rect_t, d_rect_t, spine_xy_t, spine_norm_t,
                     spine_s_t[0], max(abs(D_MIN),abs(D_MAX)))
        s_last = sample_extent(S_MIN,DS,n_s)
        d_last = sample_extent(D_MIN,DD,n_d)
        u_max = sample_extent(u_min,DS,N_u)
        v_max = sample_extent(v_min,DD,N_v)
    texture_stats["geometry"] = geometry
    in_sd = (s_rect_t >= S_MIN) & (s_rect_t <= S_MAX) & (d_rect_t >= D_MIN) & (d_rect_t <= D_MAX)
    gx_sd = 2.0 * (d_rect_t - D_MIN) / (d_last - D_MIN) - 1.0
    gy_sd = 2.0 * (s_rect_t - S_MIN) / (s_last - S_MIN) - 1.0
    grid_sd = torch.stack([gx_sd, gy_sd], dim=-1).view(1, N_v, N_u, 2)

    bev_sd_rgba_t = torch.from_numpy(np.concatenate([bev_rgb_clean, alpha_bev[:, :, None]], axis=-1)).permute(2, 0, 1).unsqueeze(0).to(device)
    rect_road_t = F.grid_sample(bev_sd_rgba_t, grid_sd, mode="bilinear", padding_mode="zeros", align_corners=True).to(torch.float16)
    rect_road_t[:, 3:4] *= in_sd.view(1, 1, N_v, N_u).to(torch.float16)

    s_rect_img = s_rect_t.view(1, 1, N_v, N_u)
    d_rect_img = d_rect_t.view(1, 1, N_v, N_u)
    re_rect = torch.from_numpy(np.interp(s_rect_t.cpu().numpy(), spine_s_grid, spine_right).astype(np.float32)).to(device).view(1, 1, N_v, N_u)
    le_rect = torch.from_numpy(np.interp(s_rect_t.cpu().numpy(), spine_s_grid, spine_left).astype(np.float32)).to(device).view(1, 1, N_v, N_u)
    d_out_rect = torch.maximum(re_rect - d_rect_img, d_rect_img - le_rect).clamp_min(0.0)
    s_min_a, s_max_a = float(bev_s_1d[s_i_min]), float(bev_s_1d[s_i_max])
    in_s_skirt = (s_rect_img >= s_min_a - 2.0) & (s_rect_img <= s_max_a + 2.0)
    skirt_w = torch.where(
        in_s_skirt & (d_out_rect >= 0.8) & (d_out_rect <= 18.0),
        (torch.sin(0.5 * math.pi * ((12.0 - d_out_rect) / 11.2).clamp(0.0, 1.0)) ** 2) * 0.78,
        torch.zeros_like(d_out_rect),
    ).to(torch.float16)
    earth_rgb = torch.tensor([0.14, 0.16, 0.13], device=device, dtype=torch.float16).view(1, 3, 1, 1)
    road_a_r = rect_road_t[:, 3:4]
    comb_a = (road_a_r + skirt_w * (1.0 - road_a_r)).clamp(0.0, 1.0)
    comb_rgb = rect_road_t[:, :3] * road_a_r + earth_rgb * skirt_w * (1.0 - road_a_r)
    comb_rgb_norm = torch.where(comb_a > 1e-4, comb_rgb / comb_a.clamp_min(1e-4), torch.zeros_like(comb_rgb))
    rect_chase_t = torch.cat([comb_rgb_norm, comb_a], dim=1)
    ground_args = None
    if args.roadside_ground_depth and fixed is None:
        stride = max(1, round(.15 / DS))
        rows = np.rint(np.linspace(0, N_v-1, (N_v-1)//stride+1)).astype(int)
        cols = np.rint(np.linspace(0, N_u-1, (N_u-1)//stride+1)).astype(int)
        width_height = np.ix_(rows, cols)
        ground_args = (
            xy_rect.reshape(N_v, N_u, 2)[width_height],
            road_a_r[0, 0].float().cpu().numpy()[width_height],
            d_out_rect[0, 0].float().cpu().numpy()[width_height],
            shift_boxes_to_local(veh_class.get("fallback_boxes_W", ()), origin_W),
            color_xfms, stride*DS, (u_min, u_max, v_min, v_max), (mu_pca, R_pca),
        )
    del comb_rgb, comb_rgb_norm, comb_a, skirt_w, road_a_r, in_s_skirt
    del s_rect_t, d_rect_t, gx_sd, gy_sd, in_sd
    reference_rect = None
    if reference_texture is not None:
        ref = torch.from_numpy(reference_texture).to(device).permute(2,0,1)[None]
        reference_rect = F.grid_sample(ref, grid_sd, align_corners=True).half().cpu()
        del ref, reference_texture
    del bev_sd_rgba_t, grid_sd, xy_rect_t, s_rect_img, d_rect_img, re_rect, le_rect, d_out_rect
    torch.cuda.empty_cache()

    # Coarse 0.25 m/px corridor fence texture for O(1) push-out clamping of detail GS
    DS_F = 0.25
    us_f = np.arange(u_min, u_max + 1e-6, DS_F, dtype=np.float64)
    vs_f = np.arange(v_min, v_max + 1e-6, DS_F, dtype=np.float64)
    N_uf, N_vf = len(us_f), len(vs_f)
    vv_f, uu_f = np.meshgrid(vs_f, us_f, indexing="ij")
    xy_f = (mu_pca[None, :] + uu_f.reshape(-1, 1) * R_pca[0:1, :] + vv_f.reshape(-1, 1) * R_pca[1:2, :]).astype(np.float32)
    s_f_t, d_f_t, norm_f_t = map_xy_to_sd_torch(torch.from_numpy(xy_f).to(device), spine_xy_t, spine_seg_t, spine_len2_t, spine_s_t, spine_norm_t)
    s_f_np = s_f_t.cpu().numpy()
    re_f = torch.from_numpy((np.interp(s_f_np, spine_s_grid, spine_right) + cfg["fence_pad"][0]).astype(np.float32)).to(device)
    le_f = torch.from_numpy((np.interp(s_f_np, spine_s_grid, spine_left) + cfg["fence_pad"][1]).astype(np.float32)).to(device)
    mid_f = 0.5 * (re_f + le_f)
    in_s_f = (s_f_t >= S_MIN - 2.0) & (s_f_t <= S_MAX + 2.0)
    in_c_f = in_s_f & (d_f_t > re_f) & (d_f_t < le_f)
    push_r_m = d_f_t < mid_f
    pen_f = torch.where(in_c_f, torch.where(push_r_m, d_f_t - (re_f - 0.06), (le_f + 0.06) - d_f_t), torch.zeros_like(d_f_t))
    push_dir = torch.where(push_r_m[:, None], -norm_f_t, norm_f_t)
    corridor_fence_t = torch.stack([pen_f, push_dir[:, 0], push_dir[:, 1]], dim=-1).view(1, N_vf, N_uf, 3).permute(0, 3, 1, 2).contiguous()

    mu_t = torch.from_numpy(mu_pca.astype(np.float32)).to(device)
    R_pca_t = torch.from_numpy(R_pca.astype(np.float32)).to(device)

    if fixed is not None:
        if (fixed["scene"] != args.scene or not np.allclose(fixed["origin"],origin_W)
                or fixed["bev"].shape != rect_chase_t.shape
                or not np.allclose(fixed["bounds"],[u_min,u_max,v_min,v_max])
                or not torch.allclose(fixed["mu"],mu_t.cpu())
                or not torch.allclose(fixed["pca"],R_pca_t.cpu())):
            raise ValueError("Fixed BEV is on a different scene grid")
        rect_chase_t=fixed["bev"].to(device)

    # Metric Depth-Anything-V2 estimation + Sobel disparity edge filtering
    # Fit side-camera depth on the reliable inner strip, away from branch traffic.
    med_depth_err_pct = compute_metric_depths(
        dataset, spine_xy_t, spine_seg_t, spine_len2_t, spine_s_t, spine_norm_t,
        spine_s_grid, initial_right, initial_left,
    )

    ground_metrics, ground_layer = None, None
    if ground_args is not None:
        from .v14_ground import build_ground

        views = separate_view_times([*train_all, *bev_only_views], .32)
        terrain, ground_metrics = build_ground(views, *ground_args)
        ground_layer = torch.from_numpy(terrain).to(device).permute(2, 0, 1)[None]
        ground_layer = F.interpolate(ground_layer, size=(N_v, N_u), mode="bilinear", align_corners=True)
        ground_alpha = ground_layer[:, 3:4]
        ground_layer[:, :3] /= ground_alpha.clamp_min(1e-4)
        ground_alpha *= (1 - rect_road_t[:, 3:4].float())
        ground_layer = ground_layer.to(torch.float16)

    fine = None
    if use_detail:
        from .v154_detail import build_detail
        host_base = rect_road_t[0].permute(1,2,0).cpu().numpy().astype(np.float32)
        atlas, texture_stats["fine"] = build_detail(
            train_all, mu_pca, R_pca, (u_min,u_max,v_min,v_max), host_base, DS)
        del host_base
        if atlas is not None:
            fine = torch.from_numpy(atlas)[None,None].to(device=device,dtype=torch.float32)
        del atlas

    # Precompute compact full-res (1280x960) GPU dataset tensors
    t_prep = time.perf_counter()
    for d_item in dataset:
        cam = d_item["camera_id"]
        g, b = color_xfms.get(cam, (np.ones(3, np.float32), np.zeros(3, np.float32)))
        img_m = np.clip(d_item["img_exp_f32"] * g[None, None, :] + b[None, None, :], 0.0, 1.0)
        d_item["img_matched_np"] = img_m.astype(np.float32)

        d_item["img_matched_u8"] = torch.from_numpy((img_m * 255.0).round().astype(np.uint8)).to(device)
        if d_item["is_val"]:
            d_item["img_raw_u8"] = torch.from_numpy((d_item["img_f32"] * 255.0).round().astype(np.uint8)).to(device)
            d_item["eval_mask_t"] = torch.from_numpy(d_item["mask_np"]).to(device)
        d_item["train_mask_t"] = torch.from_numpy(d_item["roadside_train_mask_np"]).to(device)
        clear=d_item["road_clear_np"]
        if "gs_exclude_np" in d_item:
            clear=clear & ~d_item["gs_exclude_np"]
        d_item["road_clear_t"] = torch.from_numpy(clear).to(device)
        if d_item["is_val"]:
            d_item["road_mask_t"] = torch.from_numpy(d_item["road_mask_np"]).to(device)
        sky=d_item["sky_conn_np"]
        if "gs_exclude_np" in d_item:
            sky=sky & ~d_item["gs_exclude_np"]
        d_item["sky_conn_t"] = torch.from_numpy(sky).to(device)
        d_item["depth_metric_t"] = torch.from_numpy(d_item["depth_metric_f16"]).to(device)
        d_item["viewmat_t"] = torch.from_numpy(d_item["viewmat_np"]).to(device)
        d_item["K_t"] = torch.from_numpy(d_item["K_np"]).to(device)
        d_item["sky_bg_t"] = torch.from_numpy(d_item["sky_rgb_np"]).to(device)

        with torch.no_grad():
            C_W_t = torch.from_numpy(d_item["C_W"].astype(np.float32)).to(device)
            R_w2c_t = torch.from_numpy(d_item["R_w2c_np"]).to(device)
            bev_comp, _ = sample_bev_rectilinear(
                rect_road_t, C_W_t, R_w2c_t, d_item["K_t"], W_IMG, H_IMG,
                mu_t, R_pca_t, u_min, u_max, v_min, v_max, d_item["sky_bg_t"], fine=fine,
            )
            if reference_rect is not None and d_item["is_val"] and d_item["road_mask_np"].sum() > 200:
                from .v15_road import road_metrics, aggregate
                old_tex = torch.cat((reference_rect.to(device), rect_road_t[:,3:4]), dim=1)
                old, _ = sample_bev_rectilinear(
                    old_tex, C_W_t, R_w2c_t, d_item["K_t"], W_IMG, H_IMG,
                    mu_t, R_pca_t, u_min, u_max, v_min, v_max, d_item["sky_bg_t"])
                mask_np = d_item["road_mask_np"].astype(bool)
                gt = d_item["img_matched_u8"].cpu().numpy().astype(np.float32)/255.
                pair = [x.clamp(0,1).cpu().numpy() for x in (old,bev_comp)]
                for group, img in zip(paired, pair):
                    group.append(road_metrics(gt, img, mask_np))
                if d_item["camera_id"] == "front" and mask_np.sum() > sheet_pixels:
                    sheet_pixels = int(mask_np.sum())
                    y,x = np.unravel_index(cv2.blur(mask_np.astype(np.float32),(400,200)).argmax(),mask_np.shape)
                    y,x = np.clip(y,100,H_IMG-100),np.clip(x,200,W_IMG-200)
                    sheet = np.hstack([im[y-100:y+100,x-200:x+200] for im in (gt,*pair)])
                    Image.fromarray((sheet*255).round().astype(np.uint8)).save(out_dir/"road-pair.png")
                del old_tex, old
            d_item["bev_bg_u8"] = (bev_comp.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

    if paired[0]:
        texture_stats["heldout_bev"] = [aggregate(group) for group in paired]
    fine_cpu = fine.half().cpu() if fine is not None else None
    del reference_rect, fine
    print(f"Precomputed full-res 1280x960 GPU dataset in {time.perf_counter() - t_prep:.2f}s", flush=True)
    print("V13_PROGRESS 52 GPU 데이터셋 선계산 완료", flush=True)

    # =========================================================================
    # Component 1: Continuous TV Hillside Base (Structured Grid + Space-Carving)
    # =========================================================================
    side_s_vals = np.arange(S_MIN + 2.0, S_MAX - 2.0, 0.80, dtype=np.float64)
    d_offsets_r = np.array(cfg["d_offsets_r"], dtype=np.float64)
    d_offsets_l = np.array(cfg["d_offsets_l"], dtype=np.float64)
    z_base_r = np.array(cfg["z_base_r"], dtype=np.float64)
    z_base_l = np.array(cfg["z_base_l"], dtype=np.float64)
    S_n, D_n, Z_n = len(side_s_vals), len(d_offsets_r), len(z_base_r)
    sp_r, sp_l = cfg["side_pad"]
    slope_r = cfg["slope_r"]

    grid_xyz = np.zeros((2, S_n, D_n, Z_n, 3), dtype=np.float32)
    grid_yaw = np.zeros((2, S_n, D_n, Z_n), dtype=np.float32)
    grid_tang = np.zeros((2, S_n, D_n, Z_n, 2), dtype=np.float32)
    grid_norm = np.zeros((2, S_n, D_n, Z_n, 2), dtype=np.float32)
    dn_min = np.zeros((2, S_n, D_n, Z_n), dtype=np.float32)
    dn_max = np.zeros((2, S_n, D_n, Z_n), dtype=np.float32)

    for si, sv in enumerate(side_s_vals):
        p0 = np.array([np.interp(sv, spine_s_grid, spine_xy[:, 0]), np.interp(sv, spine_s_grid, spine_xy[:, 1])])
        t0 = np.array([np.interp(sv, spine_s_grid, spine_tang[:, 0]), np.interp(sv, spine_s_grid, spine_tang[:, 1])])
        t0 /= max(np.linalg.norm(t0), 1e-6)
        n0 = np.array([-t0[1], t0[0]])
        yw = math.atan2(t0[1], t0[0])
        le = float(np.interp(sv, spine_s_grid, spine_left))
        re = float(np.interp(sv, spine_s_grid, spine_right))

        for di in range(D_n):
            xy_r = p0 + (re + sp_r + d_offsets_r[di]) * n0
            xy_l = p0 + (le + sp_l + d_offsets_l[di]) * n0
            zs_r = z_base_r + slope_r * abs(d_offsets_r[di])
            grid_xyz[0, si, di, :, 0] = xy_r[0]
            grid_xyz[0, si, di, :, 1] = xy_r[1]
            grid_xyz[0, si, di, :, 2] = zs_r
            grid_xyz[1, si, di, :, 0] = xy_l[0]
            grid_xyz[1, si, di, :, 1] = xy_l[1]
            grid_xyz[1, si, di, :, 2] = z_base_l
            grid_yaw[:, si, di, :] = yw
            grid_tang[:, si, di, :] = t0
            grid_norm[:, si, di, :] = n0
            dn_min[0, si, di, :] = -0.50
            dn_max[0, si, di, :] = +0.15
            dn_min[1, si, di, :] = -0.15
            dn_max[1, si, di, :] = +0.50

    flat_xyz = grid_xyz.reshape(-1, 3)
    flat_quats = yaw_to_quat_wxyz(grid_yaw.reshape(-1))
    flat_tang = grid_tang.reshape(-1, 2)
    flat_norm = grid_norm.reshape(-1, 2)
    N_base = len(flat_xyz)

    rgb_sum = np.zeros((N_base, 3), dtype=np.float64)
    rgb_sq_sum = np.zeros((N_base, 3), dtype=np.float64)
    rgb_w = np.zeros(N_base, dtype=np.float64)
    view_cnt = np.zeros(N_base, dtype=np.int32)
    pts_h = np.hstack([flat_xyz, np.ones((N_base, 1), dtype=np.float32)])
    cam_w_init = {"front": 2.0, "right_repeater": 1.1, "left_repeater": 1.0}
    for d_item in train_all:
        cw = cam_w_init[d_item["camera_id"]]
        P_c = (d_item["viewmat_np"] @ pts_h.T)[:3, :]
        zc = P_c[2]
        fm = (zc > 2.0) & (zc < 120.0)
        if not np.any(fm):
            continue
        uv_h = d_item["K_np"] @ P_c[:, fm]
        u = np.rint(uv_h[0] / zc[fm]).astype(int)
        v = np.rint(uv_h[1] / zc[fm]).astype(int)
        in_b = (u >= 0) & (u < W_IMG) & (v >= 0) & (v < H_IMG)
        idx_f = np.flatnonzero(fm)[in_b]
        u_v, v_v = u[in_b], v[in_b]
        ok = d_item["roadside_train_mask_np"][v_v, u_v]
        if np.any(ok):
            idx_ok = idx_f[ok]
            cols = d_item["img_matched_np"][v_v[ok], u_v[ok]].astype(np.float64)
            w = cw / np.maximum(zc[idx_ok], 4.0)
            np.add.at(rgb_sum, idx_ok, cols * w[:, None])
            np.add.at(rgb_sq_sum, idx_ok, (cols * cols) * w[:, None])
            np.add.at(rgb_w, idx_ok, w)
            np.add.at(view_cnt, idx_ok, 1)

    vis = rgb_w > 0.0
    mean_rgb = np.where(
        vis[:, None],
        rgb_sum / np.maximum(rgb_w[:, None], 1e-8),
        np.array([[0.22, 0.24, 0.21]], dtype=np.float64),
    )
    var_rgb = np.maximum(rgb_sq_sum / np.maximum(rgb_w[:, None], 1e-8) - mean_rgb ** 2, 0.0)
    std_rgb = np.sqrt(var_rgb.mean(axis=1))
    init_base_rgb = np.clip(mean_rgb, 0.03, 0.97).astype(np.float32)
    init_base_opa = np.where(
        view_cnt >= 3,
        np.clip(0.58 - 3.6 * std_rgb, 0.08, 0.56),
        np.where(view_cnt >= 1, 0.26, 0.03),
    ).astype(np.float32)

    base_anchor = torch.from_numpy(flat_xyz).to(device)
    base_tang_t = torch.from_numpy(flat_tang).to(device)
    base_norm_t = torch.from_numpy(flat_norm).to(device)
    dn_min_t = torch.from_numpy(dn_min.reshape(-1)).to(device)
    dn_max_t = torch.from_numpy(dn_max.reshape(-1)).to(device)

    means_base = torch.nn.Parameter(base_anchor.clone())
    quats_base = torch.nn.Parameter(torch.from_numpy(flat_quats).to(device))
    scales_base = torch.nn.Parameter(torch.full((N_base, 3), math.log(0.40), device=device, dtype=torch.float32))
    opas_base_logits = torch.nn.Parameter(torch.from_numpy(np.log(init_base_opa / (1.0 - init_base_opa))).to(device))
    cols_base_logits = torch.nn.Parameter(torch.from_numpy(np.log(init_base_rgb / (1.0 - init_base_rgb))).to(device))

    # =========================================================================
    # Component 2: Edge-Filtered Volumetric Depth-Anything-V2 Detail Layer
    # =========================================================================
    t_pc0 = time.perf_counter()
    us_p = np.arange(0, W_IMG, 4, dtype=np.float32) + 0.5
    vs_p = np.arange(0, H_IMG, 4, dtype=np.float32) + 0.5
    vv_p, uu_p = np.meshgrid(vs_p, us_p, indexing="ij")
    vi_p, ui_p = vv_p.astype(int).ravel(), uu_p.astype(int).ravel()
    uu_pf, vv_pf = uu_p.ravel(), vv_p.ravel()

    seed_mask_stats = None
    if args.gs_cleanup:
        base_blocked = object_seed_mask(flat_xyz, train_all)
        base_enabled = torch.from_numpy(~base_blocked).to(device)
        seed_mask_stats = {"base_grid_candidates": N_base,
                           "base_object_slots_disabled": int(base_blocked.sum()),
                           "detail_depth_mask_pixels_rejected": 0,
                           "mask_min_score": .18,
                           "mask_padding_fraction_xy": [.20, .17],
                           "mask_padding_min_px_xy": [18, 14]}
    pc_xyz, pc_rgb, pc_views = [], [], []
    for view_id, d_item in enumerate(train_all):
        valid_px = (
            d_item["roadside_train_mask_np"][vi_p, ui_p]
            & (~d_item["is_road_sem_np"][vi_p, ui_p])
            & (~d_item["sky_canopy_dil15_np"][vi_p, ui_p])
            & d_item["depth_edge_ok_np"][vi_p, ui_p]
        )
        z_arr = d_item["depth_metric_f16"][vi_p, ui_p].astype(np.float32)
        valid_px &= (z_arr >= 2.0) & (z_arr <= 28.0)
        if seed_mask_stats is not None:
            excluded_px = d_item["gs_exclude_np"][vi_p, ui_p]
            # Apply the expanded mask before unprojection and voxel aggregation.
            otherwise_seedable = (d_item["mask_np"][vi_p, ui_p]
                                  & ~d_item["is_road_sem_np"][vi_p, ui_p]
                                  & ~d_item["sky_canopy_dil15_np"][vi_p, ui_p]
                                  & d_item["depth_edge_ok_np"][vi_p, ui_p]
                                  & (z_arr >= 2.) & (z_arr <= 28.))
            seed_mask_stats["detail_depth_mask_pixels_rejected"] += int(
                (otherwise_seedable & excluded_px).sum(),
            )
            valid_px &= ~excluded_px
        if not np.any(valid_px):
            continue
        idx_px = np.flatnonzero(valid_px)
        K_np = d_item["K_np"]
        zv = z_arr[idx_px]
        xc = (uu_pf[idx_px] - K_np[0, 2]) / K_np[0, 0] * zv
        yc = (vv_pf[idx_px] - K_np[1, 2]) / K_np[1, 1] * zv
        Pc = np.stack([xc, yc, zv], axis=1)
        Pw = Pc @ d_item["R_w2c_np"] + d_item["C_W"][None, :]
        ok_z = (Pw[:, 2] >= 0.08) & (Pw[:, 2] <= 12.0)
        if np.any(ok_z):
            pc_views.append(np.full(ok_z.sum(), view_id, dtype=np.int32))
            pc_xyz.append(Pw[ok_z].astype(np.float32))
            pc_rgb.append(d_item["img_matched_np"][vi_p[idx_px[ok_z]], ui_p[idx_px[ok_z]]].astype(np.float32))

    raw_xyz = np.concatenate(pc_xyz, axis=0)
    raw_rgb = np.concatenate(pc_rgb, axis=0)
    s_pc_t, d_pc_t, _ = map_xy_to_sd_torch(torch.from_numpy(raw_xyz[:, :2]).to(device), spine_xy_t, spine_seg_t, spine_len2_t, spine_s_t, spine_norm_t)
    s_pc = s_pc_t.cpu().numpy()
    d_pc = d_pc_t.cpu().numpy()
    re_pc = np.interp(s_pc, spine_s_grid, spine_right) + cfg["fence_pad"][0]
    le_pc = np.interp(s_pc, spine_s_grid, spine_left) + cfg["fence_pad"][1]
    d_out_pc = np.where(d_pc <= re_pc, re_pc - d_pc, np.where(d_pc >= le_pc, d_pc - le_pc, -1.0))
    in_static_pc = points_in_static_boxes_np(raw_xyz, static_boxes_local, pad_xy=0.45, pad_z=0.35)
    keep_pc = ((s_pc >= S_MIN) & (s_pc <= S_MAX) & (d_out_pc >= 0.0) & (d_out_pc <= 4.0)) | in_static_pc

    raw_xyz = raw_xyz[keep_pc]
    raw_rgb = raw_rgb[keep_pc]
    d_out_pc = d_out_pc[keep_pc]

    # Aggregate once per camera frame before measuring agreement across views.
    view_ids = np.concatenate(pc_views)[keep_pc]
    keys = np.rint(raw_xyz / 0.20).astype(np.int32)
    _, voxel = np.unique(keys, axis=0, return_inverse=True)
    pairs, sample = np.unique(voxel.ravel() * len(train_all) + view_ids, return_inverse=True)
    group, camera = np.divmod(pairs, len(train_all))
    counts = np.bincount(group)
    centers = np.asarray([item["C_W"] for item in train_all])[camera]

    def average(values, index):
        index = index.ravel()
        totals = np.bincount(index)
        return np.column_stack([np.bincount(index, weights=axis) / totals for axis in values.T])

    xyz = average(average(raw_xyz, sample), group)
    colors = average(raw_rgb, sample)
    rgb = average(colors, group)
    variance = average((colors - rgb[group]) ** 2, group).mean(axis=1)
    baseline = np.sqrt(average((centers - average(centers, group)[group]) ** 2, group).sum(axis=1))
    support = np.minimum(counts / 5, 1) * np.minimum(baseline / 1.5, 1)
    confidence = np.sqrt(support) / (1.0 + variance / 0.015)
    keep = np.flatnonzero((counts >= 2) & (baseline >= 0.15))
    if seed_mask_stats is not None:
        blocked = object_seed_mask(xyz[keep].astype(np.float32), train_all)
        seed_mask_stats["detail_multiview_candidates"] = len(keep)
        seed_mask_stats["detail_object_voxels_rejected"] = int(blocked.sum())
        keep = keep[~blocked]
    if not len(keep):
        raise ValueError("No unmasked detail voxels observed from multiple poses")
    if len(keep) > MAX_DET_GS:
        keep = keep[np.argsort(confidence[keep])[-MAX_DET_GS:]]
    det_xyz = xyz[keep].astype(np.float32)
    det_rgb = np.clip(rgb[keep], 0.03, 0.97).astype(np.float32)
    reliability = confidence[keep].astype(np.float32)
    detail_temporal_agreement = (1. / (1. + variance[keep] / .015)).astype(np.float32)
    static_seed_support = {}
    for box in static_boxes_local:
        fitted = points_in_static_boxes_np(det_xyz, [box], pad_xy=.25, pad_z=.20)
        static_seed_support[box["id"]] = dict(
            multiview_seeds=int(fitted.sum()),
            median_confidence=round(float(np.median(reliability[fitted])), 3) if fitted.any() else 0.,
        )
    det_scales_log = np.repeat(np.log(0.23 - 0.07 * reliability[:, None]), 3, axis=1)
    detail_weight = torch.from_numpy(0.15 + 0.85 * reliability).to(device)

    N_det = len(det_xyz)
    if seed_mask_stats is not None:
        seed_mask_stats["detail_seeds_created"] = N_det
        print(f"Roadside initialization masks: {seed_mask_stats}", flush=True)
    base_det = torch.from_numpy(det_xyz).to(device)
    det_is_static_t = points_in_static_boxes_torch(base_det, static_boxes_local, pad_xy=0.45, pad_z=0.35)
    means_det = torch.nn.Parameter(base_det.clone())
    quats_det = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32).expand(N_det, 4).clone())
    scales_det = torch.nn.Parameter(torch.from_numpy(det_scales_log).to(device))
    opas_det_logits = torch.nn.Parameter(torch.full((N_det,), math.log(0.25 / 0.75), device=device, dtype=torch.float32))
    cols_det_logits = torch.nn.Parameter(torch.from_numpy(np.log(det_rgb / (1.0 - det_rgb))).to(device))

    N_total = N_base + N_det
    print(
        f"v13 {args.scene} Dual-Layer SH0 Init in {time.perf_counter() - t_pc0:.1f}s: "
        f"Base={N_base} (2x{S_n}x{D_n}x{Z_n}, >=3views={int(np.count_nonzero(view_cnt >= 3))}) + "
        f"Detail={N_det} (raw_filtered={len(raw_xyz)}) => Total={N_total} GS",
        flush=True,
    )
    print("V13_PROGRESS 55 Dual-Layer SH0 초기화 완료", flush=True)

    opt = torch.optim.Adam([
        {"params": [means_base], "lr": 0.0012},
        {"params": [scales_base], "lr": 0.0022},
        {"params": [quats_base], "lr": 0.0008},
        {"params": [opas_base_logits], "lr": 0.012},
        {"params": [cols_base_logits], "lr": 0.006},
        {"params": [means_det], "lr": 0.0008},
        {"params": [scales_det], "lr": 0.0025},
        {"params": [quats_det], "lr": 0.0008},
        {"params": [opas_det_logits], "lr": 0.020},
        {"params": [cols_det_logits], "lr": 0.008},
    ], eps=1e-15)
    gammas = [
        (0.00015 / 0.0012) ** (1.0 / gs_steps),
        (0.00045 / 0.0022) ** (1.0 / gs_steps),
        1.0,
        1.0,
        (0.0008 / 0.006) ** (1.0 / gs_steps),
        (0.00010 / 0.0008) ** (1.0 / gs_steps),
        (0.00050 / 0.0025) ** (1.0 / gs_steps),
        1.0,
        1.0,
        (0.0010 / 0.008) ** (1.0 / gs_steps),
    ]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=[lambda step, g=g: g ** step for g in gammas])

    train_by_cam = {c: [d for d in train_all if d["camera_id"] == c] for c in TRAIN_CAMS}
    rng = np.random.default_rng(SEED)
    t_opt0 = time.perf_counter()

    def clamp_dual_layers():
        with torch.no_grad():
            # Base component: O(1) local s/d/z tether
            dxy_b = means_base.data[:, :2] - base_anchor[:, :2]
            ds_b = (dxy_b * base_tang_t).sum(dim=-1).clamp(-0.45, 0.45)
            dn_b = (dxy_b * base_norm_t).sum(dim=-1).clamp(dn_min_t, dn_max_t)
            means_base.data[:, :2] = base_anchor[:, :2] + ds_b[:, None] * base_tang_t + dn_b[:, None] * base_norm_t
            means_base.data[:, 2].clamp_(0.15, cfg["z_max"])
            scales_base.data.clamp_(math.log(0.22), math.log(0.68))

            # Detail component: tight ±0.35m XYZ tether + corridor fence + near-isotropic [0.10, 0.36] (ratio <= 1.8)
            md = means_det.data
            md.copy_(base_det + (md - base_det).clamp(-0.35, 0.35))
            uv_p = (md[:, :2] - mu_t[None, :]) @ R_pca_t.transpose(0, 1)
            gx = (2.0 * (uv_p[:, 0] - u_min) / (u_max - u_min) - 1.0).view(1, 1, -1, 1)
            gy = (2.0 * (uv_p[:, 1] - v_min) / (v_max - v_min) - 1.0).view(1, 1, -1, 1)
            f_val = F.grid_sample(corridor_fence_t, torch.cat([gx, gy], dim=-1), mode="nearest", padding_mode="zeros", align_corners=True)[0, :, 0, :].T
            pen = f_val[:, 0]
            hit = (pen > 0.0) & (~det_is_static_t)
            if torch.any(hit):
                md[hit, :2] += pen[hit, None] * f_val[hit, 1:3]
            md[:, 2].clamp_(0.08, 13.0)

            sd = scales_det.data
            sd.clamp_(math.log(0.10), math.log(0.36))
            max_sd = sd.max(dim=1, keepdim=True).values
            sd.copy_(torch.maximum(sd, max_sd - math.log(1.8)))

    for step in range(gs_steps):
        cam_choice = rng.choice(TRAIN_CAMS, p=[0.52, 0.20, 0.28])
        pool = train_by_cam[cam_choice]
        d_item = pool[int(rng.integers(0, len(pool)))]

        opas_b = torch.sigmoid(opas_base_logits)
        if args.gs_cleanup:
            opas_b = opas_b * base_enabled
        cols_b = torch.sigmoid(cols_base_logits)
        opas_d = torch.sigmoid(opas_det_logits)
        cols_d = torch.sigmoid(cols_det_logits)

        means_all = torch.cat([means_base, means_det], dim=0)
        quats_all = F.normalize(torch.cat([quats_base, quats_det], dim=0), dim=-1)
        scales_all = torch.exp(torch.cat([scales_base, scales_det], dim=0))
        opas_all = torch.cat([opas_b, opas_d], dim=0)
        cols_all = torch.cat([cols_b, cols_d], dim=0)

        renders, alphas, _ = gsplat.rasterization(
            means=means_all,
            quats=quats_all,
            scales=scales_all,
            opacities=opas_all,
            colors=cols_all,
            viewmats=d_item["viewmat_t"].unsqueeze(0),
            Ks=d_item["K_t"].unsqueeze(0),
            width=W_IMG,
            height=H_IMG,
            render_mode="RGB+ED",
            near_plane=0.5,
            far_plane=300.0,
            backgrounds=None,
            packed=False,
        )

        rgb_side = renders[0, :, :, :3]
        ed_side = renders[0, :, :, 3]
        a_side = alphas[0].clamp(0.0, 1.0)
        bev_bg = d_item["bev_bg_u8"].float() / 255.0
        gt = d_item["img_matched_u8"].float() / 255.0
        pred = (bev_bg * (1.0 - a_side) + rgb_side).clamp(0.0, 1.0)
        mask_b = d_item["train_mask_t"]

        w_pix = torch.where(mask_b, torch.where(d_item["road_clear_t"], 0.5, 1.6), 0.0)
        w_sum_px = w_pix.sum().clamp_min(1.0) * 3.0
        diff_pix = pred - gt
        loss_l1 = (diff_pix.abs() * w_pix.unsqueeze(-1)).sum() / w_sum_px
        loss_l2 = ((diff_pix ** 2) * w_pix.unsqueeze(-1)).sum() / w_sum_px
        loss_phot = 0.30 * loss_l1 + 0.70 * loss_l2

        gt_eff = torch.where(mask_b.unsqueeze(-1), gt, pred.detach())
        pred_ds = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 2)
        gt_ds = F.avg_pool2d(gt_eff.permute(2, 0, 1).unsqueeze(0), 2)
        ssim_valid = F.avg_pool2d(mask_b[None,None].float(), 2)>=.999 if args.gs_cleanup else None
        l_ssim = ssim_loss(pred_ds, gt_ds, valid=ssim_valid)

        z_met = d_item["depth_metric_t"].float()
        d_valid = (a_side[:, :, 0] > 0.30) & mask_b & (~d_item["road_clear_t"]) & (z_met < 55.0)
        w_d = 0.12 - 0.10 * (step / float(gs_steps))
        if torch.any(d_valid):
            loss_depth = w_d * (1.0 / ed_side.clamp_min(0.8) - 1.0 / z_met.clamp_min(0.8)).abs()[d_valid].mean()
        else:
            loss_depth = 0.0

        loss_sky = 0.022 * (a_side[:, :, 0] * d_item["sky_conn_t"].float()).mean()
        loss_clear = 0.012 * (a_side[:, :, 0] * d_item["road_clear_t"].float()).mean()

        cols_g = cols_b.view(2, S_n, D_n, Z_n, 3)
        opas_g = opas_b.view(2, S_n, D_n, Z_n)
        tv_col = (cols_g[:, 1:, :, :, :] - cols_g[:, :-1, :, :, :]).abs().mean() + \
                 (cols_g[:, :, :, 1:, :] - cols_g[:, :, :, :-1, :]).abs().mean()
        tv_opa = (opas_g[:, 1:, :, :] - opas_g[:, :-1, :, :]).abs().mean()
        loss_reg = 0.0035 * tv_col + 0.0025 * tv_opa + 2e-5 * opas_b.mean() + 2.5e-4 * opas_d.mean()

        loss = loss_phot + 0.10 * l_ssim + loss_depth + loss_sky + loss_clear + loss_reg
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sch.step()
        clamp_dual_layers()

        cur_step = step + 1
        prog_interval = min(50, max(1, gs_steps // 20))
        if cur_step % prog_interval == 0 or cur_step == gs_steps:
            pct = 55 + int(round(30.0 * (cur_step / max(gs_steps, 1))))
            print(f"V13_PROGRESS {pct} v13 3DGS 학습 ({cur_step}/{gs_steps})", flush=True)

        if cur_step % 1000 == 0 or step == gs_steps - 1:
            print(
                f"Step {cur_step:4d}/{gs_steps} | loss={loss.item():.4f} l1={loss_l1.item():.4f} l2={loss_l2.item():.5f} | {time.perf_counter() - t_opt0:.1f}s",
                flush=True,
            )

    train_elapsed = time.perf_counter() - t_opt0

    # Held-out validation at native 1280x960
    psnr_raw_cam = {c: [] for c in TRAIN_CAMS}
    psnr_match_cam = {c: [] for c in TRAIN_CAMS}
    road_psnr_raw_cam = {c: [] for c in TRAIN_CAMS}
    road_psnr_match_cam = {c: [] for c in TRAIN_CAMS}
    eval_tiles = []

    with torch.no_grad():
        means_all = torch.cat([means_base, means_det], dim=0)
        quats_all = F.normalize(torch.cat([quats_base, quats_det], dim=0), dim=-1)
        scales_all = torch.exp(torch.cat([scales_base, scales_det], dim=0))
        base_opacity = torch.sigmoid(opas_base_logits)
        if args.gs_cleanup:
            base_opacity = base_opacity * base_enabled
        opas_all = torch.cat([base_opacity, torch.sigmoid(opas_det_logits)], dim=0)
        cols_all = torch.cat([torch.sigmoid(cols_base_logits), torch.sigmoid(cols_det_logits)], dim=0)

        bev_core = bev_rgb_clean[s_i_min:s_i_max + 1][in_core[s_i_min:s_i_max + 1]]
        p99_road_chroma = float(np.quantile(bev_core.max(axis=1) - bev_core.min(axis=1), 0.99))

        for d_item in val_set:
            c = d_item["camera_id"]
            renders, alphas, _ = gsplat.rasterization(
                means=means_all, quats=quats_all, scales=scales_all, opacities=opas_all, colors=cols_all,
                viewmats=d_item["viewmat_t"].unsqueeze(0), Ks=d_item["K_t"].unsqueeze(0),
                width=W_IMG, height=H_IMG, near_plane=0.5, far_plane=300.0,
                backgrounds=None, packed=False,
            )
            bev_bg = d_item["bev_bg_u8"].float() / 255.0
            pred = (bev_bg * (1.0 - alphas[0].clamp(0.0, 1.0)) + renders[0]).clamp(0.0, 1.0)
            gt_raw = d_item["img_raw_u8"].float() / 255.0
            gt_match = d_item["img_matched_u8"].float() / 255.0

            m3 = d_item["eval_mask_t"].unsqueeze(-1).expand_as(pred)
            mse_raw = float((((pred - gt_raw) ** 2)[m3]).mean().item())
            mse_match = float((((pred - gt_match) ** 2)[m3]).mean().item())
            psnr_raw = -10.0 * math.log10(max(mse_raw, 1e-8))
            psnr_match = -10.0 * math.log10(max(mse_match, 1e-8))
            psnr_raw_cam[c].append(psnr_raw)
            psnr_match_cam[c].append(psnr_match)

            rm_t = d_item["road_mask_t"]
            if int(rm_t.sum().item()) > 200:
                rm3 = rm_t.unsqueeze(-1).expand_as(pred)
                rmse_raw = float((((pred - gt_raw) ** 2)[rm3]).mean().item())
                rmse_match = float((((pred - gt_match) ** 2)[rm3]).mean().item())
                rpsnr_raw = -10.0 * math.log10(max(rmse_raw, 1e-8))
                rpsnr_match = -10.0 * math.log10(max(rmse_match, 1e-8))
                road_psnr_raw_cam[c].append(rpsnr_raw)
                road_psnr_match_cam[c].append(rpsnr_match)
            else:
                rpsnr_raw, rpsnr_match = psnr_raw, psnr_match

            eval_tiles.append((
                c, d_item["time_s"], psnr_match, rpsnr_match, psnr_raw, rpsnr_raw,
                d_item["img_raw_u8"].cpu().numpy(),
                (pred.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8),
            ))

    all_p_raw = [p for vs in psnr_raw_cam.values() for p in vs]
    all_p_match = [p for vs in psnr_match_cam.values() for p in vs]
    all_rp_raw = [p for vs in road_psnr_raw_cam.values() for p in vs]
    all_rp_match = [p for vs in road_psnr_match_cam.values() for p in vs]

    print(
        f"Val matched PSNR={np.mean(all_p_match):.2f}dB (road={np.mean(all_rp_match):.2f}dB) | "
        f"raw PSNR={np.mean(all_p_raw):.2f}dB (road={np.mean(all_rp_raw):.2f}dB, p99_chroma={p99_road_chroma:.3f})",
        flush=True,
    )

    chosen_eval = []
    for c in TRAIN_CAMS:
        sub = [e for e in eval_tiles if e[0] == c]
        if sub:
            chosen_eval.append(sub[0])
            if len(sub) > 1:
                chosen_eval.append(sub[-1])

    tile_w, tile_h = 640, 480
    font_e = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    eval_sheet = Image.new("RGB", (tile_w * 2, tile_h * len(chosen_eval)), (16, 20, 24))
    draw_e = ImageDraw.Draw(eval_sheet)
    for row_i, (cam, ts, pm, rpm, pr, rpr, gt_u8, pr_u8) in enumerate(chosen_eval):
        y0 = row_i * tile_h
        eval_sheet.paste(Image.fromarray(gt_u8).resize((tile_w, tile_h), Image.BILINEAR), (0, y0))
        eval_sheet.paste(Image.fromarray(pr_u8).resize((tile_w, tile_h), Image.BILINEAR), (tile_w, y0))
        draw_e.rectangle((0, y0, 390, y0 + 26), fill=(15, 20, 24))
        draw_e.text((8, y0 + 4), f"GT {cam} t={ts:.2f}s (sky/car masked)", font=font_e, fill=(235, 240, 245))
        draw_e.rectangle((tile_w, y0, tile_w + 575, y0 + 26), fill=(15, 20, 24))
        draw_e.text((tile_w + 8, y0 + 4), f"v13 {args.scene} | match={pm:.2f}dB (road={rpm:.2f}) | raw={pr:.2f}dB (road={rpr:.2f})", font=font_e, fill=(140, 235, 175))
    eval_sheet.save(str(out_dir / "gs-eval-views.jpg"), quality=90)

    # Keep the three held-out buffers needed to check the actual chase splats.
    trim_eval_keys = {"img_matched_u8", "road_mask_t", "bev_bg_u8"}
    for d_item in dataset:
        for k in ("img_matched_u8", "img_raw_u8", "eval_mask_t", "train_mask_t", "road_clear_t", "road_mask_t", "sky_conn_t", "depth_metric_t", "bev_bg_u8"):
            if not ((args.gs_cleanup or ground_layer is not None) and d_item["is_val"] and k in trim_eval_keys):
                d_item.pop(k, None)
    torch.cuda.empty_cache()

    chase_states = [s for s in states if cfg["render_start_s"] - 1e-6 <= float(s["time_s"]) < cfg["render_end_s"] - 1e-6]
    assert len(chase_states) >= 10, f"Expected >= 10 chase states, got {len(chase_states)}"
    # Fade only the chase render, in world coordinates so it tracks the road.
    with torch.no_grad():
        s_gs, d_gs, _ = map_xy_to_sd_torch(
            means_all[:, :2], spine_xy_t, spine_seg_t, spine_len2_t, spine_s_t, spine_norm_t,
        )
        s_gs_np = s_gs.cpu().numpy()
        right = torch.from_numpy(np.interp(s_gs_np, spine_s_grid, spine_right)).to(d_gs)
        left = torch.from_numpy(np.interp(s_gs_np, spine_s_grid, spine_left)).to(d_gs)
        outside = torch.maximum(right - d_gs, d_gs - left)
        fade_start = torch.full_like(outside, 5.0)
        in_static_fade = None
        if static_boxes_local:
            in_static_fade = points_in_static_boxes_torch(means_all, static_boxes_local, pad_xy=0.60, pad_z=0.45)
            near_static_fade = points_in_static_boxes_torch(means_all, static_boxes_local, pad_xy=2.50, pad_z=1.50)
            fade_start = torch.where(near_static_fade, torch.full_like(fade_start, 7.5), fade_start)
        fade = ((outside - fade_start) / 7.0).clamp(0.0, 1.0)
        if in_static_fade is not None:
            fade = torch.where(in_static_fade, torch.zeros_like(fade), fade)
        chase_opacity = opas_all * (1.0 - fade.square() * (3.0 - 2.0 * fade))
    checkpoint = {
        "means": means_all.detach().cpu(), "quats": quats_all.detach().cpu(),
        "scales": scales_all.detach().cpu(), "colors": cols_all.detach().cpu(),
        "opacity": chase_opacity.cpu(), "detail_weight": detail_weight.cpu(),
        "base_count": N_base, "bev": rect_chase_t.detach().cpu(),
        "mu": mu_t.cpu(), "pca": R_pca_t.cpu(), "bounds": (u_min, u_max, v_min, v_max),
        "origin": origin_W.tolist(), "states": chase_states, "scene": args.scene,
        "style": fixed["style"] if fixed is not None else proto_cfg["render_style"],
        "base_view_count": torch.from_numpy(view_cnt.copy()),
        "temporal_agreement": torch.from_numpy(np.concatenate((
            1. / (1. + np.square(std_rgb / .13)),
            detail_temporal_agreement,
        )).astype(np.float32)),
    }
    pruning = None
    if fine_cpu is not None:
        checkpoint["fine_luma"] = fine_cpu
    if args.gs_cleanup:
        print("V13_PROGRESS 86 --gs-cleanup 측면 정리 시작", flush=True)
        keep = torch.cat([base_enabled.cpu(), torch.ones(N_det, dtype=torch.bool)])
        checkpoint = compact(checkpoint, keep)
        torch.save(checkpoint, out_dir/"chase-untrimmed.pt")
        geometry=dict(s=spine_s_t.cpu(),xy=spine_xy_t.cpu(),norm=spine_norm_t.cpu(),
                      left=torch.from_numpy(spine_left),right=torch.from_numpy(spine_right),
                      static_boxes=static_boxes_local, side_pad=cfg["side_pad"])
        options = dict(opposing_lane_prior=args.opposing_lane_prior,
                       residual_views=separate_view_times(train_all, .45))
        candidate, pruning, legacy = trim(checkpoint, geometry, **options)
        reference_psnr = chase_road_psnr(legacy, val_set, device)
        candidate_psnr = chase_road_psnr(candidate, val_set, device)
        attempts = [dict(protection_scale=1., psnr_db=candidate_psnr)]

        if not within_road_psnr_budget(reference_psnr, candidate_psnr):
            cautious, cautious_metrics, _ = trim(checkpoint, geometry, protection_scale=1.55, **options)
            cautious_psnr = chase_road_psnr(cautious, val_set, device)
            attempts.append(dict(protection_scale=1.55, psnr_db=cautious_psnr))
            if cautious_psnr is not None and (candidate_psnr is None or cautious_psnr > candidate_psnr):
                candidate, pruning, candidate_psnr = cautious, cautious_metrics, cautious_psnr
            del cautious, _
        accepted = within_road_psnr_budget(reference_psnr, candidate_psnr)
        checkpoint = candidate if accepted else legacy
        pruning["rendered_mode"] = "adaptive" if accepted else "fixed_quota_quality_fallback"
        pruning["road_psnr_matched_db"] = dict(
            fixed_quota=reference_psnr, adaptive=candidate_psnr,
            rendered=candidate_psnr if accepted else reference_psnr,
        )
        pruning["road_psnr_attempts"] = attempts
        del legacy, candidate
        torch.cuda.empty_cache()
        print("V13_PROGRESS 90 측면 정리 완료", flush=True)
    if ground_layer is not None:
        baseline_psnr, roadside_psnr, use_ground = evaluate_ground(
            checkpoint, val_set, device, ground_layer, rect_chase_t, mu_t, R_pca_t,
            (u_min, u_max, v_min, v_max),
        )
        ground_metrics.update(heldout_road_psnr_before_db=baseline_psnr,
                              heldout_road_psnr_after_db=roadside_psnr, rendered=use_ground)
        if not use_ground:
            ground_layer.zero_()
        checkpoint["ground_support"] = (
            rect_road_t[:, 3:4] + ground_layer[:, 3:4]).clamp(0, 1).cpu()
        # Compact metric support sampled in world coordinates during composition.
        support = checkpoint["ground_support"][0,0,::2,::2].float().numpy()
        np.savez(out_dir/"road-support.npz",support=np.rint(support*255).astype(np.uint8),
                 center=mu_pca,rotation=R_pca,origin=origin_W,
                 bounds=[u_min,u_min+2*DS*(support.shape[1]-1),v_min,v_min+2*DS*(support.shape[0]-1)])
        del ground_layer
    if args.gs_cleanup or ground_metrics is not None:
        for item in val_set:
            for key in trim_eval_keys:
                item.pop(key, None)
    if fixed is not None:
        assert torch.equal(checkpoint["bev"],fixed["bev"])
    torch.save(checkpoint, out_dir / "chase.pt")
    metrics = {
        "scene": cfg["desc"],
        "texture": texture_stats,
        "fixed_bev": args.fixed_bev is not None,
        "vehicle_classification": strip_heavy_fields(veh_class),
        "gs_training_mask": excluded,
        "gs_seed_mask": seed_mask_stats,
        "parked_background_seed_support": static_seed_support,
        "parked_glb_duplicate_background_ids": sorted(fallback_ids & static_seed_support.keys()),
        "gs_pruning": pruning,
        "gpu": torch.cuda.get_device_name(0),
        "gsplat_version": gsplat.__version__,
        "torch_version": torch.__version__,
        "train_frames": len(train_all),
        "val_frames": len(val_set),
        "steps": gs_steps,
        "gs_steps": gs_steps,
        "bev_resolution_m_per_px": round(float(DS), 4),
        "bev_grid_shape": [n_s, n_d],
        "bev_rect_shape": [N_u, N_v],
        "bev_holes_long_filled": n_long_filled,
        "bev_holes_telea": n_telea,
        "mean_abs_dpitch_deg": round(mean_dp, 3),
        "max_abs_dpitch_deg": round(max_dp, 3),
        "depth_anything_road_rel_err_pct": round(med_depth_err_pct, 2),
        "base_gaussians": int(N_base),
        "added_core_m2": round(float(extension.sum() * DS * DD), 2),
        "road_coverage": coverage_metrics,
        "added_observed_m2": round(float((extension & observed).sum() * DS * DD), 2),
        "opposing_lane_prior": args.opposing_lane_prior,
        "near_weighted_bev": bool(near_weighted_bev),
        "mean_detail_confidence": float(reliability.mean()),
        "detail_gaussians": int(N_det),
        "total_gaussians": int(N_total),
        "train_seconds": round(train_elapsed, 2),
        "chase_frames": len(chase_states),
        "p99_road_chroma": round(p99_road_chroma, 4),
        "val_static_psnr_raw_db": round(float(np.mean(all_p_raw)), 3),
        "val_road_psnr_raw_db": round(float(np.mean(all_rp_raw)), 3),
        "val_static_psnr_matched_db": round(float(np.mean(all_p_match)), 3),
        "val_road_psnr_matched_db": round(float(np.mean(all_rp_match)), 3),
        "val_static_psnr_by_camera_matched_db": {c: round(float(np.mean(vs)), 3) for c, vs in psnr_match_cam.items() if vs},
        "val_road_psnr_by_camera_matched_db": {c: round(float(np.mean(vs)), 3) for c, vs in road_psnr_match_cam.items() if vs},
        "val_road_psnr_by_camera_raw_db": {c: round(float(np.mean(vs)), 3) for c, vs in road_psnr_raw_cam.items() if vs},
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "vram_reserved_peak_mb": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
    }
    if ground_metrics is not None:
        metrics["roadside_ground"] = ground_metrics
    render_chase(checkpoint, out_dir, detail_levels, metrics)


@torch.no_grad()
def chase_road_psnr(checkpoint, validation, device, *, terrain=None):
    """Evaluate the actual pruned splats against the fixed held-out road masks."""
    tensors = {k: checkpoint[k].to(device) for k in ("means", "quats", "scales", "colors", "opacity")}
    result = []
    for item in validation:
        mask = item["road_mask_t"]
        if int(mask.sum()) <= 200:
            continue
        rgb, alpha, _ = gsplat.rasterization(
            means=tensors["means"], quats=tensors["quats"], scales=tensors["scales"],
            colors=tensors["colors"], opacities=tensors["opacity"],
            viewmats=item["viewmat_t"].unsqueeze(0), Ks=item["K_t"].unsqueeze(0),
            width=W_IMG, height=H_IMG, near_plane=.5, far_plane=300.,
            backgrounds=None, packed=False,
        )
        base = item["bev_bg_u8"].float() / 255.
        if terrain is not None:
            layer, center, axes, bounds = terrain
            eye = torch.as_tensor(item["C_W"], dtype=torch.float32, device=device)
            view = torch.as_tensor(item["R_w2c_np"], device=device)
            added, amount = sample_bev_rectilinear(layer, eye, view, item["K_t"], W_IMG, H_IMG,
                                                  center, axes, *bounds, eye.new_zeros(3))
            base = added + base*(1-amount[..., None])
        pred = (base * (1. - alpha[0].clamp(0., 1.)) + rgb[0]).clamp(0., 1.)
        target = item["img_matched_u8"][mask].float() / 255.
        mse = float(((pred[mask] - target) ** 2).mean())
        result.append(-10. * math.log10(max(mse, 1e-8)))
    return round(float(np.mean(result)), 3) if result else None


@torch.no_grad()
def evaluate_ground(checkpoint, val_set, device, layer, baseline, center, axes, bounds):
    terrain = (layer, center, axes, bounds)
    before = chase_road_psnr(checkpoint, val_set, device)
    after = chase_road_psnr(checkpoint, val_set, device, terrain=terrain)
    from .v13_side_cleanup import within_road_psnr_budget

    if not within_road_psnr_budget(before, after):
        return before, after, False
    old_a = baseline[:, 3:4]
    new_a = layer[:, 3:4]
    combined_a = new_a + old_a*(1-new_a)
    rgb = (layer[:, :3]*new_a + baseline[:, :3]*old_a*(1-new_a)) / combined_a.clamp_min(1e-4)
    checkpoint["bev"] = torch.cat((rgb, combined_a), dim=1).to(torch.float16).cpu()
    return before, after, True


def write_chase_depth(path, rgba, alpha, moments, support, ground_depth):
    expected = moments[0] / alpha.clamp_min(1e-6)
    spread = (moments[1] / alpha.clamp_min(1e-6) - expected.square()).clamp_min(0.).sqrt()
    # Discard ambiguous expected depths instead of treating transparent layers
    # as opaque surfaces. Both color and uncertainty remain in camera space.
    rgba = torch.cat((rgba, alpha[..., None]), dim=-1)
    np.savez_compressed(
        path, rgba=(rgba.clamp(0, 1)*255).round().to(torch.uint8).cpu().numpy(),
        depth=expected.cpu().numpy().astype(np.float16), sigma=spread.cpu().numpy().astype(np.float16),
        support=(support.clamp(0, 1)*255).round().to(torch.uint8).cpu().numpy(),
        ground_depth=ground_depth.cpu().numpy().astype(np.float16),
    )



def render_chase(checkpoint, out_dir, detail_levels, metrics):
    device = torch.device("cuda")
    proto_cfg = {"render_style": checkpoint["style"]}
    chase_states = checkpoint["states"]
    origin_W = np.asarray(checkpoint["origin"])
    N_base = checkpoint["base_count"]
    u_min, u_max, v_min, v_max = checkpoint["bounds"]
    means_all = checkpoint["means"].to(device)
    quats_all = checkpoint["quats"].to(device)
    scales_all = checkpoint["scales"].to(device)
    cols_all = checkpoint["colors"].to(device)
    chase_opacity = checkpoint["opacity"].to(device)
    detail_weight = checkpoint["detail_weight"].to(device)
    fine = checkpoint.get("fine_luma")
    if fine is not None:
        fine = fine.to(device=device,dtype=torch.float32)
    rect_chase_t = checkpoint["bev"].to(device)
    unified_depth = "ground_support" in checkpoint
    if unified_depth:
        rect_chase_t = torch.cat((rect_chase_t, checkpoint["ground_support"].to(device)), dim=1)
    mu_t = checkpoint["mu"].to(device)
    R_pca_t = checkpoint["pca"].to(device)
    scene = checkpoint["scene"]
    # Chase-camera Ultra-HD rendering (3x3 SSAA 0.04 m/px BEV + 2x2 SSAA Dual-Layer SH0 3DGS)
    eye_local = np.array(proto_cfg["render_style"]["camera_eye"], dtype=np.float64)
    target_local = np.array(proto_cfg["render_style"]["camera_target"], dtype=np.float64)
    zoom = float(proto_cfg["render_style"]["camera_zoom"])
    f_vec = target_local - eye_local
    f_vec /= np.linalg.norm(f_vec)
    s_vec = np.cross(f_vec, np.array([0.0, 0.0, 1.0]))
    s_vec /= np.linalg.norm(s_vec)
    u_vec = np.cross(s_vec, f_vec)
    R_cv_local = np.vstack([s_vec, -u_vec, f_vec])

    q_proj = zoom / math.tan(math.radians(52.0) / 2.0)
    focal = q_proj * (H_RENDER / 2.0)
    K_chase_ss2 = torch.tensor(
        [[focal * 2.0, 0.0, W_RENDER], [0.0, focal * 2.0, H_RENDER], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    K_chase_ss3 = torch.tensor(
        [[focal * 3.0, 0.0, W_RENDER * 1.5], [0.0, focal * 3.0, H_RENDER * 1.5], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    bg_arr = np.asarray(proto_cfg["render_style"]["background_rgb"], dtype=np.float32) * (0.55 + 0.45 / math.sqrt(0.16 + 0.36 + 1.0))
    bg_chase_t = torch.from_numpy(bg_arr).to(device)

    renders = []
    for detail_opacity in detail_levels:
        level_name = str(detail_opacity + 0.0).removesuffix(".0")
        render_dir = out_dir if len(detail_levels) == 1 else out_dir / f"detail-{level_name}"
        render_dir.mkdir(parents=True, exist_ok=True)
        bg_mp4 = render_dir / "bg-only-10s.mp4"
        depth_dir = render_dir / "chase-depth"
        if unified_depth:
            depth_dir.mkdir(exist_ok=True)
        render_opacity = torch.cat((chase_opacity[:N_base], chase_opacity[N_base:] * detail_weight * detail_opacity))
        t_ren0 = time.perf_counter()

        with torch.no_grad(), av.open(str(bg_mp4), "w", options={"movflags": "+faststart"}) as out_cont:
            stream = out_cont.add_stream("libx264", rate=20)
            stream.width = W_RENDER
            stream.height = H_RENDER
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "16", "preset": "veryfast"}

            for j, st in enumerate(chase_states):
                cv_info = st.get("camera_view", {})
                vp = np.asarray(cv_info.get("position_W", st["ego_position_W"]), dtype=np.float64) - origin_W
                vy = float(cv_info.get("yaw_rad", st["ego_yaw_rad"]))
                R_w2c = R_cv_local @ rz_np(-vy)
                C_W = vp + rz_np(vy) @ eye_local
                t_w2c = -R_w2c @ C_W
                vm = np.eye(4, dtype=np.float32)
                vm[:3, :3], vm[:3, 3] = R_w2c, t_w2c

                C_W_t = torch.from_numpy(C_W.astype(np.float32)).to(device)
                R_w2c_t = torch.from_numpy(R_w2c.astype(np.float32)).to(device)
                vm_t = torch.from_numpy(vm).to(device)

                # 3x3 SSAA Ultra-HD 0.04 m/px BEV road
                samples = sample_bev_rectilinear(
                    rect_chase_t, C_W_t, R_w2c_t, K_chase_ss3, W_RENDER * 3, H_RENDER * 3,
                    mu_t, R_pca_t, u_min, u_max, v_min, v_max, bg_chase_t,
                    geometry=unified_depth, fine=fine,
                )
                bev_ss3 = samples[0]
                bev_720 = F.avg_pool2d(bev_ss3.permute(2, 0, 1).unsqueeze(0), 3)[0].permute(1, 2, 0)

                # 2x2 SSAA Dual-Layer SH0 3DGS roadside
                colors = cols_all
                if unified_depth:
                    z = means_all @ R_w2c_t[2] + vm_t[2, 3]
                    colors = torch.cat((cols_all, z.square()[:, None]), dim=1)
                renders_ss2, alphas_ss2, _ = gsplat.rasterization(
                    means=means_all, quats=quats_all, scales=scales_all, opacities=render_opacity, colors=colors,
                    viewmats=vm_t.unsqueeze(0), Ks=K_chase_ss2.unsqueeze(0),
                    width=W_RENDER * 2, height=H_RENDER * 2,
                    near_plane=0.5, far_plane=320.0, backgrounds=None, packed=False,
                    render_mode="RGB+D" if unified_depth else "RGB",
                )
                pooled = F.avg_pool2d(renders_ss2[0].permute(2, 0, 1).unsqueeze(0), 2)[0]
                rgb_720 = pooled[:3].permute(1, 2, 0)
                a_720 = F.avg_pool2d(alphas_ss2[0].clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0), 2)[0].permute(1, 2, 0)

                if unified_depth:
                    support = F.avg_pool2d(samples[1][None, None], 3)[0, 0]
                    ground_depth = samples[2][1::3, 1::3]
                    write_chase_depth(depth_dir / f"{j}.npz", rgb_720, a_720[..., 0],
                                      pooled[[4, 3]], support, ground_depth)
                comp = (bev_720 * (1.0 - a_720) + rgb_720).clamp(0.0, 1.0)
                rgb_u8 = (comp.cpu().numpy() * 255.0).round().astype(np.uint8)
                vf = av.VideoFrame.from_ndarray(rgb_u8, format="rgb24")
                vf.pts = j
                vf.time_base = Fraction(1, 20)
                for pkt in stream.encode(vf):
                    out_cont.mux(pkt)

            for pkt in stream.encode():
                out_cont.mux(pkt)

        ren_elapsed = time.perf_counter() - t_ren0
        renders.append((render_dir, detail_opacity, ren_elapsed))
    for render_dir, detail_opacity, ren_elapsed in renders:
        run_metrics = {
            **metrics,
            "chase_detail_opacity": detail_opacity,
            "chase_render_seconds": round(ren_elapsed, 2),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated()/1024**2, 1),
            "vram_reserved_peak_mb": round(torch.cuda.max_memory_reserved()/1024**2, 1),
        }
        (render_dir / "metrics.json").write_text(
            json.dumps(run_metrics, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        print(f"Rendered {scene} detail={detail_opacity:g} in {ren_elapsed:.2f}s -> {render_dir}", flush=True)


if __name__ == "__main__":
    main()
