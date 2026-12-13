"""Composite GLB vehicles + shadows + v13_vehicle_edges for arbitrary trim intervals."""
from fractions import Fraction
from collections import defaultdict
import json
from pathlib import Path
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .v13_trajectory import stabilize_vehicles
from .v13_parked_pose import apply_confirmed_stops
from ..prototype_front import model_vertices, rotation
from ..surrounding import SurroundRenderer
from .v13_composite import decode_selected, draw_dual_shadows


def _build_assets(assets_root: Path) -> dict[str, str]:
    assets = {"ego": str(assets_root / "tesla_ego_model3.glb")}
    for p in sorted(assets_root.glob("tesla_fsd_*.glb")):
        if p.name.endswith("_ghost.glb"):
            continue
        assets[p.stem.removeprefix("tesla_fsd_")] = str(p)
    if "small_truck" in assets and "truck" not in assets:
        assets["truck"] = assets["small_truck"]
    return assets


def _draw_vehicles_rgba(renderer, rgba_fbo, actors, ego_position, ego_yaw, view_position, view_yaw, lamps) -> np.ndarray:
    rgba_fbo.use()
    renderer.ctx.enable(renderer.gl.DEPTH_TEST)
    rgba_fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

    ego_angle = ego_yaw - view_yaw
    ego_relative = (
        rotation(-view_yaw) @ (np.asarray(ego_position) - view_position)
        + rotation(ego_angle) @ np.array([-1.2, 0.0, 0.0])
    )
    renderer.draw(renderer.models[0], ego_relative, ego_angle)
    state = lamps or {}
    for group, (off, on) in renderer.ego_lamps.items():
        lit = state.get(group + "_lit") is True if group in ("left", "right") else state.get(group) is True
        renderer.draw(on if lit else off, ego_relative, ego_angle, emissive=lit)

    for actor in actors:
        relative = rotation(-view_yaw) @ (np.asarray(actor["position_W"]) - view_position)
        model_key = actor["model"] if actor["model"] in renderer.asset_mesh else "sedan"
        renderer.draw(renderer.asset_mesh[model_key], relative, actor["yaw_rad"] - view_yaw, actor["ghost"])
        if model_key in renderer.actor_rear_mesh:
            dark, red = renderer.actor_rear_mesh[model_key]
            observed = (not actor["ghost"]) and (actor.get("rear_appearance", {}).get("rear_red_visible") is True)
            renderer.draw(red if observed else dark, relative, actor["yaw_rad"] - view_yaw, actor["ghost"])

    raw = rgba_fbo.read(components=4, alignment=1)
    return np.frombuffer(raw, np.uint8).reshape(720, 1280, 4)[::-1].copy()


def _load_font(size: int):
    for p in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/malgun.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def bev_hud_text(bev_resolution_m_per_px: float) -> str:
    return (f"{bev_resolution_m_per_px:g} m/px BEV (3x3 SS) + TV Base + "
            "Edge-Filtered Depth-Anything-V2 SH0 Detail (1280x960, 2x2 SS)")


def build_road_weight_mask(height: int = 720) -> np.ndarray:
    """Ramp enhancement weight so sky/far horizon stays smooth while lanes/road sharpen cleanly."""
    ys = np.arange(height, dtype=np.float32)
    y0 = 0.18 * height
    y1 = 0.38 * height
    t = np.clip((ys - y0) / max(1.0, y1 - y0), 0.0, 1.0)
    return (0.25 + 0.75 * t).astype(np.float32)[:, None]


def enhance_road_background(
    rgb_u8: np.ndarray,
    *,
    clahe=None,
    vy_weight: np.ndarray | None = None,
    clahe_blend: float = 0.45,
    unsharp_sigma: float = 1.1,
    unsharp_amount: float = 0.40,
) -> np.ndarray:
    """Apply subtle LAB luminance CLAHE + unsharp mask to background frames before vehicle compositing."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    if vy_weight is None:
        vy_weight = build_road_weight_mask(rgb_u8.shape[0])

    l_clahe = clahe.apply(l_ch)
    l_f = l_ch.astype(np.float32)
    eff_blend = clahe_blend * vy_weight
    l_mix = l_f * (1.0 - eff_blend) + l_clahe.astype(np.float32) * eff_blend

    l_blur = cv2.GaussianBlur(l_mix, (0, 0), sigmaX=unsharp_sigma, sigmaY=unsharp_sigma)
    l_enh = np.clip(l_mix + (unsharp_amount * vy_weight) * (l_mix - l_blur), 0.0, 255.0).round().astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def _rendered_actor_metrics(states, parked_ids, edge_error, dimensions):
    from ..collision_constraints import bodies, overlap

    samples = defaultdict(list)
    parked = {aid: dict(overlap_frames=0, max_overlap_m=0., duplicate_glb_count=0, non_ghost_frames=0)
              for aid in parked_ids}
    for frame in states:
        for actor in frame["actors"]:
            aid = actor["id"]
            samples[aid].append((frame["time_s"], actor["position_W"], actor["yaw_rad"]))
            if aid not in parked:
                continue
            stats = parked[aid]
            stats["non_ghost_frames"] += int(not actor.get("ghost"))
            all_bodies = bodies(frame)
            matches = sum(other["id"] == aid for other in all_bodies)
            stats["duplicate_glb_count"] += max(0, matches-1)
            if dimensions is not None and actor["model"] in dimensions:
                penetration = max(
                    (result[0] for other in all_bodies
                     if other["id"] != aid and other["model"] in dimensions
                     and (result := overlap(actor, other, dimensions))),
                    default=0.,
                )
                stats["max_overlap_m"] = max(stats["max_overlap_m"], round(penetration, 4))
                stats["overlap_frames"] += int(penetration > .10)
            if edge_error is not None and (error := edge_error(actor)) is not None:
                stats["road_edge_violation_m"] = max(stats.get("road_edge_violation_m", 0.), round(error, 4))
    result = {}
    for aid, rows in samples.items():
        times, positions, yaws = zip(*rows)
        positions = np.asarray(positions)
        dt = np.diff(times)
        valid = (dt > 0.) & (dt <= .051)
        jumps = np.linalg.norm(np.diff(positions, axis=0), axis=1)[valid]
        turn = np.degrees(np.abs(np.diff(np.unwrap(yaws)))[valid])
        speed = jumps/dt[valid]
        velocity = np.diff(positions, axis=0)/np.maximum(dt[:, None], 1e-6)
        acc = np.linalg.norm(np.diff(velocity, axis=0), axis=1)[valid[1:] & valid[:-1]]
        acc /= ((dt[1:]+dt[:-1])/2)[valid[1:] & valid[:-1]]
        result[aid] = dict(p95_acceleration_mps2=float(np.percentile(acc, 95)) if len(acc) else None,
                           rendered_frames=len(rows), adjacent_pairs=int(valid.sum()),
                           max_jump_m=round(float(max(jumps, default=0.)), 5),
                           max_speed_mps=round(float(max(speed, default=0.)), 5),
                           p95_speed_mps=round(float(np.percentile(speed, 95)), 5) if len(speed) else None,
                           p95_yaw_delta_deg=round(float(np.percentile(turn, 95)), 5) if len(turn) else None)
        if aid in parked:
            yaw_range = float(np.ptp(np.unwrap(yaws)))
            parked[aid].update(rendered_frames=len(rows),
                               world_position_drift_m=round(float(np.linalg.norm(np.ptp(positions, axis=0))), 6),
                               yaw_variation_deg=round(float(np.degrees(yaw_range)), 6),
                               ground_z_m=float(positions[0, 2]))
    for aid, stats in parked.items():
        stats.setdefault("rendered_frames", 0)
        stats.setdefault("world_position_drift_m", None)
        stats.setdefault("yaw_variation_deg", None)
        stats.setdefault("road_edge_violation_m", None)
    return result, parked


def render(cfg, scene, out_dir, camera_config, *, edge_csv, edge_report, fixed_states,
           static_ids=None, fallback_boxes=(), confirmed_stops=None, road_enhance: bool = True):
    t0 = time.perf_counter()
    report = json.loads((cfg["state_dir"] / "report.json").read_text(encoding="utf-8"))
    proto_cfg = json.loads(Path(camera_config).read_text(encoding="utf-8"))
    all_states = [json.loads(l) for l in (cfg["state_dir"] / "render-states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sel_pairs = [
        (g_idx, s) for g_idx, s in enumerate(all_states)
        if cfg["render_start_s"] - 1e-6 <= float(s["time_s"]) < cfg["render_end_s"] - 1e-6
    ]
    assert len(sel_pairs) >= 10, f"Expected >= 10 states, got {len(sel_pairs)}"
    states = [s for _, s in sel_pairs]
    fallback_by_id = {box["id"]: box for box in fallback_boxes}
    fallback_frames = {}
    if static_ids or fallback_by_id:
        static_set = set(static_ids or ()) | fallback_by_id.keys()
        for st in states:
            fallback_frames[st["time_s"]] = {a["id"]: a for a in st["actors"] if a["id"] in fallback_by_id}
            st["actors"] = [a for a in st["actors"] if a["id"] not in static_set]
    global_indices = [g_idx for g_idx, _ in sel_pairs]

    frames = json.loads((cfg["source_dir"] / "frames.json").read_text(encoding="utf-8"))
    sequences = {
        c: sorted([f for f in frames if f["camera_id"] == c], key=lambda f: f["camera_time_s"])
        for c in ("front", "back", "left_repeater", "right_repeater")
    }

    from .export import _assets_root
    assets = _build_assets(_assets_root())
    edge_error = None
    dimensions = None
    if edge_csv:
        from ..junctions import inside
        from .v13_vehicle_edges import ObservedEdges, constrain_to_edges, footprint

        fixed = [json.loads(line) for line in Path(fixed_states).read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(fixed) != len(states):
            raise ValueError(f"Fixed camera-state count ({len(fixed)}) does not match vehicle clip ({len(states)})")
        for state, anchor in zip(states, fixed):
            if abs(state["time_s"] - anchor["time_s"]) > 1e-6 or not np.allclose(
                state["ego_position_W"], anchor["ego_position_W"], rtol=0.0, atol=1e-5
            ):
                raise ValueError("Fixed v13 background and vehicle world frames do not align")
            for name in ("ego_position_W", "ego_yaw_rad", "ego_lamps", "camera_view"):
                state[name] = anchor[name]
        road = json.loads(Path(edge_report).read_text(encoding="utf-8"))["road"]
        dimensions = report.get("vehicle_dimensions_m") or {
            name: np.ptp(model_vertices(path)[:, :3], axis=0).tolist() for name, path in assets.items()
        }
        dimensions = dict(dimensions, ego=np.ptp(model_vertices(assets["ego"])[:, :3], axis=0).tolist())
        states, edge_review = constrain_to_edges(states, road, edge_csv, dimensions)
        (out_dir / "vehicle-edge-review.json").write_text(json.dumps(edge_review, indent=2), encoding="utf-8")

        observed_edges = ObservedEdges(edge_csv, road)

        def edge_error(actor):
            if actor["model"] not in dimensions or inside(road, actor["position_W"]):
                return None
            point = footprint(actor, observed_edges, dimensions)
            if point is None:
                return None
            d, right, left, half, *_ = point
            return max(0., right - d + half, d + half - left)

    trajectory = stabilize_vehicles(states, cfg["state_dir"] / "actors.json", edge_error=edge_error, dimensions=dimensions)
    if confirmed_stops:
        apply_confirmed_stops(states, confirmed_stops)
    if fallback_by_id:
        from .v13_trajectory import bridge_parked_handoffs

        bridge_parked_handoffs(fallback_frames, cfg["state_dir"] / "actors.json", fallback_by_id)
    fallback_counts = dict.fromkeys(fallback_by_id, 0)
    for state in states:
        for aid, actor in fallback_frames.get(state["time_s"], {}).items():
            pose = fallback_by_id[aid]
            state["actors"].append(dict(actor, position_W=pose["position_W"].copy(),
                                        yaw_rad=pose["yaw_rad"], v13_parked_fallback=True))
            fallback_counts[aid] += 1
    if dimensions:
        from .v155_contact import correct_contacts, tire_support, final_motion
        support_file = out_dir/"road-support.npz"
        trajectory["tires_before"] = tire_support(states,dimensions,support_file)
        original_xy = [(a,a["position_W"]) for frame in states for a in frame["actors"]]
        trajectory["contacts"] = correct_contacts(
            states, dimensions, cfg["state_dir"]/"actors.json", confirmed_stops, edge_error)
        after = tire_support(states,dimensions,support_file)
        if after and after["supported"] < trajectory["tires_before"]["supported"]:
            for a,original in original_xy:
                a["position_W"] = original
            trajectory["contacts"]["rejected"] = "lost_ground_support"
            after = trajectory["tires_before"]
        trajectory["tires_after"] = after
        trajectory["pre_contact_motion"] = trajectory["all_rendered"]
        trajectory["all_rendered"] = final_motion(states)
    actor_motion, parked_pose = _rendered_actor_metrics(states, fallback_by_id, edge_error, dimensions)
    for aid, stats in parked_pose.items():
        stats["source_actor_frames"] = sum(aid in frame for frame in fallback_frames.values())
    if edge_csv:
        with (out_dir / "vehicle-placement.jsonl").open("w", encoding="utf-8") as f:
            for state in states:
                f.write(json.dumps(state) + "\n")

    renderer = SurroundRenderer(assets, report["road"], proto_cfg.get("render_style"))
    rgba_fbo = renderer.ctx.simple_framebuffer((1280, 720), components=4)
    shadow_fbo = renderer.ctx.simple_framebuffer((1280, 720), components=4)

    n_st = len(states)
    want_local = {min(n_st - 1, int(round(k * (n_st - 1) / 4.0))) for k in range(5)}
    want_global = {global_indices[j]: j for j in want_local}
    orig_global = decode_selected(cfg["state_dir"] / "surrounding-world.mp4", set(want_global.keys()))

    metrics_p = out_dir / "metrics.json"
    metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
    object_reports = cfg.get("object_reports", {})
    object_dirs = cfg.get("object_directories", {})
    unified_depth = cfg.get("roadside_ground_depth", False)
    depth_stats = defaultdict(int)
    if unified_depth:
        from .v14_depth import composite_depth, load_background

        depth_path = out_dir / "chase-depth"
    if object_reports:
        from .v14_object import composite_objects, load_patch

        for report in object_reports.values():
            report["rendered_frames"] = 0
            report["replacement_frames"] = 0
        metrics["object_reconstructions"] = object_reports
        if cfg.get("object_gs"):
            metrics["object_gs"] = cfg["object_gs"]
    bev_label = bev_hud_text(metrics["bev_resolution_m_per_px"])
    if metrics.get("texture",{}).get("fine",{}).get("active"):
        bev_label = "0.02 m/px near detail | " + bev_label
    font = _load_font(18)
    font_sm = _load_font(14)
    tile_cache = {}
    out_mp4 = out_dir / "gs-composite-10s.mp4"
    v13_samples = {}

    road_clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)) if road_enhance else None
    road_vy_weight = build_road_weight_mask(720) if road_enhance else None

    print("V13_PROGRESS 96 MP4 인코딩 시작", flush=True)
    with av.open(str(out_dir / "bg-only-10s.mp4")) as bg_cont, av.open(
        str(out_mp4), "w", options={"movflags": "+faststart"}
    ) as out_cont:
        bg_iter = iter(bg_cont.decode(video=0))
        stream = out_cont.add_stream("libx264", rate=20)
        stream.width = 1280
        stream.height = 1000
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast"}

        for j, st in enumerate(states):
            t = float(st["time_s"])
            cv_info = st.get("camera_view", {})
            ep = np.asarray(st["ego_position_W"], dtype=np.float64)
            eyaw = float(st["ego_yaw_rad"])
            vp = np.asarray(cv_info.get("position_W", ep), dtype=np.float64)
            vy = float(cv_info.get("yaw_rad", eyaw))

            core_sh, soft_sh = draw_dual_shadows(renderer, shadow_fbo, st["actors"], ep, eyaw, vp, vy)
            try:
                bg_rgb = next(bg_iter).to_ndarray(format="rgb24")
            except StopIteration as exc:
                raise AssertionError(f"bg stream ended early at frame {j}/{n_st}") from exc
            background = None
            if unified_depth:
                packet = depth_path / f"{j}.npz"
                if packet.is_file():
                    background = load_background(packet)
                    supported = (background["support"] >= 96)[..., None]
                    depth_stats["ground_shadow_pixels"] += int(np.count_nonzero((core_sh > .01) & supported))
                    depth_stats["unsupported_shadow_pixels_removed"] += int(np.count_nonzero((core_sh > .01) & ~supported))
                    depth_stats["depth_frames"] += 1
                    core_sh = core_sh * supported
                    soft_sh = soft_sh * supported
            if road_enhance and background is not None:
                from .v15_road import enhance_ground
                enhanced = enhance_road_background(bg_rgb, clahe=road_clahe, vy_weight=road_vy_weight)
                bg_rgb = enhance_ground(bg_rgb, enhanced, background)
            bg_shadowed = bg_rgb.astype(np.float32) * (1.0 - 0.48 * core_sh) * (1.0 - 0.24 * soft_sh)

            actors = st["actors"]
            patches = {}
            for actor in actors:
                aid = actor["id"]
                if (directory := object_dirs.get(aid)) is not None:
                    path = directory / f"object-{j}.npz"
                    if path.is_file() and (patch := load_patch(path)) is not None:
                        patches[aid] = patch
            if patches:
                actors = [actor for actor in actors if actor["id"] not in patches]
            veh_rgba = _draw_vehicles_rgba(renderer, rgba_fbo, actors, ep, eyaw, vp, vy, st.get("ego_lamps"))
            if patches or background is not None:
                raw = rgba_fbo.read(attachment=-1, components=1, dtype="f4", alignment=1)
                depth = np.frombuffer(raw, np.float32).reshape(720, 1280)[::-1]
                if background is not None:
                    comp_rgb, visible, depth_counts = composite_depth(
                        bg_shadowed, veh_rgba[..., :3], depth, patches, background)
                    for counter, value in depth_counts.items():
                        depth_stats[counter] += value
                else:
                    comp_rgb, visible = composite_objects(bg_shadowed, veh_rgba[..., :3], depth, patches)
                for aid, seen in visible.items():
                    object_reports[aid]["replacement_frames"] += 1
                    object_reports[aid]["rendered_frames"] += int(seen)
                    fallback_counts[aid] -= 1
            else:
                alpha = (veh_rgba[:, :, 3:4] > 0).astype(np.float32)
                comp_rgb = (veh_rgba[:, :, :3].astype(np.float32) * alpha + bg_shadowed * (1.0 - alpha)).round().astype(np.uint8)

            canvas = Image.new("RGB", (1280, 1000), (22, 27, 31))
            canvas.paste(Image.fromarray(comp_rgb), (0, 0))

            banner_w, banner_h = 910, 90
            banner_bg = Image.new("RGBA", (banner_w, banner_h), (16, 20, 24, 175))
            canvas.paste(Image.alpha_composite(canvas.crop((0, 0, banner_w, banner_h)).convert("RGBA"), banner_bg).convert("RGB"), (0, 0))
            d = ImageDraw.Draw(canvas)
            d.text((18, 12), f"v13 {scene.upper()} OBSERVED ROAD EDGES | {t:05.2f}s | {len(st['actors'])} vehicles", font=font, fill=renderer.text_color)
            d.text((18, 39), bev_label, font=font, fill=renderer.secondary_text_color)
            d.text((18, 63), f"Camera view: {cv_info.get('mode', 'ego_follow')} | {cfg['render_start_s']:.2f}..{cfg['render_end_s']:.2f}s ({n_st / 20.0:.1f}s)", font=font, fill=(140, 220, 175))

            if len(tile_cache) > 64:
                tile_cache.clear()
            for k, (cam, seq) in enumerate(sequences.items()):
                if not seq:
                    continue
                f = min(seq, key=lambda x: abs(x["camera_time_s"] - t))
                if f["frame_id"] not in tile_cache:
                    tile_cache[f["frame_id"]] = Image.open(cfg["source_dir"] / f["image"]).convert("RGB").resize((320, 240))
                tile = tile_cache[f["frame_id"]].copy()
                td = ImageDraw.Draw(tile)
                td.rectangle((0, 0, 320, 24), fill=(15, 20, 24))
                td.text((4, 2), f"{cam} {f['camera_time_s']:.3f}s", fill="white", font=font_sm)
                canvas.paste(tile, (k * 320, 720))

            d.text((10, 970), f"Experimental v13 Roadside Fade ({scene}) + GLB vehicles.", font=font, fill=(200, 207, 212))

            vf = av.VideoFrame.from_image(canvas)
            vf.pts = j
            vf.time_base = Fraction(1, 20)
            for pkt in stream.encode(vf):
                out_cont.mux(pkt)

            if j in want_local:
                v13_samples[j] = canvas.copy()
            if j % 10 == 0 or j + 1 == n_st:
                pct = 96 + int(round(3.0 * ((j + 1) / max(n_st, 1))))
                print(f"V13_PROGRESS {pct} MP4 인코딩 ({j + 1}/{n_st})", flush=True)

        extra = next(bg_iter, None)
        assert extra is None, "bg-only-10s.mp4 has extra trailing frames beyond states"
        for pkt in stream.encode():
            out_cont.mux(pkt)

    with av.open(str(out_mp4)) as chk:
        decoded = sum(1 for _ in chk.decode(video=0))
    assert decoded == len(states), f"Decoded {decoded} != {len(states)}"

    rows = sorted(want_global.items(), key=lambda kv: kv[1])
    tw, th = 640, 500
    sheet = Image.new("RGB", (tw * 2, th * len(rows)), (18, 20, 24))
    ds = ImageDraw.Draw(sheet)
    for ri, (g_idx, l_idx) in enumerate(rows):
        y0 = ri * th
        sheet.paste(orig_global[g_idx].resize((tw, th)), (0, y0))
        sheet.paste(v13_samples[l_idx].resize((tw, th)), (tw, y0))
        ds.rectangle((0, y0, tw * 2, y0 + 2), fill=(70, 80, 90))
    sheet.save(str(out_dir / "gs-comparison-sheet.jpg"), quality=90)

    metrics["bev_hud_text"] = bev_label
    metrics["trajectory"] = trajectory
    metrics["parked_glb_frames"] = fallback_counts
    if unified_depth:
        metrics["unified_depth"] = dict(depth_stats)
    metrics["rendered_actor_motion"] = actor_motion
    for aid, object_report in object_reports.items():
        pose = parked_pose.get(aid, {})
        object_report["world_position_drift_m"] = pose.get("world_position_drift_m")
        object_report["yaw_variation_deg"] = pose.get("yaw_variation_deg")
        object_report["parked_body_overlap_m"] = pose.get("max_overlap_m")
        object_report["actor_frames"] = actor_motion.get(aid, {}).get("rendered_frames", 0)
        object_report["fallback_frames"] = fallback_counts.get(aid, 0)
    metrics["parked_glb_pose"] = parked_pose
    if dimensions:
        from .v15_position import collisions
        metrics["body_contacts"] = collisions(states, dimensions)
    times = np.array([state["time_s"] for state in states])
    metrics["composite_timeline"] = dict(
        count=len(times), first_s=float(times[0]), last_s=float(times[-1]),
        max_step_error_s=float(np.max(np.abs(np.diff(times) - .05))),
        duplicate_actor_frames=sum(len(state["actors"]) != len({a["id"] for a in state["actors"]})
                                   for state in states),
    )
    metrics["composite_seconds"] = round(time.perf_counter() - t0, 2)
    metrics["composite_decoded_frames"] = decoded
    metrics["road_enhance"] = bool(road_enhance)
    metrics_p.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE v13 {scene} composite: {decoded} frames in {metrics['composite_seconds']}s -> {out_mp4}", flush=True)
