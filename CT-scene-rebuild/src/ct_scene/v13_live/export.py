"""Export a v13 preview from the currently selected analysis run or front video."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

# Studio can supply an existing runtime and its model/cache directories.
SOURCE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CT_SCENE_V13_RUNTIME_ROOT", SOURCE_ROOT.parent))

from .v13_chunking import (
    MAX_CHUNK_S,
    MIN_TAIL_S,
    OVERLAP_S,
    merge_edges_csv,
    plan_chunks,
    stitch_chunk_backgrounds,
)
from .v13_static_vehicles import (
    classify_vehicle_tracks,
    format_classification_log,
    strip_heavy_fields,
)


_V13_PROGRESS_RE = re.compile(r"^V13_PROGRESS\s+(\d+)\s*(.*)$")


def _progress(pct: int, msg: str):
    print(f"V13_PROGRESS {max(0, min(100, int(pct)))} {msg}", flush=True)


class _AnalyzeStdoutRelay:
    """Tee pipeline.analyze stdout and map preprocessing milestones to V13_PROGRESS."""

    _STAGE_PCT = {
        "ingest": 6,
        "detect": 8,
        "tracks": 10,
        "road": 12,
        "scene": 22,
        "metrics": 34,
    }
    _ROAD_RE = re.compile(r"Road masks\s+(\d+)\s*/\s*(\d+)")
    _RENDER_RE = re.compile(r"Surrounding render\s+(\d+)\s*/\s*(\d+)")

    def __init__(self, stream):
        self._stream = stream
        self._buf = ""
        self._last_pct = 5

    def _emit_progress(self, pct: int, msg: str):
        pct = max(self._last_pct, min(35, int(pct)))
        self._last_pct = pct
        self._stream.write(f"V13_PROGRESS {pct} {msg}\n")
        self._stream.flush()

    def _handle_line(self, line: str):
        stripped = line.strip()
        if not stripped:
            return
        m_road = self._ROAD_RE.search(stripped)
        if m_road:
            cur, tot = int(m_road.group(1)), max(1, int(m_road.group(2)))
            pct = 12 + int(round(10.0 * min(cur, tot) / tot))
            self._emit_progress(pct, f"도로 마스크 ({cur}/{tot})")
            return
        m_ren = self._RENDER_RE.search(stripped)
        if m_ren:
            cur, tot = int(m_ren.group(1)), max(1, int(m_ren.group(2)))
            pct = 22 + int(round(13.0 * min(cur, tot) / tot))
            self._emit_progress(pct, f"3D 장면 렌더 ({cur}/{tot})")
            return
        if stripped.startswith("{"):
            try:
                evt = json.loads(stripped)
            except ValueError:
                return
            if isinstance(evt, dict) and "stage" in evt:
                st = str(evt["stage"])
                if st in self._STAGE_PCT:
                    self._emit_progress(self._STAGE_PCT[st], f"4채널 주행 분석 ({st})")

    def write(self, data):
        if not data:
            return 0
        written = self._stream.write(data)
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._handle_line(line)
        return written

    def flush(self):
        if self._buf:
            self._handle_line(self._buf)
            self._buf = ""
        self._stream.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self._stream, name)


def analyzed_run(scene):
    """Find the analysis inputs belonging to the open scene artifact."""
    scene = Path(scene).resolve()
    run = scene.parent
    required = (
        "source/frames.json",
        "tracks/observations.jsonl",
        "road-masks/frames.json",
        "detections/observations.jsonl",
        "scene/render-states.jsonl",
        "scene/report.json",
    )
    if scene.name != "scene" or any(not (run / name).is_file() for name in required):
        raise ValueError("전체 분석을 마친 원본 작업 폴더의 scene 결과를 먼저 열어주세요.")
    report = json.loads((scene / "report.json").read_text(encoding="utf-8"))
    if len(report.get("road", {}).get("reference_line", {}).get("points_W_xy", [])) < 2:
        raise ValueError("v13 배경을 만들 도로 기준선이 없습니다. 분석 로그를 확인하세요.")
    return run


def cuda_python():
    configured = os.environ.get("CT_SCENE_V13_CUDA_PYTHON")
    candidates = [Path(configured)] if configured else [
        ROOT / ".venv-gs/Scripts/python.exe",
        ROOT.parent / "gemini/gs-env/Scripts/python.exe",
    ]
    runtime = next((p for p in candidates if p.is_file()), None)
    if runtime is None:
        raise ValueError("v13 CUDA Python을 찾을 수 없습니다. CT_SCENE_V13_CUDA_PYTHON을 확인하세요.")
    return runtime


def _assets_root() -> Path:
    preferred = ROOT / "runs/curb-steering-engine-002/assets"
    if (preferred / "tesla_ego_model3.glb").is_file():
        return preferred
    fallback = ROOT / "assets"
    if (fallback / "tesla_ego_model3.glb").is_file():
        return fallback
    raise ValueError("GLB 차량 에셋 폴더를 찾지 못했습니다.")


def _find_or_run_analysis(front: Path, backend: str = "directml") -> Path:
    from ..ingest import discover, file_hash
    from ..pipeline import analyze

    sources = discover(front)
    if not {"front", "back", "left_repeater", "right_repeater"} <= sources.keys():
        raise ValueError("같은 시각의 4채널 원본(front/back/left_repeater/right_repeater)이 필요합니다.")
    src_hashes = {k: file_hash(v) for k, v in sources.items()}

    _progress(5, "분석 캐시 탐색 중")
    runs_dir = ROOT / "runs"
    if runs_dir.is_dir():
        candidates = sorted(
            [p for p in runs_dir.iterdir() if p.is_dir() and (p / "pipeline.json").is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in candidates:
            try:
                state = json.loads((cand / "pipeline.json").read_text(encoding="utf-8"))
                if state.get("status") != "complete":
                    continue
                if state.get("config", {}).get("source_hashes") != src_hashes:
                    continue
                run = analyzed_run(cand / "scene")
                _progress(35, f"기존 분석 캐시 재사용: {run.name}")
                return run
            except (OSError, ValueError, KeyError):
                continue

    _progress(6, "4채널 주행 분석 실행 중 (최초 1회)...")
    run_out = runs_dir / f"lab-v2-v13-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    osm_path = ROOT / "map-cache" / (front.name.removesuffix("-front.mp4") + ".osm")
    orig_stdout = sys.stdout
    relay = _AnalyzeStdoutRelay(orig_stdout)
    try:
        sys.stdout = relay
        analyze(
            front=str(front),
            output=str(run_out),
            detector=str(ROOT.parent / "scene-models/yolo11x.onnx"),
            road_model=str(ROOT.parent / "scene-models/model-review/yolopv2-roads.onnx"),
            lens_config=str(ROOT / "configs/multicam-optical-candidates.json"),
            prototype_config=str(ROOT / "configs/surrounding-prototype.json"),
            assets_root=str(_assets_root()),
            osm=str(osm_path) if osm_path.is_file() else None,
            backend=backend,
        )
    finally:
        relay.flush()
        sys.stdout = orig_stdout
    _progress(35, "4채널 주행 분석 완료")
    return analyzed_run(run_out / "scene")


def _run_train_subprocess(
    run: Path,
    start_s: float,
    end_s: float,
    out_dir: Path,
    env: dict[str, str],
    *,
    chunk_index: int = 0,
    chunk_count: int = 1,
    static_vehicles_path: Path | None = None,
    gs_steps: int = 3000,
    bev_resolution: float = 0.03,
    near_weighted_bev: bool = True,
    opposing_lane_prior: bool = True,
    roadside_ground_depth: bool = False,
) -> float:
    t_sub0 = time.perf_counter()
    bev_res_clamped = max(0.02, min(0.06, float(bev_resolution)))
    cmd = [
        str(cuda_python()), "-u", "-m", "ct_scene.v13_live.v13_train_run",
        "--root", str(ROOT), "--run", str(run),
        "--start", str(start_s), "--end", str(end_s),
        "--output", str(out_dir),
        "--gs-steps", str(max(1000, min(10000, int(gs_steps)))),
        "--bev-resolution", f"{bev_res_clamped:g}",
        "--opposing-lane-prior" if opposing_lane_prior else "--no-opposing-lane-prior",
        "--near-weighted-bev" if near_weighted_bev else "--no-near-weighted-bev",
    ]
    if roadside_ground_depth:
        cmd.append("--roadside-ground-depth")
    if static_vehicles_path is not None:
        cmd.extend(["--static-vehicles", str(static_vehicles_path)])
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    band_start = 35.0 + chunk_index * (55.0 / chunk_count)
    band_span = 55.0 / chunk_count
    for raw_line in iter(proc.stdout.readline, ""):
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if chunk_count > 1:
            m = _V13_PROGRESS_RE.match(line)
            if m:
                child_pct = max(35, min(90, int(m.group(1))))
                child_msg = m.group(2).strip()
                frac = (child_pct - 35.0) / 55.0
                mapped_pct = int(round(band_start + frac * band_span))
                _progress(mapped_pct, f"[청크 {chunk_index + 1}/{chunk_count}] {child_msg}")
                continue
        print(line, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, proc.args)
    return round(time.perf_counter() - t_sub0, 2)


def _reference_s_bounds(report_path: Path) -> tuple[float, float]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    ref_line = report["road"]["reference_line"]
    pts = ref_line["points_W_xy"]
    s0 = float(ref_line.get("station_origin_m", 0.0))
    s1 = s0 + sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    return (s0, s1)


def render_run(
    scene=None,
    start=0.0,
    destination=None,
    *,
    front=None,
    end=None,
    backend="directml",
    gs_steps=3000,
    bev_resolution=0.03,
    max_chunk_s=10.0,
    overlap_s=2.0,
    near_weighted_bev=True,
    road_enhance=True,
    opposing_lane_prior=True,
    object_gs_id=None,
    object_gs_mode=None,
    object_gs_ids=(),
    object_gs_max_objects=None,
    object_gs_steps=600,
    object_gs_cache=None,
    roadside_ground_depth=False,
):
    from . import v13_composite_range

    gs_steps = max(1000, min(10000, int(gs_steps)))
    bev_resolution = max(0.02, min(0.06, float(bev_resolution)))
    max_chunk_s = max(6.0, min(15.0, float(max_chunk_s)))
    overlap_s = max(1.0, min(3.0, float(overlap_s)))
    overlap_s = min(overlap_s, max_chunk_s - 1.0)
    near_weighted_bev = bool(near_weighted_bev)
    road_enhance = bool(road_enhance)

    if destination is None:
        raise ValueError("출력 경로(--output)가 필요합니다.")
    destination = Path(destination).resolve()
    if destination.suffix.lower() != ".mp4":
        raise ValueError("출력 파일은 .mp4 확장자여야 합니다.")

    ids = tuple(dict.fromkeys((*object_gs_ids, *((object_gs_id,) if object_gs_id else ()))))
    mode = object_gs_mode or ("selected" if ids else "off")
    if mode not in ("off", "selected", "auto") or bool(ids) != (mode == "selected"):
        raise ValueError("Selected object mode requires actor IDs; auto and off modes take no IDs")
    if not 300 <= object_gs_steps <= 800:
        raise ValueError("Object training steps must be between 300 and 800")
    if object_gs_max_objects is not None and object_gs_max_objects < 1:
        raise ValueError("Object limit must be positive")

    _progress(2, "입력 클립 검증 중")
    if scene is not None:
        _progress(5, "분석 캐시 탐색 중")
        run = analyzed_run(scene)
        _progress(35, f"기존 분석 결과 확인: {run.name}")
    elif front is not None:
        from ..ingest import discover

        front_p = Path(front).resolve()
        sources = discover(front_p)
        if destination in {p.resolve() for p in sources.values()}:
            raise ValueError("원본 카메라 파일과 다른 이름으로 저장하세요.")
        run = _find_or_run_analysis(front_p, backend=backend)
        scene = run / "scene"
    else:
        raise ValueError("--scene 또는 --front 중 하나를 지정해야 합니다.")

    if destination.is_relative_to(Path(scene).resolve()):
        raise ValueError("분석 결과 폴더 밖에 .mp4 파일로 저장하세요.")

    with (run / "scene/render-states.jsonl").open(encoding="utf-8") as f:
        all_states = [json.loads(line) for line in f if line.strip()]
    times = [float(s["time_s"]) for s in all_states]
    if not times:
        raise ValueError("분석된 차량 상태(render-states.jsonl)가 비어 있습니다.")

    start_s = max(times[0], float(start))
    if end is None:
        end_s = start_s + 10.0
        n_frames = sum(start_s - 1e-6 <= t < end_s - 1e-6 for t in times)
        if n_frames != 200:
            raise ValueError("선택한 시작 시각 뒤에 10초 분량의 분석 프레임이 필요합니다.")
    else:
        end_s = min(times[-1] + 0.05, float(end))
        n_frames = sum(start_s - 1e-6 <= t < end_s - 1e-6 for t in times)
        if n_frames < 10:
            raise ValueError(f"선택한 구간({start_s:.2f}..{end_s:.2f}s)에 최소 10프레임(0.5초) 이상의 분석 결과가 필요합니다.")

    target_states = [s for s in all_states if start_s - 1e-6 <= float(s["time_s"]) < end_s - 1e-6]
    chunks = plan_chunks(start_s, end_s, max_chunk_s=max_chunk_s, overlap_s=overlap_s)
    for idx, (c_start, c_end) in enumerate(chunks):
        c_frames = sum(c_start - 1e-6 <= t < c_end - 1e-6 for t in times)
        if c_frames < 10:
            raise ValueError(
                f"청크 {idx + 1}/{len(chunks)} ({c_start:.2f}..{c_end:.2f}s)의 분석 프레임이 부족합니다 ({c_frames}프레임)."
            )

    import cv2

    from .v13_motion_evidence import ImageMotionEstimator

    _progress(35, "차량 접지점의 도로 상대 움직임 확인 중")
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(min(threads, 2))
        veh_class = classify_vehicle_tracks(
            run / "scene/render-states.jsonl",
            window_start_s=max(0.0, start_s - 2.0),
            window_end_s=end_s + 3.0,
            actors_path=run / "scene/actors.json",
            static_mesh_review_path=run / "scene/static-mesh-pose-review.json",
            report_path=run / "scene/report.json",
            image_estimator=ImageMotionEstimator(run, ROOT / "configs"),
            pose_config=ROOT / "configs",
        )
    finally:
        cv2.setNumThreads(threads)
    print(format_classification_log(veh_class), flush=True)
    veh_class_summary = strip_heavy_fields(veh_class)
    static_ids = set(veh_class["static_ids"])

    parked_ids = {box["id"] for box in veh_class["fallback_boxes_W"]}
    if missing := set(ids) - parked_ids:
        raise ValueError(f"Object GS requires parked GLB targets: {', '.join(sorted(missing))}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ct-v13-", dir=destination.parent, ignore_cleanup_errors=True) as pending:
        output = Path(pending)
        static_veh_json = output / "static-vehicles.json"
        static_veh_json.write_text(json.dumps(veh_class, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(SOURCE_ROOT),
            PYTHONUTF8="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )

        if len(chunks) == 1:
            _progress(35, f"v13 CUDA 배경 + 측면 정리 준비 ({start_s:.1f}..{end_s:.1f}s)")
            elapsed_s = _run_train_subprocess(
                run,
                start_s,
                end_s,
                output,
                env,
                chunk_index=0,
                chunk_count=1,
                static_vehicles_path=static_veh_json,
                gs_steps=gs_steps,
                bev_resolution=bev_resolution,
                near_weighted_bev=near_weighted_bev,
                opposing_lane_prior=opposing_lane_prior,
                roadside_ground_depth=roadside_ground_depth,
            )
            chunking_meta = {
                "enabled": False,
                "chunk_count": 1,
                "max_chunk_s": round(max_chunk_s, 3),
                "overlap_s": 0.0,
                "min_tail_s": MIN_TAIL_S,
                "chunks": [{
                    "index": 0,
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "duration_s": round(end_s - start_s, 3),
                    "elapsed_s": elapsed_s,
                }],
            }
        else:
            _progress(35, f"v13 청크 분할 추출 시작 ({start_s:.1f}..{end_s:.1f}s, {len(chunks)}개 청크)")
            chunk_dirs: list[Path] = []
            chunk_records: list[dict] = []
            chunk_metrics_list: list[dict] = []

            for idx, (c_start, c_end) in enumerate(chunks):
                chunk_dir = output / f"chunk-{idx:02d}"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                chunk_dirs.append(chunk_dir)
                pct_start = int(round(35.0 + idx * (55.0 / len(chunks))))
                _progress(pct_start, f"[청크 {idx + 1}/{len(chunks)}] v13 CUDA 학습 시작 ({c_start:.1f}..{c_end:.1f}s)")
                elapsed_s = _run_train_subprocess(
                    run,
                    c_start,
                    c_end,
                    chunk_dir,
                    env,
                    chunk_index=idx,
                    chunk_count=len(chunks),
                    static_vehicles_path=static_veh_json,
                    gs_steps=gs_steps,
                    bev_resolution=bev_resolution,
                    near_weighted_bev=near_weighted_bev,
                    opposing_lane_prior=opposing_lane_prior,
                    roadside_ground_depth=roadside_ground_depth,
                )
                cm = json.loads((chunk_dir / "metrics.json").read_text(encoding="utf-8"))
                chunk_metrics_list.append(cm)
                chunk_records.append({
                    "index": idx,
                    "start_s": round(c_start, 3),
                    "end_s": round(c_end, 3),
                    "duration_s": round(c_end - c_start, 3),
                    "elapsed_s": elapsed_s,
                    "chase_frames": cm.get("chase_frames"),
                    "total_gaussians": cm.get("total_gaussians"),
                    "detail_gaussians": cm.get("detail_gaussians"),
                    "vram_peak_mb": cm.get("vram_peak_mb"),
                    "vram_reserved_peak_mb": cm.get("vram_reserved_peak_mb"),
                    "val_static_psnr_matched_db": cm.get("val_static_psnr_matched_db"),
                    "val_road_psnr_matched_db": cm.get("val_road_psnr_matched_db"),
                })

            _progress(91, f"오버랩 배경 블렌딩 ({len(chunks)}개 청크 연결)")
            stitch_stats = stitch_chunk_backgrounds(
                chunk_dirs,
                target_states,
                output / "bg-only-10s.mp4",
                output / "fixed-camera-states.jsonl",
            )
            merge_edges_csv(
                [d / "edges.csv" for d in chunk_dirs],
                output / "edges.csv",
                ref_s_bounds=_reference_s_bounds(run / "scene/report.json"),
            )
            shutil.copy2(chunk_dirs[0] / "camera.json", output / "camera.json")

            base_metrics = dict(chunk_metrics_list[0])
            base_metrics.update({
                "scene": f"{run.name} {start_s:g}–{end_s:g}s (chunked x{len(chunks)})",
                "chase_frames": len(target_states),
                "train_seconds": round(sum(float(cm.get("train_seconds", 0.0)) for cm in chunk_metrics_list), 2),
                "vram_peak_mb": max(float(cm.get("vram_peak_mb", 0.0)) for cm in chunk_metrics_list),
                "vram_reserved_peak_mb": max(
                    float(cm.get("vram_reserved_peak_mb", 0.0)) for cm in chunk_metrics_list
                ),
            })
            if roadside_ground_depth:
                base_metrics["roadside_ground_by_chunk"] = [cm.get("roadside_ground") for cm in chunk_metrics_list]
            chunking_meta = {
                "enabled": True,
                "chunk_count": len(chunks),
                "max_chunk_s": round(max_chunk_s, 3),
                "overlap_s": round(overlap_s, 3),
                "min_tail_s": MIN_TAIL_S,
                "chunks": chunk_records,
                "overlap_regions": stitch_stats["overlap_regions"],
            }
            base_metrics["chunking"] = chunking_meta
            (output / "metrics.json").write_text(json.dumps(base_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

            for d in chunk_dirs:
                shutil.rmtree(d, ignore_errors=True)

        _progress(93, "차량 경계/GLB 합성 시작")
        config = dict(
            source_dir=run / "source",
            state_dir=run / "scene",
            v8_dir=None,
            render_start_s=start_s,
            render_end_s=end_s,
            roadside_ground_depth=roadside_ground_depth,
        )
        if mode != "off":
            from .v14_object import build_objects

            _progress(94, "독립 차량 Gaussian 준비")
            config["object_reports"], config["object_directories"] = build_objects(
                run, ROOT, output, veh_class["fallback_boxes_W"], veh_class, _assets_root(),
                start_s, end_s, cuda_python(), env, mode=mode, ids=ids,
                limit=object_gs_max_objects or len(parked_ids), steps=object_gs_steps,
                cache=Path(object_gs_cache).resolve() if object_gs_cache else destination.parent / "object-models",
            )
            if object_gs_id is not None:
                config["object_gs"] = config["object_reports"][object_gs_id]
        v13_composite_range.render(
            config, "active-v13", output, output / "camera.json",
            edge_csv=output / "edges.csv", edge_report=run / "scene/report.json",
            fixed_states=output / "fixed-camera-states.jsonl",
            static_ids=static_ids,
            fallback_boxes=veh_class["fallback_boxes_W"],
            confirmed_stops=veh_class["confirmed_stop_poses_W"],
            road_enhance=road_enhance,
        )
        metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        if len(chunks) == 1:
            chunking_meta["chunks"][0].update({
                "chase_frames": metrics.get("chase_frames"),
                "vram_peak_mb": metrics.get("vram_peak_mb"),
                "vram_reserved_peak_mb": metrics.get("vram_reserved_peak_mb"),
            })
            metrics["chunking"] = chunking_meta
        metrics.update(
            source_run=str(run),
            source_start_s=start_s,
            source_end_s=end_s,
            gs_steps=gs_steps,
            bev_resolution_m_per_px=round(bev_resolution, 4),
            max_chunk_s=round(max_chunk_s, 3),
            overlap_s=round(overlap_s, 3),
            near_weighted_bev=near_weighted_bev,
            road_enhance=road_enhance,
            vehicle_classification=veh_class_summary,
        )
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        if mode != "off":
            sheets = sorted(output.glob("object-work-*/object-comparison.jpg"))
            if sheets:
                from PIL import Image, ImageDraw

                reports = config["object_reports"]
                sheets.sort(key=lambda path: int(path.parent.name.rsplit("-", 1)[-1]))
                panels = []
                for sheet in sheets:
                    if (sheet.parent / "object-report.json").is_file():
                        report = json.loads((sheet.parent / "object-report.json").read_text(encoding="utf-8"))
                        aid = report["actor_id"]
                        panel = Image.open(sheet).convert("RGB")
                        if report["accepted"] or not panels:
                            panels.append((aid, reports[aid]["rendering_mode"], panel))
                if panels:
                    accepted = [panel for panel in panels if panel[1] == "object_gs"]
                    panels = (accepted or panels)[:4]
                    width = sum(panel.width for _, _, panel in panels)
                    height = max(panel.height for _, _, panel in panels)
                    sheet = Image.new("RGB", (width, height+21))
                    draw = ImageDraw.Draw(sheet)
                    x = 0
                    for aid, method, panel in panels:
                        draw.text((x+5, 4), f"{aid}  {method}", fill="white")
                        sheet.paste(panel, (x, 21))
                        x += panel.width
                    sheet.save(destination.with_suffix(".object.jpg"), quality=90)
            if object_gs_id and config["object_gs"]["accepted"]:
                shutil.copyfile(config["object_gs"]["model_path"], destination.with_suffix(".object.npz"))
        if (output / "road-pair.png").is_file():
            os.replace(output / "road-pair.png", destination.with_suffix(".road.png"))
        os.replace(output / "gs-composite-10s.mp4", destination)
        os.replace(output / "metrics.json", destination.with_suffix(".v13.json"))
    _progress(100, "v13 추출 완료")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--front", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--gs-steps", type=int, default=3000)
    parser.add_argument("--bev-resolution", type=float, default=0.03)
    parser.add_argument("--max-chunk-s", type=float, default=10.0)
    parser.add_argument("--overlap-s", type=float, default=2.0)
    parser.add_argument("--near-weighted-bev", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--opposing-lane-prior", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--object-gs-id", help="Select one parked actor (legacy option)")
    parser.add_argument("--object-gs-mode", choices=("off", "selected", "auto"))
    parser.add_argument("--object-gs-ids", nargs="+", default=(), metavar="ID")
    parser.add_argument("--object-gs-max-objects", type=int, metavar="N")
    parser.add_argument("--object-gs-steps", type=int, default=600)
    parser.add_argument("--object-gs-cache", type=Path)
    parser.add_argument("--roadside-ground-depth", action="store_true")
    parser.add_argument("--road-enhance", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    render_run(
        scene=args.scene,
        start=args.start,
        destination=args.output,
        front=args.front,
        end=args.end,
        backend=args.backend,
        gs_steps=args.gs_steps,
        bev_resolution=args.bev_resolution,
        max_chunk_s=args.max_chunk_s,
        overlap_s=args.overlap_s,
        near_weighted_bev=args.near_weighted_bev,
        road_enhance=args.road_enhance,
        opposing_lane_prior=args.opposing_lane_prior,
        object_gs_id=args.object_gs_id,
        object_gs_mode=args.object_gs_mode,
        object_gs_ids=args.object_gs_ids,
        object_gs_max_objects=args.object_gs_max_objects,
        object_gs_steps=args.object_gs_steps,
        object_gs_cache=args.object_gs_cache,
        roadside_ground_depth=args.roadside_ground_depth,
    )


if __name__ == "__main__":
    main()
