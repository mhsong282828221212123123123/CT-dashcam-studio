"""Background QThread worker running latest ct_scene.v13_live.export on a trim interval."""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PyQt6.QtCore import QThread, pyqtSignal


_V13_PREFIX_RE = re.compile(r"^(?:\[v13_export\](?:\[[^\]]+\])?\s*)+")
_V13_PROGRESS_RE = re.compile(r"V13_PROGRESS\s+(\d+)\s*(.*)")


def format_v13_log_line(
    raw_line: str,
    t0: float,
    *,
    now_str: str | None = None,
    now_monotonic: float | None = None,
) -> str:
    """Format one worker/subprocess log line with a single timestamped [v13_export] prefix."""
    clean = _V13_PREFIX_RE.sub("", str(raw_line).rstrip("\r\n")).strip()
    cur_t = time.monotonic() if now_monotonic is None else float(now_monotonic)
    elapsed = max(0.0, cur_t - float(t0))
    ts = datetime.now().strftime("%H:%M:%S") if now_str is None else now_str
    return f"[v13_export][{ts} +{elapsed:05.1f}s] {clean}"


def parse_v13_progress_line(line: str) -> tuple[int, str] | None:
    """Parse V13_PROGRESS percentage (0..100) and stage message with or without prefixes."""
    match = _V13_PROGRESS_RE.search(str(line))
    if not match:
        return None
    pct = max(0, min(100, int(match.group(1))))
    msg = match.group(2).strip()
    return pct, msg


def find_scene_engine_root() -> Path:
    editor = Path(__file__).resolve().parents[1]
    candidates = (editor / "CT-scene-rebuild", editor.parent / "CT-scene-rebuild")
    for candidate in candidates:
        if (candidate / ".venv/Scripts/python.exe").is_file():
            return candidate
    raise FileNotFoundError(f"주행 재현 엔진(.venv)을 찾지 못했습니다: {candidates[0]}")


class V13ExportWorker(QThread):
    progress = pyqtSignal(int)
    status_text = pyqtSignal(str)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    cancelled = pyqtSignal()

    _STAGE_PROGRESS = {
        "telemetry": 6,
        "input-preflight": 8,
        "source": 10,
        "detections": 14,
        "tracks": 18,
        "ego-rotation": 22,
        "base": 26,
        "image-headings": 30,
        "road-masks": 32,
        "scene": 34,
    }

    def __init__(
        self,
        front_path: str,
        start_s: float,
        end_s: float,
        output_path: str,
        backend: str = "directml",
        *,
        gs_steps: int = 3000,
        bev_resolution: float = 0.03,
        max_chunk_s: float = 10.0,
        overlap_s: float = 2.0,
        near_weighted_bev: bool = True,
        road_enhance: bool = True,
    ):
        super().__init__()
        self.front_path = str(front_path)
        self.start_s = float(start_s)
        self.end_s = float(end_s)
        self.output_path = str(output_path)
        self.backend = backend
        self.gs_steps = max(1000, min(10000, int(gs_steps)))
        self.bev_resolution = max(0.02, min(0.06, float(bev_resolution)))
        self.max_chunk_s = max(6.0, min(15.0, float(max_chunk_s)))
        self.overlap_s = min(max(1.0, min(3.0, float(overlap_s))), self.max_chunk_s - 1.0)
        self.near_weighted_bev = bool(near_weighted_bev)
        self.road_enhance = bool(road_enhance)
        self._proc = None
        self._cancelled = False
        self.command_line = ""

    def build_command(self, root: Path) -> list[str]:
        python_exe = root / ".venv/Scripts/python.exe"
        return [
            str(python_exe),
            "-u",
            "-m",
            "ct_scene.v13_live.export",
            "--front",
            self.front_path,
            "--start",
            f"{self.start_s:.3f}",
            "--end",
            f"{self.end_s:.3f}",
            "--output",
            self.output_path,
            "--backend",
            self.backend,
            "--gs-steps",
            str(self.gs_steps),
            "--bev-resolution",
            f"{self.bev_resolution:g}",
            "--max-chunk-s",
            f"{self.max_chunk_s:g}",
            "--overlap-s",
            f"{self.overlap_s:g}",
            "--near-weighted-bev" if self.near_weighted_bev else "--no-near-weighted-bev",
            "--road-enhance" if self.road_enhance else "--no-road-enhance",
        ]

    def stop(self):
        self._cancelled = True
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        if sys.platform == "win32" and proc.pid:
            try:
                subprocess.Popen(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                return
            except OSError:
                pass
        try:
            proc.terminate()
        except OSError:
            pass

    def run(self):
        output_lines: list[str] = []
        t0 = time.monotonic()
        try:
            root = find_scene_engine_root()
            cmd = self.build_command(root)
            self.command_line = subprocess.list2cmdline(cmd)
            cmd_log = format_v13_log_line(f"CMD: {self.command_line}", t0)
            output_lines.append(cmd_log)
            print(cmd_log, flush=True)

            env = os.environ.copy()
            # Use the version shipped with Studio even with a sibling virtualenv.
            embedded = Path(__file__).resolve().parents[1] / "CT-scene-rebuild" / "src"
            source = embedded if (embedded / "ct_scene/v13_live/export.py").is_file() else root / "src"
            env["PYTHONPATH"] = str(source)
            env["CT_SCENE_V13_RUNTIME_ROOT"] = str(root)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"

            kwargs = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            self._proc = subprocess.Popen(
                cmd,
                cwd=str(root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **kwargs,
            )
            self.progress.emit(2)
            self.status_text.emit("v13 3D 추출 준비 중...")

            assert self._proc.stdout is not None
            for raw_line in iter(self._proc.stdout.readline, ""):
                if self._cancelled:
                    break
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                formatted = format_v13_log_line(line, t0)
                output_lines.append(formatted)
                print(formatted, flush=True)

                parsed = parse_v13_progress_line(line)
                if parsed is not None:
                    pct, msg = parsed
                    self.progress.emit(pct)
                    if msg:
                        self.status_text.emit(msg)
                    continue
                clean = _V13_PREFIX_RE.sub("", line).strip()
                if clean.startswith("{"):
                    try:
                        evt = json.loads(clean)
                        if isinstance(evt, dict) and "stage" in evt:
                            st = evt["stage"]
                            pct = self._STAGE_PROGRESS.get(st, 20)
                            self.progress.emit(pct)
                            self.status_text.emit(f"v13 4채널 분석 중 ({st})...")
                            continue
                    except ValueError:
                        pass

            rc = self._proc.wait()
            if self._cancelled:
                self.cancelled.emit()
                return
            full_log = "\n".join(output_lines) if output_lines else "(출력 없음)"
            if rc != 0:
                report = (
                    f"v13 3D 추출 실패 (exit code={rc})\n\n"
                    f"실행 커맨드:\n{self.command_line}\n\n"
                    f"stdout/stderr 전체 로그:\n{full_log}"
                )
                print(report, file=sys.stderr, flush=True)
                self.error.emit(report)
                return
            if not Path(self.output_path).is_file():
                report = (
                    f"v13 출력 MP4 파일이 생성되지 않았습니다: {self.output_path}\n\n"
                    f"실행 커맨드:\n{self.command_line}\n\n"
                    f"stdout/stderr 전체 로그:\n{full_log}"
                )
                print(report, file=sys.stderr, flush=True)
                self.error.emit(report)
                return
            self.progress.emit(100)
            self.finished.emit(self.output_path)
        except Exception as exc:
            if self._cancelled:
                self.cancelled.emit()
            else:
                import traceback

                tb = traceback.format_exc()
                full_log = "\n".join(output_lines)
                report = (
                    f"v13 3D 추출 워커 예외: {exc}\n\n"
                    f"실행 커맨드:\n{self.command_line or '(시작 전 실패)'}\n\n"
                    f"{tb}\n{full_log}".strip()
                )
                print(report, file=sys.stderr, flush=True)
                self.error.emit(report)
        finally:
            self._proc = None
