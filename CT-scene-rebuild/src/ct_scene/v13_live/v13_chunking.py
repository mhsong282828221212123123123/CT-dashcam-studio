"""Chunk planning, road-edge merging, and overlap background blending for long v13 intervals."""
from fractions import Fraction
import json
from pathlib import Path

import av
import numpy as np


MAX_CHUNK_S = 12.0
OVERLAP_S = 2.0
MIN_TAIL_S = 4.0


def plan_chunks(
    start_s: float,
    end_s: float,
    *,
    max_chunk_s: float = MAX_CHUNK_S,
    overlap_s: float = OVERLAP_S,
    min_tail_s: float = MIN_TAIL_S,
) -> list[tuple[float, float]]:
    """Split intervals longer than max_chunk_s into overlapping chunks without short tails or triple overlaps."""
    start_f = float(start_s)
    end_f = float(end_s)
    if end_f <= start_f:
        raise ValueError(f"Invalid interval: {start_f}..{end_f}")
    if end_f - start_f <= max_chunk_s + 1e-6:
        return [(round(start_f, 6), round(end_f, 6))]

    stride = max_chunk_s - overlap_s
    if stride <= 0.0:
        raise ValueError("max_chunk_s must exceed overlap_s")

    chunks: list[tuple[float, float]] = []
    cur = start_f
    while cur + max_chunk_s < end_f - 1e-6:
        chunks.append((round(cur, 6), round(cur + max_chunk_s, 6)))
        cur = round(cur + stride, 6)

    if end_f - cur < min_tail_s - 1e-6:
        min_cur = (chunks[-2][1] + 0.5) if len(chunks) >= 2 else (start_f + 0.5)
        cur = max(min_cur, round(end_f - max(min_tail_s, 6.0), 6))
    chunks.append((round(cur, 6), round(end_f, 6)))
    return chunks


def _load_edge_curve(path: Path) -> dict[str, np.ndarray]:
    rows = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    return {
        key: np.atleast_1d(np.asarray(rows[key], dtype=np.float64))
        for key in ("station", "v12_right", "v12_left", "right", "left")
    }


def merge_edges_csv(
    chunk_edge_paths: list[Path],
    out_path: Path,
    ref_s_bounds: tuple[float, float] | None = None,
) -> Path:
    """Merge overlapping per-chunk edges.csv files into one continuous road-edge profile."""
    if not chunk_edge_paths:
        raise ValueError("No chunk edges.csv files provided")

    curves = [_load_edge_curve(Path(p)) for p in chunk_edge_paths]
    s_min = min(float(c["station"][0]) for c in curves)
    s_max = max(float(c["station"][-1]) for c in curves)
    if ref_s_bounds is not None:
        s_min = max(s_min, float(ref_s_bounds[0]))
        s_max = min(s_max, float(ref_s_bounds[1]))

    s_grid = np.arange(s_min, s_max, 1.0, dtype=np.float64)
    if s_grid.size == 0 or s_max - s_grid[-1] > 0.05:
        s_grid = np.append(s_grid, s_max)
    assert np.all(np.diff(s_grid) > 0), "Merged station grid must be strictly increasing"

    cols = ("v12_right", "v12_left", "right", "left")
    merged = {k: np.zeros(len(s_grid), dtype=np.float64) for k in cols}

    for idx, s_val in enumerate(s_grid):
        covering = [c for c in curves if c["station"][0] - 1e-6 <= s_val <= c["station"][-1] + 1e-6]
        if not covering:
            nearest = min(curves, key=lambda c: min(abs(s_val - c["station"][0]), abs(s_val - c["station"][-1])))
            covering = [nearest]

        w_sum = 0.0
        for c in covering:
            w = min(float(s_val - c["station"][0]), float(c["station"][-1] - s_val)) + 1.0
            w = max(w, 1e-3)
            w_sum += w
            for k in cols:
                merged[k][idx] += w * float(np.interp(s_val, c["station"], c[k]))
        for k in cols:
            merged[k][idx] /= w_sum

    assert np.all(merged["right"] < merged["left"]), "Merged road edges invalid: right >= left"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out_path,
        np.column_stack((s_grid, merged["v12_right"], merged["v12_left"], merged["right"], merged["left"])),
        fmt="%.3f",
        delimiter=",",
        header="station,v12_right,v12_left,right,left",
        comments="",
    )
    return out_path


class _SequentialBgReader:
    """Lazy sequential MP4 decoder so stitching never holds all chunks' frames in memory."""

    def __init__(self, path: Path):
        self._path = Path(path)
        self._container = None
        self._iter = None
        self._next_idx = 0

    def read_frame(self, target_idx: int) -> np.ndarray:
        if target_idx < self._next_idx:
            raise RuntimeError(f"Non-monotonic frame request {target_idx} < {self._next_idx} on {self._path}")
        if self._container is None:
            self._container = av.open(str(self._path))
            self._iter = iter(self._container.decode(video=0))
        while True:
            assert self._iter is not None
            frame = next(self._iter)
            cur_idx = self._next_idx
            self._next_idx += 1
            if cur_idx == target_idx:
                return frame.to_ndarray(format="rgb24")

    def close(self):
        if self._container is not None:
            self._container.close()
            self._container = None
            self._iter = None


def _build_state_lookup(chunk_dir: Path) -> dict[int, tuple[int, dict]]:
    states_path = chunk_dir / "fixed-camera-states.jsonl"
    lookup: dict[int, tuple[int, dict]] = {}
    with states_path.open("r", encoding="utf-8") as f:
        local_idx = 0
        for line in f:
            if not line.strip():
                continue
            st = json.loads(line)
            key = int(round(float(st["time_s"]) * 1_000_000))
            lookup[key] = (local_idx, st)
            local_idx += 1
    return lookup


def stitch_chunk_backgrounds(
    chunk_dirs: list[Path],
    target_states: list[dict],
    out_bg_mp4: Path,
    out_fixed_states: Path,
) -> dict:
    """Align chunk background renders by timestamp and crossfade overlap zones smoothly."""
    if not chunk_dirs:
        raise ValueError("No chunk directories provided")
    if not target_states:
        raise ValueError("Target state sequence is empty")

    lookups = [_build_state_lookup(Path(d)) for d in chunk_dirs]
    frame_matches: list[list[tuple[int, int, dict]]] = []
    last_global_for_chunk = [-1] * len(chunk_dirs)

    for g_idx, tgt in enumerate(target_states):
        t_us = int(round(float(tgt["time_s"]) * 1_000_000))
        matches: list[tuple[int, int, dict]] = []
        for c_idx, lkup in enumerate(lookups):
            hit = lkup.get(t_us)
            if hit is None:
                # Fallback within +/- 15 microseconds for float formatting edge cases
                for k_us, val in lkup.items():
                    if abs(k_us - t_us) <= 15:
                        hit = val
                        break
            if hit is not None:
                local_idx, st = hit
                matches.append((c_idx, local_idx, st))
                last_global_for_chunk[c_idx] = g_idx
        if not matches:
            raise ValueError(f"Global frame {g_idx} (t={tgt['time_s']:.3f}s) is missing from all chunks")
        if len(matches) > 2:
            raise ValueError(f"Triple chunk overlap at global frame {g_idx} (t={tgt['time_s']:.3f}s)")
        if len(matches) == 2 and matches[1][0] != matches[0][0] + 1:
            raise ValueError(f"Non-adjacent chunk overlap at frame {g_idx}: {matches[0][0]} vs {matches[1][0]}")
        frame_matches.append(matches)

    # Collect ordered overlap frame indices per boundary (i, i+1)
    pair_indices: dict[tuple[int, int], list[int]] = {}
    for g_idx, matches in enumerate(frame_matches):
        if len(matches) == 2:
            pair = (matches[0][0], matches[1][0])
            pair_indices.setdefault(pair, []).append(g_idx)

    alpha_by_global: dict[int, float] = {}
    overlap_regions = []
    for (ca, cb), g_list in sorted(pair_indices.items()):
        total_m = len(g_list)
        for pos, g_idx in enumerate(g_list):
            alpha_by_global[g_idx] = (pos + 1) / (total_m + 1)
        overlap_regions.append({
            "chunk_a": ca,
            "chunk_b": cb,
            "start_s": float(target_states[g_list[0]]["time_s"]),
            "end_s": float(target_states[g_list[-1]]["time_s"]),
            "frames": total_m,
        })

    readers = [_SequentialBgReader(Path(d) / "bg-only-10s.mp4") for d in chunk_dirs]
    out_bg_mp4 = Path(out_bg_mp4)
    out_fixed_states = Path(out_fixed_states)
    out_bg_mp4.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1280, 720
    depth_dir = out_bg_mp4.parent / "chase-depth"
    has_depth = any((Path(d) / "chase-depth").is_dir() for d in chunk_dirs)
    if has_depth:
        import shutil

        depth_dir.mkdir(exist_ok=True)

    try:
        with out_fixed_states.open("w", encoding="utf-8") as fs_out, av.open(
            str(out_bg_mp4), "w", options={"movflags": "+faststart"}
        ) as out_cont:
            stream = out_cont.add_stream("libx264", rate=20)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "16", "preset": "veryfast"}

            for g_idx, matches in enumerate(frame_matches):
                if len(matches) == 1:
                    c_idx, l_idx, st_anchor = matches[0]
                    rgb_u8 = readers[c_idx].read_frame(l_idx)
                    if rgb_u8.shape[1] != width or rgb_u8.shape[0] != height:
                        raise ValueError(f"Unexpected chunk frame shape {rgb_u8.shape} in chunk {c_idx}")
                else:
                    (ca, la, st_a), (cb, lb, st_b) = matches
                    rgb_a = readers[ca].read_frame(la)
                    rgb_b = readers[cb].read_frame(lb)
                    alpha = alpha_by_global[g_idx]
                    rgb_u8 = np.rint(
                        (1.0 - alpha) * rgb_a.astype(np.float32) + alpha * rgb_b.astype(np.float32)
                    ).clip(0, 255).astype(np.uint8)
                    st_anchor = st_a if alpha < 0.5 else st_b

                if has_depth:
                    paths = [Path(chunk_dirs[idx]) / "chase-depth" / f"{local}.npz"
                             for idx, local, _ in matches]
                    if all(path.is_file() for path in paths):
                        dst = depth_dir / f"{g_idx}.npz"
                        if len(paths) == 1:
                            shutil.copyfile(paths[0], dst)
                        else:
                            from .v14_depth import load_background

                            first, second = map(load_background, paths)
                            # A video-space crossfade has no unique splat depth.
                            first["rgba"].fill(0)
                            first["support"] = np.minimum(first["support"], second["support"])
                            agree = np.abs(first["ground_depth"]-second["ground_depth"]) <= .15
                            first["support"][~agree] = 0
                            np.savez_compressed(dst, **first)
                fs_out.write(json.dumps(st_anchor) + "\n")
                vf = av.VideoFrame.from_ndarray(rgb_u8, format="rgb24")
                vf.pts = g_idx
                vf.time_base = Fraction(1, 20)
                for pkt in stream.encode(vf):
                    out_cont.mux(pkt)

                for c_idx, _, _ in matches:
                    if g_idx >= last_global_for_chunk[c_idx]:
                        readers[c_idx].close()

            for pkt in stream.encode():
                out_cont.mux(pkt)
    finally:
        for reader in readers:
            reader.close()

    return {
        "total_frames": len(target_states),
        "overlap_regions": overlap_regions,
    }
