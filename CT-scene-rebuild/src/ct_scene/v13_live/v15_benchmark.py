"""Run fixed short export comparisons from a frozen benchmark manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import cv2


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def check_config(b, scene):
    expected = dict(gs_steps=3000, bev_resolution_m_per_px=.03, max_chunk_s=10,
                    overlap_s=2, near_weighted_bev=True, road_enhance=True,
                    opposing_lane_prior=True, source_start_s=scene["start"], source_end_s=scene["end"])
    if (any(b.get(k) != v for k, v in expected.items())
            or Path(b["source_run"]).name != scene["run"]
            or not 8 <= round(scene["end"] - scene["start"], 6) <= 10):
        raise ValueError("Incompatible export")


def decode(video, duration):
    cap = cv2.VideoCapture(str(video))
    pts = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while cap.read()[0]:
        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    cap.release()
    if not pts or abs(len(pts) - fps * duration) > .51:
        raise ValueError("Incomplete decode")
    error = max(abs(t - i / fps) for i, t in enumerate(pts))
    if error > .002:
        raise ValueError(f"PTS error {error}")
    return dict(frames=len(pts), duration=len(pts)/fps, pts_error=error)


def summarize(rows):
    result = {}
    for split in sorted({r["split"] for r in rows} | {"all"}):
        group = [r for r in rows if split == "all" or r["split"] == split]
        out = dict(count=len(group), failed=[r["id"] for r in group if "error" in r])
        for key in ("matched", "raw", "supported", "seconds", "allocated", "reserved", "delta"):
            vals = [r[key] for r in group if r.get(key) is not None]
            if vals:
                out[key] = (max if key in ("allocated", "reserved") else statistics.mean)(vals)
        result[split] = out
    return result


def run(manifest, phase, selected=()):
    m = read(manifest)
    root = manifest.parent.resolve()
    report = root / f"benchmark-{phase}.json"
    rows = {r["id"]: r for r in read(report)} if report.exists() else {}
    before = {r["id"]: r for r in read(root/"benchmark-baseline.json")} if phase != "baseline" else {}
    digest = hashlib.sha256(manifest.read_bytes())
    for p in sorted(Path(__file__).parent.glob("*.py")):
        if p.name != Path(__file__).name:
            digest.update(p.read_bytes())
    for folder in (phase, "metrics", "logs", "object-models"):
        (root/folder).mkdir(exist_ok=True)
    for s in m["scenes"]:
        key = s["id"]
        if selected and key not in selected:
            continue
        prefix = phase + "-" + key
        old = s.get("baseline") if phase == "baseline" else None
        video = Path(old) if old else root/phase/(key+".mp4")
        meta = video.with_suffix(".v13.json")
        log = root/"logs"/(prefix+".log")
        row = dict(id=key, split=s["split"], video=str(video), settings=m["settings"],
                   signature=digest.hexdigest())
        previous = rows.get(key, {})
        try:
            if not 8 <= round(s["end"]-s["start"], 6) <= 10:
                raise ValueError("Segment length")
            if old:
                row["seconds"] = s["seconds"]
            elif (previous.get("signature") == row["signature"] and "seconds" in previous
                  and video.exists() and meta.exists()):
                row["seconds"] = previous["seconds"]
            else:
                cmd = [sys.executable, "-u", "-m", "ct_scene.v13_live.export",
                       "--scene", str(root.parent/s["run"]/"scene"),
                       "--start", str(s["start"]), "--end", str(s["end"]), "--output", str(video),
                       "--object-gs-cache", str(root/"object-models"), *m["settings"]]
                start = time.monotonic()
                with log.open("wb") as stream:
                    subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
                row["seconds"] = round(time.monotonic()-start, 2)
            b = read(meta)
            check_config(b, s)
            row.update(decode(video, s["end"]-s["start"]))
            row.update(matched=b["val_road_psnr_matched_db"], raw=b["val_road_psnr_raw_db"],
                       allocated=b["vram_peak_mb"], reserved=b["vram_reserved_peak_mb"],
                       supported=b["road_coverage"]["after"]["total"]["valid_m2"],
                       motion=b["rendered_actor_motion"], timeline=b["composite_timeline"],
                       static=b["vehicle_classification"]["static_ids"],
                       dynamic=b["vehicle_classification"]["dynamic_ids"])
            if key in before and "matched" in before[key]:
                row["delta"] = round(row["matched"]-before[key]["matched"], 4)
            tile = root/phase/(key+".jpg")
            if not old:
                with log.open("ab") as stream:
                    subprocess.run([os.getenv("IMAGEIO_FFMPEG_EXE","ffmpeg"), "-y", "-i", str(video),
                                    "-vf", "fps=0.5,scale=640:-1,tile=2x2", "-frames:v","1",str(tile)],
                                   stdout=stream, stderr=subprocess.STDOUT, check=True)
        except Exception as exc:
            row["error"] = str(exc)
        rows[key] = row
        save(root/"metrics"/(prefix+".json"), row)
        save(report, list(rows.values()))
        save(report.with_name(report.stem+"-summary.json"), summarize(list(rows.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("phase", choices=["baseline","position","final"])
    parser.add_argument("scenes", nargs="*")
    args = parser.parse_args()
    run(args.manifest, args.phase, args.scenes)
