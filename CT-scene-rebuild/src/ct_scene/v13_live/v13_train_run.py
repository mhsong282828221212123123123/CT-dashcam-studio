"""Build the v13 background for a completed native analysis interval in CUDA."""
import argparse
import json
import math
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--start",type=float,required=True)
    parser.add_argument("--end",type=float,default=None)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--static-vehicles",type=Path,default=None)
    parser.add_argument("--gs-steps",type=int,default=3000)
    parser.add_argument("--bev-resolution",type=float,default=0.03)
    parser.add_argument("--opposing-lane-prior", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--near-weighted-bev",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--roadside-ground-depth", action="store_true")
    args=parser.parse_args()
    gs_steps=max(1000,min(10000,int(args.gs_steps)))
    bev_resolution=max(0.02,min(0.06,float(args.bev_resolution)))
    near_weighted_bev=bool(args.near_weighted_bev)
    from . import v13_background as engine
    end_s=float(args.end) if args.end is not None else float(args.start)+10.
    scene=args.run/"scene"
    engine.LENS_CFG=args.root/"configs/multicam-optical-candidates.json"
    engine.PROTO_CFG=args.root/"configs/surrounding-prototype.json"
    engine.SCENES["active-v13"]={
        **engine.SCENES["junction"],"desc":f"{args.run.name} {args.start:g}–{end_s:g}s",
        "source_dir":args.run/"source","tracks_path":args.run/"tracks/observations.jsonl",
        "road_masks_dir":args.run/"road-masks","states_path":scene/"render-states.jsonl",
        "report_path":scene/"report.json","train_start_s":max(0.,args.start-2.),
        "train_end_s":end_s+3.,"render_start_s":args.start,"render_end_s":end_s,
        "floor_bounds":None,"use_gap_occupancy":False,
        "camera_eye":[-30.,0.,30*math.tan(math.radians(20.))],
    }
    sys.argv=[
        sys.argv[0],"--scene","active-v13","--out-dir",str(args.output),
        "--detail-opacity","1","--gs-cleanup",
        "--gs-steps",str(gs_steps),
        "--bev-resolution",f"{bev_resolution:g}",
        "--opposing-lane-prior" if args.opposing_lane_prior else "--no-opposing-lane-prior",
        "--near-weighted-bev" if near_weighted_bev else "--no-near-weighted-bev",
    ]
    if args.static_vehicles is not None:
        sys.argv.extend(["--static-vehicles",str(args.static_vehicles)])
    if args.roadside_ground_depth:
        sys.argv.append("--roadside-ground-depth")
    engine.main()
    import torch
    ck=torch.load(args.output/"chase.pt",map_location="cpu",weights_only=True)
    (args.output/"fixed-camera-states.jsonl").write_text(
        "".join(json.dumps(s)+"\n" for s in ck["states"]),encoding="utf-8")


if __name__=="__main__":
    main()
