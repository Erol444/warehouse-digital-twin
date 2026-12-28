"""Live multi-camera warehouse tracking with Roboflow Cloud Streaming and Rerun."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from prepare import CAMERAS, RUN, blender, build, calibration_current, fetch, solve


def _pose_defaults(args):
    """Select the benchmark profile only for compatible eight-job pose grids."""
    eight = args.sessions == 8 or (
        args.sessions is None and not args.site and len(args.cameras) == 36
    )
    paired = (
        args.cloud_pose
        and eight
        and not args.pose_diameter
        and not args.forklift_model_id
        and not args.cloud_tracker
        and not args.tracker_connector
        and args.compact_pose is not False
        and args.pose_window in (None, 5)
        and args.pose_grace_ms is None
    )
    # An explicit CLI value always wins, including zero and --no-* switches.
    for name, optimized, standard in (
        ("compact_pose", True, False),
        ("high_quality_uplink", True, False),
        ("pose_window", 5, 10),
        ("async_fusion", True, False),
        ("inference_cap", 6, 30),
        ("forklift_anchor_weight", 0.75, 0.27),
        ("live_backend", "cpu", "auto"),
        ("reid_policy", "events", "periodic"),
        ("reid_batch", 2, 4),
        ("reid_per_view", 2, 4),
    ):
        if getattr(args, name) is None:
            setattr(args, name, optimized if paired else standard)
    if paired and args.pose_wait_ms is None:
        args.pose_wait_ms = 750


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--publisher-check",
        action="store_true",
        help="Time local recording decode, packing and encoding without connecting to Roboflow (10 s by default).",
    )
    p.add_argument(
        "--seconds",
        type=int,
        help="Duration (120 seconds live, 6 seconds for v2 replay)",
    )
    p.add_argument("--start", type=int, help="Start second in the two-minute recording")
    p.add_argument(
        "--hz",
        type=int,
        choices=(1, 2, 3, 5, 6),
        help="Only for v2 offline comparisons",
    )
    p.add_argument(
        "--cameras",
        nargs="+",
        choices=CAMERAS,
        default=CAMERAS,
        help="Views to stream. Calibration always uses all 36.",
    )
    p.add_argument(
        "--no-viewer",
        action="store_true",
        help="Write .rrd without launching the desktop viewer",
    )
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Recompute calibration and scene even if present",
    )
    p.add_argument(
        "--replay",
        action="store_true",
        help="Re-use saved predictions without starting a new preview",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build calibration and 3D assets without cloud usage",
    )
    p.add_argument(
        "--detector",
        choices=("rfdetr", "cnn", "hybrid", "split_hybrid"),
        help="Live default uses the CNN for people and both models for trucks. cnn alone is offline.",
    )
    p.add_argument(
        "--cloud-pose",
        action="store_true",
        help="Use hosted single-stage RF-DETR keypoints or RF-DETR + RF-Pose for floor contacts and overlays. Provide --model-id or set POSE_MODEL_ID.",
    )
    p.add_argument(
        "--forecast-hz",
        type=int,
        choices=(0, 15, 30),
        default=0,
        help="Publish separate present-time floor estimates in forecast.jsonl (default off).",
    )
    p.add_argument(
        "--tracker-connector",
        action="store_true",
        help="Use local RTSP with MediaMTX and rfv-connector for a cloud tracker preview instead of WHIP.",
    )
    p.add_argument(
        "--compact-pose",
        action=argparse.BooleanOptionalAction,
        help="Return integer box corners and joint arrays for a single cloud pose model.",
    )
    p.add_argument(
        "--high-quality-uplink",
        action=argparse.BooleanOptionalAction,
        help="Use 1900 kbps per publisher (default for the compact eight-job profile). Use --no-high-quality-uplink for 850 kbps.",
    )
    p.add_argument(
        "--cloud-tracker",
        action="store_true",
        help="Run ByteTrack in each pose branch and keep unmatched poses.",
    )
    p.add_argument(
        "--forklift-model-id",
        help="Use a second hosted keypoint model for forklifts on the same frames. The first supplies people. Requires --cloud-pose and individual camera tiles.",
    )
    p.add_argument(
        "--stabilize-people",
        action=argparse.BooleanOptionalAction,
        help="Smooth worker positions and confirm sustained lower-confidence observations (on by default for live tracking).",
    )
    p.add_argument(
        "--forklift-anchor-weight",
        type=float,
        help="Weight the cloud forklift floor landmark from 0 to 1. The remaining weight uses the height-corrected box center.",
    )
    p.add_argument(
        "--pose-diameter",
        choices=(341, 384, 512, 640),
        type=int,
        help="Effective fisheye diameter in a fixed 1024px hosted pose image. For 36 cameras use four sessions (three at 512, eight at 384).",
    )
    p.add_argument(
        "--pose-wait-ms",
        type=int,
        help="Maximum wait after a cloud pose fusion window ends, in milliseconds "
        "(0-10000, default 750 for compact eight-job pose, otherwise 3000). Fixed waits of 1500 ms or more outlast the "
        "present-time forecast.",
    )
    p.add_argument(
        "--pose-grace-ms",
        type=int,
        help="Release a closed window as soon as every stream group has responded. "
        "With at least four groups, wait this many ms for the last one. "
        "Set equal to --pose-wait-ms to require all groups until the deadline. "
        "Only for fixed-window fusion.",
    )
    p.add_argument(
        "--release-when-ready",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Release an async window when every job reaches its final frame "
        "(default with --async-fusion). Use --no-release-when-ready for a fixed timer.",
    )
    p.add_argument(
        "--async-fusion",
        action=argparse.BooleanOptionalAction,
        help="Accept recent, unused camera results that missed a 6 Hz pose window.",
    )
    p.add_argument(
        "--fusion-max-age-ms",
        type=int,
        help="Maximum source age for async fusion in ms (167–1000, default 333).",
    )
    p.add_argument(
        "--pose-window",
        type=int,
        choices=(0, 2, 5, 10, 15),
        help="Source frames per cloud pose fusion window at 30 FPS. Two targets 15 updates/s when predictions arrive fast enough. Zero selects the low-delay synchronizer.",
    )
    p.add_argument("--poses", choices=("all", "forklifts", "off"), default="all")
    p.add_argument(
        "--deploy",
        action="store_true",
        help="Install the release weights into your Roboflow workspace if absent",
    )
    p.add_argument(
        "--model-id", help="Use an existing warehouse detection or keypoint deployment"
    )
    p.add_argument(
        "--example",
        action="store_true",
        help="Replay the published Cloud Streaming results without an API key",
    )
    p.add_argument(
        "--local",
        action="store_true",
        help="Run the RF-DETR release with ONNX Runtime on CPU",
    )
    p.add_argument(
        "--site",
        type=Path,
        help="Calibrated RTSP(S) fisheyes instead of the recorded warehouse",
    )
    p.add_argument(
        "--live-backend",
        choices=("auto", "cpu", "coreml"),
        help="Local live contact and OSNet inference. Auto accelerates OSNet on Apple Silicon. Use coreml for both or cpu for neither.",
    )
    p.add_argument("--gpu", choices=("small", "medium", "large"), default="small")
    p.add_argument(
        "--fresh-rig",
        action="store_true",
        help="Only use the new calibration for this recording",
    )
    p.add_argument(
        "--reid-policy",
        choices=("periodic", "events"),
        help="Rotate through cameras or use OSNet on new, ambiguous and returning people with a 5 s refresh.",
    )
    p.add_argument("--reid-batch", type=int, help="Maximum cameras per OSNet update")
    p.add_argument(
        "--sessions",
        type=int,
        choices=(1, 2, 3, 4, 8, 18, 36),
        help="Concurrent Cloud Streaming jobs. Defaults to eight for 36 cameras, up to four otherwise. 18 and 36 require mediamtx and rfv-connector on PATH for live runs.",
    )
    p.add_argument(
        "--inference-cap",
        type=int,
        choices=range(1, 31),
        metavar="FPS",
        help="Cloud FPS limit per job for bounded runs, cloud tracking or compact pose. Video sources still publish at 30 FPS.",
    )
    p.add_argument(
        "--stream-cells",
        nargs=4,
        metavar="CELL",
        help="Optional processing cell for each of the four registered publishers, in order. Use only cells allowed by your workspace.",
    )
    p.add_argument(
        "--bounded-stream",
        action="store_true",
        help="Use metered non-recovering deployments instead of previews for 18 or 36 jobs. Allows up to 1350 s of startup and 120 s of measurement with independent cleanup.",
    )
    p.add_argument(
        "--reid-per-view",
        type=int,
        help="Maximum high-confidence person embeddings per selected camera per update",
    )
    args = p.parse_args()
    args.live = not (
        args.example
        or args.replay
        or args.prepare_only
        or args.local
        or args.detector == "cnn"
    )
    # A configured hosted pose model is the default for this warehouse.
    # Explicit box models, deployments, other sites and offline modes keep
    # their existing model selection.
    hosted = os.getenv("POSE_MODEL_ID", "").strip()
    if (
        hosted
        and args.live
        and not args.deploy
        and not args.model_id
        and (
            args.cloud_pose
            or (
                not args.site
                and not args.forklift_model_id
                and args.detector is None
                and args.cameras == CAMERAS
                and args.sessions in (None, 8)
            )
        )
    ):
        args.model_id = hosted
        args.cloud_pose = True
    _pose_defaults(args)
    if args.publisher_check and (
        not args.live or args.site or args.deploy or args.rebuild
    ):
        p.error(
            "--publisher-check only supports the demo recordings without deployment or reconstruction"
        )
    if args.release_when_ready is None:
        args.release_when_ready = args.async_fusion
    elif args.release_when_ready and not args.async_fusion:
        p.error("--release-when-ready requires --async-fusion")
    if args.async_fusion and (
        not args.cloud_pose or args.pose_window != 5 or args.pose_grace_ms is not None
    ):
        p.error(
            "--async-fusion requires --cloud-pose --pose-window 5 without --pose-grace-ms"
        )
    if args.fusion_max_age_ms is None:
        args.fusion_max_age_ms = 333
    elif not args.async_fusion or not 167 <= args.fusion_max_age_ms <= 1000:
        p.error(
            "--fusion-max-age-ms requires --async-fusion and a value from 167 to 1000"
        )
    if args.pose_wait_ms is None:
        args.pose_wait_ms = 3000 if args.cloud_pose and args.pose_window else 0
    elif not (args.cloud_pose and args.pose_window):
        p.error("--pose-wait-ms requires --cloud-pose and a positive --pose-window")
    elif not 0 <= args.pose_wait_ms <= 10_000:
        p.error("--pose-wait-ms must be between 0 and 10000")
    if args.pose_grace_ms is not None and not (
        args.cloud_pose
        and args.pose_window
        and 0 <= args.pose_grace_ms <= args.pose_wait_ms
    ):
        p.error(
            "--pose-grace-ms requires windowed cloud pose and 0 <= grace <= --pose-wait-ms"
        )
    if args.sessions in (18, 36) and not args.cloud_pose:
        p.error("18 and 36 sessions require --cloud-pose and all 36 cameras")
    if args.pose_diameter is not None:
        if not args.cloud_pose or (
            args.sessions != 4
            and not (args.pose_diameter == 512 and args.sessions == 3)
            and not (args.pose_diameter == 384 and args.sessions == 8)
        ):
            p.error(
                "--pose-diameter requires --cloud-pose and --sessions 4 (or 3 at 512, 8 at 384)"
            )
    if not 0 <= args.forklift_anchor_weight <= 1 or (
        not args.cloud_pose and args.forklift_anchor_weight != 0.27
    ):
        p.error("--forklift-anchor-weight must be in [0, 1] and requires --cloud-pose")
    if args.forklift_model_id and (
        not args.cloud_pose
        or args.pose_diameter
        or args.forklift_model_id == args.model_id
    ):
        p.error(
            "--forklift-model-id requires --cloud-pose, a distinct model, and no --pose-diameter"
        )
    if args.forecast_hz and (not args.live or args.publisher_check):
        p.error("--forecast-hz requires live tracking")
    if args.forecast_hz and args.pose_wait_ms >= 1500 and not args.release_when_ready:
        print(
            "Warning: present-time forecasts expire at 1.5 seconds. "
            "With a long pose wait, forecast.jsonl may contain no tracks. "
            "Use live.jsonl for the buffered results.",
            file=sys.stderr,
        )
    if args.compact_pose and (
        not args.cloud_pose or args.pose_diameter or args.forklift_model_id
    ):
        p.error(
            "--compact-pose requires --cloud-pose with one model and separate camera tiles"
        )
    if args.high_quality_uplink and (
        not args.compact_pose
        or args.tracker_connector
        or args.sessions not in (8, None)
    ):
        p.error("--high-quality-uplink requires --compact-pose and eight WHIP jobs")
    if args.tracker_connector and not args.cloud_tracker:
        p.error("--tracker-connector requires --cloud-tracker")
    if args.cloud_tracker and (
        not args.cloud_pose or args.pose_diameter or args.forklift_model_id
    ):
        p.error(
            "--cloud-tracker requires --cloud-pose with one model and separate camera tiles"
        )
    if args.cloud_pose:
        if (
            not args.live
            or (not args.model_id and not args.publisher_check)
            or args.detector not in (None, "rfdetr")
        ):
            p.error("--cloud-pose requires live --model-id and no local detector")
        args.detector = "rfdetr"
    if args.stabilize_people is None:
        args.stabilize_people = args.live
    elif not args.live:
        p.error("--[no-]stabilize-people requires live tracking")
    if args.detector is None:
        args.detector = "split_hybrid" if args.live else "rfdetr"
    if not args.live and args.detector == "split_hybrid":
        p.error("Use labbenchmark for offline split_hybrid")
    if args.live and args.hz is not None:
        p.error("--hz is only for offline v2 comparisons")
    if args.site and (
        not args.live
        or args.start
        or args.cameras != CAMERAS
        or args.fresh_rig
        or args.rebuild
    ):
        p.error(
            "--site takes all views and calibration from the given site file. Use a live run without demo-specific options."
        )
    if args.reid_policy == "events" and not args.cloud_pose:
        p.error("--reid-policy events requires --cloud-pose")
    if args.reid_per_view < 1:
        p.error("--reid-per-view must be positive")
    if args.reid_batch < 1:
        p.error("--reid-batch must be positive")
    if args.seconds is None:
        args.seconds = 10 if args.publisher_check else (120 if args.live else 6)
    if args.inference_cap != 30 and not (
        args.bounded_stream or args.cloud_tracker or args.compact_pose
    ):
        p.error(
            "--inference-cap requires --bounded-stream, --compact-pose or --cloud-tracker"
        )
    if args.stream_cells and not args.bounded_stream:
        p.error("--stream-cells requires --bounded-stream")
    if args.bounded_stream and (
        args.sessions not in (18, 36)
        or args.publisher_check
        or not 1 <= args.seconds <= 120
    ):
        p.error(
            "--bounded-stream requires a live 18 or 36 session run of 1 to 120 seconds"
        )
    if args.start is None:
        args.start = 0 if args.live else 14
    if args.hz is None:
        args.hz = 3
    if args.example and args.hz not in (1, 3):
        p.error("The example covers the full shift at 1 Hz or 3 Hz.")
    offline = sum(
        (
            args.example,
            args.replay,
            args.prepare_only,
            args.local,
            args.detector == "cnn",
        )
    )
    if offline > 1:
        p.error(
            "Choose one of --example, --replay, --prepare-only, --local or --detector cnn."
        )
    if (args.deploy or args.model_id) and offline:
        p.error("--deploy and --model-id require a new Cloud Streaming run.")
    if args.model_id and args.deploy:
        p.error("Choose one of --deploy or --model-id.")
    if args.site and not 1 <= args.seconds <= 3400:
        p.error("Use 1 to 3400 seconds for RTSP previews")
    if not args.site and not 0 <= args.start < args.start + args.seconds <= 120:
        p.error("Use a positive interval within the 120 s shift.")
    if len(args.cameras) != len(set(args.cameras)):
        p.error("Duplicate camera ID.")
    if not offline and not args.publisher_check and not os.getenv("ROBOFLOW_API_KEY"):
        p.error(
            "Set ROBOFLOW_API_KEY or use --example, --local, --detector cnn or --prepare-only."
        )
    return args


def main():
    opts = arguments()
    if opts.publisher_check:
        fetch()
    if opts.site or opts.publisher_check:
        from live import run

        return run(opts)
    needed = ["mesh.npz", "sparse.npz", "twin.blend", "quality.json", "estimates.json"]
    rebuild = (
        opts.rebuild
        or not all((RUN / n).is_file() for n in needed)
        or not calibration_current(RUN)
    )
    if rebuild:
        blender()
    if (
        not (RUN / "videos").exists()
        and shutil.disk_usage(Path(__file__).parent).free < 2_200_000_000
    ):
        raise SystemExit(
            "Free at least 2.2 GB for the video inputs and generated files."
        )
    print("Checking 36 videos against the pinned SHA-256 manifest", flush=True)
    fetch()
    if rebuild:
        solve()
        build()
    print("Calibration:", (RUN / "quality.json").read_text())
    if opts.prepare_only:
        return
    if opts.live:
        from live import run

        return run(opts)
    from viewer import record
    from deploy import release_file, SHA256

    indices = list(
        range(opts.start * 30, (opts.start + opts.seconds) * 30, 30 // opts.hz)
    )
    required = {f"{c}-{j:04}" for c in opts.cameras for j in indices}
    meta = RUN / "cloud-model.json"
    if opts.detector == "cnn":
        data = {}
    elif opts.local:
        from rf import LocalRFDETR

        data = LocalRFDETR(RUN)
    elif opts.example:
        path = release_file(
            RUN,
            "cloud.json.gz",
            "fa12fdf0b709e3abc520a807013a41fe407dfeb0b17c5fd0cd2d93f5df5e8ed2",
        )
        with gzip.open(path) as f:
            data = json.load(f)
    elif opts.replay:
        if not meta.exists() or not (RUN / "cloud.json").exists():
            raise SystemExit(
                "Missing v2 cached predictions. Use --example for the archived demo."
            )
        info = json.loads(meta.read_text())
        if info.get("release") not in (SHA256, None):
            raise SystemExit("Different model release in run/cloud.json.")
        print("Replaying", info["model"])
        data = json.loads((RUN / "cloud.json").read_text())
    if not opts.local and opts.detector != "cnn" and required - data.keys():
        raise SystemExit(
            "Incomplete predictions. Check --start, --seconds, --hz and --cameras against the cloud run."
        )
    (RUN / "tracking-rig.json").unlink(missing_ok=True)
    record(data, opts.cameras, indices, opts.detector, opts.poses)
    if not opts.no_viewer:
        exe = Path(sys.executable).with_name(
            "rerun.exe" if os.name == "nt" else "rerun"
        )
        subprocess.run([str(exe), str(RUN / "warehouse.rrd")], check=True)


if __name__ == "__main__":
    main()
