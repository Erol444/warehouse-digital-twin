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
        help="Use hosted single-stage RF-DETR keypoints or RF-DETR + RF-Pose for floor contacts and overlays. Requires --model-id.",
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
        default=800,
        help="Maximum wait after a cloud pose fusion window ends, in milliseconds (0-800).",
    )
    p.add_argument(
        "--pose-window",
        type=int,
        choices=(0, 5, 10, 15),
        default=10,
        help="Source frames per cloud pose fusion window at 30 FPS. Zero selects the low-delay synchronizer.",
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
        default="auto",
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
        default="periodic",
        help="Rotate through cameras or use OSNet on new, ambiguous and returning people with a 5 s refresh.",
    )
    p.add_argument(
        "--reid-batch", type=int, default=4, help="Maximum cameras per OSNet update"
    )
    p.add_argument(
        "--sessions",
        type=int,
        choices=(1, 2, 3, 4, 8),
        help="Concurrent Cloud Streaming jobs. Defaults to eight for 36 cameras, up to four otherwise.",
    )
    p.add_argument(
        "--reid-per-view",
        type=int,
        default=4,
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
    if args.publisher_check and (
        not args.live or args.site or args.deploy or args.rebuild
    ):
        p.error(
            "--publisher-check only supports the demo recordings without deployment or reconstruction"
        )
    if not 0 <= args.pose_wait_ms <= 800:
        p.error("--pose-wait-ms must be between 0 and 800")
    if args.pose_wait_ms != 800 and not (args.cloud_pose and args.pose_window):
        p.error("--pose-wait-ms requires --cloud-pose and a positive --pose-window")
    if args.pose_diameter is not None:
        if not args.cloud_pose or (
            args.sessions != 4
            and not (args.pose_diameter == 512 and args.sessions == 3)
            and not (args.pose_diameter == 384 and args.sessions == 8)
        ):
            p.error(
                "--pose-diameter requires --cloud-pose and --sessions 4 (or 3 at 512, 8 at 384)"
            )
    if args.cloud_pose:
        if (
            not args.live
            or (not args.model_id and not args.publisher_check)
            or args.detector not in (None, "rfdetr")
        ):
            p.error("--cloud-pose requires live --model-id and no local detector")
        args.detector = "rfdetr"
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
