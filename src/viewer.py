"""Write a self-contained Rerun recording with editable 3D and camera views."""

import json

import cv2 as cv
import numpy as np
import rerun as rr
import rerun.blueprint as bp

from cloud import read_frames
from labinputs.detector import plane
from pose import FORKLIFT_EDGES, PERSON_EDGES, PoseEstimator
from prepare import RUN
from tracking import ASSETS, Detector, Tracker

BLUE = [80, 197, 255]
GOLD = [255, 182, 44]
MINT = [132, 255, 206]
NAVY = [9, 18, 28]
FEATURED = ["F06", "F09", "F04", "F19", "F35", "F15"]


def site_bounds(site):
    """Extend the floor by the tracker's 3.3-height coverage radius on each side."""
    centers = np.array([c["C"] for c in site])
    x, y, _ = (centers.min(0) + centers.max(0)) / 2
    width, depth = np.ptp(centers[:, :2], axis=0) + 6.8 * np.median(centers[:, 2])
    return x, y, width, depth


def blueprint(cams, *, site=None, live=False):
    def camera(name):
        return bp.Spatial2DView(name=name, origin="/fisheyes/" + name, background=NAVY)

    def scene(name, eye, target, contents):
        return bp.Spatial3DView(
            name=name,
            origin="/world",
            background=NAVY,
            contents=contents,
            line_grid=False,
            eye_controls=bp.EyeControls3D(
                position=eye, look_target=target, eye_up=[0, 0, 1]
            ),
        )

    overview = scene(
        "Warehouse",
        [42, -105, 118],
        [5, -14, 0],
        ["$origin/mesh", "$origin/tracks/**", "$origin/actors/**"],
    )
    closeup = scene(
        "Receiving",
        [25, -68, 33],
        [20, -38, 0],
        ["$origin/mesh", "$origin/tracks/**", "$origin/actors/**"],
    )
    sparse = scene(
        "SIFT landmarks",
        [40, -99, 116],
        [0, -3, 1],
        ["$origin/landmarks", "$origin/cameras"],
    )
    views = bp.Tabs(overview, closeup, sparse, active_tab=0)
    if site is not None:
        # Fit a generic floor view to the calibrated camera centers.
        x, y, width, depth = site_bounds(site)
        distance = max(width, depth)
        views = scene(
            "Site",
            [x, y - distance * 0.65, distance * 1.15],
            [x, y, 0],
            [
                "$origin/floor/**",
                "$origin/cameras",
                "$origin/tracks/**",
                "$origin/actors/**",
            ],
        )
    first = [c for c in FEATURED if c in cams]
    rest = [c for c in cams if c not in first]
    slots = first + rest[: 6 - len(first)]
    tabs = [
        bp.Tabs(
            *(
                camera(n)
                for n in [c] + rest
                if n == c
                or n in rest
                and n not in slots
                and rest.index(n) % len(slots) == i
            ),
            active_tab=0,
        )
        for i, c in enumerate(slots)
    ]
    if len(tabs) >= 4:
        layout = bp.Horizontal(
            bp.Vertical(*tabs[:3]),
            views,
            bp.Vertical(*tabs[3:]),
            column_shares=[1, 3.45, 1],
        )
    else:
        layout = bp.Horizontal(views, bp.Vertical(*tabs), column_shares=[3, 1])
    return bp.Blueprint(
        layout,
        bp.TimePanel(
            timeline="shift", state="Collapsed", loop_mode="Off" if live else "All"
        ),
        bp.BlueprintPanel(state="Hidden"),
        bp.SelectionPanel(state="Hidden"),
        auto_views=False,
        auto_layout=False,
    )


def static(rig, *, run=RUN, custom_site=False):
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for kind in ("people", "lifts"):
        with np.load(ASSETS / (kind + ".npz")) as mesh:
            rr.log(
                "world/actors/" + kind,
                rr.Mesh3D(
                    vertex_positions=mesh["xyz"],
                    triangle_indices=mesh["tri"],
                    vertex_colors=mesh["colors"],
                ),
                static=True,
            )
    if custom_site:
        x, y, width, depth = site_bounds(rig)
        rr.log(
            "world/floor",
            rr.Boxes3D(
                centers=[[x, y, -0.1]],
                sizes=[[width, depth, 0.2]],
                colors=[[83, 103, 123]],
                fill_mode="Solid",
            ),
            static=True,
        )
        left, right = x - width / 2, x + width / 2
        low, high = y - depth / 2, y + depth / 2
        spacing = max(width, depth) / 20
        lines = [
            [[u, low, 0.015], [u, high, 0.015]]
            for u in np.arange(left + spacing, right, spacing)
        ] + [
            [[left, v, 0.015], [right, v, 0.015]]
            for v in np.arange(low + spacing, high, spacing)
        ]
        rr.log(
            "world/floor/grid",
            rr.LineStrips3D(
                lines, colors=[110, 129, 147], radii=rr.Radius.ui_points(0.5)
            ),
            static=True,
        )
    else:
        with np.load(run / "mesh.npz") as mesh:
            rr.log(
                "world/mesh",
                rr.Mesh3D(vertex_positions=mesh["xyz"], vertex_colors=mesh["colors"]),
                static=True,
            )
        with np.load(run / "sparse.npz") as cloud:
            rr.log(
                "world/landmarks",
                rr.Points3D(cloud["xyz"], colors=cloud["colors"], radii=0.21),
                static=True,
            )
    rr.log(
        "world/cameras",
        rr.Points3D(
            [c["C"] for c in rig],
            labels=[f"F{int(c.get('cam', i)):02}" for i, c in enumerate(rig)],
            radii=0.65,
            colors=[197, 150, 255],
        ),
        static=True,
    )


def headings(rig, poses):
    """Average projected rear-to-front directions, even if a truck is reversing."""
    directions = {}
    for pose in poses:
        if not pose.hit.vehicle:
            continue
        cam = rig[int(pose.hit.camera[1:])]
        wheels = plane({"D": [0.0] * 4, **cam}, pose.xy[1:5])
        vector = wheels[2:].mean(0) - wheels[:2].mean(0)
        norm = np.linalg.norm(vector)
        if norm > 1e-5:
            key = pose.hit.identity
            directions[key] = directions.get(key, 0) + pose.score * vector / norm
    return directions


def world(tracks, directions):
    positions = []
    colors = []
    labels = []
    trails = []
    stroke = []
    for tr in tracks:
        positions.append([*tr.xy, 3.3 if tr.vehicle else 2.25])
        colors.append(GOLD if tr.vehicle else BLUE)
        labels.append(str(tr.identity))
        if len(tr.trail) > 1:
            trails.append([[*p, 0.16] for _, p in tr.trail])
            stroke.append(colors[-1])
    if not tracks:
        rr.log("world/tracks", rr.Clear(recursive=True))
    elif not trails:
        rr.log("world/tracks/paths", rr.Clear(recursive=False))
    for vehicle, kind in enumerate(("people", "lifts")):
        group = [tr for tr in tracks if tr.vehicle == vehicle]
        translations = [[*tr.xy, 0.02] for tr in group]
        rotations = [
            rr.RotationAxisAngle(
                axis=[0, 0, 1],
                radians=float(
                    np.arctan2(*directions.get(tr.identity, tr.velocity)[::-1])
                ),
            )
            for tr in group
        ]
        rr.log(
            "world/actors/" + kind,
            rr.InstancePoses3D(
                translations=translations or [[0, 0, 0]],
                rotation_axis_angles=rotations
                or [rr.RotationAxisAngle(axis=[0, 0, 1], radians=0.0)],
                scales=[[1.0, 1.0, 1.0] if group else [0.0, 0.0, 0.0]],
            ),
        )
    if not tracks:
        return
    rr.log(
        "world/tracks/markers",
        rr.Points3D(
            positions,
            colors=colors,
            radii=rr.Radius.ui_points(5.5),
            labels=labels,
            show_labels=False,
        ),
    )
    if trails:
        rr.log(
            "world/tracks/paths",
            rr.LineStrips3D(trails, colors=stroke, radii=rr.Radius.ui_points(1.6)),
        )


def skeletons(path, estimates):
    joints, joint_colors, sizes = [], [], []
    segments, colors, widths = [], [], []
    origins, vectors = [], []
    for p in estimates:
        vehicle = p.hit.vehicle
        color = GOLD if vehicle else BLUE
        edges = FORKLIFT_EDGES if vehicle else PERSON_EDGES
        segments.extend(p.xy[list(edge)] for edge in edges)
        colors.extend([color] * len(edges))
        widths.extend([1.45 if vehicle else 0.9] * len(edges))
        # Skip the virtual floor anchor and the dense facial landmarks.
        pts = p.xy[1:] if vehicle else p.xy[[0, *range(5, 17)]]
        joints.extend(pts)
        joint_colors.extend(
            [[255, 216, 115] if vehicle else [172, 231, 255]] * len(pts)
        )
        sizes.extend([2.4 if vehicle else 1.55] * len(pts))
        if vehicle:
            rear, front = p.xy[1:3].mean(0), p.xy[3:5].mean(0)
            origins.append(rear)
            vectors.append(front - rear)
    if not origins:
        rr.log(path + "/heading", rr.Clear(recursive=False))
    if not segments:
        for name in ("outline", "bones", "joints"):
            rr.log(path + "/" + name, rr.Clear(recursive=False))
        return
    for layer, radius, color, order in [
        ("outline", np.asarray(widths) + 0.8, NAVY, 10),
        ("bones", widths, colors, 11),
    ]:
        rr.log(
            path + "/" + layer,
            rr.LineStrips2D(segments, colors=color, radii=radius, draw_order=order),
        )
    rr.log(
        path + "/joints",
        rr.Points2D(joints, colors=joint_colors, radii=sizes, draw_order=12),
    )
    if origins:
        rr.log(
            path + "/heading",
            rr.Arrows2D(
                origins=origins, vectors=vectors, radii=2.4, colors=MINT, draw_order=15
            ),
        )


def label_groups(hits, fitted, previous=frozenset()):
    """Keep small camera tiles legible. Rerun still exposes hidden IDs on hover."""
    taken = []
    groups = {True: [], False: []}
    # Keep older identities stable as people enter or leave a busy aisle.
    for h in sorted(
        hits, key=lambda h: (h.identity not in previous, not h.vehicle, h.identity)
    ):
        p = fitted.get(h.identity)
        x, y = h.pixel
        if p is not None:
            y = p.xy[:, 1].max() + 6
        # Rerun places the label below the anchor. Reserve its screen area at
        # a tile width of ~225 pixels. Don't cover a neighboring skeleton.
        # Use distinct show/hide thresholds to avoid flapping at a boundary.
        margin = 18 if h.identity in previous else 0
        clear = (
            y < 934 + margin
            and all(
                abs(x - u) >= 126 - margin or abs(y - v) >= 92 - margin
                for u, v in taken
            )
            and all(
                other is h
                or abs(x - other.pixel[0]) >= 78 - margin
                or not y + 12 + margin < other.pixel[1] < y + 102 - margin
                for other in hits
            )
        )
        if clear:
            taken.append((x, y))
        groups[bool(clear)].append((h, [x, y] if clear else h.pixel, 0.1 if p else 9))
    return groups


def feed(cam, img, hits, estimates, previous=frozenset()):
    path = "fisheyes/" + cam
    rr.log(
        path + "/image",
        rr.EncodedImage(contents=img, media_type="image/jpeg")
        if isinstance(img, bytes)
        else rr.Image(cv.cvtColor(img, cv.COLOR_BGR2RGB)).compress(jpeg_quality=88),
    )
    path += "/tracks"
    skeletons(path, estimates)
    fitted = {p.hit.identity: p for p in estimates}
    groups = label_groups(hits, fitted, previous)
    for visible, group in groups.items():
        if not group:
            rr.log(path + ("/ids" if visible else "/hover"), rr.Clear(recursive=False))
            continue
        objects, points, radii = zip(*group)
        rr.log(
            path + ("/ids" if visible else "/hover"),
            rr.Points2D(
                points,
                radii=radii,
                colors=[GOLD if h.vehicle else BLUE for h in objects],
                labels=[str(h.identity) for h in objects],
                show_labels=visible,
                draw_order=20,
            ),
        )

    return {h.identity for h, _, _ in groups[True]}


def keypoints(p):
    return dict(
        camera=p.hit.camera,
        id=p.hit.identity,
        kind="forklift" if p.hit.vehicle else "person",
        score=round(p.score, 5),
        xy=p.xy.round(3).tolist(),
        visibility=None if p.visibility is None else p.visibility.round(4).tolist(),
    )


def record(data, cams, indices, detector_mode="rfdetr", poses="all"):
    if poses not in ("all", "forklifts", "off"):
        raise ValueError(f"Invalid pose selection {poses}")
    rig = json.loads((RUN / "estimates.json").read_text())
    detector = Detector(detector_mode)
    estimator = PoseEstimator(rig, people=poses == "all") if poses != "off" else None
    tracker = Tracker()
    rr.init("Warehouse twin", strict=True)
    rr.save(RUN / "warehouse.rrd", default_blueprint=blueprint(cams))
    static(rig)
    streams = {cam: read_frames(RUN, cam, indices) for cam in cams}
    summary = []
    landmarks = []
    for index in indices:
        t = index / 30
        rr.set_time("shift", duration=t)
        images = {}
        groups = {}
        for cam in cams:
            j, img = next(streams[cam])
            assert j == index
            images[cam] = img
            groups[cam] = detector.detect(
                cam,
                rig[int(cam[1:])],
                img,
                data(img)
                if callable(data)
                else data[f"{cam}-{index:04}"]
                if detector_mode != "cnn"
                else [],
            )
        tracks = tracker.update([h for g in groups.values() for h in g], t)
        frame_poses = []
        for cam in cams:
            visible = [h for h in groups[cam] if h.identity]
            estimates = (
                estimator.predict(images[cam], rig[int(cam[1:])], visible)
                if estimator and visible
                else []
            )
            frame_poses.extend(estimates)
            feed(cam, images[cam], visible, estimates)
        world(tracks, headings(rig, frame_poses))
        landmarks.append(
            json.dumps(
                dict(frame=index, poses=[keypoints(p) for p in frame_poses]),
                separators=(",", ":"),
            )
        )
        summary.append(
            dict(
                frame=index,
                tracks=[
                    dict(
                        id=tr.identity,
                        kind="forklift" if tr.vehicle else "person",
                        xy=tr.xy.tolist(),
                        views=[
                            h.camera
                            for g in groups.values()
                            for h in g
                            if h.identity == tr.identity
                        ],
                        cloud_views=[
                            h.camera
                            for g in groups.values()
                            for h in g
                            if not callable(data)
                            and h.identity == tr.identity
                            and h.cloud
                        ],
                    )
                    for tr in tracks
                ],
            )
        )
    rr.disconnect()
    (RUN / "tracks.json").write_text(json.dumps(summary, indent=1))
    (RUN / "keypoints.json").write_text("[" + ",\n".join(landmarks) + "]")
    print("Saved", RUN / "warehouse.rrd", flush=True)
