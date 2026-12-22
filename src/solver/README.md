# The reconstruction

## What Opus 5.6 received

For the original experiment we supplied one synchronized frame per fisheye from an earlier shift and a shared lens estimate (`optics.json`). We explicitly asked for **feature matching and joint bundle adjustment** in the [original brief](original-brief.txt). Opus chose SIFT, wrote the solver and generated the Blender scene. It received no precomputed feature matches, camera poses, solver scripts or simulator geometry. The brief allowed video, but the reconstruction used only the stills and lens estimate.

## Reproduce this warehouse

Follow the [setup instructions](../../README.md#run-the-recorded-warehouse-live). From the repository root, run `uv run --frozen python src/demo.py --prepare-only --rebuild` to recompute the calibration and scene. Omit `--rebuild` to reuse complete cached outputs. No Claude account or Roboflow key is needed for preparation.

[prepare.py](../prepare.py) takes frame zero from each of the 36 public videos and saves it in `run/images/`. It runs the following scripts adapted from that original experiment. This repeatable version uses the earlier warehouse layout as a prior.

- `optics.py` estimates the lens from straight lines as a diagnostic. The default solver uses the specified full 180° circle for this dataset. Check the actual focal length in `quality.json` and the final intrinsics in `estimates.json`. The center uses pixel edges at (512,512), equivalent to OpenCV's (511.5,511.5).
- `layout.json` contains approximate camera locations measured from the earlier reconstruction. It supplies overlap candidates, resolves repeated shelves and anchors the coordinate system. Three ambiguous rack views rely on architectural measurements.
- `s03_upright.py` computes SIFT in five virtual views. `s04_calib.py` filters pairs and calls the robust sparse bundle solver in `s02_solve.py`. The output includes a sparse colored reconstruction. `align.py` registers it to the plan, marks weak views and computes floor homographies. The model uses arbitrary units, with average camera height around eight units.
- `s10_build.py` builds the editable scene using those poses and a warehouse-specific procedural model. Rack spacing, dock positions and fixtures come from calibrated images of this site. Cartons and materials are approximations. The static mesh excludes the illustrative vehicles during export.

This solver expects exactly these fixed, aligned downward cameras. A different building needs new correspondences, scale, orientation and layout. Reprojection error describes accepted matches and does not measure absolute floor accuracy.

## Ask a coding agent to reproduce it

> Follow the top-level README. Keep the supplied 180° fisheye preset (`circle`, `13-recall`). Run the preparation pipeline with `--prepare-only --rebuild`. Check the 36 extracted images, inspect `run/quality.json` for weak cameras and verify `run/twin.blend`, `run/sparse.npz` and `run/estimates.json`. Report which cameras rely on architectural priors. Stop before starting metered previews unless I've authorized them.

To repeat the original open-ended experiment instead, give the agent an isolated directory with just `images/` and `optics.json`, plus the linked brief. The public shift has different moving objects from the earlier experiment. Independent reconstructions can differ.

## Calibration results

We selected the profile with the lowest 90th percentile floor error across 12 validation cameras. See the [69 validation results](validation.csv). A separate set of 12 anchors provided a floor similarity transform for evaluation. The remaining 12 cameras supplied the test measurements below. All cameras contributed images to matching. The split holds back reference geometry for scoring. The solver never reads simulated poses or actor labels.

| First frame, 12 test cameras | Original | Selected |
| --- | ---: | ---: |
| Floor error P90, radius ≤400 px | 35.6 cm | 8.7 cm |
| Floor error P90, radius 400–460 px | 160.8 cm | 23.2 cm |
| Projection error P90 at visible actor positions | 94.9 cm | 19.4 cm |
| Floor error P90 when recalibrating at 90 s, radius ≤400 px | 24.9 cm | 11.0 cm |

The floor grid uses 20-pixel steps from the optical center. The actor test projects known occupied floor positions into the reference camera and back through the estimated camera, so it excludes detector error. The later stills test sensitivity to moving objects at the same site. Neither experiment establishes accuracy in another building.

The selected profile keeps up to 2,600 SIFT features per virtual view, accepts more candidate matches (ratio 0.91 and RANSAC threshold 0.35°), halves the robust loss scales and increases the rotation penalty to 1,200. Much of the gain came from the lens model. On the validation split, changing just the lens reduced grid P90 from 38.8 cm to 10.7 cm. Retuning matching and bundle adjustment brought it to 8.3 cm.

| Offline tracking with fixed Shift 03 detections and OSNet | People IDF1 / switches | Forklifts IDF1 / switches |
| --- | ---: | ---: |
| Original long-line fit + stock matching | 84.41% / 122 | 97.89% / 0 |
| Full circle + stock matching | 92.58% / 6 | 98.57% / 0 |
| Full circle + selected matching | 95.66% / 3 | 98.55% / 0 |

These are retrospective scores for the same two minutes. The fixed-site reference used in the video keeps Shift 02 calibration and scored 95.66% and 98.64%. Live tracking has separate timing and accuracy measurements in the [main README](../../README.md).

## Reproduce the calibration comparison

Run `uv run --frozen python src/demo.py --prepare-only` to obtain the 36 first frames and lens fit. From the root of the repository run

```bash
uv run --frozen python src/solver/sweep.py --output run/sweep --jobs 4
```

This evaluates 23 matching and bundle adjustment profiles under three equidistant lens assumptions. For a quick check, add `--focal long --trials 00-stock` to run only the original solver. Each configuration uses the same frame set, seed, prior layout, camera pairs and alignment. The sweep runs locally. It writes a new `estimates.json`, `sparse.npz` and `quality.json` per run under `run/sweep/<lens>/results/<profile>/`. It leaves the live rig untouched. Reuse the output directory only for trusted local scratch files. Feature extraction and mutual nearest-neighbor candidates are shared across trials with the same lens initialization and SIFT settings. Keep several GB of free space.

- `long` fits the shared focal length from straight segments and fixes it during bundle adjustment.
- `circle` uses the full-circle 180° prior, so `f = image width / π`. This assumes the entire circle exactly fills the image and the lens is equidistant. A physical camera often needs a separate lens calibration.
- `joint` starts with the straight-line estimate and treats focal length as a shared unknown in the camera block of the Schur solve. It restricts the change to 3% from initialization and recomputes rays between rounds.

[profiles.py](profiles.py) lists the actual settings. They vary the upright RootSIFT feature budget and contrast, local contrast enhancement, Lowe ratio, angular inlier threshold, pair support, Cauchy loss and camera rotation prior. `07-rotation-fixed` applies a strong soft penalty. Camera rotations remain free parameters.

The fit residual summarizes accepted matches. A stricter filter can lower the residual while losing coverage. Check `prior_only`, floor accuracy and cross-view tracking before selecting a profile. The released layout supplies architectural priors for F10, F16 and F27 in every trial.


To score the selected rig with the archived 30 Hz observations, follow the [benchmark download instructions](../labbenchmark/README.md#reproduce-from-the-repository-root), then run

```bash
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --rig run/estimates.json
```

After the sweep, substitute `run/sweep/long/results/00-stock/estimates.json` for the original baseline. These commands reproduce tracking metrics locally. The floor errors in the CSV were measured separately using evaluation-only simulator metadata.
