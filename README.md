# pose-compression
![File size vs frame count](pose_compression_file_size_vs_frames.png)
Can we improve context window and/or reduce computation/hard drive space for pose-based Sign Language Processing by leveraging compression schemes? 

I'm curious to investigate whether we can compress [.pose files](https://pose-format.readthedocs.io/), and then do our sign-language processing _on those compressed files_. Figuring out how to compress them would also be useful just for saving hard drive space - a typical .pose is much larger than the .mp4 it came from. 

## Benchmark: Open Sign Bibles (December 2026)

254 MediaPipe Holistic `.pose` files (21.8 GB), 15 drawn at random from each of the 17 language subsets of
[bible-nlp/sign-bibles](https://huggingface.co/datasets/bible-nlp/sign-bibles) (one West Bengal sample has no pose
file). Slow codecs ran on 3 files per subset (51 files, 4.4 GB). Every lossless codec gave back the exact bytes;
every lossy one kept the mask exactly. Errors cover all three dimensions, in pixels for image landmarks (z converted
with the image width) and millimetres for world landmarks. Unless the row says otherwise, image z uses the same step
as x and y.

| codec | files | ratio (total) | bits/point/frame | encode MB/s | load MB/s | max error |
|:--|--:|--:|--:|--:|--:|:--|
| raw `.pose` | 254 | 1.00 | 128 | | 2240 | |
| gzip-6 | 254 | 1.53 | 83.8 | 44 | 189 | lossless |
| zstd-3 | 254 | 1.53 | 83.8 | 413 | 515 | lossless |
| zstd-19 | 51 | 1.53 | 83.4 | 4.5 | 378 | lossless |
| xz-6 | 51 | 1.79 | 71.6 | 2.9 | 51 | lossless |
| quantize 1/16 px, frame delta, zstd-9 | 254 | 6.00 | 21.3 | 107 | 209 | 0.032 px, 0.05 mm |
| **quantize 1/16 px, skeleton delta, zstd-9** | 254 | **8.72** | 14.7 | 64 | 154 | 0.032 px, 0.05 mm |
| quantize 1/16 px, z 1 px, skeleton delta, zstd-9 (default) | 254 | 10.2 | 12.6 | 65 | 158 | x/y 0.032 px, z 0.5 px, 0.05 mm |
| quantize 1/16 px, no image z, skeleton delta, zstd-9 | 254 | 12.2 | 10.5 | 70 | 161 | x/y 0.032 px, z dropped, 0.05 mm |
| quantize 1/4 px, skeleton delta, zstd-9 | 254 | 12.4 | 10.3 | 65 | 159 | 0.125 px, 0.05 mm |
| quantize 1/4 px, z 1 px, skeleton delta, zstd-9 | 254 | 13.5 | 9.5 | 67 | 164 | x/y 0.125 px, z 0.5 px, 0.05 mm |
| quantize 1 px, skeleton delta, zstd-9 | 254 | 19.0 | 6.8 | 68 | 164 | 0.5 px, 0.5 mm |

"load" is compressed blob to `Pose` object, so for gzip/zstd it includes `Pose.read`. Throughput is per core,
with three files processed in parallel on a 4-core machine. The full table (with ablations), per-language ratios
and raw per-file results are in [`results/osb-2026-12/`](results/osb-2026-12/).

What matters, in order:

1. **Quantize per dimension in physical units.** pose-format stores MediaPipe image x/y in pixels but image z
   *unscaled* (fractions of the image width), and world x/y multiplied by width/height (world z in metres).
   `coordinate_steps` maps every (point, dim) to a step in pixels or metres.
2. **Zigzag before byte shuffling.** Without it, small negative deltas fill the high bytes with 0xFF and
   delta coding loses to no prediction at all (4.2x against 4.9x; with zigzag, 6.0x).
3. **Skeleton prediction.** Storing each joint's frame-to-frame motion minus its parent joint's (fingers move with
   the hand, the hand with the wrist) takes 31% fewer bytes than plain frame deltas (8.7x against 6.0x).
4. The step size. Each halving of the step costs about one bit per value.
5. **Image z.** At 1/16 px it takes about 29% of the output, for MediaPipe's least reliable dimension (noisy, see
   [sign-vq#3](https://github.com/sign-language-processing/sign-vq/issues/3); Holistic's body z is on a different
   scale from face and hand z, see [mediapipe#3818](https://github.com/google-ai-edge/mediapipe/issues/3818)).
   `QuantizedPoseCodec` therefore defaults to `image_z_step=1.0` (1 px after scaling by width: 10.2x). Pass
   `image_z_step=None` to use the x/y step, or `drop_image_z=True` to store no image z (12.2x). SignCLIP and the
   segmentation model take z as input, so check a downstream task before dropping it.

Things that did not pay off: higher zstd levels (19 against 9: +3%, 13x slower to encode), DCT over 1 s chunks (FAST-style),
per-clip PCA, x265 on a coordinate grid, and smoothing before quantizing (2-3% at 24-30 fps, 7-9% at 60 fps:
most frame-to-frame change at these frame rates is real motion, not jitter).

### Figures

Made by [`scripts/make_figures.py`](scripts/make_figures.py) from the results above and one clip (Estonian Sign
Language, Mark 14:3-9, 25 fps).

**What each predictor stores.** The codec never stores positions directly. With frame deltas it stores how far each
point moved since the last frame; with the skeleton predictor it stores how much *more* it moved than its parent
joint. For a fingertip most motion is the whole hand moving, so the residual is far smaller, and smaller integers
take fewer bytes after zstd.

![Fingertip x position, its frame delta, and its skeleton residual over 4 seconds](docs/figures/technique_signals.png)

**The skeleton.** Parents come from a breadth-first walk of each component's limbs from point 0. Hands hang off the
body-pose wrists and the face off the nose. MediaPipe's body limbs form three separate groups (head, mouth, and
torso with arms and legs); groups the walk can't reach hang off point 0, so shoulder, elbow and wrist form a chain.

![One frame with parent-to-child arrows on the upper body and both hands](docs/figures/skeleton_tree.png)

**Why zigzag.** Byte shuffling stores all lowest bytes together, then all second bytes, and so on, so zstd sees
long runs of zeros in the high bytes. A delta of -1 in two's complement is 0xFFFFFFFF, which ruins those runs;
zigzag maps 0, -1, 1, -2, ... to 0, 1, 2, 3, ... so small magnitudes keep their high bytes zero.

![Compressed size of each byte plane of the frame-delta stream, with and without zigzag](docs/figures/zigzag_byte_planes.png)

**Each step, cumulative.** Quantizing does most of the work; delta coding only helps once zigzag is on; the skeleton
predictor and a coarser image z each add a further step.

![Compression ratio after each step, from raw to no image z](docs/figures/ablation_ladder.png)

**Precision against size.** Max error is half the step. The gap between the delta and skeleton curves holds at
every step size.

![Compression ratio against x/y step for frame delta, skeleton, and skeleton with 1 px z](docs/figures/ratio_vs_step.png)

**Speed.** General-purpose compressors either run fast and barely shrink the file (zstd, gzip) or run slowly for
a little more (xz). The pose-aware codecs are both smaller and fast enough; zstd-19 on top buys 3% for 13x the time.

![Compression ratio against encode throughput, log scale](docs/figures/ratio_vs_speed.png)

**By language.** The ranking holds in every OSB subset. The three 60 fps subsets (ins, sqs, nsp) compress best,
since consecutive frames are closer together.

![Per-language compression ratio for zstd-3, frame delta and skeleton with 1 px z](docs/figures/ratio_by_language.png)

**Smoothing.** A Savitzky-Golay filter before quantizing saves 2-3% (window 5) at 24-30 fps and 7-9% at 60 fps, and
changes the poses. Not worth it as a default.

![Size saved by smoothing against frame rate](docs/figures/smoothing_vs_fps.png)

### Which points move together

[`scripts/joint_motion.py`](scripts/joint_motion.py) measures, for every pair of image points, the correlation of
their frame-to-frame velocity (x and y separately, then averaged), over frames where both are detected. Per-file
group summaries for all 254 files are in
[`results/osb-2026-12/joint_motion.csv.gz`](results/osb-2026-12/joint_motion.csv.gz).

![Correlation heatmaps of velocity and skeleton residuals, for face, arm and hand points of one clip](docs/figures/joint_correlation_heatmap.png)

The same velocity heatmap with its blocks explained, then close-ups of the face, the arm chain and the right hand:

![Velocity correlation heatmap with numbered callouts on its blocks](docs/figures/joint_correlation_annotated.png)

![Detail panels: face points by group, shoulder-elbow-wrist, and the right hand by finger](docs/figures/joint_correlation_details.png)

![Per-file mean correlation by point group, before and after the skeleton predictor](docs/figures/joint_correlation_groups.png)

Medians across files:

| points | velocity | skeleton residual |
|:--|--:|--:|
| face mesh, within | 0.87 | 0.05 |
| palm (wrist, thumb CMC, four MCPs), within | 0.85-0.87 | -0.03 |
| whole hand, within | 0.78-0.80 | 0.18-0.20 |
| fingertips, within | 0.74-0.76 | 0.37-0.42 |
| hand vs same-side elbow | 0.19-0.27 | -0.03 |
| left hand vs right hand | 0.02 | 0.01 |
| face vs either hand | 0.04-0.05 | 0.00 |

* The two hands move independently, and so do face and hands; points within the face, a palm or a hand move
  together. The skeleton predictor removes nearly all of the shared motion within the face and the palm.
* What it leaves is in the fingers: fingertip residuals still correlate at about 0.4, because a finger curling or
  spreading moves every joint after the knuckle together. Predicting a finger joint's residual from its
  neighbours' (fingers as a group, not one chain at a time) is the obvious next step for the codec.
* At 60 fps, motion within a hand correlates less (0.68-0.72 against 0.79-0.82 at 24-30 fps). Motion per frame is
  smaller, so tracking jitter makes up more of it, which matches smoothing saving more at 60 fps.

![Velocity and skeleton residual of eleven joints over the same four seconds](docs/figures/joint_traces.png)

### Where the bytes go

[`scripts/point_costs.py`](scripts/point_costs.py) estimates what each point costs under the default codec
(1/16 px, z 1 px, skeleton predictor): the order-0 entropy of the integers stored for each point and dimension.
Summed, the estimate comes to 89% of the real compressed size (the rest is confidence and zstd's own overhead), so
it is a fair guide to shares. Per-point means are in
[`results/osb-2026-12/point_costs_summary.csv`](results/osb-2026-12/point_costs_summary.csv).

![Share of the bits by component and dimension, and per point](docs/figures/bits_by_component.png)

![One frame with every point coloured by its bits per frame, with the face and right hand enlarged](docs/figures/bits_per_point_map.png)

* **The face mesh takes 70% of the bits.** Each face point is cheap (about 10 bits per frame against 16 for a hand
  point), but there are 468-478 of them. Hands, the part that matters most for signing, take 10%.
* **The lower body costs 6.5%** (hips, knees, ankles, heels and feet, image and world landmarks), for points that
  are mostly out of frame in OSB videos and estimated anyway.
* x and y take 41% and 40%, z 18% (image z at 1 px, world z at 0.1 mm).
* Within a hand the wrist is the most expensive point (26 bits per frame): it carries the hand's motion relative
  to the body-pose wrist, which a second detector tracks.

So the biggest remaining lever is the face: fewer face points (pose-format's `reduce_holistic` keeps the contours),
or predicting the mesh from a few anchor points. See #7.

### Predicting points from their neighbours

[`scripts/neighbour_prediction.py`](scripts/neighbour_prediction.py) runs three experiments on 102 files (6 per
language), fitting on half and testing on the other half (split by file). Results:
[`results/osb-2026-12/neighbour_prediction.json`](results/osb-2026-12/neighbour_prediction.json).

![Hand PCA, face rebuilt from anchors, hand points rebuilt from the rest](docs/figures/neighbour_prediction.png)

![One held-out frame: real face mesh, the same face rebuilt from 40 anchors, and the error per point](docs/figures/face_from_anchors_example.png)

In this typical frame (median error 0.9 px on a face about 290 px wide) the rebuilt mesh sits on the real one almost
everywhere. The worst points are the mouth corners (up to 9 px), which move independently with mouthing, so a lossy
face codec would want a few anchors more around the mouth.

* **Hand synergies.** Four components cover 90% of a hand's frame-to-frame motion (mostly the whole hand moving).
  After the skeleton predictor, 12-13 of 42 are needed: what is left is spread over many small finger motions.
* **Lossless: predict a hand point's residual from the hand's earlier points** (a linear map fitted on the
  training files, which the decoder can repeat). Saves 12% of the hand bits, about 1% of the file: the pinky
  knuckle gains most (18 to 10 bits per frame, from its neighbours' knuckles). Not worth the complexity alone.
* **Lossy: rebuild the face mesh from K anchor points** (a linear map on positions relative to the nose tip). With
  40 anchors the other 428 points come back within 0.6 px (median) and 2.4 px (95th percentile); with 160, 0.35
  and 1.2 px. Since the face is 70% of the coordinate bits, storing 40 of 468 face points would cut those bits by about
  60% (an estimate from the entropy shares, not a measured file size), at that error. A lossless version would store the anchors plus the (small) rebuild error.
* **Lossy: drop one hand point and rebuild it from the rest of the hand.** The middle finger joints (I3, M3, R3, P3,
  M1, R1) come back within about 1.1-1.3 px median; fingertips and the thumb do not (2.4-5.8 px median, 8-16 px at
  the 95th percentile). Dropping points from the hands would save little and cost accuracy where signing needs it.

Reproduce:

```bash
pip install -e ".[report,fetch,figures]"
python scripts/fetch_osb_sample.py results/osb-2026-12/sample.csv data/osb
python -m pose_compression.benchmark data/osb --out fast.csv --codecs fast
python -m pose_compression.benchmark data/osb --files results/osb-2026-12/slow_subsample.txt --out slow.csv --codecs slow
python -m pose_compression.report fast.csv slow.csv --out report.md
python scripts/make_figures.py results/osb-2026-12 "data/osb/eso/eso_the_bible_in_estonian_sign_language_mrk_14_3-9.pose-mediapipe.pose"
python scripts/joint_motion.py clip "data/osb/eso/eso_the_bible_in_estonian_sign_language_mrk_14_3-9.pose-mediapipe.pose"
python scripts/joint_motion.py corpus data/osb --out joint_motion.csv --figures docs/figures
python scripts/point_costs.py data/osb --out point_costs.csv.gz --summary point_costs_summary.csv \
    --frame-pose "data/osb/eso/eso_the_bible_in_estonian_sign_language_mrk_14_3-9.pose-mediapipe.pose" --figures docs/figures
python scripts/neighbour_prediction.py data/osb --out neighbour_prediction.json --figures docs/figures --face-example
```

## Compression schemes to try:

### General Compression Algorithms
General file compression algorithms make a good baseline. I've found that simply using [`pyzstd`](https://github.com/Rogdham/pyzstd) works fastest and saves 30-50% hard drive space, though I did also ![try others](compress_files_with_standard_algorithms.py). Turns out .xz can get them a bit smaller but at the cost of taking _forever_.

### Video Compression

* Video compression. Quite a simple idea: create a visualization of the .pose file, modified so every point has a different color, maybe use one of the RGB channels for depth. Let .mp4 handle the compression. Later, read back the coordinates of the various shapes to recover joint positions.

### Trajectory compression algorithms
Trajectory compression algorithms like Douglas-Peucker, SQUISH-E, and so forth

### Topological algorithms like Mapper that work on point clouds
* https://mapperinteractive.github.io/
* https://www.quantmetry.com/blog/topological-data-analysis-with-mapper/
* https://giotto-ai.github.io/gtda-docs/latest/notebooks/mapper_quickstart.html

### Adaptive Resonance Theory?
I'm told that ART networks can be used for clustering and unsupervised learning, as well as things like [image compression](https://www.spiedigitallibrary.org/journals/Journal-of-Electronic-Imaging/volume-14/issue-2/023009/Adaptive-technique-for-image-compression-based-on-vector-quantization-using/10.1117/1.1901678.short).

Some code: 
* https://github.com/NiklasMelton/AdaptiveResonanceLib has a library, pip installable, with some simple examples. 
* ACIL group does various ART work: https://github.com/NiklasMelton/AdaptiveResonanceLib
