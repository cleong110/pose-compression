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
| **quantize 1/16 px, skeleton delta, zstd-9** | 254 | **8.54** | 15.0 | 71 | 170 | 0.032 px, 0.05 mm |
| quantize 1/16 px, z 1 px, skeleton delta, zstd-9 (default) | 254 | 9.94 | 12.9 | 70 | 170 | x/y 0.032 px, z 0.5 px, 0.05 mm |
| quantize 1/16 px, no image z, skeleton delta, zstd-9 | 254 | 11.9 | 10.7 | 74 | 167 | x/y 0.032 px, z dropped, 0.05 mm |
| quantize 1/4 px, skeleton delta, zstd-9 | 254 | 12.1 | 10.6 | 72 | 174 | 0.125 px, 0.05 mm |
| quantize 1/4 px, z 1 px, skeleton delta, zstd-9 | 254 | 13.1 | 9.8 | 71 | 175 | x/y 0.125 px, z 0.5 px, 0.05 mm |
| quantize 1 px, skeleton delta, zstd-9 | 254 | 18.2 | 7.0 | 76 | 179 | 0.5 px, 0.5 mm |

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
   the hand, the hand with the wrist) takes 30% fewer bytes than plain frame deltas (8.5x against 6.0x).
4. The step size. Each halving of the step costs about one bit per value.
5. **Image z.** At 1/16 px it takes about 28% of the output, for MediaPipe's least reliable dimension (noisy, see
   [sign-vq#3](https://github.com/sign-language-processing/sign-vq/issues/3); Holistic's body z is on a different
   scale from face and hand z, see [mediapipe#3818](https://github.com/google-ai-edge/mediapipe/issues/3818)).
   `QuantizedPoseCodec` therefore defaults to `image_z_step=1.0` (1 px after scaling by width: 9.9x). Pass
   `image_z_step=None` to use the x/y step, or `drop_image_z=True` to store no image z (11.9x). SignCLIP and the
   segmentation model take z as input, so check a downstream task before dropping it.

Things that did not pay off: higher zstd levels (19 against 9: +3%, 11x slower to encode), DCT over 1 s chunks (FAST-style),
per-clip PCA, x265 on a coordinate grid, and smoothing before quantizing (2-3% at 24-30 fps, 7-9% at 60 fps:
most frame-to-frame change at these frame rates is real motion, not jitter).

Reproduce:

```bash
pip install -e ".[report,fetch]"
python scripts/fetch_osb_sample.py results/osb-2026-12/sample.csv data/osb
python -m pose_compression.benchmark data/osb --out fast.csv --codecs fast
python -m pose_compression.benchmark data/osb --files results/osb-2026-12/slow_subsample.txt --out slow.csv --codecs slow
python -m pose_compression.report fast.csv slow.csv --out report.md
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
