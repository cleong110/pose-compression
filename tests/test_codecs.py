from __future__ import annotations

import io

import numpy as np
import pytest
from pose_format import Pose
from pose_format.numpy import NumPyPoseBody
from pose_format.pose_header import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions

from pose_compression.benchmark import compare
from pose_compression.codecs import (
    Bz2Codec,
    GzipCodec,
    QuantizedPoseCodec,
    RawCodec,
    XzCodec,
    ZstdCodec,
)


def _component(name: str, n: int) -> PoseHeaderComponent:
    points = [f"p{i}" for i in range(n)]
    return PoseHeaderComponent(name=name, points=points, limbs=[], colors=[(255, 0, 0)], point_format="XYZC")


@pytest.fixture
def pose_bytes() -> bytes:
    rng = np.random.default_rng(0)
    header = PoseHeader(
        version=0.2,
        dimensions=PoseHeaderDimensions(width=1920, height=1080, depth=1000),
        components=[_component("POSE_LANDMARKS", 5), _component("POSE_WORLD_LANDMARKS", 5)],
    )
    frames = 40
    image = np.cumsum(rng.normal(0, 2, (frames, 1, 5, 3)), axis=0) + [960, 540, 0]
    world = np.cumsum(rng.normal(0, 0.005, (frames, 1, 5, 3)), axis=0)
    data = np.concatenate([image, world], axis=2).astype(np.float32)
    confidence = rng.uniform(0, 1, (frames, 1, 10)).astype(np.float32)
    confidence[5:12, :, 2] = 0  # a gap: masked points
    confidence[0, 0, 0] = 1e-4  # tiny but positive: must stay unmasked
    buffer = io.BytesIO()
    Pose(header, NumPyPoseBody(fps=25, data=data, confidence=confidence)).write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("codec", [RawCodec(), GzipCodec(6), Bz2Codec(9), XzCodec(6), ZstdCodec(3)], ids=str)
def test_lossless_codecs_round_trip_bytes(codec, pose_bytes: bytes) -> None:
    blob = codec.encode(pose_bytes)
    assert codec.decompress(blob) == pose_bytes
    loaded = codec.load(blob)
    assert compare(Pose.read(pose_bytes), loaded)["image_max_err"] == 0


@pytest.mark.parametrize("predictor", ["none", "delta"])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("image_step", [1 / 16, 1.0])
def test_quantized_codec_error_is_within_half_a_step(
    pose_bytes: bytes, predictor: str, shuffle: bool, image_step: float
) -> None:
    codec = QuantizedPoseCodec(image_step=image_step, world_step=1e-4, predictor=predictor, shuffle=shuffle)
    original = Pose.read(pose_bytes)
    errors = compare(original, codec.load(codec.encode(pose_bytes)))
    # float32 storage of the reconstruction adds a little on top of the half step
    assert errors["image_max_err"] <= image_step / 2 + 1e-3
    assert errors["world_max_err"] <= 1e-4 / 2 + 1e-6
    assert errors["mask_equal"]
    assert errors["conf_max_err"] <= 1 / 255


def test_quantized_codec_keeps_header_and_fps(pose_bytes: bytes) -> None:
    codec = QuantizedPoseCodec()
    original = Pose.read(pose_bytes)
    loaded = codec.load(codec.encode(pose_bytes))
    assert loaded.body.fps == original.body.fps
    assert [c.name for c in loaded.header.components] == [c.name for c in original.header.components]
    assert loaded.header.dimensions.width == original.header.dimensions.width


def test_quantized_codec_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        QuantizedPoseCodec(predictor="cubic")
    with pytest.raises(ValueError):
        QuantizedPoseCodec(image_step=0)
