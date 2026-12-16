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
    limbs = [(0, 1), (1, 2), (0, 3), (3, 4)][: max(n - 1, 0)]  # a small branching chain
    return PoseHeaderComponent(name=name, points=points, limbs=limbs, colors=[(255, 0, 0)], point_format="XYZC")


@pytest.fixture
def pose_bytes() -> bytes:
    rng = np.random.default_rng(0)
    header = PoseHeader(
        version=0.2,
        dimensions=PoseHeaderDimensions(width=1920, height=1080, depth=1000),
        components=[_component("POSE_LANDMARKS", 5), _component("POSE_WORLD_LANDMARKS", 5)],
    )
    frames = 40
    # Units as pose-format writes MediaPipe Holistic: image x, y in pixels and z unscaled
    # (fractions of width); world x, y multiplied by width and height, world z in metres.
    image = np.cumsum(rng.normal(0, [2, 2, 0.002], (frames, 1, 5, 3)), axis=0) + [960, 540, 0]
    world = np.cumsum(rng.normal(0, 0.005, (frames, 1, 5, 3)), axis=0) * [1920, 1080, 1]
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


@pytest.mark.parametrize("predictor", ["none", "delta", "parent"])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("zigzag", [False, True])
@pytest.mark.parametrize("image_step", [1 / 16, 1.0])
def test_quantized_codec_error_is_within_half_a_step(
    pose_bytes: bytes, predictor: str, shuffle: bool, zigzag: bool, image_step: float
) -> None:
    codec = QuantizedPoseCodec(
        image_step=image_step,
        world_step=1e-4,
        image_z_step=None,
        predictor=predictor,
        shuffle=shuffle,
        zigzag=zigzag,
    )
    original = Pose.read(pose_bytes)
    errors = compare(original, codec.load(codec.encode(pose_bytes)))
    # errors are in pixels (z converted with the image width) and metres;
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


def test_zigzag_round_trips_int32_extremes() -> None:
    from pose_compression.codecs import _unzigzag, _zigzag

    a = np.array([0, -1, 1, -2, 2, 2**31 - 1, -(2**31)], dtype=np.int32)
    assert np.array_equal(_unzigzag(_zigzag(a)), a)
    assert list(_zigzag(a[:5]).view(np.uint32)) == [0, 1, 2, 3, 4]


def test_steps_follow_pose_format_units(pose_bytes: bytes) -> None:
    from pose_compression.codecs import coordinate_steps

    header = Pose.read(pose_bytes).header
    steps = coordinate_steps(header, image_step=1 / 16, world_step=1e-4)
    np.testing.assert_allclose(steps[0], [1 / 16, 1 / 16, 1 / 16 / 1920])  # image: px, px, width-normalized z
    np.testing.assert_allclose(steps[5], [1e-4 * 1920, 1e-4 * 1080, 1e-4])  # world: m*width, m*height, m


def test_quantized_codec_keeps_image_z_precision(pose_bytes: bytes) -> None:
    original = Pose.read(pose_bytes)
    codec = QuantizedPoseCodec(image_step=1.0, image_z_step=None)
    loaded = codec.load(codec.encode(pose_bytes))
    z_err = np.abs(np.ma.getdata(original.body.data)[..., :5, 2] - np.ma.getdata(loaded.body.data)[..., :5, 2])
    valid = ~np.ma.getmaskarray(original.body.data)[..., :5, 0]
    assert z_err[valid].max() * 1920 <= 0.5 + 1e-3


def test_skeleton_tree_orders_parents_before_children(pose_bytes: bytes) -> None:
    from pose_compression.codecs import skeleton_tree

    parent, levels = skeleton_tree(Pose.read(pose_bytes).header)
    assert list(parent[:5]) == [-1, 0, 1, 0, 3]
    done = set(np.flatnonzero(parent < 0))
    for level in levels:
        assert all(parent[i] in done for i in level)
        done.update(level.tolist())
    assert done == set(range(len(parent)))


def test_skeleton_tree_attaches_disconnected_limb_groups_to_point_0() -> None:
    from pose_compression.codecs import skeleton_tree

    # Like MediaPipe's body pose: head (0-2) and torso (3-5) share no limb; 6 has none.
    component = PoseHeaderComponent(
        name="POSE_LANDMARKS",
        points=[f"p{i}" for i in range(7)],
        limbs=[(0, 1), (1, 2), (3, 4), (4, 5)],
        colors=[(255, 0, 0)],
        point_format="XYZC",
    )
    header = PoseHeader(version=0.2, dimensions=PoseHeaderDimensions(1, 1, 1), components=[component])
    parent, _ = skeleton_tree(header)
    assert list(parent) == [-1, 0, 1, 0, 3, 4, -1]


@pytest.mark.parametrize("z_step", [None, 1.0, 4.0])
def test_image_z_step_bounds_z_error_only(pose_bytes: bytes, z_step: float | None) -> None:
    codec = QuantizedPoseCodec(image_step=1 / 16, image_z_step=z_step)
    original = Pose.read(pose_bytes)
    loaded = codec.load(codec.encode(pose_bytes))
    a = np.ma.getdata(original.body.data)[..., :5, :]
    b = np.ma.getdata(loaded.body.data)[..., :5, :]
    valid = ~np.ma.getmaskarray(original.body.data)[..., :5, 0]
    xy_err = np.abs(a[..., :2] - b[..., :2])[valid].max()
    z_err = np.abs(a[..., 2] - b[..., 2])[valid].max() * 1920
    assert xy_err <= 1 / 32 + 1e-3
    assert z_err <= (1 / 16 if z_step is None else z_step) / 2 + 1e-3


def test_default_z_step_is_one_pixel_and_named() -> None:
    assert QuantizedPoseCodec().image_z_step == 1.0
    assert "-z1px" in QuantizedPoseCodec().name
    assert "px-z" not in QuantizedPoseCodec(image_z_step=None).name
    assert "px-z" not in QuantizedPoseCodec(image_step=1.0).name


def test_drop_image_z_zeroes_image_z_and_keeps_the_rest(pose_bytes: bytes) -> None:
    codec = QuantizedPoseCodec(drop_image_z=True)
    original = Pose.read(pose_bytes)
    loaded = codec.load(codec.encode(pose_bytes))
    a = np.ma.getdata(original.body.data)
    b = np.ma.getdata(loaded.body.data)
    valid = ~np.ma.getmaskarray(original.body.data)[..., 0]
    assert np.all(b[..., :5, 2] == 0)  # image z gone
    assert np.abs(a[..., :5, :2] - b[..., :5, :2])[valid[..., :5]].max() <= 1 / 32 + 1e-3
    world_z_err = np.abs(a[..., 5:, 2] - b[..., 5:, 2])[valid[..., 5:]].max()
    assert world_z_err <= 1e-4 / 2 + 1e-6  # world z kept
    assert "-noz" in codec.name


def _swinging_pose(amplitude: float) -> bytes:
    """Two points whose x jumps between +amplitude and -amplitude px every frame."""
    component = PoseHeaderComponent(
        name="POSE_LANDMARKS", points=["a", "b"], limbs=[(0, 1)], colors=[(255, 0, 0)], point_format="XYZC"
    )
    header = PoseHeader(version=0.2, dimensions=PoseHeaderDimensions(1920, 1080, 1), components=[component])
    data = np.zeros((6, 1, 2, 3), dtype=np.float32)
    data[:, 0, :, 0] = (amplitude * np.array([1, -1, 1, -1, 1, -1]))[:, None]
    data[:, 0, 1, 1] = 0.3
    buffer = io.BytesIO()
    Pose(header, NumPyPoseBody(fps=25, data=data, confidence=np.ones((6, 1, 2), np.float32))).write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("predictor", ["delta", "parent"])
def test_step_finer_than_float32_resolution_is_refused(predictor: str) -> None:
    # 1500 px at 1e-6 px per step would overflow int32 frame deltas; 1e-4 px is below float32's
    # resolution at 1500 px. Either way the codec must refuse rather than return wrong coordinates.
    for step in (1e-6, 1e-4):
        with pytest.raises(OverflowError):
            QuantizedPoseCodec(image_step=step, predictor=predictor).encode(_swinging_pose(1500))


@pytest.mark.parametrize("predictor", ["delta", "parent"])
def test_large_swings_round_trip_at_a_fine_step(predictor: str) -> None:
    raw = _swinging_pose(1500)
    codec = QuantizedPoseCodec(image_step=1 / 1024, predictor=predictor)
    loaded = codec.load(codec.encode(raw))
    err = np.abs(np.ma.getdata(loaded.body.data) - np.ma.getdata(Pose.read(raw).body.data))[..., :2]
    assert err.max() <= 1 / 2048 + 1e-6
