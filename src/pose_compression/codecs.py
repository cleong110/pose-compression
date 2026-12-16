"""Codecs for .pose files.

Every codec turns the bytes of a ``.pose`` file into a compressed blob and loads
that blob back as a :class:`pose_format.Pose`. Measuring "blob to Pose" keeps the
comparison fair between general-purpose compressors (decompress, then
``Pose.read``) and pose-aware codecs (decode straight to arrays).
"""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import struct
from collections import deque
from dataclasses import dataclass, field
from typing import ClassVar, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
import pyzstd
from pose_format import Pose
from pose_format.numpy import NumPyPoseBody
from pose_format.pose_header import PoseHeader
from pose_format.utils.reader import BufferReader

__all__ = [
    "Codec",
    "RawCodec",
    "GzipCodec",
    "Bz2Codec",
    "XzCodec",
    "ZstdCodec",
    "QuantizedPoseCodec",
    "header_bytes",
]


@runtime_checkable
class Codec(Protocol):
    """A way of storing a .pose file."""

    name: str
    lossless: bool

    def encode(self, pose_bytes: bytes) -> bytes:
        """Compress the bytes of a .pose file."""
        ...

    def load(self, blob: bytes) -> Pose:
        """Load a Pose from a compressed blob."""
        ...


class _ByteCodec:
    """Base for lossless general-purpose compressors over the whole file."""

    name: str
    lossless: ClassVar[bool] = True

    def compress(self, data: bytes) -> bytes:
        raise NotImplementedError

    def decompress(self, blob: bytes) -> bytes:
        raise NotImplementedError

    def encode(self, pose_bytes: bytes) -> bytes:
        return self.compress(pose_bytes)

    def load(self, blob: bytes) -> Pose:
        return Pose.read(self.decompress(blob))


@dataclass(frozen=True)
class RawCodec(_ByteCodec):
    """No compression: the .pose file as it is. The baseline."""

    name: str = "raw"

    def compress(self, data: bytes) -> bytes:
        return data

    def decompress(self, blob: bytes) -> bytes:
        return blob


@dataclass(frozen=True)
class GzipCodec(_ByteCodec):
    level: int = 6
    name: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", f"gzip-{self.level}")

    def compress(self, data: bytes) -> bytes:
        return gzip.compress(data, compresslevel=self.level, mtime=0)

    def decompress(self, blob: bytes) -> bytes:
        return gzip.decompress(blob)


@dataclass(frozen=True)
class Bz2Codec(_ByteCodec):
    level: int = 9
    name: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", f"bz2-{self.level}")

    def compress(self, data: bytes) -> bytes:
        return bz2.compress(data, compresslevel=self.level)

    def decompress(self, blob: bytes) -> bytes:
        return bz2.decompress(blob)


@dataclass(frozen=True)
class XzCodec(_ByteCodec):
    preset: int = 6
    name: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", f"xz-{self.preset}")

    def compress(self, data: bytes) -> bytes:
        return lzma.compress(data, preset=self.preset)

    def decompress(self, blob: bytes) -> bytes:
        return lzma.decompress(blob)


@dataclass(frozen=True)
class ZstdCodec(_ByteCodec):
    level: int = 3
    name: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", f"zstd-{self.level}")

    def compress(self, data: bytes) -> bytes:
        return pyzstd.compress(data, self.level)

    def decompress(self, blob: bytes) -> bytes:
        return pyzstd.decompress(blob)


def header_bytes(pose: Pose) -> bytes:
    """Serialize a pose header exactly as pose-format writes it."""
    buffer = io.BytesIO()
    pose.header.write(buffer)
    return buffer.getvalue()


def unit_scale(header: PoseHeader) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Per-(point, dim) factor from stored value to a physical unit, and a world-component mask.

    Follows how pose-format writes MediaPipe Holistic (``utils/holistic.py``):

    * image components store x, y in pixels but z *unscaled* (MediaPipe's normalized
      depth, roughly in units of image width), so ``z * width`` is in pixels;
    * ``*WORLD*`` components store x and y multiplied by width and height, and z in
      metres, so ``x / width``, ``y / height`` and ``z`` are metres.

    Image components come out in pixels, world components in metres.
    """
    width = float(header.dimensions.width or 1)
    height = float(header.dimensions.height or 1)
    dims = header.num_dims()
    scales, world = [], []
    for component in header.components:
        is_world = "WORLD" in component.name.upper()
        scale = np.ones(dims)
        if is_world:
            scale[0] = 1 / width
            if dims > 1:
                scale[1] = 1 / height
        elif dims > 2:
            scale[2] = width
        scales.extend([scale] * len(component.points))
        world.extend([is_world] * len(component.points))
    return np.asarray(scales), np.asarray(world)


def coordinate_steps(
    header: PoseHeader, image_step: float, world_step: float, image_z_step: float | None = None
) -> npt.NDArray[np.float64]:
    """Quantization step per (point, dim) in stored units.

    ``image_step`` px for image x and y, ``image_z_step`` px-equivalent for image z
    (``image_step`` if None), ``world_step`` m for world components.
    """
    scale, world = unit_scale(header)
    physical = np.where(world[:, None], world_step, image_step) * np.ones(scale.shape)
    if image_z_step is not None and scale.shape[1] > 2:
        physical[~world, 2] = image_z_step
    return physical / scale


def _byte_shuffle(a: npt.NDArray[np.int32]) -> bytes:
    """Group byte k of every value together, so the high (mostly zero) bytes form long runs."""
    return np.ascontiguousarray(a.view(np.uint8).reshape(-1, a.itemsize).T).tobytes()


def _zigzag(a: npt.NDArray[np.int32]) -> npt.NDArray[np.int32]:
    """Map signed to unsigned (0, -1, 1, -2, ... -> 0, 1, 2, 3, ...): small magnitudes keep zero high bytes."""
    return ((a << 1) ^ (a >> 31)).view(np.int32)


def _unzigzag(z: npt.NDArray[np.int32]) -> npt.NDArray[np.int32]:
    u = z.view(np.uint32)
    return ((u >> 1).view(np.int32)) ^ -(u & 1).view(np.int32)


def _byte_unshuffle(b: bytes, dtype: npt.DTypeLike, count: int) -> npt.NDArray:
    itemsize = np.dtype(dtype).itemsize
    planes = np.frombuffer(b, dtype=np.uint8).reshape(itemsize, count)
    return np.ascontiguousarray(planes.T).view(dtype).reshape(count)


# Blob layout (all little-endian):
#   magic b"PQZ2", float fps, uint32 frames, uint16 people, uint32 header_len,
#   float64 image_step, float64 world_step, uint8 predictor, uint8 flags (bit 0 shuffle, bit 1 zigzag),
#   header bytes, float64 step per (point, dim) as used (so decoding needs no unit conventions),
#   then one zstd frame holding: confidence as uint8 (frames, people, points), then the coordinate stream.
_MAGIC = b"PQZ2"
_PREAMBLE = struct.Struct("<4sfIHIddBB")
_PREDICTORS = ("none", "delta", "parent")
_CHUNK = 4096  # frames quantized at a time
# Coordinates are float32 (24-bit significand). A quantized value of 2**23 or more means the step is
# finer than the data's own resolution, so the half-step error bound could not hold; refusing it also
# keeps frame deltas and parent residuals (at most 4x larger) far inside int32.
_MAX_QUANTUM = 2**23

# Where each MediaPipe Holistic sub-skeleton hangs off the body pose: (component, point) of the parent
# of its point 0. Components not listed (and unknown formats) start a tree of their own.
_ATTACH = {
    "FACE_LANDMARKS": ("POSE_LANDMARKS", 0),  # nose
    "LEFT_HAND_LANDMARKS": ("POSE_LANDMARKS", 15),  # left wrist
    "RIGHT_HAND_LANDMARKS": ("POSE_LANDMARKS", 16),  # right wrist
}


def skeleton_tree(header: PoseHeader) -> tuple[npt.NDArray[np.int64], list[npt.NDArray[np.int64]]]:
    """A spanning tree over all points, from a breadth-first walk of each component's limbs.

    Limb subgraphs that point 0 does not reach are attached to point 0; points with no
    limbs at all stay roots.

    Returns each point's parent (-1 for roots) and the points grouped by depth, so that
    every parent sits in an earlier group than its children.
    """
    offsets, offset = {}, 0
    for component in header.components:
        offsets[component.name] = offset
        offset += len(component.points)
    parent = np.full(offset, -1, dtype=np.int64)
    for component in header.components:
        base, n = offsets[component.name], len(component.points)
        neighbours: dict[int, list[int]] = {i: [] for i in range(n)}
        for a, b in component.limbs:
            neighbours[a].append(b)
            neighbours[b].append(a)
        if component.name in _ATTACH and _ATTACH[component.name][0] in offsets:
            target, point = _ATTACH[component.name]
            parent[base] = offsets[target] + point
        # Walk from point 0; a limb subgraph the walk cannot reach (MediaPipe's body pose
        # is three: head, mouth, torso with limbs) hangs off point 0 by its lowest point.
        seen: set[int] = set()
        for root in range(n):
            if root in seen:
                continue
            if root > 0 and neighbours[root]:
                parent[base + root] = base
            seen.add(root)
            queue = deque([root])
            while queue:
                u = queue.popleft()
                for v in sorted(neighbours[u]):
                    if v not in seen:
                        seen.add(v)
                        parent[base + v] = base + u
                        queue.append(v)
    depth = np.zeros(offset, dtype=np.int64)
    for i in range(offset):  # follow parents to the root; trees are shallow
        j, d = i, 0
        while parent[j] >= 0:
            j, d = parent[j], d + 1
        depth[i] = d
    levels = [np.flatnonzero(depth == d) for d in range(1, int(depth.max(initial=0)) + 1)]
    return parent, levels


@dataclass(frozen=True)
class QuantizedPoseCodec:
    """Fixed-point quantization, optional temporal prediction, then zstd.

    * Coordinates are rounded to ``image_step`` (pixels) or ``world_step`` (metres,
      for ``*WORLD*`` components), per dimension; see :func:`unit_scale` for how
      pose-format's units map to pixels and metres. Max error is half a step (plus
      float32 rounding of the loaded values). A step finer than the coordinates' own
      float32 resolution raises OverflowError.
    * Image z gets its own step, ``image_z_step`` (in pixels after scaling z by the
      image width; None means ``image_step``). MediaPipe's z is noisy
      (sign-language-processing/sign-vq#3) and Holistic's body z is on a different
      scale from face and hand z (google-ai-edge/mediapipe#3818); at 1/16 px it takes
      about 28% of the output, so the default is 1 px. ``drop_image_z=True`` stores
      no image z at all (it loads as 0): the most compact option, for uses that only
      need x and y. World z is kept either way.
    * Masked points are encoded as a hold of the previous frame's value, so they
      cost almost nothing; the mask is restored from confidence (pose-format masks
      exactly the points whose confidence is 0).
    * Confidence is stored in 8 bits; any positive value maps to at least 1, so the
      mask round-trips exactly.
    * ``predictor="delta"`` stores frame-to-frame differences per trajectory.
      ``predictor="parent"`` stores each point's frame-to-frame difference minus its
      parent joint's (see :func:`skeleton_tree`): fingers move with the hand, the hand
      with the wrist, so most of the motion is shared.
    * ``zigzag`` maps signed values to unsigned, so small negative numbers do not fill
      the high bytes with 0xFF. Without it, byte shuffling after a delta predictor
      works against you.
    """

    image_step: float = 1 / 16
    world_step: float = 1e-4
    image_z_step: float | None = 1.0
    drop_image_z: bool = False
    predictor: str = "delta"
    shuffle: bool = True
    zigzag: bool = True
    zstd_level: int = 19
    lossless: ClassVar[bool] = False
    name: str = field(init=False)

    def __post_init__(self) -> None:
        if self.predictor not in _PREDICTORS:
            raise ValueError(f"predictor must be one of {_PREDICTORS}, got {self.predictor!r}")
        if self.image_step <= 0 or self.world_step <= 0 or (self.image_z_step is not None and self.image_z_step <= 0):
            raise ValueError("quantization steps must be positive")
        step = f"{self.image_step:g}px"
        if self.drop_image_z:
            step += "-noz"
        elif self.image_z_step is not None and self.image_z_step != self.image_step:
            step += f"-z{self.image_z_step:g}px"
        object.__setattr__(
            self,
            "name",
            f"quant-{step}-{self.predictor}{'-zz' if self.zigzag else ''}{'-shuf' if self.shuffle else ''}"
            f"-zstd{self.zstd_level}",
        )

    def encode(self, pose_bytes: bytes) -> bytes:
        return self.encode_pose(Pose.read(pose_bytes))

    def residuals(self, pose: Pose) -> npt.NDArray[np.int32]:
        """The integers this codec stores for the coordinates, (frames, people, points, dims).

        Quantized coordinates after the predictor (and before zigzag, shuffling and zstd).
        """
        body = pose.body
        # float32 keeps memory down on long videos; coordinates / step stay well inside
        # float32's exact-integer range for any sensible step.
        held = np.array(np.ma.getdata(body.data), dtype=np.float32)
        mask = np.ma.getmaskarray(body.data)[..., 0]
        frames = held.shape[0]

        # Hold masked points at their last valid value (0 before the first one).
        held[0][mask[0]] = 0
        for t in range(1, frames):
            held[t][mask[t]] = held[t - 1][mask[t]]

        steps = coordinate_steps(pose.header, self.image_step, self.world_step, self.image_z_step)
        if self.drop_image_z and held.shape[-1] > 2:
            _, world = unit_scale(pose.header)
            held[:, :, ~world, 2] = 0  # stored as a constant 0, which costs next to nothing
        q = np.empty(held.shape, dtype=np.int32)
        for start in range(0, frames, _CHUNK):  # float64 division, in chunks to bound memory
            chunk = np.round(held[start : start + _CHUNK] / steps[None, None])
            if np.abs(chunk).max(initial=0) >= _MAX_QUANTUM:
                raise OverflowError(
                    "quantization step is finer than the float32 resolution of the coordinates; use a larger step"
                )
            q[start : start + _CHUNK] = chunk
        del held
        if self.predictor in ("delta", "parent"):
            q = np.diff(q, axis=0, prepend=np.zeros_like(q[:1]))
        if self.predictor == "parent":
            parent, _ = skeleton_tree(pose.header)
            child = np.flatnonzero(parent >= 0)
            q[:, :, child] -= q[:, :, parent[child]]
        return q

    def encode_pose(self, pose: Pose) -> bytes:
        body = pose.body
        q = self.residuals(pose)
        frames, people, _, _ = q.shape
        mask = np.ma.getmaskarray(body.data)[..., 0]
        steps = coordinate_steps(pose.header, self.image_step, self.world_step, self.image_z_step)
        # Point-major: each trajectory is contiguous.
        stream = np.ascontiguousarray(q.transpose(1, 2, 3, 0)).reshape(-1)
        if self.zigzag:
            stream = _zigzag(stream)

        conf = np.asarray(body.confidence, dtype=np.float64)
        conf_q = np.clip(np.round(conf * 255), 0, 255).astype(np.uint8)
        conf_q[(conf > 0) & (conf_q == 0)] = 1
        conf_q[mask] = 0

        payload = conf_q.tobytes() + (_byte_shuffle(stream) if self.shuffle else stream.tobytes())
        head = header_bytes(pose)
        preamble = _PREAMBLE.pack(
            _MAGIC,
            float(body.fps),
            frames,
            people,
            len(head),
            self.image_step,
            self.world_step,
            _PREDICTORS.index(self.predictor),
            int(self.shuffle) | int(self.zigzag) << 1,
        )
        return preamble + head + steps.astype("<f8").tobytes() + pyzstd.compress(payload, self.zstd_level)

    def load(self, blob: bytes) -> Pose:
        magic, fps, frames, people, head_len, image_step, world_step, predictor, flags = _PREAMBLE.unpack_from(blob)
        if magic != _MAGIC:
            raise ValueError("not a quantized pose blob")
        offset = _PREAMBLE.size
        header = PoseHeader.read(BufferReader(blob[offset : offset + head_len]))
        offset += head_len
        points = header.total_points()
        dims = header.num_dims()
        steps = np.frombuffer(blob, dtype="<f8", count=points * dims, offset=offset).reshape(points, dims)
        payload = pyzstd.decompress(blob[offset + steps.nbytes :])

        n_conf = frames * people * points
        conf = np.frombuffer(payload, dtype=np.uint8, count=n_conf).reshape(frames, people, points)
        count = n_conf * dims
        raw = payload[n_conf:]
        shuffle, zigzag = bool(flags & 1), bool(flags & 2)
        stream = _byte_unshuffle(raw, np.int32, count) if shuffle else np.frombuffer(raw, np.int32, count)
        if zigzag:
            stream = _unzigzag(stream)
        q = stream.reshape(people, points, dims, frames).transpose(3, 0, 1, 2).astype(np.int64)
        if _PREDICTORS[predictor] == "parent":
            parent, levels = skeleton_tree(header)
            for level in levels:  # parents are restored before their children
                q[:, :, level] += q[:, :, parent[level]]
        if _PREDICTORS[predictor] in ("delta", "parent"):
            q = np.cumsum(q, axis=0)

        data = (q * steps[None, None]).astype(np.float32)
        confidence = conf.astype(np.float32) / 255
        data[confidence == 0] = 0
        return Pose(header, NumPyPoseBody(fps=fps, data=data, confidence=confidence))
