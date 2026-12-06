"""Read public ABC sim_224 episodes directly: no conversion or dataset service."""

import json
from concurrent.futures import Executor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from numpy.typing import NDArray

from suga.recipe import CAMERAS, FPS, IMAGE_HEIGHT, IMAGE_SHAPE, IMAGE_WIDTH, JOINT_DIM

STATE_ACTION = "states_actions.bin"
VIDEO = "combined_camera-images-rgb.mp4"

FloatArray = NDArray[np.float32]
Images = NDArray[np.uint8]


@dataclass(frozen=True)
class Episode:
    """Paths and frame count for an official ABC episode."""

    path: Path
    frames: int

    @classmethod
    def open(cls, path: Path) -> "Episode":
        """Check the public joint, camera-order and time-grid contract."""
        meta = json.loads((path / "episode_metadata.json").read_text())
        frames = int(meta["num_steps"])
        if (
            frames < 1
            or meta["fps"] != FPS
            or tuple(meta["cameras"]) != CAMERAS
            or (meta["image_height"], meta["image_width"]) != (IMAGE_HEIGHT, IMAGE_WIDTH)
        ):
            raise ValueError(f"{path}: expected a 30 Hz ABC sim_224 episode with top/left/right RGB.")
        expected = frames * 2 * JOINT_DIM * np.dtype("<f8").itemsize
        if (path / STATE_ACTION).stat().st_size != expected or not (path / VIDEO).is_file():
            raise ValueError(f"{path}: missing video or state/action rows do not match metadata.")
        return cls(path, frames)

    def rows(self) -> NDArray[np.float64]:
        """Map the (state, commanded action) rows without copying the whole episode."""
        return np.memmap(self.path / STATE_ACTION, mode="r", dtype="<f8", shape=(self.frames, 2 * JOINT_DIM))

    def sample(self, start: int, horizon: int) -> tuple[Images, FloatArray, FloatArray]:
        """Read one observation and a complete action chunk in the same episode."""
        if start < 0 or start + horizon > self.frames:
            raise IndexError("Action chunk would cross an episode boundary.")
        rows = self.rows()
        return (
            decode_frame(self.path / VIDEO, start),
            rows[start, :JOINT_DIM].astype(np.float32),
            rows[start : start + horizon, JOINT_DIM:].astype(np.float32),
        )


def decode_frame(path: Path, frame_index: int) -> Images:
    """Seek to the preceding keyframe, then decode the exact 30 Hz RGB frame."""
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        time_base = stream.time_base
        if time_base is None:
            raise ValueError(f"{path}: video has no time base.")
        origin = stream.start_time or 0
        if frame_index:
            pts = origin + int(Fraction(frame_index, FPS) / time_base)
            clip.seek(pts, stream=stream, backward=True)
        for frame in clip.decode(stream):
            if frame.pts is None:
                continue
            index = round((frame.pts - origin) * time_base * FPS)
            if index < frame_index:
                continue
            if index != frame_index:
                break
            image = frame.to_ndarray(format="rgb24")
            if image.shape != (len(CAMERAS) * IMAGE_HEIGHT, IMAGE_WIDTH, 3):
                raise ValueError(f"{path}: unexpected combined image shape {image.shape}.")
            return np.asarray(image.reshape(IMAGE_SHAPE), dtype=np.uint8)
    raise ValueError(f"{path}: could not decode frame {frame_index} on the ABC time grid.")


@dataclass
class TaskData:
    """Separate training and held-out probe pools for a task."""

    train: list[Episode]
    probe: list[Episode]

    @classmethod
    def open(
        cls, root: Path, horizon: int, probe_limit: int, seed: int, train_limit: int | None = None
    ) -> "TaskData":
        """Use only the official train split for updates and val split for probes."""
        if not (root / "train_sim").is_dir():
            root = root / "sim"
        train = sorted((root / "train_sim").glob("episode_*"))
        probe = sorted((root / "val_sim").glob("episode_*"))
        if {p.name for p in train} & {p.name for p in probe}:
            raise ValueError(f"{root}: an episode appears in both train_sim and val_sim.")

        def eligible(paths: list[Path], limit: int | None, split_seed: int) -> list[Episode]:
            if limit == 0:
                return []
            if limit is not None and len(paths) > limit:
                order = np.random.default_rng(split_seed).permutation(len(paths))
                paths = [paths[i] for i in order]
            accepted = []
            for path in paths:
                episode = Episode.open(path)
                if episode.frames >= horizon:
                    accepted.append(episode)
                    if len(accepted) == limit:
                        break
            return sorted(accepted, key=lambda ep: ep.path)

        training = eligible(train, train_limit, seed)
        validation = eligible(probe, probe_limit, seed + 1)
        if not training or (probe_limit and not validation):
            raise ValueError(f"{root}: no complete chunks in a required ABC split.")
        return cls(training, validation)


def sample_batch(
    pool: list[Episode], count: int, horizon: int, rng: np.random.Generator, workers: Executor
) -> tuple[Images, FloatArray, FloatArray]:
    """Sample episodes uniformly, then valid chunk starts uniformly within each episode."""
    selected = [pool[i] for i in rng.choice(len(pool), count, replace=count > len(pool))]
    futures = [
        workers.submit(ep.sample, int(rng.integers(ep.frames - horizon + 1)), horizon) for ep in selected
    ]
    images, states, actions = zip(*(f.result() for f in futures), strict=True)
    return np.stack(images), np.stack(states), np.stack(actions)


def training_quantiles(datasets: list[TaskData]) -> FloatArray:
    """Estimate pooled 1st/99th percentiles from evenly spaced training frames."""
    samples = []
    for data in datasets:
        for episode in data.train:
            indices = np.linspace(0, episode.frames - 1, min(32, episode.frames), dtype=np.int64)
            samples.append(episode.rows()[indices].astype(np.float32))
    values = np.concatenate(samples)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite states/actions in training quantile samples.")
    return np.quantile(values, [0.01, 0.99], axis=0).astype(np.float32)
