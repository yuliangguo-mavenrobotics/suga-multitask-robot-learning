import json
from pathlib import Path

import av
import numpy as np
import pytest

from suga.abc_data import STATE_ACTION, VIDEO, TaskData, training_quantiles
from suga.recipe import CAMERAS, FPS, IMAGE_HEIGHT, IMAGE_WIDTH, JOINT_DIM


@pytest.fixture
def abc_task(tmp_path: Path) -> Path:
    """Write public-format train and validation episodes with different joint ranges."""
    for split, base in (("train_sim", 0), ("val_sim", 10_000)):
        episode = tmp_path / split / f"episode_{split}"
        episode.mkdir(parents=True)
        frames = 6
        meta = {
            "num_steps": frames,
            "fps": FPS,
            "image_height": IMAGE_HEIGHT,
            "image_width": IMAGE_WIDTH,
            "cameras": CAMERAS,
        }
        (episode / "episode_metadata.json").write_text(json.dumps(meta))
        rows = np.broadcast_to(np.arange(frames)[:, None], (frames, 2 * JOINT_DIM)).astype("<f8").copy()
        rows += base
        rows[:, JOINT_DIM:] += 30
        rows.tofile(episode / STATE_ACTION)
        with av.open(str(episode / VIDEO), "w") as clip:
            stream = clip.add_stream("mpeg4", rate=FPS)
            stream.width = IMAGE_WIDTH
            stream.height = 3 * IMAGE_HEIGHT
            stream.pix_fmt = "yuv420p"
            for step in range(frames):
                image = np.zeros((3, IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
                for camera in range(3):
                    image[camera, ..., camera] = 60 + 30 * step
                video_frame = av.VideoFrame.from_ndarray(image.reshape(-1, IMAGE_WIDTH, 3), format="rgb24")
                for packet in stream.encode(video_frame):
                    clip.mux(packet)
            for packet in stream.encode():
                clip.mux(packet)
    return tmp_path


def test_official_layout_seeks_exact_frame_and_never_crosses_boundary(abc_task: Path) -> None:
    data = TaskData.open(abc_task, horizon=3, probe_limit=1, seed=2)
    frame, state, actions = data.train[0].sample(3, 3)
    colors = frame[:, IMAGE_HEIGHT // 2, IMAGE_WIDTH // 2].astype(int)
    np.testing.assert_allclose(np.diag(colors), [150, 150, 150], atol=10)
    assert colors.trace() > colors.sum() * 0.9
    np.testing.assert_array_equal(state, 3)
    np.testing.assert_array_equal(actions[:, 0], [33, 34, 35])
    with pytest.raises(IndexError, match="boundary"):
        data.train[0].sample(4, 3)


def test_held_out_episodes_do_not_contribute_to_stats_and_overlap_is_rejected(abc_task: Path) -> None:
    data = TaskData.open(abc_task, horizon=3, probe_limit=1, seed=2)
    assert data.probe[0].rows()[0, 0] == 10_000
    assert training_quantiles([data]).max() < 36
    data.probe[0].path.rename(data.probe[0].path.with_name(data.train[0].path.name))
    with pytest.raises(ValueError, match="both train_sim and val_sim"):
        TaskData.open(abc_task, horizon=3, probe_limit=1, seed=2)
