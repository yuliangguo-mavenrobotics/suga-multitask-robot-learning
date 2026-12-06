import numpy as np

from suga.eval import pack_cameras, rollout
from suga.recipe import CAMERAS, IMAGE_HEIGHT, IMAGE_SHAPE, IMAGE_WIDTH, JOINT_DIM


class CountingEnv:
    def __init__(self) -> None:
        self.executed: list[float] = []

    def obs(self) -> dict[str, int]:
        return {"frame": len(self.executed)}

    def step_one(self, action: np.ndarray) -> None:
        self.executed.append(float(action[0]))

    def evaluate(self) -> dict[str, float | bool]:
        success = len(self.executed) >= 10
        return {"reward": len(self.executed) / 10, "success": success, "ever_success": success}


def test_rtc_plans_early_and_only_executes_each_committed_row_once() -> None:
    env = CountingEnv()
    observations: list[int] = []
    prefixes: list[list[float] | None] = []

    def infer(obs: dict, prefix: np.ndarray | None, chunk: int) -> np.ndarray:
        observations.append(obs["frame"])
        prefixes.append(None if prefix is None else prefix[:, 0].tolist())
        fresh = np.broadcast_to(np.arange(chunk * 4, chunk * 4 + 6)[:, None], (6, JOINT_DIM))
        return fresh if prefix is None else np.concatenate((prefix, fresh), axis=0)

    result = rollout(env, env.obs(), infer, chunks=4, execute=4, prefix=2)
    assert observations == [0, 2, 6]
    assert prefixes == [None, [2, 3], [6, 7]]
    assert env.executed == list(range(10))
    assert result["steps"] == 10 and result["success"]


def test_simulator_chw_views_match_training_camera_order() -> None:
    obs = {
        "images": {
            cam: np.full((3, IMAGE_HEIGHT, IMAGE_WIDTH), i, dtype=np.uint8)
            for i, cam in reversed(list(enumerate(CAMERAS)))
        }
    }
    packed = pack_cameras(obs)
    assert packed.shape == IMAGE_SHAPE
    np.testing.assert_array_equal(packed[:, 0, 0, 1], [0, 1, 2])
