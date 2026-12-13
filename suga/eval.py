"""Local π0.5 policy server and a thin client for the official ABC simulator."""

import argparse
import io
import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
from numpy.typing import NDArray

from suga.recipe import CAMERAS, FPS, IMAGE_HEIGHT, IMAGE_SHAPE, IMAGE_WIDTH, JOINT_DIM, MODEL_DIM, TASKS

Observation = dict[str, Any]
Joints = NDArray[np.float32]


def pack_cameras(obs: Observation) -> NDArray[np.uint8]:
    """Translate the official simulator's CHW arrays to the raw data's RGB layout."""
    return np.stack([obs["images"][cam] for cam in CAMERAS]).transpose(0, 2, 3, 1)


def rollout(
    env: Any,
    obs: Observation,
    infer: Callable[[Observation, Joints | None, int], Joints],
    *,
    chunks: int,
    execute: int,
    prefix: int,
    on_step: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Execute ABC's 30 Hz joint interface with the reference RTC lead schedule.

    Start fresh. At `execute - prefix`, observe and condition the next plan on
    the still-unexecuted actions. Execute those actions once, in the old window;
    skip their copies at the front of the new plan. Inference is synchronous in
    simulator time so GPU latency cannot change when an observation is taken.
    """
    result = env.evaluate()
    best = float(result["reward"])
    steps = 0
    plan = None
    for chunk in range(chunks):
        if result["ever_success"] or result.get("timeout", False):
            break
        if plan is None:
            plan = infer(obs, None, chunk)
        offset = prefix if chunk > 0 else 0
        window = plan[offset : offset + execute]
        if window.shape != (execute, JOINT_DIM) or not np.isfinite(window).all():
            raise ValueError(f"Bad executable action window: {window.shape}.")
        plan = None
        for i, action in enumerate(window):
            if prefix and i == execute - prefix and chunk + 1 < chunks:
                plan = infer(env.obs(), window[i:].copy(), chunk + 1)
            env.step_one(action)
            steps += 1
            result = env.evaluate()
            best = max(best, float(result["reward"]))
            if on_step is not None:
                on_step(steps)
            if result["ever_success"] or result.get("timeout", False):
                break
        if not prefix and chunk + 1 < chunks and not (result["ever_success"] or result.get("timeout", False)):
            obs = env.obs()
    return {
        "success": bool(result["ever_success"]),
        "final_success": bool(result["success"]),
        "reward": float(result["reward"]),
        "max_reward": best,
        "steps": steps,
        "final_task_eval": result,
    }


def serve(args: argparse.Namespace) -> None:
    """Load one SuGA checkpoint and answer requests on loopback only."""
    import torch

    from suga.checkpoint import MODEL_FILE, Checkpoint, build_model
    from suga.pi05 import ABCInputs

    checkpoint = Checkpoint.load(args.checkpoint)
    device = torch.device(args.device)
    model = build_model(
        args.checkpoint / MODEL_FILE, checkpoint.recipe, len(checkpoint.tasks), device, trained=True
    )
    model.eval()
    inputs = ABCInputs(checkpoint.quantiles, device)
    metadata = {
        "tasks": checkpoint.tasks,
        "horizon": checkpoint.recipe.horizon,
        "rtc_max_prefix": checkpoint.recipe.rtc_max_prefix,
        "checkpoint_step": checkpoint.step,
    }

    class Handler(BaseHTTPRequestHandler):
        """Local NumPy-array RPC; checkpoint paths are never accepted over HTTP."""

        def send_payload(self, data: bytes, mime: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path != "/metadata":
                self.send_error(404)
                return
            self.send_payload(json.dumps(metadata).encode(), "application/json")

        def do_POST(self) -> None:
            if self.path != "/infer":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 1_000_000:
                    raise ValueError("Invalid request length.")
                with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as data:
                    images, state, prefix = data["images"], data["state"], data["prefix"]
                    task, prompt = str(data["task"].item()), str(data["prompt"].item())
                    seed, steps = int(data["seed"].item()), int(data["steps"].item())
                bank = checkpoint.tasks.index(task)
                if (
                    images.shape != IMAGE_SHAPE
                    or images.dtype != np.uint8
                    or state.shape != (JOINT_DIM,)
                    or not np.isfinite(state).all()
                    or prefix.ndim != 2
                    or prefix.shape[1] != JOINT_DIM
                    or not np.isfinite(prefix).all()
                    or len(prefix) >= max(1, checkpoint.recipe.rtc_max_prefix)
                    or not 1 <= steps <= 100
                    or not 0 <= seed < 2**32
                    or not 0 < len(prompt) <= 256
                ):
                    raise ValueError("Invalid ABC observation, RTC prefix, task prompt or sampling settings.")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.send_error(400, str(exc))
                return
            with torch.inference_mode(), model.routing.use(bank):
                obs = inputs.observation(images[None], state[None].astype(np.float32), prompt)
                committed = inputs.actions(prefix[None].astype(np.float32)) if len(prefix) else None
                generator = torch.Generator(device=device).manual_seed(seed)
                noise = torch.randn(
                    (1, checkpoint.recipe.horizon, MODEL_DIM), generator=generator, device=device
                )
                joints = inputs.decode(model.sample_chunk(obs, noise, committed, steps))[0]
            body = io.BytesIO()
            np.save(body, joints, allow_pickle=False)
            self.send_payload(body.getvalue(), "application/octet-stream")

        def log_message(self, fmt: str, *args: Any) -> None:
            if len(args) > 1 and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

    with HTTPServer((args.host, args.port), Handler) as server:
        print(f"π0.5 step {checkpoint.step} listening at http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def evaluate(args: argparse.Namespace) -> None:
    """Reuse official ABC assets, environment, task randomization and reward."""
    from abc_minimal.eval_policy import jsonable, video_frame
    from abc_minimal.sim_env import SimTaskEnv
    from abc_sim.randomization.core import RandomizationSamplingError

    url = f"http://{args.host}:{args.port}"
    with urlopen(f"{url}/metadata", timeout=10) as response:
        metadata = json.load(response)
    if args.task not in metadata["tasks"]:
        raise ValueError(f"The checkpoint has no adapter/recipe entry for {args.task!r}: {metadata['tasks']}")
    prefix_len = args.rtc_prefix_length if args.rtc else 0
    if args.rtc and not (
        0 < prefix_len == args.rtc_inference_lead_steps <= args.execute_chunk_dim
        and prefix_len < metadata["rtc_max_prefix"]
    ):
        raise ValueError(
            "RTC requires prefix == lead <= execute and a prefix length trained by the checkpoint."
        )
    if prefix_len + args.execute_chunk_dim > metadata["horizon"]:
        raise ValueError("RTC prefix + execute window exceeds the checkpoint's action horizon.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = args.output_dir / "summary.json"
    if summary_file.exists():
        raise FileExistsError(summary_file)
    label, default_prompt = TASKS[args.task]
    prompt = args.prompt or default_prompt
    env = SimTaskEnv(
        task=args.task,
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH,
        camera_keys=CAMERAS,
        camera_backend=args.camera_backend,
        prompt=prompt,
    )
    worlds = []
    try:
        for world in range(args.num_worlds):
            seed = args.seed + world
            env.forget_arm_state()
            try:
                obs = env.reset(seed=seed)
            except RandomizationSamplingError:
                seed += 100_000
                env.forget_arm_state()
                obs = env.reset(seed=seed)

            def infer(obs: Observation, prefix: Joints | None, chunk: int) -> Joints:
                request = io.BytesIO()
                noise_seed = np.random.SeedSequence([args.policy_seed, world, chunk]).generate_state(1)[0]
                np.savez(
                    request,
                    images=pack_cameras(obs),
                    state=obs["state"],
                    prefix=np.empty((0, JOINT_DIM), np.float32) if prefix is None else prefix,
                    task=args.task,
                    prompt=prompt,
                    seed=noise_seed,
                    steps=args.diffusion_steps,
                )
                with urlopen(Request(f"{url}/infer", data=request.getvalue()), timeout=300) as response:
                    return np.load(io.BytesIO(response.read()), allow_pickle=False)

            video = None
            try:
                if args.save_video:
                    import imageio.v2 as imageio

                    video = imageio.get_writer(
                        str(args.output_dir / f"world_{world:03d}.mp4"),
                        fps=FPS / args.execute_chunk_dim,
                        macro_block_size=1,
                    )
                    video.append_data(video_frame(obs["images"], CAMERAS))

                def frame(step: int) -> None:
                    if video is not None and step % args.execute_chunk_dim == 0:
                        video.append_data(video_frame(env.render_cameras(), CAMERAS))

                result = rollout(
                    env,
                    obs,
                    infer,
                    chunks=args.num_chunks,
                    execute=args.execute_chunk_dim,
                    prefix=prefix_len,
                    on_step=frame if video is not None else None,
                )
            finally:
                if video is not None:
                    video.close()
            worlds.append(
                {"world_index": world, "world_seed": seed, "randomization": env.randomization, **result}
            )
            print(
                f"world={world:03d} seed={seed} success={result['success']} steps={result['steps']}",
                flush=True,
            )
    finally:
        env.close()
    successes = sum(world["success"] for world in worlds)
    summary = {
        "task": args.task,
        "adapter_label": label,
        "prompt": prompt,
        "checkpoint_step": metadata["checkpoint_step"],
        "seed": args.seed,
        "policy_seed": args.policy_seed,
        "num_worlds": len(worlds),
        "num_chunks": args.num_chunks,
        "execute_chunk_dim": args.execute_chunk_dim,
        "camera_backend": args.camera_backend,
        "diffusion_steps": args.diffusion_steps,
        "rtc_prefix_length": prefix_len,
        "rtc_inference_lead_steps": prefix_len,
        "num_success": successes,
        "success_rate": successes / len(worlds),
        "mean_max_progress": sum(world["max_reward"] for world in worlds) / len(worlds),
        "worlds": worlds,
    }
    summary_file.write_text(json.dumps(jsonable(summary), indent=2, allow_nan=False))
    print(f"{args.task}: {successes}/{len(worlds)} strict successes — {summary_file}")


def main() -> None:
    """Launch the model server or official simulator client in their respective environments."""
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    server, client = (subcommands.add_parser(name) for name in ("server", "client"))
    for command in (server, client):
        command.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
        command.add_argument("--port", type=int, default=5801)
    server.add_argument("--checkpoint", type=Path, required=True)
    server.add_argument("--device", default="cuda")
    client.add_argument("--task", choices=tuple(TASKS), required=True)
    client.add_argument("--output-dir", type=Path, required=True)
    client.add_argument("--prompt")
    client.add_argument("--num-worlds", type=int, default=50)
    client.add_argument("--num-chunks", type=int, default=236)
    client.add_argument("--execute-chunk-dim", type=int, default=16)
    client.add_argument("--diffusion-steps", type=int, default=10)
    client.add_argument("--seed", type=int, default=20260511)
    client.add_argument("--policy-seed", type=int, default=0)
    client.add_argument("--camera-backend", choices=("mjwarp", "mujoco"), default="mjwarp")
    client.add_argument("--rtc", action="store_true")
    client.add_argument("--rtc-prefix-length", type=int, default=4)
    client.add_argument("--rtc-inference-lead-steps", type=int, default=4)
    client.add_argument("--save-video", action="store_true")
    args = parser.parse_args()
    if args.command == "client":
        if (
            min(args.num_worlds, args.num_chunks, args.execute_chunk_dim) < 1
            or not 1 <= args.diffusion_steps <= 100
        ):
            parser.error("World, chunk, and execute counts must be positive; specify 1–100 diffusion steps.")
        if min(args.seed, args.policy_seed) < 0:
            parser.error("Seeds must be nonnegative.")
        evaluate(args)
    else:
        serve(args)


if __name__ == "__main__":
    main()
