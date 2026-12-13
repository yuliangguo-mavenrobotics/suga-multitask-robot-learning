<div align="center">
  <h1><img src="docs/media/suga-cube.svg" height="32" align="absmiddle" alt="SuGA" /> SuGA: Surgical Gradient Alignment for Multi-Task Robot Learning</h1>
  <p>
    <a href="https://adityadutt09.github.io/"><strong>Aditya Dutt</strong></a>¹ &middot;
    <a href="https://rongxuezoe.github.io/"><strong>Rong Xue</strong></a>¹ &middot;
    <a href="https://personal-site-abc.pages.dev/"><strong>Benjamin J. Kolligs</strong></a>¹ &middot;
    <a href="https://junjieye.com/"><strong>Junjie Ye</strong></a>¹<sup>,</sup>² &middot;
    <a href="https://yuliangguo.github.io/"><strong>Yuliang Guo</strong></a>¹<sup>,</sup>†
  </p>
  <p>
    ¹Maven Robotics &emsp; ²University of Southern California &emsp; †Corresponding author
  </p>
  <p>
    <a href="https://arxiv.org/abs/2612.06289"><img src="docs/media/badge-arxiv.svg" alt="arXiv: 2612.06289" /></a>
    <a href="https://yuliangguo.github.io/suga/"><img src="docs/media/badge-project.svg" alt="Project Page: SuGA" /></a>
    <a href="https://yuliangguo.github.io/suga/suga_arxiv.pdf"><img src="docs/media/badge-pdf.svg" alt="Paper: PDF" /></a>
    <a href="https://yuliangguo.github.io/suga/#video"><img src="docs/media/badge-video.svg" alt="Overview Video (4:40)" /></a>
  </p>
  <p>
    <img src="docs/media/suga-method-teaser.webp" width="49%" alt="SuGA animated surgical method and benchmark payoff" />
    <img src="docs/media/suga-teaser.webp" width="49%" alt="Autonomous physical bimanual manipulation on YAM-Ultra across Sort Legos, Insert Pens, and Unscrew Caps" />
  </p>
  <p>
    <sub><b>Left:</b> Online 4-D gradient alignment drives forward task–flow scheduling and backward modular gating + routed LoRA with <b>0% inference overhead</b>. <b>Right:</b> One consolidated SuGA policy autonomously executing <i>Sort Legos</i>, <i>Insert Pens</i>, and <i>Unscrew Caps</i> on physical bimanual YAM-Ultra.</sub>
  </p>
</div>

---

In robot post-training, can one multi-task policy match—or beat—separate task specialists?

**SuGA** (**Su**rgical **G**radient **A**lignment) rescues multi-task skill collapse and surpasses single-task specialists inside **one consolidated policy** with **zero inference overhead**:

- **Is multi-task post-training solved?** Not by naive pooling—jointly fine-tuning flow-matching policies routinely collapses high-precision skills while leaving cross-task transfer unrealized.
- **How to measure?** Cross-task transfer flips sign across denoising noise levels *t* and clashes locally inside specific modules *m* even when whole-model gradients appear aligned; SuGA explicitly tracks mutual synergy and conflict via an online **4-D task &times; task &times; flow-noise &times; module** alignment probe.
- **How to control?** Unified gradient alignment guides both a parameter-free **forward task–flow curriculum** (harvesting high-noise synergy under no-regression constraints) and **backward module-wise gradient gating with task-routed LoRA** (shielding shared weights when module gradients oppose).

> [!NOTE]
> **Release Scope:** This first code release covers **OpenPI &pi;<sub>0.5</sub> on ABC-Sim**: local post-training on five bimanual tasks and closed-loop evaluation with training-time Real-Time Chunking (RTC). It reads official ABC `sim_224` data directly and uses the official simulator for scenes, control, randomization, and scoring (no model weights, datasets, or simulator assets bundled).

## Method Overview

<div align="center">

<p>
  <img src="docs/media/suga-training-loop.svg" width="96%" alt="SuGA closed-loop online training architecture: periodic alignment probes update forward task-flow sampling and backward module-wise gradient gates" />
</p>

<p>
  <img src="docs/media/suga-overall-results.svg" width="98%" alt="Cross-backbone and cross-benchmark summary across ABC-Sim, RoboTwin 2.0, and physical ABC-Real" />
</p>

</div>

## Setup

Use Linux, `uv`, an NVIDIA GPU and `ffmpeg` (for videos). OpenPI and ABC use separate Python environments because they pin different Torch and simulator dependencies. Run these commands from the SuGA repository:

```bash
ROOT="$PWD"
PI="$ROOT/third_party/openpi"
ABC="$ROOT/third_party/abc"
PI_PY="$ROOT/.venv-pi05/bin/python"
ABC_PY="$ABC/.venv/bin/python"

git clone --filter=blob:none https://github.com/Physical-Intelligence/openpi.git "$PI"
git -C "$PI" checkout c23745b5ad24e98f66967ea795a07b2588ed6c79
GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT="$ROOT/.venv-pi05" \
  uv sync --project "$PI" --frozen --no-dev --python 3.11 --link-mode copy
# On RTX 50 series, replace the locked Torch build with CUDA 12.8 wheels:
# uv pip install --python "$PI_PY" --index-url https://download.pytorch.org/whl/cu128 \
#   torch==2.7.1+cu128 torchvision==0.22.1+cu128
# For B300 multi-GPU training, use the newer NCCL bundled with Torch 2.8 instead:
# uv pip install --python "$PI_PY" --index-url https://download.pytorch.org/whl/cu128 \
#   torch==2.8.0+cu128 torchvision==0.23.0+cu128
cp -r "$PI/src/openpi/models_pytorch/transformers_replace/." \
  "$("$PI_PY" -c 'import pathlib, transformers; print(pathlib.Path(transformers.__file__).parent)')/"
uv pip install --python "$PI_PY" -e "$ROOT[train,test]"

git clone --filter=blob:none https://github.com/amazon-far/abc.git "$ABC"
git -C "$ABC" checkout 6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0
uv sync --project "$ABC" --frozen --no-dev --python 3.12
uv pip install --python "$ABC_PY" --no-deps -e "$ROOT"
```

Convert the [public OpenPI base checkpoint](https://github.com/Physical-Intelligence/openpi#model-checkpoints) once. Pass an existing **OpenPI PyTorch** `model.safetensors` directly if you already have one.

```bash
BASE="$(JAX_PLATFORMS=cpu "$PI_PY" -c \
  'from openpi.shared.download import maybe_download; print(maybe_download("gs://openpi-assets/checkpoints/pi05_base", gs={"token": "anon"}))')"
JAX_PLATFORMS=cpu "$PI_PY" "$PI/examples/convert_jax_model_to_pytorch.py" \
  --checkpoint-dir "$BASE" --config-name pi05_libero --output-path "$ROOT/weights/pi05_base"
```

Download each public ABC dataset into a separate cache. This also installs the corresponding sim assets in the ABC checkout. The five datasets total tens of GB.

```bash
get_task() {
  (cd "$ABC" && "$ABC_PY" prepare.py --cache "$ROOT/data/$1" --sim-data "$2")
}
get_task put_plastic_bottles_in_bin sim_put_the_plastic_bottles_in_the_bin
get_task sweep_away_paper_scraps_from_table sim_sweep_away_paper_scraps_from_the_table
get_task turn_mug_right_side_up sim_turn_the_mug_right_side_up
get_task load_plates_into_dish_rack sim_load_the_plates_into_the_dish_rack
get_task hang_mug_on_mug_rack sim_hang_the_mug_on_the_mug_rack
```

## Training

The [SuGA + RTC preset](configs/pi05_abc_sim_rtc_mt_suga.toml) uses absolute bimanual YAM joints (14-D), 30 action rows, three letterboxed cameras and a uniform starting task prior. SuGA probes training and disjoint held-out episodes across eight equal-mass flow-time bins; it updates the constrained task/time sampler and four shared-gradient gates. A batch uses one task's rank-64 LoRA bank. Only shared gradients are gated, before DDP reduction. Checkpoints include the task order and normalization, and `curriculum.jsonl` records probe updates.

```bash
.venv-pi05/bin/torchrun --standalone --nproc-per-node=8 -m suga.train \
  --config configs/pi05_abc_sim_rtc_mt_suga.toml \
  --data-root data --base-weights weights/pi05_base/model.safetensors --output runs/suga
```

Every 1,000 steps, SuGA probes each task with eight batches of 16 held-out chunks (128 chunks per task; episodes can repeat across batches). The source gradient for each flow-time bin uses 16 training chunks.

Without `--config`, the trainer uses the RTC preset for the selected `--mode` (default: `suga`). SuGA and uniform multi-task training (MT) use 40,000 steps with a global batch of 256 on eight GPUs. Single-task training (ST) uses 20,000 steps with a global batch of 128 on four GPUs. All three use 32 examples per GPU. `--steps` changes the stopping point; use `--lr-schedule-steps` to change the cosine schedule too.

For one GPU, run `"$PI_PY" -m suga.train` and adjust `--batch-size`, `--probe-batch-size`, and `--val-batch-size` separately to fit. To smoke-test training, probing, and validation, add `--steps 1 --batch-size 1 --probe-every 1 --probe-batch-size 1 --val-batch-size 1 --val-batches 1 --max-train-episodes 2 --model-only`, and optionally select two downloaded tasks with `--tasks`. Smoke checkpoints are not useful for measuring task success.

On a 32 GB GPU, the five-task rank-64 optimizer state may not fit even at batch size one. For a smoke test only, lower `lora_rank` and `lora_alpha` to `8` in a copy of the preset and add `--probe-offload-optimizer` to move AdamW state to host memory during probes.

The [MT + RTC preset](configs/pi05_abc_sim_rtc_mt.toml) shares SuGA's 40,000-step budget, seed, batch size, learning-rate schedule, optimizer, RTC, and held-out validation settings. It samples tasks uniformly and does not use SuGA probes, adapters, or gradient gates. The preset selects `mt` without a `--mode` flag:

```bash
.venv-pi05/bin/torchrun --standalone --nproc-per-node=8 -m suga.train \
  --config configs/pi05_abc_sim_rtc_mt.toml \
  --data-root data --base-weights weights/pi05_base/model.safetensors --output runs/mt
```

The [single-task + RTC preset](configs/pi05_abc_sim_rtc_st.toml) trains for 20,000 steps with a global batch of 128 on four GPUs (32 per GPU). It uses the MT optimizer and RTC settings without SuGA. Select exactly one task with `--tasks` and use a separate output directory for each run:

```bash
.venv-pi05/bin/torchrun --standalone --nproc-per-node=4 -m suga.train \
  --config configs/pi05_abc_sim_rtc_st.toml --tasks put_plastic_bottles_in_bin \
  --data-root data --base-weights weights/pi05_base/model.safetensors \
  --output runs/st/put_plastic_bottles_in_bin
```

To resume training, replace `--base-weights` and its path with `--resume runs/suga/step_010000`. Omit `--config` and recipe overrides to use the saved settings. Keep the same GPU count, task order, and any `--max-train-episodes` limit. Checkpoints saved with `--model-only` lack optimizer state and cannot resume training.

### Held-out validation

Validation covers every task selected with `--tasks` (all five by default for SuGA and MT). It runs at step 1, every 500 steps, and at the final step, using the same 512 chunks per task and fixed noise. The trainer logs `val/<task>/loss` and `val/<task>/mse` per task and averages `val/loss`, `val/mse`, and `val/mae` equally across tasks.

Loss uses the unmasked flow objective on the uncommitted suffix. MSE and MAE compare actions from 10 Euler denoising steps against the original 14 joint commands in simulator units; neither the RTC prefix nor model padding contributes to MSE or MAE. For RTC, both calculations condition on a fixed midpoint prefix (4 rows by default) with 0.05 normalized noise on the real joint channels. These metrics measure held-out action prediction, not closed-loop success.

SuGA and MT reserve identical reporting episodes from `val_sim`, disjoint from SuGA's probes. The caps are 64 probe and 32 reporting episodes per task. Smaller splits are divided proportionally: sweeping uses 37 probe and 18 reporting episodes. Neither pool contributes to training normalization.

### W&B logging (optional)

Logging is local by default. To enable W&B, run the following once and add `--wandb-project suga` to your training command:

```bash
uv pip install --python "$PI_PY" -e "$ROOT[wandb]"
"$ROOT/.venv-pi05/bin/wandb" login
```

W&B tracks training and validation metrics, console logs, and SuGA’s task sampling and flow-noise plots. Full probe results stay local in `curriculum.jsonl`.

## Evaluate locally

From the repository root, start the policy server with a trained checkpoint:

```bash
.venv-pi05/bin/python -m suga.eval server --host 127.0.0.1 --port 5801 \
  --checkpoint runs/suga/step_040000
```

In a second terminal, run the simulator client from the repository root. `--task` selects the task prompt and, for SuGA, the corresponding adapter.

```bash
MUJOCO_GL=egl third_party/abc/.venv/bin/python -m suga.eval client \
  --host 127.0.0.1 --port 5801 --task put_plastic_bottles_in_bin \
  --output-dir runs/eval/bottles \
  --num-worlds 50 --num-chunks 236 --execute-chunk-dim 16 \
  --diffusion-steps 10 --seed 20260511 --policy-seed 0 \
  --rtc --rtc-prefix-length 4 --rtc-inference-lead-steps 4
```

The client uses ABC's `SimTaskEnv` and starts each world with a fresh policy chunk. It requests the next chunk four actions early, conditions it on those in-flight actions, and does not execute the returned prefix twice. It writes `summary.json` with world seeds, strict success, and progress. Add `--save-video` for per-world videos, omit `--rtc` for synchronous execution, or use `--num-worlds 1 --num-chunks 2` to check the connection and rendering. With a native MuJoCo EGL setup you can also use `--camera-backend mujoco`.

## Updated results and reproducibility

After further tuning, both &pi;<sub>0.5</sub> + RTC methods achieved higher mean strict success on ABC-Sim than in the [paper](https://arxiv.org/abs/2612.06289). We evaluated both 40k-step checkpoints on the same 50 seeded worlds per task across five tasks.

- **Paper:** MT 49%, SuGA 58% (+9 percentage points).
- **Follow-up experiments:** MT **56%** (140/250), SuGA **62%** (155/250), a gain of **6 percentage points**.

For stability, the release presets mask near-clean actions with `flow_loss_min_time = 0.03`, which we found effective preventing late training divergence.

### Differences from the paper

The release reads public ABC episodes directly, estimates pooled normalization on the training split, and uses up to 64 `val_sim` episodes per task for probes. It probes every 1,000 steps rather than the 2,000 listed in Appendix B.1. Evaluation defaults to the paper's 10 Euler steps and 16 actions per window, with 50 seeded worlds per task instead of 100.

Run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PI_PY" -m pytest` for local tests. The base model/tokenizer and ABC code/data/assets are upstream resources; see their [OpenPI](https://github.com/Physical-Intelligence/openpi) and [ABC](https://github.com/amazon-far/abc) terms.

## Citation

```bibtex
@article{dutt2026suga,
  title   = {SuGA: Surgical Gradient Alignment for Multi-Task Robot Learning},
  author  = {Dutt, Aditya and Xue, Rong and Kolligs, Benjamin J and Ye, Junjie and Guo, Yuliang},
  journal = {arXiv preprint arXiv:2612.06289},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.06289}
}
```
