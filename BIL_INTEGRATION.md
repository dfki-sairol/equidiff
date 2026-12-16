# Evaluate ActionFlow checkpoints with EquiDiff on MimicGen

ActionFlow pins this fork at `deps/equidiff`. The integration is based on
upstream EquiDiff commit `e40abb003b25071d4e5b01bfa9933dc16cd32c67`.
The evaluation command retains its original module name,
`equi_diffpo.scripts.eval_bil_checkpoint`.

The adapter loads an ActionFlow checkpoint and runs inference over EquiDiff's
environment batch. It exposes canonical object poses and IDs to the policy,
converts end-effector rotations to the OSC controller site frame, and emits
absolute actions with position, 6D rotation, and gripper commands.

EquiDiff's `RobomimicImageRunner` handles environment creation, seeded resets,
vector workers, stepping, and scoring. It reports the mean of the maximum
episode rewards as `test/mean_score`. Both projects use MuJoCo 2.3.2 and the
same robosuite commit. The `mujoco_py` shim maps a legacy robomimic exception
to `mujoco.FatalError`.

## Environment

Run these commands from the ActionFlow repository root.

```bash
git submodule update --init --recursive -- deps/equidiff
bash scripts/setup_mimicgen.sh
```

The `actionflow-mimicgen` Pixi environment adds the repository root and
`deps/equidiff` to `PYTHONPATH`. The wrapper imports environment helpers from
`actionflow.robomimic_mimicgen`. Only the evaluator loads the checkpoint
factories from `actionflow.robomimic_ext`.

## Full EquiDiff-protocol evaluation

```bash
MUJOCO_GL=egl \
pixi run -e actionflow-mimicgen python -m equi_diffpo.scripts.eval_bil_checkpoint \
  --checkpoint /absolute/path/to/model.pth \
  --dataset "$PWD/data/mimicgen/square_d2.hdf5" \
  --output-dir "$PWD/results_equidiff_actionflow/square_seed0" \
  --task Square_D2 \
  --device cuda \
  --seed 0 \
  --n-train 6 \
  --n-test 50 \
  --test-start-seed 100000 \
  --n-envs 28 \
  --max-steps 400
```

`--task` can be omitted when the task name is stored in the checkpoint. The
runner reads `To`, `Ta`, and `Tp` from the checkpoint and rejects a horizon
mismatch instead of silently changing evaluation behavior.

Flow inference defaults to the step count stored in the ActionFlow checkpoint. Pass
`--num-inference-steps N` to rebuild the inference schedule with a different
count. `N` must be positive and no larger than the checkpoint's training step
count. The checkpoint file itself is not modified.

Pass `--action-horizon N` to execute only the first `N` actions from each
predicted trajectory before replanning. This changes the policy's effective
`Ta` while leaving `Tp` and the checkpoint file unchanged. `N` must not exceed
the checkpoint prediction horizon.

By default video recording is disabled to reduce GPU and renderer memory. Use
`--n-test-vis N` or `--n-train-vis N` to enable it for the first `N` episodes.
Numerical results are written to `<output-dir>/metrics.json`.

## Object-pose noise robustness

The EquiDiff entry point can reuse ActionFlow's rollout-time object-pose noise while
leaving the official environment runner unchanged.

```bash
MUJOCO_GL=egl \
pixi run -e actionflow-mimicgen python -m equi_diffpo.scripts.eval_bil_checkpoint \
  --checkpoint /absolute/path/to/model.pth \
  --dataset "$PWD/data/mimicgen/square_d2.hdf5" \
  --output-dir "$PWD/results_equidiff_actionflow/square_noise" \
  --task Square_D2 \
  --device cuda \
  --n-train-vis 0 \
  --n-test-vis 0 \
  --inference-object-noise
```

The default ActionFlow input-noise settings use position standard deviation
`0.005 / 2.795` m clipped to `±0.005` m, and rotation standard deviation
`5 / 1.96` degrees clipped to `±5` degrees. The noise affects only valid
entries in the ActionFlow `object` observation. It does not perturb the simulator,
robot EEF observations, or actions. Use the `--noise-position-std`,
`--noise-position-clip`, `--noise-rotation-std`, and
`--noise-rotation-clip` options to override it.

For a language-conditioned checkpoint, pass the exact training instruction
with `--task-description`. The adapter repeats it across the vector batch.

## Quick smoke test

The following tests the complete two-worker path without claiming a meaningful
success rate.

```bash
MUJOCO_GL=egl \
pixi run -e actionflow-mimicgen python -m equi_diffpo.scripts.eval_bil_checkpoint \
  --checkpoint /absolute/path/to/model.pth \
  --dataset "$PWD/data/mimicgen/square_d2.hdf5" \
  --output-dir /tmp/actionflow_equidiff_smoke \
  --device cpu \
  --n-train 0 \
  --n-test 2 \
  --n-envs 2 \
  --max-steps 8
```

## Fair comparison checklist

Use the same EquiDiff runner settings for all methods.

- task and raw MimicGen dataset
- 6 train initializations and 50 test seeds
- test seeds starting at 100000
- 28 environment workers
- the checkpoint's observation/action horizons and EquiDiff's task-specific
  episode limit (400, 500, 800, or 1000 steps)
- absolute OSC control
- policy sampling seed and number of repeated evaluation runs.

The body-to-site rotation is measured inside every worker and passed as an
adapter-only observation. It is not an input to the learned ActionFlow network.
