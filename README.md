# RLBot-CUDA

Bridge package and RLBot v5 bot entrypoint for playing with policies trained by
[`GigaLearn-CUDA`](../GigaLearn-CUDA).

- **No training code here.** This repository only loads GigaLearn-CUDA
  checkpoints, rebuilds the trainer's observation/action pipeline, and drives a
  car locally through [RLBot v5](https://wiki.rlbot.org/v5/framework/v5/).
- **Pure NumPy inference.** The bot does not need PyTorch or CUDA at runtime; it
  reads LibTorch's checkpoint archive directly.
- **Offline / local play only.** No online services, no network calls, no game
  modification beyond RLBot's standard offline match interface.

Verified against:

| Component | Version / path |
| :--- | :--- |
| GigaLearn-CUDA checkpoint | `GigaLearn-CUDA/build/run4/ckpt` (`1v1`, `obs_dim=89`, `512x512` tanh MLP + LayerNorm, `update=33`, `global_steps=401408`) |
| Python | `3.14.7` (core package supports Python `>=3.10`) |
| NumPy | `2.5.3` |
| RLBot v5 bindings (optional) | `rlbot 2.0.0b58` + `rlbot_flatbuffers 0.19.0` (`requires-python >= 3.11`) |
| PyTorch (optional, tests only) | `2.14.1+cpu` used to cross-check our raw checkpoint parser and forward pass bit-for-bit / `< 1e-5` |

---

## Repository layout

```
RLBot-CUDA/
├── bot.py                      # RLBot v5 bot process entrypoint
├── export_checkpoint.py        # Raw checkpoint dir -> portable .npz
├── run_match.py                # Starts an RLBot v5 match (needs rlbot)
├── rlbot.toml                  # Match config: Human (Blue) vs bot (Orange)
├── bot.toml                    # Agent config (run_command, env vars, agent_id)
├── dev.toml                    # Dev match config (auto_start_agents = false)
├── pyproject.toml
├── src/rlbot_cuda_bridge/
│   ├── constants.py            # Field/physics constants, pad permutations
│   ├── obs.py                  # GigaLearn-CUDA DefaultObs + rotator->quat
│   ├── actions.py              # 90x8 canonical action table, masks, Controls
│   ├── checkpoint.py           # LibTorch archive parser + portable .npz IO
│   ├── policy.py               # MLP architecture, LayerNorm, masked argmax
│   ├── bridge.py               # Stateful runner: reset/repeat/prev-action/fallbacks
│   ├── rlbot_adapter.py        # RLBot v5 packet -> bridge snapshot conversion
│   ├── bot.py                  # GigaLearnBot(Bot) implementation
│   └── export_checkpoint.py    # Export CLI module
└── tests/                      # pytest suite (58 tests)
```

Sibling repositories (`GigaLearn-CUDA`, `RLGym-CUDA`, `RocketSim`,
`GigaLearn-Original`, `RLGym-Original`, `RocketSim-Original`) are **read-only
references**; nothing in this repository modifies them.

---

## Quick start

### 1. Install

Core package (observation builder, checkpoint exporter, tests) needs only
NumPy:

```powershell
cd C:\Users\Choosen\Documents\Estudo-Executor\RLBot-CUDA
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

To actually connect as an RLBot bot, also install the RLBot v5 Python bindings
(currently a beta line, `rlbot >= 2.0.0b58`, which pulls `rlbot_flatbuffers` and
`psutil`):

```powershell
pip install -e ".[rlbot]"
# or: pip install "rlbot>=2.0.0b58"
```

> **Python / RLBot note:** `rlbot 2.0.0b58` declares `Requires-Python >= 3.11`.
> It installed and imported cleanly on Python 3.14.7 in our test environment
> (its `rlbot_flatbuffers` wheel is `cp310-abi3`), but RLBot's own examples
> recommend Python 3.11–3.13, so use a 3.11+ venv for the bot. The core bridge
> package avoids 3.11-only syntax and stays compatible with Python 3.10+.
> The legacy `rlbot 1.x` package (RLBot v4 API) is **not** supported.

### 2. Load a checkpoint (directly or exported)

The bot accepts any of:

1. **A raw GigaLearn-CUDA checkpoint directory** (`TRAIN_STATE.json` +
   `POLICY.pt` [+ `SHARED_HEAD.pt`, `OBS_STAT.json`]) — loaded directly. This
   was verified on `GigaLearn-CUDA/build/run4/ckpt` end-to-end, and supports
   Phase 5A architectures (`silu`/`gelu`, variable widths, residual blocks).
2. **A portable bridge `.npz`** produced by:

```powershell
python export_checkpoint.py ..\GigaLearn-CUDA\build\run4\ckpt ..\exports\run4_policy.npz
# equivalent option form: --input <dir-or-npz> --output <out.npz>
```

3. **A Phase 5B BC policy `.npz`** (`format: "gigalearn-cuda-policy-npz"`,
   `metadata` uint8 JSON + `policy.*` / optional `shared_head.*` arrays) — loaded
   directly or re-exported to the portable bridge format with the same CLI:

```powershell
python export_checkpoint.py ..\GigaLearn-CUDA\bc_ckpt\policy.npz ..\exports\bc_policy.npz
```

The exporter accepts a raw directory, portable `.npz`, or BC `.npz`; it
validates topology, activation, LayerNorm, residual, shapes, and optional
critic; the resulting portable `.npz` holds the same float32 weights plus JSON
metadata (including `residual`) and needs no `torch` to load.

### 3. Launch a match

Edit `rlbot.toml` (`launcher = "Steam" | "Epic" | "NoLaunch"`) and `bot.toml`
(`GIGALEARN_CKPT` path / `run_command`) as needed, then:

```powershell
python run_match.py --config rlbot.toml
```

`rlbot.toml` starts a 1v1 Soccar match on `Stadium_P`: Human on Blue, the bot on
Orange. RLBot launches the bot via `bot.toml`:

```toml
[settings]
name = "GigaLearn-CUDA PPO"
root_dir = ""
run_command = "python bot.py"
agent_id = "gigalearn-cuda/ppo_bot"

[settings.environment]
GIGALEARN_CKPT = "../GigaLearn-CUDA/build/run4/ckpt"
GIGALEARN_ACTION_REPEAT = "8"
```

If you use a virtual environment, point `run_command` at it, e.g.
`run_command = ".venv\\Scripts\\python.exe bot.py"`.

#### Development mode (run the bot manually, no restart per change)

Terminal 1:

```powershell
$env:RLBOT_AGENT_ID = "gigalearn-cuda/ppo_bot"
python bot.py --checkpoint ..\GigaLearn-CUDA\build\run4\ckpt
# or: python bot.py --checkpoint ..\exports\run4_policy.npz
```

Terminal 2:

```powershell
python run_match.py --config dev.toml
```

`dev.toml` sets `auto_start_agents = false`, so RLBot will not spawn the bot;
it waits for the bot to connect with `RLBOT_AGENT_ID`.

### Bot CLI / environment variables

| Option | Env var | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `--checkpoint PATH` | `GIGALEARN_CKPT` | `../GigaLearn-CUDA/build/run4/ckpt` | Raw checkpoint dir or portable `.npz` |
| `--repeat N` / `--action-repeat N` | `GIGALEARN_ACTION_REPEAT` | `8` | Physics frames to hold each discrete action; match trainer `--tick-skip` |
| `--stochastic` | — | off (deterministic argmax) | Sample from masked categorical |
| `--temperature T` | `GIGALEARN_TEMPERATURE` | `1.0` | Sampling temperature |
| `--no-mask` | — | masking enabled | Disable RocketSim action mask |
| `--agent-id ID` | `RLBOT_AGENT_ID` | `gigalearn-cuda/ppo_bot` | RLBot agent id (must match `bot.toml`) |
| `--log-level LEVEL` | `GIGALEARN_LOG_LEVEL` | `INFO` | Python logging level |

---

## What the bridge reproduces

### Observation (`obs.py`)

GigaLearn-CUDA's `DefaultObs` layout (`obs_dim = 51 + 19 * cars_per_env`) from
`src/obs_builder.cu`:

| Slots | Feature |
| :--- | :--- |
| `[0:3]` | Ball position, scaled `(1/4096, 1/5120, 1/2044)`; X/Y mirrored for Orange |
| `[3:6]` | Ball velocity `/2300`; X/Y mirrored |
| `[6:9]` | Ball angular velocity `/5.5` (`CAR_MAX_ANG_VEL`, **not** `/6.0`); X/Y mirrored |
| `[9:17]` | Previous action row, raw table values `[-1, 0, 1]`, **not** mirrored/scaled |
| `[17:51]` | 34 boost-pad active booleans; RLGym `BOOST_LOCATIONS` order, reversed for Orange |
| `[51:70]` | Ego car block (19 features, see below) |
| `[70:...]` | Teammates then opponents, 19 features each, zero-padded to capacity |

Per-player 19-feature block: position (3), forward vector (3), up vector (3),
linear velocity `/2300` (3), angular velocity `/5.5` (3), boost `/100` (1),
`is_on_ground` (1), `has_flip_or_jump` (1), `is_demoed` (1). All spatial/vector
features are multiplied by `s_xy = -1` for Orange (`+1` Blue); Z is never
mirrored. `has_flip_or_jump = on_ground or (not has_flipped and not
has_double_jumped and air_time_since_jump < 1.25)`.

`cars_per_env` for the supported training modes: `1v0` -> 1 (dim 70), `1v1` ->
2 (89), `2v2` -> 4 (127), `3v3` -> 6 (165).

#### RLBot v5 live mapping (`rlbot_adapter.py`)

- **Rotation:** RLBot v5 `Physics.rotation` is a `Rotator(pitch, yaw, roll)` in
  **radians** (verified in `rlbot_flatbuffers` stubs). It is converted with
  `q = q_yaw * q_pitch * q_roll` into RocketSim's `(w, x, y, z)` convention; the
  forward/up vectors match the trainer and Unreal's `FRotationMatrix` to ~1e-16.
- **Boost pads:** `field_info.boost_pads` is matched to the 34 canonical RLGym
  pad locations by nearest 3D position at `initialize()`, independent of
  RLBot's internal ordering. `packet.boost_pads` is reordered through that map;
  if field info is unavailable/incomplete the packet order is assumed to
  already be RLGym order. Pad cooldown timers are ignored because GigaLearn's
  observation only uses `is_active`.
- **Flip/dodge state:** RLBot gives `air_state`, `has_jumped`,
  `has_double_jumped`, `has_dodged`, and `dodge_timeout`. These map to
  `is_on_ground = (air_state == OnGround)`, `has_flipped = has_dodged`, and an
  encoded `air_time_since_jump` of `0.0` when the flip/double-jump window is
  open (or the car fell off a surface without jumping) and `2.0` when it has
  expired, so the exact C++ `has_flip_or_jump` predicate yields live flip
  availability.
- **Demo:** `demolished_timeout >= 0`.

### Actions (`actions.py`)

Canonical `float32[90, 8]` table from `src/action_parser.cu`, columns
`[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`:

- 24 ground actions (indices `0..23`), 66 aerial actions (`24..89`);
- anchors: row 0 `[-1,-1,0,-1,0,0,0,0]`, row 23 `[1,1,0,1,0,0,1,1]`, row 24
  `[0,-1,-1,-1,-1,0,0,0]`, row 89 `[1,1,1,1,1,0,1,0]`;
- mask popcounts match C++ parity tests: ground 24, air 53, jump 18, boost 39;
  (action 24 is never unmasked, faithfully matching the C++ table);
- `compute_action_mask` reproduces `k_build_action_masks`: ground/air base,
  remove boost actions when `boost <= 0`, then OR jump actions when
  `has_flip_or_jump` or turtled;
- `action_index_to_controls` maps to `Controls`, converted to
  `rlbot.flat.ControllerState`. `jump/boost/handbrake` use `> 0.5`.

Deterministic evaluation uses masked argmax with disabled logits `-1e9`, the
same as `sample_masked_actions(..., deterministic=true)`.

### Policy / checkpoint (`checkpoint.py`, `policy.py`)

- **Architecture:** `Sequential(Linear -> [LayerNorm] -> activation) * N ->
  Linear(out))` per `src/models.cpp`, LayerNorm eps `1e-5`, TorchScript
  `Sequential` module indices in state-dict keys (e.g. `0,1,3,4,6` for 2 layers
  + LayerNorm + tanh). Supports `tanh`, `relu`, `leaky_relu` (slope 0.01),
  `sigmoid`, `silu` (`x * sigmoid(x)`), and `gelu` (exact erf formulation via a
  vectorized Abramowitz & Stegun approximation, max erf error `<= 1.5e-7`,
  matching `torch::nn::GELU()` within `< 1e-5`); optional `--shared-head`
  (`SHARED_HEAD.pt`); optional critic.
- **Residual blocks & variable widths (Phase 5A):** `residual=true` in
  `TRAIN_STATE.json` wraps each hidden layer after the first whose input and
  output width match as `ResidualBlock: y = x + Act(LayerNorm?(Linear(x)))`.
  Its state-dict keys are `<idx>.linear.weight/bias` and optional
  `<idx>.layer_norm.weight/bias` (one `Sequential` index per block); width-
  changing layers and the first hidden layer stay plain
  `Linear -> [LayerNorm] -> activation`. `policy_layer_sizes`,
  `critic_layer_sizes`, and `shared_head_layers` may have arbitrary per-layer
  widths. `TrainState` accepts `silu`/`gelu` and parses `residual` (default
  `false` for legacy checkpoints), while tolerating extra Phase 5A/5B metadata.
- **Raw LibTorch archive loading:** `POLICY.pt` saved by `torch::save(seq_, ...)`
  is a TorchScript zip (`<name>/data.pkl` + `<name>/data/<key>` raw storages).
  Our allow-listed unpickler + raw storage reader needs only NumPy. On the real
  `build/run4/ckpt` checkpoint, extracted `POLICY.pt` and `CRITIC.pt` weights
  are bit-for-bit identical to `torch.jit.load(...).state_dict()`, and our NumPy
  forward matches a PyTorch reference to `< 1e-5` with identical argmax. If the
  fast parser ever fails, `torch.jit.load` is tried as an optional fallback.
- **Portable `.npz`:** `__meta__` JSON (`format: "gigalearn-cuda-policy"`,
  `format_version: 1`, full `TRAIN_STATE.json` metadata including `residual`)
  plus `policy.<idx>.weight/bias` (or residual keys), optional `shared_head.*` /
  `critic.*`, and `obs_stat.{means,m2,count}`. Legacy bundles without
  `residual` load with `residual=false`.
- **Phase 5B BC `.npz`:** `load_policy_npz_bundle` / `load_npz_bundle` /
  `Policy.load` read `gigalearn-cuda-policy-npz` bundles (`metadata` uint8 JSON,
  arrays `policy.<seq_key>` / optional `shared_head.<seq_key>` / `critic.*`,
  optional `obs_stat.*`). Metadata accepts both `layer_norm`/`add_layer_norm`
  and `shared_head`/`has_shared_head`; `hidden_dim`/`layers` are derived from
  `policy_layer_sizes` when omitted; `activation`, layer sizes, residual,
  shapes, and finite values are validated. `Policy` exposes `residual` and
  `metadata` (plus `Policy.from_policy_npz`).
- **`--normalize-obs`:** `OBS_STAT.json` stores `{"means": [...], "vars": [...],
  "count": N}` where **`vars` is actually the raw sum of squared deviations
  M2**, not variance (`BatchedWelfordStat::to_json`). Normalization matches
  `launch_batched_welford_normalize`:
  `count < 2 -> identity`; `clamped_mean = clamp(float32(mean), -3, 3)`;
  `var = m2 / (count - 1)`; `std = 1 if var <= 1e-12 else max(float32(sqrt(var)),
  0.1)`; `out = (in - clamped_mean) / std`.

---

## Live-play behaviour and limitations

- **Mode must match the checkpoint.** A 1v1 checkpoint expects 1v1 (`cars_per_env
  = 2`). Playing a 2v2/3v3 checkpoint in a different team size truncates/zero-
  pads slots with a one-time warning; use the matching RLBot match mode.
  A `1v0` checkpoint ignores opponents by design.
- **Action repeat is not stored in `TRAIN_STATE.json`.** The trainer default
  `--tick-skip` is `8` (physics ticks at 120 Hz); `--repeat`/`GIGALEARN_ACTION_REPEAT`
  defaults to `8` and should be set to the `--tick-skip` used for training.
  Repeat timing uses `match_info.frame_num` (duplicate frames are ignored);
  packet counting is the fallback when `frame_num` is 0.
- **Reset semantics:** outside `active`/`kickoff` phases (countdown, goal
  scored, replay, paused, ended, inactive) the bot sends neutral controls and
  zeroes `prev_action`; the next play tick starts from a fresh reset
  observation. During `kickoff` it already acts from the kickoff state, like
  the training environment after reset.
- **Turtled cars:** RLBot v5 does not expose ground-contact normals, so
  `is_turtled` is always `False`; the trainer's special jump allowance for
  upside-down cars is not reproduced.
- **DefaultObsPadded checkpoints are not supported.** Supported `obs_dim`
  values are `{70, 89, 127, 165}`; ambiguous padded dimensions are rejected.
- **Standard Soccar only.** 90-action table, 34 Soccar boost pads, 100 boost;
  Rumble items, mutators changing boost/jump behavior, Hoops/Dropshot etc. were
  not trained/tested and are out of scope.
- **Live physics differs from RocketSim** (latency, 120 Hz discretization,
  game-specific car physics). Even an exact observation match does not
  guarantee identical trajectories; this bridge is aimed at local evaluation of
  GigaLearn-CUDA policies in the real game.
- **Partial packets:** missing ball or ego car returns neutral `Controls` with
  a reason and recovers on the next valid tick; incomplete other players are
  skipped (zero-padded slots); missing/short boost pad state is treated as
  inactive. Exceptions in `get_output` are logged and fall back to neutral
  controls instead of killing the process.
- **CPU inference:** NumPy on CPU, ~1M FLOPs per decision; no GPU required.

---

## Tests

```powershell
python -m pytest -q
```

Coverage (58 tests):

- `tests/test_actions.py` — 90x8 table vs independent reference, exact anchor
  rows, mask counts/rules, parity mask cases, action→`Controls` mapping,
  masked deterministic/stochastic selection.
- `tests/test_obs.py` — golden State A 89-float vector from
  `GigaLearn-CUDA/tests/test_parity.cu`, Orange pad mirroring, raw
  `prev_action`, `CAR_MAX_ANG_VEL` ball scaling, flip-availability polarity,
  symmetric mirror invariance, padded slot layouts/dims, radian rotator→quat
  vs Unreal matrix over 100 random orientations.
- `tests/test_rlbot_adapter.py` — duck-typed RLBot v5 packet conversion,
  radian rotation, flip/demo flags, boost-pad location matching for
  RocketSim/RLGym/reversed orderings, partial packet fallbacks, ControllerState
  mapping.
- `tests/test_bridge.py` — action-repeat cadence, prev-action chronology, reset
  phases, duplicate frames, masked vs unmasked decisions, all fallback paths,
  frame-0 counter mode.
- `tests/test_checkpoint_policy.py` — Welford normalization vs C++ formula,
  synthetic raw LibTorch archive roundtrip across activations/LayerNorm/depth,
  shared head + `OBS_STAT.json` checkpoint, portable `.npz` roundtrip, error
  handling, and real `build/run4/ckpt` load/export/torch cross-check (skipped
  only if the sibling checkpoint is absent).
- `tests/test_phase5a_architecture.py` — `TrainState` parsing/validation of
  `silu`/`gelu`, `residual`, variable dims and extra Phase 5A fields; synthetic
  residual+SiLU/GELU+LayerNorm checkpoints in exact LibTorch key layout compared
  to NumPy and PyTorch references (`< 1e-5`, torch tests skipped if missing);
  shared head + critic residual parity; SiLU/GELU accuracy vs `math.erf`;
  portable export/load metadata roundtrip incl. legacy bundles without
  `residual`; Phase 5B BC `.npz` loading/parity/error cases; export CLI on raw,
  portable, and BC `.npz` inputs (positional and `--input`/`--output`).
- `tests/test_bot_cli_and_rlbot.py` — CLI/env parsing and optional real
  `rlbot` integration (real flatbuffer packet through `GigaLearnBot.get_output`,
  config parsing). Skipped parts depend on whether `rlbot` is installed.

Observed in this workspace:

- Python 3.14.7 without `rlbot`: **57 passed, 1 skipped** (RLBot integration).
- Python 3.14.7 with `rlbot==2.0.0b58` on `PYTHONPATH`: the same suite plus
  the real `rlbot` integration test (constructing `GigaLearnBot`, calling
  `get_output` with real `rlbot.flat.GamePacket` objects, and validating
  `rlbot.toml`/`dev.toml` with `rlbot.config.load_match_config`).

---

## Source provenance

| Behaviour | Reference file (read-only sibling) |
| :--- | :--- |
| Observation layout/scaling/mirroring | `GigaLearn-CUDA/src/obs_builder.cu`, `include/gigalearn_cuda/obs_builder.cuh` |
| Physics/mode constants & pad permutations | `GigaLearn-CUDA/include/gigalearn_cuda/common.cuh` |
| 90-action table & masks | `GigaLearn-CUDA/src/action_parser.cu`, `include/gigalearn_cuda/action_parser.cuh` |
| MLP architecture & masked sampling | `GigaLearn-CUDA/src/models.cpp`, `src/ppo_learner.cpp` |
| Checkpoint layout/`TRAIN_STATE.json` | `GigaLearn-CUDA/src/learner.cpp` |
| Welford normalization & `OBS_STAT.json` | `GigaLearn-CUDA/src/welford_stat.cpp`, `src/welford_kernel.cu` |
| Golden parity vectors | `GigaLearn-CUDA/tests/test_parity.cu` |
| RLGym pad order | `RLGym-CUDA/src/rlgym_cuda/common_values.py` |
| RocketSim pad coordinates | `RocketSim/include/rocketsim_cuda/types/arena_state.cuh` |
| RLBot v5 Python API | `rlbot 2.0.0b58` + `rlbot_flatbuffers 0.19.0` stubs/source |

## License

MIT — see [LICENSE](LICENSE).
