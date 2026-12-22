from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from _fixtures import (
    base_train_state,
    make_sequential_state_dict,
    write_raw_checkpoint,
)
from rlbot_cuda_bridge import bot as bot_module
from rlbot_cuda_bridge.actions import Controls
from rlbot_cuda_bridge.constants import RLGYM_BOOST_LOCATIONS
from rlbot_cuda_bridge.policy import Policy

ROOT = Path(__file__).resolve().parents[1]


def test_bot_arg_parser_and_env(monkeypatch, tmp_path: Path) -> None:
    parser = bot_module.build_arg_parser()
    args = parser.parse_args([])
    assert args.checkpoint is None and args.repeat is None
    args2 = parser.parse_args(
        ["--checkpoint", "x.npz", "--repeat", "4", "--stochastic", "--no-mask"]
    )
    assert args2.checkpoint == "x.npz"
    assert args2.repeat == 4 and args2.stochastic and args2.no_mask
    assert bot_module.DEFAULT_AGENT_ID == "gigalearn-cuda/ppo_bot"
    assert bot_module._env_int("TEST_MISSING_ENV_VAR", 8) == 8
    monkeypatch.setenv("TEST_ENV_INT", "12")
    assert bot_module._env_int("TEST_ENV_INT", 8) == 12
    monkeypatch.setenv("TEST_ENV_INT", "abc")
    with pytest.raises(ValueError):
        bot_module._env_int("TEST_ENV_INT", 8)
    monkeypatch.setenv("TEST_ENV_FLOAT", "0.5")
    assert bot_module._env_float("TEST_ENV_FLOAT", 1.0) == 0.5


@pytest.mark.skipif(
    bot_module._RLBOT_IMPORT_ERROR is None,
    reason="rlbot package is installed; missing-package path not applicable",
)
def test_bot_cli_explains_missing_rlbot() -> None:
    assert bot_module._RLBOT_IMPORT_ERROR is not None
    with pytest.raises(SystemExit) as helper_exc:
        bot_module.main(["--help"])
    assert helper_exc.value.code == 0
    with pytest.raises(SystemExit) as exc:
        bot_module.main([])
    assert exc.value.code == 2
    with pytest.raises(RuntimeError, match="rlbot"):
        bot_module.GigaLearnBot(checkpoint="ignored")


# ---------------------------------------------------------------------------
# Optional real RLBot v5 package integration
# ---------------------------------------------------------------------------
def _tiny_portable_checkpoint(tmp_path: Path) -> Path:
    rng = np.random.default_rng(321)
    state = base_train_state(layer_sizes=[8, 8])
    policy_sd = make_sequential_state_dict(
        rng, input_dim=89, layer_sizes=[8, 8], output_dim=90, add_layer_norm=True
    )
    raw = write_raw_checkpoint(tmp_path / "tiny_raw", train_state=state, policy_sd=policy_sd)
    policy = Policy.from_raw_checkpoint(raw)
    out = tmp_path / "tiny.npz"
    policy.save_portable(out)
    return out


def test_real_rlbot_package_integration(tmp_path: Path) -> None:
    flat = pytest.importorskip("rlbot.flat")
    pytest.importorskip("rlbot.managers")
    from rlbot.config import load_match_config

    from rlbot_cuda_bridge.rlbot_adapter import (
        build_pad_index_map,
        controls_to_controller_state,
        packet_to_snapshot,
    )

    # TOML configs parse with the real RLBot v5 config loader.
    match_cfg = load_match_config(ROOT / "rlbot.toml")
    assert len(match_cfg.player_configurations) == 2
    bot_cfg = match_cfg.player_configurations[1]
    assert bot_cfg.team == 1
    assert bot_cfg.variety.name == "GigaLearn-CUDA PPO"
    assert bot_cfg.variety.agent_id == "gigalearn-cuda/ppo_bot"
    assert bot_cfg.variety.run_command == "python bot.py"
    env = {e.name: e.value for e in bot_cfg.variety.environment}
    assert env["GIGALEARN_CKPT"].endswith("GigaLearn-CUDA/build/run4/ckpt")
    dev_cfg = load_match_config(ROOT / "dev.toml")
    assert len(dev_cfg.player_configurations) == 2

    # Real flatbuffer objects convert through the adapter.
    def fvec(x: float, y: float, z: float):
        return flat.Vector3(x, y, z)

    def fphys(loc=(0.0, 0.0, 17.0), rot=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0)):
        return flat.Physics(
            location=fvec(*loc),
            rotation=flat.Rotator(pitch=rot[0], yaw=rot[1], roll=rot[2]),
            velocity=fvec(*vel),
            angular_velocity=fvec(*ang),
        )

    ego = flat.PlayerInfo(
        physics=fphys(loc=(0.0, -2560.0, 17.0), rot=(0.0, math.pi / 2, 0.0)),
        team=0,
        boost=33.0,
        air_state=flat.AirState.OnGround,
        demolished_timeout=-1.0,
        dodge_timeout=-1.0,
    )
    opp = flat.PlayerInfo(
        physics=fphys(loc=(0.0, 2560.0, 17.0), rot=(0.0, -math.pi / 2, 0.0)),
        team=1,
        boost=77.0,
        air_state=flat.AirState.OnGround,
        demolished_timeout=-1.0,
        dodge_timeout=-1.0,
    )
    ball = flat.BallInfo(
        physics=fphys(loc=(0.0, 0.0, 93.15), vel=(0.0, 100.0, 0.0), ang=(0.0, 0.0, 1.0))
    )
    pad_states = [flat.BoostPadState(is_active=True, timer=0.0) for _ in range(34)]
    pad_states[3] = flat.BoostPadState(is_active=False, timer=1.0)
    match_info = flat.MatchInfo(
        seconds_elapsed=1.0,
        game_time_remaining=299.0,
        match_phase=flat.MatchPhase.Active,
        frame_num=42,
    )
    # RLBot order == RLGym absolute order here.
    field_info = flat.FieldInfo(
        boost_pads=[
            flat.BoostPad(location=fvec(*loc), is_full_boost=False)
            for loc in RLGYM_BOOST_LOCATIONS
        ]
    )
    pad_map = build_pad_index_map(field_info)
    assert pad_map is not None
    np.testing.assert_array_equal(pad_map, np.arange(34))

    packet = flat.GamePacket(
        players=[opp, ego],  # ego is player index 1
        balls=[ball],
        boost_pads=pad_states,
        match_info=match_info,
    )
    snap = packet_to_snapshot(packet, ego_index=1, pad_map=pad_map)
    assert snap.frame_num == 42 and snap.match_phase == "active"
    assert snap.ego_index == 0
    assert [c.team for c in snap.cars] == [0, 1]
    assert snap.ball is not None and snap.ball.pos == (0.0, 0.0, 93.15)
    assert snap.cars[0].is_on_ground is True
    assert snap.pads_active is not None and bool(snap.pads_active[3]) is False
    # yaw=+pi/2 gives forward (0, 1, 0).
    from rlbot_cuda_bridge.obs import quat_to_forward_up

    fwd, up = quat_to_forward_up(snap.cars[0].quat)
    np.testing.assert_allclose(fwd, (0.0, 1.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(up, (0.0, 0.0, 1.0), atol=1e-6)
    # ego has 33 boost, opponent 77.
    assert snap.cars[0].boost == 33.0 and snap.cars[1].boost == 77.0

    cs = controls_to_controller_state(
        Controls(throttle=1.0, steer=-1.0, pitch=0.5, yaw=-0.5, roll=0.25, jump=True, boost=True, handbrake=False),
        flat.ControllerState,
    )
    assert isinstance(cs, flat.ControllerState)
    assert cs.throttle == 1.0 and cs.steer == -1.0 and cs.pitch == 0.5
    assert cs.yaw == -0.5 and cs.roll == 0.25
    assert cs.jump is True and cs.boost is True and cs.handbrake is False

    # GigaLearnBot end-to-end without a running RLBotServer: construct, initialize
    # with real field info, call get_output on a real GamePacket.
    ckpt = _tiny_portable_checkpoint(tmp_path)
    bot = bot_module.GigaLearnBot(
        checkpoint=ckpt,
        action_repeat=8,
        deterministic=True,
        default_agent_id="test/tiny_bot",
    )
    bot.index = 1  # ego is players[1]
    bot.team = 0
    bot.field_info = field_info
    bot.initialize()
    c0 = bot.get_output(packet)
    assert isinstance(c0, flat.ControllerState)
    c1 = bot.get_output(packet)  # duplicate frame_num -> held controls
    for attr in ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake"):
        assert getattr(c0, attr) == getattr(c1, attr)
    # Packet with no ball -> safe zero fallback, no exception.
    empty_ball_packet = flat.GamePacket(
        players=[opp, ego],
        balls=[],
        boost_pads=pad_states,
        match_info=flat.MatchInfo(
            seconds_elapsed=2.0,
            game_time_remaining=298.0,
            match_phase=flat.MatchPhase.Active,
            frame_num=43,
        ),
    )
    c_fallback = bot.get_output(empty_ball_packet)
    assert isinstance(c_fallback, flat.ControllerState)
    assert c_fallback.throttle == 0.0 and c_fallback.steer == 0.0
    assert c_fallback.jump is False and c_fallback.boost is False
