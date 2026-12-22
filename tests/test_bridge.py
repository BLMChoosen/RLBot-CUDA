from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pytest

from rlbot_cuda_bridge.actions import ACTIONS, Controls, action_index_to_controls, compute_action_mask
from rlbot_cuda_bridge.actions import ActionMaskContext
from rlbot_cuda_bridge.bridge import BridgeConfig, BridgeCore, GameSnapshot
from rlbot_cuda_bridge.obs import BallState, PlayerState


class RecordingPolicy:
    """Stub policy returning a scripted list of action indices."""

    def __init__(
        self,
        actions: Sequence[int] = (5,),
        *,
        obs_dim: int = 89,
        num_actions: int = 90,
    ) -> None:
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self._actions = list(actions) if actions else [0]
        self.calls: list[dict] = []

    def act(
        self,
        obs,
        action_mask=None,
        *,
        deterministic=True,
        temperature=1.0,
        rng=None,
    ) -> int:
        self.calls.append(
            {
                "obs": np.asarray(obs, dtype=np.float32).copy(),
                "mask": None if action_mask is None else np.asarray(action_mask).copy(),
                "deterministic": deterministic,
                "temperature": temperature,
                "rng": rng,
            }
        )
        idx = min(len(self.calls) - 1, len(self._actions) - 1)
        return int(self._actions[idx])


def make_ball() -> BallState:
    return BallState(pos=(0.0, 0.0, 93.15), vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0))


def make_car(
    team: int,
    y: float,
    *,
    boost: float = 50.0,
    on_ground: bool = True,
    has_flipped: bool = False,
    has_double_jumped: bool = False,
    air_time: float = 0.0,
    is_demoed: bool = False,
) -> PlayerState:
    return PlayerState(
        team=team,
        pos=(0.0, y, 17.0),
        quat=(1.0, 0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        boost=boost,
        is_on_ground=on_ground,
        has_flipped=has_flipped,
        has_double_jumped=has_double_jumped,
        air_time_since_jump=air_time,
        is_demoed=is_demoed,
    )


def make_snapshot(
    frame: int = 1,
    *,
    phase: str = "active",
    ego_team: int = 0,
    include_ball: bool = True,
    ego: Optional[PlayerState] = None,
    cars: Optional[list[PlayerState]] = None,
    pads: Optional[np.ndarray] = None,
) -> GameSnapshot:
    if cars is None:
        if ego is None:
            ego = make_car(ego_team, -2560.0 if ego_team == 0 else 2560.0)
        opponent = make_car(1 - ego_team, 2560.0 if ego_team == 0 else -2560.0)
        cars = [ego, opponent]
    if pads is None:
        pads = np.ones(34, dtype=bool)
    return GameSnapshot(
        frame_num=frame,
        match_phase=phase,
        ego_index=0,
        ball=make_ball() if include_ball else None,
        cars=cars,
        pads_active=pads,
    )


def test_bridge_action_repeat_prev_action_and_masks() -> None:
    policy = RecordingPolicy([5, 7, 9])
    core = BridgeCore(policy, BridgeConfig(action_repeat=8))
    results = [core.step(make_snapshot(frame=f)) for f in range(1, 26)]

    decided_frames = [f for f in range(1, 26) if results[f - 1].decided]
    assert decided_frames == [1, 9, 17, 25]
    assert len(policy.calls) == 4
    assert [r.action for r in results if r.decided] == [5, 7, 9, 9]
    assert [r.reason for r in results if r.decided] == ["decision"] * 4
    assert all(r.reason == "hold" and not r.decided for r in results if not r.decided)

    # Decision 1 -> actions[5]; decision 2 -> actions[7]; decision 3 -> actions[9].
    assert results[0].controls == action_index_to_controls(5)
    assert results[8].controls == action_index_to_controls(7)
    assert results[16].controls == action_index_to_controls(9)
    # Hold frames return the same controls.
    for i in range(1, 8):
        assert results[i].controls == results[0].controls
        assert results[i].action == 5

    # Observation chronology: zero prev_action on reset, then last action row.
    obs0 = policy.calls[0]["obs"]
    np.testing.assert_array_equal(obs0[9:17], np.zeros(8))
    np.testing.assert_array_equal(policy.calls[1]["obs"][9:17], ACTIONS[5])
    np.testing.assert_array_equal(policy.calls[2]["obs"][9:17], ACTIONS[7])
    np.testing.assert_array_equal(policy.calls[3]["obs"][9:17], ACTIONS[9])
    np.testing.assert_array_equal(core.prev_action, ACTIONS[9])
    assert core.last_action == 9
    assert results[0].obs.shape == (89,)

    # Ground + boost=50 -> ground mask | jump mask (42 valid actions).
    expected_mask = compute_action_mask(ActionMaskContext(True, 50.0, False, False, 0.0))
    assert int(expected_mask.sum()) == 42
    for call in policy.calls:
        assert call["mask"] is not None
        np.testing.assert_array_equal(call["mask"], expected_mask)
        assert call["deterministic"] is True
        assert call["temperature"] == 1.0


def test_bridge_duplicate_frame_is_ignored() -> None:
    policy = RecordingPolicy([5, 7])
    core = BridgeCore(policy, BridgeConfig(action_repeat=8))
    first = core.step(make_snapshot(frame=10))
    assert first.decided and first.action == 5
    dup = core.step(make_snapshot(frame=10))
    assert dup.reason == "duplicate_frame"
    assert not dup.decided
    assert dup.controls == first.controls
    assert len(policy.calls) == 1
    # Next physics frame is a normal hold, then decision at frame 18.
    hold = core.step(make_snapshot(frame=11))
    assert hold.reason == "hold"
    nxt = core.step(make_snapshot(frame=18))
    assert nxt.decided and nxt.action == 7


def test_bridge_resets_on_non_play_phases() -> None:
    policy = RecordingPolicy([5, 7, 9])
    core = BridgeCore(policy, BridgeConfig(action_repeat=8))
    assert core.step(make_snapshot(frame=1)).action == 5
    assert core.step(make_snapshot(frame=2)).reason == "hold"
    assert core.step(make_snapshot(frame=3)).action == 5  # still holding

    for offset, phase in enumerate(("goal_scored", "replay", "countdown", "paused", "ended")):
        res = core.step(make_snapshot(frame=4 + offset, phase=phase))
        assert not res.decided
        assert res.action is None
        assert res.controls == Controls()
        assert res.reason == f"phase_{phase}"

    # Kickoff is a play phase: decide immediately with prev_action reset to zero.
    kickoff = core.step(make_snapshot(frame=20, phase="kickoff"))
    assert kickoff.decided and kickoff.action == 7
    assert kickoff.reason == "decision"
    np.testing.assert_array_equal(policy.calls[-1]["obs"][9:17], np.zeros(8))
    # The action selected at kickoff is held into active play.
    active_hold = core.step(make_snapshot(frame=21, phase="active"))
    assert active_hold.reason == "hold"
    assert active_hold.action == 7
    assert active_hold.controls == action_index_to_controls(7)


def test_bridge_fallbacks_for_partial_packets() -> None:
    policy = RecordingPolicy([5, 7])
    core = BridgeCore(policy, BridgeConfig(action_repeat=8))
    assert core.step(make_snapshot(frame=1)).decided

    no_ball = core.step(make_snapshot(frame=2, include_ball=False))
    assert no_ball.reason == "fallback_no_ball"
    assert no_ball.action is None
    assert no_ball.controls == Controls()
    assert not no_ball.decided

    # Recovery decides immediately, carrying the last selected action as prev_action.
    recovered = core.step(make_snapshot(frame=3))
    assert recovered.decided and recovered.action == 7
    np.testing.assert_array_equal(policy.calls[-1]["obs"][9:17], ACTIONS[5])

    no_car = core.step(make_snapshot(frame=4, cars=[]))
    assert no_car.reason == "fallback_no_car"
    assert no_car.controls == Controls()

    bad_ego = make_snapshot(frame=5, cars=[make_car(0, -100.0)])
    bad_ego.ego_index = 3
    invalid_idx = core.step(bad_ego)
    assert invalid_idx.reason == "fallback_no_car"
    assert invalid_idx.controls == Controls()

    # Invalid team -> build_obs error is converted into a safe fallback.
    weird = make_car(7, -100.0)
    bad_team = core.step(make_snapshot(frame=6, cars=[weird]))
    assert bad_team.reason == "fallback_invalid_state"
    assert bad_team.controls == Controls()
    calls_before = len(policy.calls)
    assert calls_before == 2  # only the two valid decisions called the policy


def test_bridge_pads_none_or_wrong_length_default_to_zero() -> None:
    policy = RecordingPolicy([0])
    core = BridgeCore(policy, BridgeConfig(action_repeat=1))
    snap_none = make_snapshot(frame=1, pads=None)
    snap_none.pads_active = None
    res = core.step(snap_none)
    assert res.decided and res.obs is not None
    np.testing.assert_array_equal(res.obs[17:51], 0.0)

    snap_bad = make_snapshot(frame=2)
    snap_bad.pads_active = np.ones(5, dtype=bool)
    res2 = core.step(snap_bad)
    assert res2.decided and res2.obs is not None
    np.testing.assert_array_equal(res2.obs[17:51], 0.0)


def test_bridge_frame_zero_counter_cadence() -> None:
    policy = RecordingPolicy([1, 2, 3])
    core = BridgeCore(policy, BridgeConfig(action_repeat=3))
    results = [core.step(make_snapshot(frame=0)) for _ in range(10)]
    decided_indices = [i for i, r in enumerate(results) if r.decided]
    assert decided_indices == [0, 3, 6, 9]
    assert [results[i].action for i in decided_indices] == [1, 2, 3, 3]
    # At the second decision (index 3) prev_action is action 1.
    np.testing.assert_array_equal(policy.calls[1]["obs"][9:17], ACTIONS[1])


def test_bridge_mask_disabled_and_airborne_mask() -> None:
    policy = RecordingPolicy([10, 11])
    core = BridgeCore(policy, BridgeConfig(action_repeat=1, mask_actions=False))
    res = core.step(make_snapshot(frame=1))
    assert res.decided
    assert policy.calls[0]["mask"] is None

    policy2 = RecordingPolicy([10, 11])
    core2 = BridgeCore(policy2, BridgeConfig(action_repeat=1, mask_actions=True))
    air_ego = make_car(
        0, -1000.0, boost=0.0, on_ground=False, has_flipped=True, air_time=0.5
    )
    core2.step(make_snapshot(frame=1, ego=air_ego))
    mask = policy2.calls[0]["mask"]
    assert mask is not None and int(mask.sum()) == 26

    air_flip_ego = make_car(
        0, -1000.0, boost=0.0, on_ground=False, has_flipped=False, air_time=0.5
    )
    core2.step(make_snapshot(frame=2, ego=air_flip_ego))
    mask2 = policy2.calls[1]["mask"]
    assert mask2 is not None and int(mask2.sum()) == 44


def test_bridge_config_and_constructor_validation() -> None:
    policy = RecordingPolicy([0])
    with pytest.raises(ValueError):
        BridgeConfig(action_repeat=0).validate()
    with pytest.raises(ValueError):
        BridgeConfig(temperature=0.0).validate()
    with pytest.raises(ValueError):
        BridgeCore(policy, BridgeConfig(action_repeat=0))
    with pytest.raises(ValueError):
        BridgeCore(policy, BridgeConfig(temperature=float("nan")))
    with pytest.raises(ValueError):
        BridgeCore(RecordingPolicy([0], obs_dim=90), BridgeConfig())
    with pytest.raises(ValueError):
        BridgeCore(RecordingPolicy([0], num_actions=89), BridgeConfig())
    with pytest.raises(ValueError):
        BridgeCore(policy, BridgeConfig(), cars_per_env=4)


def test_bridge_orange_ego_records_controls_and_obs() -> None:
    policy = RecordingPolicy([23])
    core = BridgeCore(policy, BridgeConfig(action_repeat=2))
    snap = make_snapshot(frame=1, ego_team=1)
    res = core.step(snap)
    assert res.decided and res.action == 23
    assert res.controls == action_index_to_controls(23)
    assert res.controls.boost is True and res.controls.handbrake is True
    # Orange self block is [51:70]; its y coordinate is mirrored (-y/5120).
    # ego at (0, +2560) -> obs y = -0.5.
    assert res.obs[51 + 1] == pytest.approx(-0.5)
