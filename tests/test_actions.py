from __future__ import annotations

import numpy as np
import pytest

from rlbot_cuda_bridge.actions import (
    ACTIONS,
    ACTION_MASKS,
    ActionMaskContext,
    Controls,
    action_index_to_controls,
    action_row_to_controls,
    build_action_masks,
    build_action_table,
    compute_action_mask,
    has_flip_or_jump,
    select_action,
)


def reference_action_table() -> np.ndarray:
    """Independent mirror of GigaLearn-CUDA/src/action_parser.cu."""
    actions: list[list[float]] = []
    for throttle in (-1.0, 0.0, 1.0):
        for steer in (-1.0, 0.0, 1.0):
            for boost in (0.0, 1.0):
                for handbrake in (0.0, 1.0):
                    if boost == 1.0 and throttle != 1.0:
                        continue
                    actions.append([throttle, steer, 0.0, steer, 0.0, 0.0, boost, handbrake])
    num_ground = len(actions)
    assert num_ground == 24
    for pitch in (-1.0, 0.0, 1.0):
        for yaw in (-1.0, 0.0, 1.0):
            for roll in (-1.0, 0.0, 1.0):
                for jump in (0.0, 1.0):
                    for boost in (0.0, 1.0):
                        if jump == 1.0 and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        handbrake = (
                            1.0
                            if (jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0))
                            else 0.0
                        )
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.asarray(actions, dtype=np.float32)


def reference_masks(table: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ground = np.zeros(90, dtype=bool)
    air = np.zeros(90, dtype=bool)
    jump = np.zeros(90, dtype=bool)
    boost = np.zeros(90, dtype=bool)
    for i in range(90):
        row = table[i]
        jump[i] = row[5] != 0.0
        boost[i] = row[6] != 0.0
        ground[i] = i < 24
        is_air = False
        if i > 24 and row[5] == 0.0:
            is_air = True
        if i < 24:
            if row[0] == row[6] and ((row[3] != 0.0) == (row[7] != 0.0)):
                is_air = True
        air[i] = is_air
    return ground, air, jump, boost


def test_action_table_matches_cpp_reference() -> None:
    ref = reference_action_table()
    assert ref.shape == (90, 8)
    assert ACTIONS.shape == (90, 8)
    assert ACTIONS.dtype == np.float32
    np.testing.assert_array_equal(ACTIONS, ref)
    np.testing.assert_array_equal(build_action_table(), ref)

    # Anchor rows from tests/test_parity.cu lines 214-221.
    np.testing.assert_array_equal(ACTIONS[0], [-1, -1, 0, -1, 0, 0, 0, 0])
    np.testing.assert_array_equal(ACTIONS[23], [1, 1, 0, 1, 0, 0, 1, 1])
    np.testing.assert_array_equal(ACTIONS[24], [0, -1, -1, -1, -1, 0, 0, 0])
    np.testing.assert_array_equal(ACTIONS[89], [1, 1, 1, 1, 1, 0, 1, 0])

    # Values are only -1, 0 or 1.
    assert set(np.unique(ACTIONS).tolist()) == {-1.0, 0.0, 1.0}


def test_action_masks_match_cpp_reference() -> None:
    ground, air, jump, boost = reference_masks(ACTIONS)
    np.testing.assert_array_equal(ACTION_MASKS.ground, ground)
    np.testing.assert_array_equal(ACTION_MASKS.air, air)
    np.testing.assert_array_equal(ACTION_MASKS.jump, jump)
    np.testing.assert_array_equal(ACTION_MASKS.boost, boost)

    # Popcounts asserted by test_parity.cu lines 223-227.
    assert int(ACTION_MASKS.ground.sum()) == 24
    assert int(ACTION_MASKS.air.sum()) == 53
    assert int(ACTION_MASKS.jump.sum()) == 18
    assert int(ACTION_MASKS.boost.sum()) == 39
    assert not bool(ACTION_MASKS.air[24])

    rebuilt = build_action_masks(ACTIONS)
    np.testing.assert_array_equal(rebuilt.ground, ACTION_MASKS.ground)
    np.testing.assert_array_equal(rebuilt.air, ACTION_MASKS.air)
    np.testing.assert_array_equal(rebuilt.jump, ACTION_MASKS.jump)
    np.testing.assert_array_equal(rebuilt.boost, ACTION_MASKS.boost)


def test_has_flip_or_jump() -> None:
    assert has_flip_or_jump(True, True, True, 99.0) is True
    assert has_flip_or_jump(False, False, False, 0.5) is True
    assert has_flip_or_jump(False, False, False, 1.249) is True
    assert has_flip_or_jump(False, False, False, 1.25) is False
    assert has_flip_or_jump(False, True, False, 0.5) is False
    assert has_flip_or_jump(False, False, True, 0.5) is False


def test_compute_action_mask_parity_cases() -> None:
    # Cases 0..5 from tests/test_parity.cu lines 248-327 (world contact reduced to
    # the is_turtled boolean used by ActionMaskContext).
    cases = [
        # (ctx, expected popcount)
        (ActionMaskContext(True, 50.0, False, False, 0.0, False), 42),
        (ActionMaskContext(True, 0.0, False, False, 0.0, False), 36),
        (ActionMaskContext(False, 0.0, True, False, 0.5, False), 26),
        (ActionMaskContext(False, 0.0, False, False, 0.5, False), 44),
        (ActionMaskContext(False, 0.0, True, True, 2.0, True), 44),
        (ActionMaskContext(False, 0.0, True, False, 0.5, False), 26),
    ]
    for ctx, expected_count in cases:
        mask = compute_action_mask(ctx)
        assert mask.dtype == bool
        assert mask.shape == (90,)
        assert int(mask.sum()) == expected_count, ctx

    # Direct rule verification for case 0.
    ctx = ActionMaskContext(True, 50.0, False, False, 0.0, False)
    mask = compute_action_mask(ctx)
    expected = ACTION_MASKS.ground.copy()
    expected |= ACTION_MASKS.jump
    np.testing.assert_array_equal(mask, expected)

    # Ground + zero boost: boost-containing base ground actions are removed first,
    # then allow_jump re-enables jump actions (jump mask is ORed after the boost
    # filter in k_build_action_masks, even for jump actions that also press boost).
    ctx = ActionMaskContext(True, 0.0, False, False, 0.0, False)
    mask = compute_action_mask(ctx)
    expected = (ACTION_MASKS.ground & ~ACTION_MASKS.boost) | ACTION_MASKS.jump
    np.testing.assert_array_equal(mask, expected)
    assert int(mask.sum()) == 36

    # Airborne, no boost, has_flipped=1, has_double_jumped=0, flip window open:
    # base air mask minus boost bits; jump actions are not added because action
    # rows with jump=1 are mostly not in the air mask.
    ctx = ActionMaskContext(False, 0.0, True, False, 0.5, False)
    mask = compute_action_mask(ctx)
    expected = ACTION_MASKS.air & ~ACTION_MASKS.boost
    np.testing.assert_array_equal(mask, expected)
    assert int(mask.sum()) == 26

    # Airborne, flip available (no double jump/flip yet) adds jump actions.
    ctx = ActionMaskContext(False, 0.0, False, False, 0.5, False)
    mask = compute_action_mask(ctx)
    expected = (ACTION_MASKS.air & ~ACTION_MASKS.boost) | ACTION_MASKS.jump
    np.testing.assert_array_equal(mask, expected)
    assert int(mask.sum()) == 44


def test_action_to_controls_mapping_all_rows() -> None:
    for i in range(90):
        row = ACTIONS[i]
        controls = action_index_to_controls(i)
        assert isinstance(controls, Controls)
        assert controls.throttle == float(row[0])
        assert controls.steer == float(row[1])
        assert controls.pitch == float(row[2])
        assert controls.yaw == float(row[3])
        assert controls.roll == float(row[4])
        assert controls.jump is (float(row[5]) > 0.5)
        assert controls.boost is (float(row[6]) > 0.5)
        assert controls.handbrake is (float(row[7]) > 0.5)
        assert action_row_to_controls(row.tolist()) == controls

    c0 = action_index_to_controls(0)
    assert c0 == Controls(throttle=-1.0, steer=-1.0, pitch=0.0, yaw=-1.0, roll=0.0)
    c23 = action_index_to_controls(23)
    assert c23.throttle == 1.0 and c23.steer == 1.0 and c23.yaw == 1.0
    assert c23.boost is True and c23.handbrake is True and c23.jump is False
    c89 = action_index_to_controls(89)
    assert c89.throttle == 1.0 and c89.pitch == 1.0 and c89.roll == 1.0
    assert c89.boost is True and c89.jump is False

    # Find an action with jump bit set (aerial jump action) and verify bool conversion.
    jump_rows = np.nonzero(ACTIONS[:, 5] > 0.5)[0]
    assert len(jump_rows) == 18
    assert action_index_to_controls(int(jump_rows[0])).jump is True

    with pytest.raises(ValueError):
        action_index_to_controls(90)
    with pytest.raises(ValueError):
        action_index_to_controls(-1)
    with pytest.raises(ValueError):
        action_row_to_controls([1.0, 2.0])


def test_select_action_deterministic_and_masked() -> None:
    logits = np.full(90, -5.0, dtype=np.float32)
    logits[5] = 3.0
    logits[7] = 2.0
    assert select_action(logits) == 5
    # Masking out the argmax picks the next best valid logit.
    mask = np.zeros(90, dtype=bool)
    mask[[2, 7]] = True
    assert select_action(logits, mask) == 7
    # Temperature scaling does not change argmax.
    assert select_action(logits / 0.25, mask) == 7
    # Ties resolve to the lowest index, like torch.argmax.
    tied = np.zeros(90, dtype=np.float32)
    tied[[4, 9]] = 1.0
    assert select_action(tied) == 4
    # All-masked => all -1e9 => argmax 0 (matches masked_log_probs + argmax).
    assert select_action(logits, np.zeros(90, dtype=bool)) == 0
    with pytest.raises(ValueError):
        select_action(logits, deterministic=True, temperature=0.0)
    with pytest.raises(ValueError):
        select_action(logits, np.zeros(10, dtype=bool))


def test_select_action_stochastic_respects_mask() -> None:
    rng = np.random.default_rng(123)
    logits = np.zeros(90, dtype=np.float32)
    mask = np.zeros(90, dtype=bool)
    mask[[3, 4, 5]] = True
    seen = set()
    for _ in range(200):
        a = select_action(logits, mask, deterministic=False, rng=rng)
        assert a in (3, 4, 5)
        seen.add(a)
    assert seen == {3, 4, 5}
