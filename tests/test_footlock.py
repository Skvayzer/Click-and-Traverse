"""Unit tests of cat_mjlab/cos/footlock.py (contact-based foot locking, S3 fallback; code only, no data run)."""
import numpy as np
import pytest
import torch

from cat_mjlab.cos.footlock import DT, FootLockConfig, FootLocker, planted_weights, skate_of, sole_state


@pytest.fixture(scope="module")
def locker():
    torch.set_num_threads(2)
    return FootLocker(cfg=FootLockConfig(iters=200))


def standing(locker, T=60):
    """The model's default pose with the root lowered so the lower sole bottom sits on the floor (z = 0), T frames."""
    q = np.array(locker.G.model.qpos0, np.float64)
    q[3:7] = (1, 0, 0, 0)
    with torch.no_grad():
        _, bot = sole_state(locker.G, torch.as_tensor(q[None], dtype=torch.float32), locker.sole_ix)
    q[2] -= float(bot.min())
    return np.repeat(q[None], T, 0)


def test_weights_and_skate_on_arrays():
    T = 11
    bottom = np.zeros((T, 2)); bottom[:, 1] = 0.10                     # left planted, right 10 cm up
    w = planted_weights(bottom)
    assert w.shape == (T - 1, 2)
    assert np.allclose(w[:, 0], 1.0) and np.allclose(w[:, 1], 0.0)
    cen = np.zeros((T, 2, 3)); cen[:, 0, 0] = np.arange(T) * 0.1 * DT     # planted foot slides at 0.1 m/s
    cen[:, 1, 0] = np.arange(T) * 2.0 * DT                                # swing foot fast: not counted
    assert skate_of(cen, w) == pytest.approx(0.1, rel=1e-6)


def test_still_motion_is_unchanged(locker):
    M = standing(locker)
    out, info = locker(M)
    assert info["before"]["skate"] == pytest.approx(0.0, abs=1e-4)
    assert info["after"]["skate"] < 1e-3
    assert np.abs(out - M).max() < 1e-3


def test_weights_are_stance_relative(locker):
    # as motion_gates: heights are taken relative to the clip's own stance level, so a uniformly raised clip (pitched
    # mocap feet sitting above the floor) keeps its planted weights
    M = standing(locker)
    with torch.no_grad():
        _, b0 = sole_state(locker.G, torch.as_tensor(M, dtype=torch.float32), locker.sole_ix)
        M2 = M.copy(); M2[:, 2] += 0.04
        _, b1 = sole_state(locker.G, torch.as_tensor(M2, dtype=torch.float32), locker.sole_ix)
    assert np.allclose(planted_weights(b0.numpy().astype(np.float64)), planted_weights(b1.numpy().astype(np.float64)), atol=1e-4)


def test_short_clip_is_returned_as_is(locker):
    M = standing(locker, T=2)
    out, info = locker(M)
    assert info["iters"] == 0 and np.array_equal(out, M)


def test_sliding_stance_is_locked(locker):
    M = standing(locker)
    M[:, 0] += np.arange(len(M)) * 0.15 * DT                             # whole body glides at 0.15 m/s, feet planted
    out, info = locker(M)
    assert info["before"]["skate"] == pytest.approx(0.15, rel=0.05)
    assert info["after"]["skate"] < 0.5 * info["before"]["skate"]
    assert np.allclose(out[:, 3:7], M[:, 3:7])                             # pelvis orientation kept
    j = out[:, 7:]
    assert (j >= locker.lo.numpy() - 1e-5).all() and (j <= locker.hi.numpy() + 1e-5).all()
    with torch.no_grad():                                                   # planted soles stay at their height
        _, b0 = sole_state(locker.G, torch.as_tensor(M, dtype=torch.float32), locker.sole_ix)
        _, b1 = sole_state(locker.G, torch.as_tensor(out, dtype=torch.float32), locker.sole_ix)
    assert float((b1 - b0).abs().max()) < 0.01


def test_never_worse(locker, monkeypatch):
    # a result whose measured skate is not lower is rejected: the input comes back unchanged
    M = standing(locker); M[:, 0] += np.arange(len(M)) * 0.15 * DT
    real = locker.measure
    calls = {"n": 0}

    def fake(x):
        calls["n"] += 1
        r = real(x)
        return r if calls["n"] == 1 else dict(r, skate=10.0)          # pretend the result skates more
    monkeypatch.setattr(locker, "measure", fake)
    out, info = locker(M)
    assert info["rejected"] and np.array_equal(out, M)
