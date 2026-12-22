import numpy as np
import pytest

from core.policy import PairQ, load_policy, save_bundle
from simforge.elevator_dispatch import env
from simforge.elevator_dispatch.experiment import HOLD, POLICY, episode, network
from simforge.elevator_dispatch.observations import FEATURES, Dispatch


def test_info_and_age(monkeypatch):
    def get(dest, future):
        data = {0: [(4, dest)], 2: [(6, 1)], 8: [(0, future)]}
        monkeypatch.setattr(env, "arrivals", lambda *args: data)
        e = Dispatch()
        x, _ = e.reset(seed=500)
        y, *_ = e.step(0)
        assert e.observation_space.contains(y)
        assert y[0, FEATURES.index("oldest")] == pytest.approx(2 / 60)
        assert y[1, FEATURES.index("oldest")] == 0
        return x, y

    np.testing.assert_array_equal(get(7, 2), get(6, 5))


def test_aligned_queue_integral_and_terminal():
    e = Dispatch()
    x, _ = e.reset(seed=121)
    accumulated = 0
    while not e.done:
        prev = e.potential
        x, r, _, _, _ = e.step(int(x[:, 0].argmax()))
        accumulated += r + prev - e.potential
    assert not x.any() and e.potential == 0
    assert accumulated == -sum(e.waits)


def test_export_and_order(tmp_path):
    rng = np.random.default_rng(42)
    dims = [8, 5, 2, 1]

    def rand(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    model = PairQ(tuple((rand(b, a), rand(b)) for a, b in zip(dims[:-1], dims[1:], strict=True)))
    file = tmp_path / "example.zip"
    save_bundle(file, {11: model})
    x = rand(2, 4)
    clone = load_policy(file, 11, 4)
    np.testing.assert_array_equal(model.scores(x), clone.scores(x))
    np.testing.assert_allclose(model.scores(x)[::-1], clone.scores(x[::-1]))
    with pytest.raises(ValueError):
        load_policy(file, 11, 5)


def test_episode_reproducible():
    assert not set(HOLD).intersection(range(90000, 90048))
    assert POLICY.stat().st_size < 5_000_000
    for seed in env.SEEDS:
        model = network(POLICY, seed)
        result, frames = episode(42, "test", model=model, record=True)
        assert result == episode(42, "test", model=model)[0]
        assert result["n"] == frames[-1][2]
        assert result["wait"] == sum(f[3] for f in frames) / result["n"]
