import numpy as np
import pytest

from audiomentations import HighShelfFilter, LowShelfFilter


SAMPLE_RATE = 16000
CENTER_FREQ = 2000.0


@pytest.mark.parametrize("filter_cls", [LowShelfFilter, HighShelfFilter])
@pytest.mark.parametrize("gain_db", [-12.0, 12.0])
def test_zero_phase_shelf_preserves_gain_and_centers_impulse(filter_cls, gain_db):
    augment = filter_cls(
        min_center_freq=CENTER_FREQ,
        max_center_freq=CENTER_FREQ,
        min_gain_db=gain_db,
        max_gain_db=gain_db,
        min_q=0.707,
        max_q=0.707,
        p=1.0,
        zero_phase=True,
    )

    # Centered impulse isolates the transient from endpoint padding.
    offsets = np.arange(-1024, 1025)
    samples = (offsets == 0).astype(np.float32)
    result = augment(samples, SAMPLE_RATE)
    assert result.dtype == samples.dtype
    assert result.shape == samples.shape
    assert np.max(np.abs(result[:1024])) > 0.01
    np.testing.assert_allclose(result, result[::-1], atol=1e-6, rtol=0)

    expected_db = (
        [gain_db, gain_db / 2, 0.0]
        if filter_cls is LowShelfFilter
        else [0.0, gain_db / 2, gain_db]
    )
    frequencies = np.array([0.0, CENTER_FREQ, SAMPLE_RATE / 2])
    omega = 2 * np.pi * frequencies / SAMPLE_RATE
    response = np.exp(-1j * np.outer(omega, offsets)) @ result
    np.testing.assert_allclose(response.imag, 0.0, atol=1e-6)
    np.testing.assert_allclose(20 * np.log10(np.abs(response)), expected_db, atol=1e-4)


@pytest.mark.parametrize("filter_cls", [LowShelfFilter, HighShelfFilter])
@pytest.mark.parametrize("length", [1, 5, 17])
def test_zero_phase_shelf_handles_short_clips_and_channels(filter_cls, length):
    args = (CENTER_FREQ, CENTER_FREQ, 6.0, 6.0, 0.707, 0.707, 1.0)
    augment = filter_cls(*args, zero_phase=True)
    samples = np.zeros(length, dtype=np.float32)
    samples[length // 2] = 1.0
    channels = np.stack([samples, -0.5 * samples])

    result = augment(channels, SAMPLE_RATE)
    mono = augment(samples, SAMPLE_RATE)
    assert result.dtype == np.float32
    assert result.shape == channels.shape
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result[0], mono, atol=1e-6)
    np.testing.assert_allclose(result[1], -0.5 * mono, atol=1e-6)


@pytest.mark.parametrize("filter_cls", [LowShelfFilter, HighShelfFilter])
def test_default_shelf_stays_causal_and_keeps_positional_probability(filter_cls):
    args = (CENTER_FREQ, CENTER_FREQ, 6.0, 6.0, 0.707, 0.707, 1.0)
    offsets = np.arange(-24, 25)
    samples = (offsets == 0).astype(np.float32)
    legacy = filter_cls(*args)(samples, SAMPLE_RATE)
    explicit = filter_cls(*args, zero_phase=False)(samples, SAMPLE_RATE)
    np.testing.assert_array_equal(legacy, explicit)
    np.testing.assert_array_equal(legacy[:24], 0.0)
    assert np.max(np.abs(legacy[25:])) > 0.01


@pytest.mark.parametrize("filter_cls", [LowShelfFilter, HighShelfFilter])
def test_zero_phase_shelf_option_is_serialized(filter_cls):
    opts = filter_cls(zero_phase=True).to_dict()["transform"]
    assert opts["zero_phase"] is True
    opts.pop("__class_fullname__")
    loaded = filter_cls(**opts)
    assert loaded.zero_phase is True
