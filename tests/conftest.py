"""Shared fixtures.

JIT is disabled so coverage can see inside the numba kernels; test_jit.py
re-runs the compiled path in a subprocess and checks the two agree.
"""

import os

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

# pylint: disable=wrong-import-position
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

# One OpenCV thread per worker; its default pool oversubscribes badly under xdist.
cv2.setNumThreads(1)


@pytest.fixture(name="step")
def step_fixture():
    """Frame split into a dark and a bright half."""
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:, 32:] = 240
    frame[:, :32] = 16
    return frame


@pytest.fixture(name="noise")
def noise_fixture():
    """Deterministic random frame."""
    rng = np.random.default_rng(1234)
    return rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)


@pytest.fixture(name="ramp")
def ramp_fixture():
    """Horizontal luminance ramp from black to white."""
    row = np.linspace(0, 255, 64, dtype=np.uint8)
    return np.repeat(np.tile(row, (48, 1))[:, :, None], 3, axis=2)


@pytest.fixture(name="assert_repeatable")
def assert_repeatable_fixture():
    """Check that calling ``compute`` again gives bit-identical arrays."""

    def check(compute, runs=5):
        first = compute()
        for _ in range(runs):
            assert np.array_equal(compute(), first)

    return check


@pytest.fixture(name="render_video")
def render_video_fixture(tmp_path):
    """Check a renderer entry point turns a three frame source into lit video."""

    def render(main, source, size_flag, size=64):
        out = tmp_path / "rendered.avi"
        argv = [str(source), "--outfile", str(out), size_flag, str(size), "--fps", "25"]
        assert main(argv) == 0
        cap = cv2.VideoCapture(str(out))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        assert len(frames) == 3
        assert frames[0].shape == (size, size, 3)
        assert max(f.max() for f in frames) > 0

    return render
