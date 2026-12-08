import numpy as np
import pytest

from pmve import spatial


def test_missing_deps_raise_helpful_errors():
    try:
        import cv2  # noqa: F401
        cv2_missing = False
    except ImportError:
        cv2_missing = True
    try:
        import librosa  # noqa: F401
        librosa_missing = False
    except ImportError:
        librosa_missing = True

    if cv2_missing:
        with pytest.raises(ImportError, match="opencv-python"):
            spatial._need_cv2()
    if librosa_missing:
        with pytest.raises(ImportError, match="librosa"):
            spatial._need_librosa()
            spatial.analyze_audio("/nope.wav")


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("cv2") is None,
    reason="opencv not installed")
def test_v1_distortion_shape():
    eng = spatial.SpatialQuantumEngineV1()
    frame = np.random.randint(0, 255, (64, 64, 3)).astype(np.uint8)
    out = eng.apply_unified_distortion(frame, 32, 32, 0.5)
    assert out.shape == (64, 64, 3)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("cv2") is None,
    reason="opencv not installed")
def test_v2_process_frame_shape():
    eng = spatial.SpatialQuantumEngine()
    frame = np.random.randint(0, 255, (64, 64, 3)).astype(np.uint8)
    audio = {"bass": 0.5, "mids": 0.5, "highs": 0.5}
    out = eng.process_frame(frame, audio, 0.0, 0)
    assert out.shape == (64, 128, 3)  # side-by-side with dot grid


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("cv2") is None
    or __import__("importlib").util.find_spec("librosa") is None,
    reason="opencv or librosa not installed")
def test_render_v2_pan_shorter_than_bands(monkeypatch, tmp_path):
    """Regression (Dec 8, 2026): in render() v2, the pan series is
    computed at the RMS hop and can be shorter than the band series
    the frame index is scaled by; indexing pan with the band index
    crashed with IndexError on the final frames. The pan index is
    now clamped to the pan series' own length."""
    import cv2

    frames = [np.full((16, 16, 3), 40 + i, dtype=np.uint8)
              for i in range(30)]
    written = []

    class FakeCap:
        def __init__(self, path):
            self._frames = list(frames)

        def get(self, prop):
            return {cv2.CAP_PROP_FPS: 30.0,
                    cv2.CAP_PROP_FRAME_WIDTH: 16,
                    cv2.CAP_PROP_FRAME_HEIGHT: 16,
                    cv2.CAP_PROP_FRAME_COUNT: len(frames)}[prop]

        def isOpened(self):
            return True

        def read(self):
            if self._frames:
                return True, self._frames.pop(0)
            return False, None

        def release(self):
            pass

    class FakeWriter:
        def __init__(self, *a, **k):
            pass

        def write(self, frame):
            written.append(frame)

        def release(self):
            pass

    bands = {"bass": np.linspace(0, 1, 300),
             "mids": np.linspace(0, 1, 300),
             "highs": np.linspace(0, 1, 300),
             "pan": np.linspace(-1, 1, 100),
             "time_stamps": 300}
    import librosa
    monkeypatch.setattr(librosa, "load",
                        lambda p, mono=False: (np.zeros((2, 1024)), 22050))
    monkeypatch.setattr(spatial, "analyze_audio", lambda p: bands)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    out = spatial.render("in.mp4", str(tmp_path / "out.mp4"),
                         engine="v2")
    assert out.endswith("out.mp4")
    assert len(written) == 30
