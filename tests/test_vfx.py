import json
import os

import numpy as np
import pytest

from pmve import vfx

requires_imageio = pytest.mark.skipif(
    not vfx.HAS_IMAGEIO, reason="imageio not installed")
requires_ort = pytest.mark.skipif(
    not vfx.HAS_ORT, reason="onnxruntime not installed")


def _write_frame(path, array=None):
    """Write a real, decodable frame file for ingest to read."""
    if array is None:
        array = (np.arange(8 * 8 * 3, dtype=np.uint8)
                 .reshape(8, 8, 3))
    vfx.imageio.imwrite(str(path), array)
    return array


def _ctx(tmp_path, frame=None):
    src = tmp_path / "shot.tif"
    if vfx.HAS_IMAGEIO:
        _write_frame(src)
    else:
        src.write_bytes(b"fake-frame-bytes")
    return {"shot_name": "sc01_sh010", "input_path": str(src),
            "output_dir": str(tmp_path / "out"), "metadata": {}}


def test_pipeline_success_and_failure():
    ok_pipe = vfx.Pipeline("ok", [lambda c: {**c, "x": 1}])
    res = ok_pipe.run({"shot_name": "s"})
    assert res["status"] == "SUCCESS" and res["x"] == 1

    def boom(ctx):
        raise RuntimeError("nope")

    bad_pipe = vfx.Pipeline("bad", [boom])
    res = bad_pipe.run({"shot_name": "s"})
    assert res["status"] == "FAILED"
    assert "nope" in res["error"]


@requires_imageio
def test_ingest_reads_the_real_frame(tmp_path):
    src = tmp_path / "shot.tif"
    array = _write_frame(src)
    ctx = {"shot_name": "s", "input_path": str(src),
           "output_dir": str(tmp_path / "out"), "metadata": {}}
    ctx = vfx.ingest_exr_stage(ctx)
    assert len(ctx["input_hash"]) == 64
    assert ctx["frame"].shape == (8, 8, 3)
    np.testing.assert_allclose(
        ctx["frame"], array.astype(np.float32) / 255.0)
    assert ctx["metadata"]["ingest_decoder"] == "imageio"


def test_ingest_without_decoder_fails_loudly(tmp_path, monkeypatch):
    # Regression: ingest once substituted np.random.rand(...) for the
    # source when imageio was absent: a fabricated, non-deterministic
    # frame, disclosed nowhere. It must now raise a named error.
    monkeypatch.setattr(vfx, "HAS_IMAGEIO", False)
    src = tmp_path / "shot.tif"
    src.write_bytes(b"real-source-bytes")
    ctx = {"shot_name": "s", "input_path": str(src),
           "output_dir": str(tmp_path / "out"), "metadata": {}}
    with pytest.raises(vfx.FrameDecoderUnavailableError,
                       match="imageio is not installed"):
        vfx.ingest_exr_stage(ctx)
    assert "frame" not in ctx


def test_ingest_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        vfx.ingest_exr_stage({"shot_name": "s",
                              "input_path": str(tmp_path / "nope.tif"),
                              "output_dir": "o", "metadata": {}})


@requires_imageio
def test_provenance_and_save(tmp_path):
    ctx = _ctx(tmp_path)
    ctx = vfx.ingest_exr_stage(ctx)
    ctx = vfx.ml_denoise_stage(ctx)
    ctx = vfx.ml_roto_stage(ctx)
    assert ctx["aovs"]["roto_matte"].shape[:2] == ctx["frame"].shape[:2]
    ctx = vfx.write_provenance_stage(ctx)
    assert ctx["provenance"]["shot"] == "sc01_sh010"
    ctx = vfx.save_exr_stage(ctx)
    assert os.path.exists(ctx["provenance_path"])
    vfx.qc_check_stage(ctx)  # raises on failure; silence means QC passed


def test_stub_stages_are_labeled_as_stubs(tmp_path):
    # Without ONNX models, denoise and roto use deterministic stubs;
    # the metadata and provenance must say so by name, never record
    # a model name that did not run.
    ctx = _ctx(tmp_path)
    ctx["frame"] = np.full((8, 8, 3), 0.5, dtype=np.float32)
    ctx["aovs"] = {}
    ctx = vfx.ml_denoise_stage(ctx)
    assert ctx["metadata"]["denoise_backend"] == "stub"
    assert "stub" in ctx["metadata"]["denoise_model"]
    ctx = vfx.ml_roto_stage(ctx)
    assert ctx["metadata"]["roto_backend"] == "stub"
    assert "stub" in ctx["metadata"]["roto_model"]
    assert ctx["requires_human_review"] is True
    ctx = vfx.write_provenance_stage(ctx)
    assert ctx["provenance"]["backends"]["roto"] == "stub"
    assert ctx["provenance"]["backends"]["denoise"] == "stub"


def _write_threshold_roto_model(path):
    """A tiny real ONNX model: matte = 1 where the frame's mean
    channel value exceeds 0.5, else 0. Built with the onnx package
    so the test exercises genuine ONNX inference, not a mock."""
    import onnx
    from onnx import TensorProto, helper

    mean = helper.make_node(
        "ReduceMean", inputs=["frame"], outputs=["mean"],
        axes=[1], keepdims=1)
    threshold = helper.make_tensor(
        "threshold", TensorProto.FLOAT, [], [0.5])
    greater = helper.make_node(
        "Greater", inputs=["mean", "threshold"], outputs=["mask"])
    cast = helper.make_node(
        "Cast", inputs=["mask"], outputs=["matte"], to=TensorProto.FLOAT)
    graph = helper.make_graph(
        [mean, greater, cast], "threshold-roto",
        [helper.make_tensor_value_info(
            "frame", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info(
            "matte", TensorProto.FLOAT, [1, 1, 8, 8])],
        initializer=[threshold])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))
    return str(path)


@requires_ort
def test_roto_runs_the_onnx_model_for_real(tmp_path):
    pytest.importorskip("onnx")
    model_path = _write_threshold_roto_model(tmp_path / "roto.onnx")
    frame = np.zeros((8, 8, 3), dtype=np.float32)
    frame[:, :4] = 1.0  # bright left half, dark right half
    ctx = {"shot_name": "s", "input_path": "x",
           "output_dir": str(tmp_path / "out"), "metadata": {},
           "frame": frame, "roto_model_path": model_path, "aovs": {}}
    ctx = vfx.ml_roto_stage(ctx)
    matte = ctx["aovs"]["roto_matte"]
    expected = np.zeros((8, 8), dtype=np.float32)
    expected[:, :4] = 1.0
    np.testing.assert_array_equal(matte, expected)
    assert matte.max() == 1.0 and matte.min() == 0.0  # not an all-zero matte
    assert ctx["metadata"]["roto_backend"] == "onnx"
    assert ctx["metadata"]["roto_model"] == "roto.onnx"
    assert ctx["requires_human_review"] is False


@requires_ort
def test_roto_broken_model_fails_loudly(tmp_path):
    bad = tmp_path / "broken.onnx"
    bad.write_bytes(b"this is not an onnx model")
    ctx = {"shot_name": "s", "input_path": "x",
           "output_dir": str(tmp_path / "out"), "metadata": {},
           "frame": np.zeros((4, 4, 3), dtype=np.float32),
           "roto_model_path": str(bad), "aovs": {}}
    with pytest.raises(vfx.RotoModelError):
        vfx.ml_roto_stage(ctx)


@requires_imageio
def test_qc_rejects_nan(tmp_path):
    ctx = _ctx(tmp_path)
    ctx = vfx.ingest_exr_stage(ctx)
    ctx["frame"] = np.full((4, 4, 3), np.nan, dtype=np.float32)
    ctx["provenance_path"] = str(tmp_path / "p.json")
    (tmp_path / "p.json").write_text("{}")
    with pytest.raises(ValueError, match="NaN"):
        vfx.qc_check_stage(ctx)


def test_dispatcher_json_timeline(tmp_path):
    tl = tmp_path / "tl.json"
    tl.write_text(json.dumps({"clips": [
        {"name": "a", "source": "x"}, {"name": "b", "source": "y"}]}))
    farm = vfx.FarmDispatcher(vfx.default_pipeline())
    farm.parse_timeline(str(tl), output_dir="o")
    assert len(farm.job_queue) == 2
    assert farm.job_queue[0]["shot_name"] == "a"


@requires_imageio
def test_run_demo_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = vfx.run_demo(str(tmp_path))
    assert len(results) == 2
    assert all(r["status"] == "SUCCESS" for r in results)
    prov = json.loads(open(results[0]["provenance_path"]).read())
    assert prov["shot"] == "sc01_sh010"
