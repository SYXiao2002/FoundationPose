from types import ModuleType, SimpleNamespace
from pathlib import Path

import numpy as np

from pose_service.runtime_wapr import WAPRRuntime


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def __getitem__(self, item):
        return Tensor(self.value[item])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def test_batch_returns_scores_and_generates_top_ten_history_score_image(monkeypatch, tmp_path):
    calls = []
    rendered = []

    class Estimator:
        def estimate_many_categories_many_instances(self, rgb, depth, K, instances, *, score_top_k):
            calls.append(score_top_k)
            return [{
                "pose_4x4": np.eye(4),
                "score_6d": .43,
                "score_candidates": {
                    "within_group": np.linspace(.91, .1, 10),
                    "between_group": np.linspace(17.5, 1., 10),
                },
            } for _ in instances]

    fake_utils = ModuleType("Utils")
    fake_utils.nvdiffrast_render = lambda **kwargs: (
        None, Tensor(np.ones((1, 2, 2), dtype=np.float32)), None)
    monkeypatch.setitem(__import__("sys").modules, "Utils", fake_utils)
    monkeypatch.setattr("pose_service.runtime_wapr.screen", lambda *_args, **_kwargs: {"status": "clear"})

    def write_score_image(candidates, score, output_path, *, top_k):
        rendered.append((len(candidates["within_group"]), score, top_k))
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"vis-score")
        return min(len(candidates["within_group"]), top_k)

    monkeypatch.setattr("pose_service.wapr_score_vis.write_wapr_score_image", write_score_image)

    runtime = WAPRRuntime.__new__(WAPRRuntime)
    runtime.torch = SimpleNamespace(
        cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                             synchronize=lambda: None,
                             max_memory_allocated=lambda: 0),
        as_tensor=lambda value, **_kwargs: Tensor(value),
    )
    runtime.estimator = Estimator()
    runtime.pose_mesh = object()
    runtime.diameter_m = .1
    runtime.score_top_k = 10
    runtime.screening = {}
    runtime.context = object()
    runtime.raw_mesh_tensors = object()

    result = runtime.infer_batch({
        "request_id": "batch-request", "observation_id": "obs", "instances": [
            {"instance_id": "obs:0", "mask": np.ones((2, 2), dtype=np.uint8)},
        ],
        "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
        "depth_m": np.ones((2, 2), dtype=np.float32),
        "K": np.eye(3),
    }, str(tmp_path))

    assert calls == [10]
    assert rendered == [(10, .43, 10)]
    item = result["results"][0]
    assert item["score"] == .43
    assert item["within_group"] == .91
    assert item["between_group"] == 17.5
    preview_path = Path(item["_history_score_preview_path"])
    assert preview_path == tmp_path / "instance-0" / "vis_score.png"
    assert preview_path.read_bytes() == b"vis-score"
    assert result["timings"]["score_vis_ms"] >= 0
