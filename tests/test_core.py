import numpy as np

from vidsearch.core import fmt_ts, merge_hits
from vidsearch.indexes.numpy_index import NumpyIndex


def test_fmt_ts():
    assert fmt_ts(5) == "0:05"
    assert fmt_ts(151) == "2:31"
    assert fmt_ts(3725) == "1:02:05"


def test_merge_hits():
    hits = [(0.9, {"video": "a", "t": 10}), (0.8, {"video": "a", "t": 11}), (0.7, {"video": "a", "t": 30})]
    assert [m["t"] for _, m in merge_hits(hits)] == [10, 30]


def test_numpy_index(tmp_path):
    idx = NumpyIndex()
    v = np.eye(3, dtype="float32")
    idx.add(v, [{"video": "x", "t": i} for i in range(3)])
    assert idx.search(v[1], 1)[0][1]["t"] == 1
    idx.save(tmp_path)
    assert NumpyIndex.load(tmp_path).search(v[2], 1)[0][1]["t"] == 2
