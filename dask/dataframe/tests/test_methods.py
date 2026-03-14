from __future__ import annotations

import numpy as np
import pandas as pd

from dask.dataframe import methods


def test_assign_not_modifying_array_inplace():
    df = pd.DataFrame({"a": [1, 2, 3], "b": 1.5})
    result = methods.assign(df, "a", 5)
    assert not np.shares_memory(df["a"].values, result["a"].values)
    assert np.shares_memory(df["b"].values, result["b"].values)


def test_try_loc_no_cindexer_on_nonmonotonic_index():
    # When a partition has a non-monotonic index and the label is absent,
    # try_loc raises a KeyError internally and falls back to an empty result.
    # With cindexer=None the fallback must not pass None to .loc[:, None].
    df = pd.DataFrame({"a": [3, 1, 2]}, index=[30, 10, 20])
    result = methods.try_loc(df, slice(99, 99), None)
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["a"]
    assert len(result) == 0


def test_try_loc_with_cindexer_on_nonmonotonic_index():
    df = pd.DataFrame({"a": [3, 1, 2], "b": [4, 5, 6]}, index=[30, 10, 20])
    result = methods.try_loc(df, slice(99, 99), "a")
    assert isinstance(result, pd.Series)
    assert result.name == "a"
    assert len(result) == 0
