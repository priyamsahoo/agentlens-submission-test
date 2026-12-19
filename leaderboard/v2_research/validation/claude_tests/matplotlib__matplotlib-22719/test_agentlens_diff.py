import logging
import warnings

import numpy as np
import pytest

import matplotlib.category as cat
import matplotlib.pyplot as plt
from matplotlib import MatplotlibDeprecationWarning


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_plot_empty_data_on_category_xaxis_no_warning():
    fig, ax = plt.subplots()
    ax.xaxis.update_units(["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        lines = ax.plot([], [])
    assert len(lines) == 1
    assert len(lines[0].get_xdata()) == 0
    assert len(lines[0].get_ydata()) == 0


def test_plot_empty_data_on_category_yaxis_no_warning():
    fig, ax = plt.subplots()
    ax.yaxis.update_units(["low", "high"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        lines = ax.plot([], [])
    assert len(lines) == 1
    assert lines[0].get_path().vertices.size == 0


def test_convert_xunits_empty_list_no_warning():
    fig, ax = plt.subplots()
    ax.xaxis.update_units(["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        result = ax.convert_xunits([])
    assert np.asarray(result).size == 0


def test_axis_convert_units_empty_array_no_warning():
    fig, ax = plt.subplots()
    ax.xaxis.update_units(["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        result = ax.xaxis.convert_units(np.array([], dtype=float))
    assert np.asarray(result).size == 0


def test_str_category_converter_convert_empty():
    unit = cat.UnitData(["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        result = cat.StrCategoryConverter.convert([], unit, None)
    assert np.asarray(result).size == 0


def test_scatter_empty_data_on_category_axes_no_warning():
    fig, ax = plt.subplots()
    ax.xaxis.update_units(["a", "b"])
    ax.yaxis.update_units(["c", "d"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        coll = ax.scatter([], [])
        fig.canvas.draw()
    assert len(coll.get_offsets()) == 0


def test_draw_figure_with_empty_line_on_category_axis_no_warning():
    fig, ax = plt.subplots()
    ax.plot(["a", "b", "c"], [1, 2, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        ax.plot([], [])
        fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["a", "b", "c"]


def test_category_mapping_unchanged_by_empty_plot():
    fig, ax = plt.subplots()
    ax.xaxis.update_units(["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        ax.plot([], [])
        line, = ax.plot(["b", "c"], [1, 2])
    np.testing.assert_array_equal(
        ax.xaxis.convert_units(["a", "b", "c"]), [0, 1, 2])
    np.testing.assert_array_equal(line.get_xydata()[:, 0], [1, 2])


def test_unit_data_update_with_empty_data_does_not_log(caplog):
    unit = cat.UnitData(["a", "b"])
    with caplog.at_level(logging.INFO, logger="matplotlib.category"):
        unit.update([])
    category_records = [r for r in caplog.records
                        if r.name == "matplotlib.category"
                        and r.levelno >= logging.INFO]
    assert category_records == []


def test_unit_data_empty_construction_does_not_log(caplog):
    with caplog.at_level(logging.INFO, logger="matplotlib.category"):
        cat.UnitData([])
    category_records = [r for r in caplog.records
                        if r.name == "matplotlib.category"
                        and r.levelno >= logging.INFO]
    assert category_records == []


def test_numeric_data_through_category_converter_still_warns():
    fig, ax = plt.subplots()
    ax.xaxis.update_units(["a", "b"])
    with pytest.warns(MatplotlibDeprecationWarning):
        ax.xaxis.convert_units([1, 2])


def test_empty_plot_then_string_data_on_fresh_category_axis():
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        ax.plot(["x", "y"], [1, 2])
        ax.plot([], [])
        ax.plot(["y", "z"], [3, 4])
        fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["x", "y", "z"]
