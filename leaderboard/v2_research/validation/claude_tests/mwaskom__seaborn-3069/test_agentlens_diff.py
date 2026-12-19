import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from seaborn._core.plot import Plot
from seaborn._core.scales import Nominal


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _first_ax(plot):
    return plot.plot()._figure.axes[0]


def _any_visible(gridlines):
    return any(line.get_visible() for line in gridlines)


def test_nominal_x_limits_span_half_unit_beyond_ticks():
    ax = _first_ax(Plot(x=["a", "b", "c"], y=[1, 2, 3]))
    assert ax.get_xlim() == pytest.approx((-.5, 2.5))


def test_nominal_y_axis_is_inverted_with_half_unit_padding():
    ax = _first_ax(Plot(x=[1, 2, 3], y=["a", "b", "c"]))
    assert ax.get_ylim() == pytest.approx((2.5, -.5))
    assert ax.yaxis_inverted()


def test_nominal_x_limits_scale_with_number_of_categories():
    cats = list("abcde")
    ax = _first_ax(Plot(x=cats, y=list(range(len(cats)))))
    assert ax.get_xlim() == pytest.approx((-.5, len(cats) - .5))


def test_single_category_limits():
    ax = _first_ax(Plot(x=["only", "only"], y=[1, 2]))
    assert ax.get_xlim() == pytest.approx((-.5, .5))


def test_repeated_categories_use_unique_levels():
    ax = _first_ax(Plot(x=["a", "b", "a", "c", "b"], y=[1, 2, 3, 4, 5]))
    assert ax.get_xlim() == pytest.approx((-.5, 2.5))


def test_nominal_axes_have_no_grid_even_when_style_requests_grid():
    with mpl.rc_context({"axes.grid": True}):
        ax_x = _first_ax(Plot(x=["a", "b", "c"], y=[1, 2, 3]))
        ax_y = _first_ax(Plot(x=[1, 2, 3], y=["a", "b", "c"]))
    assert not _any_visible(ax_x.xaxis.get_gridlines())
    assert not _any_visible(ax_y.yaxis.get_gridlines())


def test_continuous_axis_not_inverted_or_category_padded():
    ax = _first_ax(Plot(x=["a", "b", "c"], y=[10, 20, 30]))
    lo, hi = ax.get_ylim()
    assert lo < hi
    assert not ax.yaxis_inverted()
    assert lo <= 10 and hi >= 30

    ax2 = _first_ax(Plot(x=[10, 20, 30], y=["a", "b", "c"]))
    lo2, hi2 = ax2.get_xlim()
    assert lo2 < hi2
    assert not ax2.xaxis_inverted()


def test_user_limits_override_nominal_defaults():
    lim = (-1, 2.1)
    p = Plot(x=["a", "b", "c"], y=["u", "v", "w"])
    ax = p.limit(x=lim, y=lim).plot()._figure.axes[0]
    assert ax.get_xlim() == pytest.approx(lim)
    assert ax.get_ylim() == pytest.approx(lim)


def test_user_category_limits_are_respected():
    p = Plot(x=["a", "b", "c", "d"], y=[1, 2, 3, 4])
    ax = p.limit(x=("a", "b")).plot()._figure.axes[0]
    assert ax.get_xlim() == pytest.approx((-.5, 1.5))


def test_explicit_nominal_scale_on_numeric_data():
    p = Plot(x=[1, 2, 3, 4], y=[5, 6, 7, 8]).scale(x=Nominal())
    ax = _first_ax(p)
    assert ax.get_xlim() == pytest.approx((-.5, 3.5))
    assert not _any_visible(ax.xaxis.get_gridlines())

    p = Plot(x=[5, 6, 7, 8], y=[1, 2, 3, 4]).scale(y=Nominal())
    ax = _first_ax(p)
    assert ax.get_ylim() == pytest.approx((3.5, -.5))


def test_nominal_tweaks_apply_to_every_facet():
    df = pd.DataFrame({
        "x": ["a", "b", "c", "a", "b"],
        "y": [1, 2, 3, 4, 5],
        "col": ["u", "u", "u", "v", "v"],
    })
    fig = Plot(df, x="x", y="y").facet(col="col").plot()._figure
    assert len(fig.axes) == 2
    for ax in fig.axes:
        assert ax.get_xlim() == pytest.approx((-.5, 2.5))
        assert not _any_visible(ax.xaxis.get_gridlines())


def test_paired_axes_only_nominal_one_is_adjusted():
    df = pd.DataFrame({
        "cat": ["a", "b", "c"],
        "num": [10., 20., 30.],
        "y": [1, 2, 3],
    })
    fig = Plot(df, y="y").pair(x=["cat", "num"]).plot()._figure
    ax_cat, ax_num = fig.axes[:2]
    assert ax_cat.get_xlim() == pytest.approx((-.5, 2.5))
    lo, hi = ax_num.get_xlim()
    assert lo < hi
    assert (lo, hi) != pytest.approx((-.5, 2.5))
    assert lo <= 10 and hi >= 30
