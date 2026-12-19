import io

import pytest

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.legend import Legend


def _texts(leg):
    return [t.get_text() for t in leg.get_texts()]


def test_subfigure_legend_from_issue():
    subfig = plt.figure().subfigures()
    ax = subfig.subplots()
    ax.plot([0, 1, 2], [0, 1, 2], label="test")
    leg = subfig.legend()
    assert isinstance(leg, Legend)
    assert _texts(leg) == ["test"]


def test_subfigure_legend_belongs_to_subfigure():
    subfig = plt.figure().subfigures()
    ax = subfig.subplots()
    ax.plot([0, 1], [0, 1], label="line")
    leg = subfig.legend()
    assert leg.figure is subfig


def test_subfigure_legend_is_registered_on_subfigure():
    subfig = plt.figure().subfigures()
    ax = subfig.subplots()
    ax.plot([0, 1], [0, 1], label="line")
    leg = subfig.legend()
    assert leg in subfig.legends


def test_subfigure_legend_with_explicit_handles_and_labels():
    subfig = plt.figure().subfigures()
    ax = subfig.subplots()
    line1, = ax.plot([0, 1], [0, 1])
    line2, = ax.plot([0, 1], [1, 0])
    leg = subfig.legend([line1, line2], ["first", "second"])
    assert _texts(leg) == ["first", "second"]


def test_each_subfigure_gets_its_own_legend():
    fig = plt.figure()
    subfigs = fig.subfigures(1, 2)
    legends = []
    for i, sf in enumerate(subfigs):
        ax = sf.subplots()
        ax.plot([0, 1], [0, i], label="line%d" % i)
        legends.append(sf.legend())
    for i, (sf, leg) in enumerate(zip(subfigs, legends)):
        assert leg.figure is sf
        assert _texts(leg) == ["line%d" % i]


def test_nested_subfigure_legend():
    fig = plt.figure()
    outer = fig.subfigures(1, 2)
    inner = outer[0].subfigures(2, 1)
    ax = inner[0].subplots()
    ax.plot([0, 1], [0, 1], label="inner")
    leg = inner[0].legend()
    assert leg.figure is inner[0]
    assert _texts(leg) == ["inner"]


def test_subfigure_legend_draws():
    fig = plt.figure()
    subfig = fig.subfigures()
    ax = subfig.subplots()
    ax.plot([0, 1], [0, 1], label="line")
    leg = subfig.legend()
    fig.canvas.draw()
    bbox = leg.get_window_extent(fig.canvas.get_renderer())
    assert bbox.width > 0
    assert bbox.height > 0


def test_subfigure_legend_savefig():
    fig = plt.figure()
    subfigs = fig.subfigures(1, 2)
    for sf in subfigs:
        ax = sf.subplots()
        ax.plot([0, 1], [0, 1], label="line")
        sf.legend()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getvalue()


def test_legend_constructor_accepts_subfigure_parent():
    subfig = plt.figure().subfigures()
    handle = mlines.Line2D([0], [0])
    leg = Legend(subfig, [handle], ["direct"])
    assert leg.figure is subfig
    assert _texts(leg) == ["direct"]


def test_legend_rejects_invalid_parent():
    with pytest.raises(TypeError):
        Legend(object(), [], [])


def test_subfigure_legend_accepts_loc_and_title():
    subfig = plt.figure().subfigures()
    ax = subfig.subplots()
    ax.plot([0, 1], [0, 1], label="line")
    leg = subfig.legend(loc="upper left", title="My title")
    assert leg.get_title().get_text() == "My title"
    assert _texts(leg) == ["line"]


def test_figure_legend_still_works():
    fig = plt.figure()
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], label="line")
    leg = fig.legend()
    assert leg.figure is fig
    assert _texts(leg) == ["line"]
