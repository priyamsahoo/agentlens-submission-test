import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.testing.decorators import check_figures_equal


X = np.arange(0.0, 2 * np.pi, 0.01)
Y = np.sin(X)


def _tick_state(axis, which="major"):
    ticks = axis.get_major_ticks() if which == "major" else axis.get_minor_ticks()
    return [
        (t.tick1line.get_visible(), t.tick2line.get_visible(),
         t.label1.get_visible(), t.label2.get_visible(),
         t.gridline.get_visible())
        for t in ticks
    ]


def _labels_visible(axis):
    return [t.label1.get_visible() for t in axis.get_major_ticks()]


def _make_grid(nrows, ncols, clear, minor=False, **kwargs):
    fig = plt.figure()
    axs = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False, **kwargs))
    for ax in axs.flat:
        if clear:
            ax.clear()
        ax.plot(X, Y)
        if minor:
            ax.minorticks_on()
    fig.canvas.draw()
    return fig, axs


@check_figures_equal(extensions=["png"])
def test_shared_axes_clear_matches_uncleared(fig_test, fig_ref):
    axs = fig_ref.subplots(2, 2, sharex=True, sharey=True)
    for ax in axs.flat:
        ax.plot(X, Y)

    axs = fig_test.subplots(2, 2, sharex=True, sharey=True)
    for ax in axs.flat:
        ax.clear()
        ax.plot(X, Y)


@check_figures_equal(extensions=["png"])
def test_single_axes_clear_matches_uncleared(fig_test, fig_ref):
    ax = fig_ref.subplots()
    ax.plot(X, Y)

    ax = fig_test.subplots()
    ax.clear()
    ax.plot(X, Y)


def test_shared_inner_tick_labels_stay_hidden_after_clear():
    fig, axs = _make_grid(2, 2, clear=True, sharex=True, sharey=True)
    # Top row: x tick labels hidden.
    assert not any(_labels_visible(axs[0, 0].xaxis))
    assert not any(_labels_visible(axs[0, 1].xaxis))
    # Bottom row: x tick labels shown.
    assert all(_labels_visible(axs[1, 0].xaxis))
    assert all(_labels_visible(axs[1, 1].xaxis))
    # Right column: y tick labels hidden.
    assert not any(_labels_visible(axs[0, 1].yaxis))
    assert not any(_labels_visible(axs[1, 1].yaxis))
    # Left column: y tick labels shown.
    assert all(_labels_visible(axs[0, 0].yaxis))
    assert all(_labels_visible(axs[1, 0].yaxis))


def test_shared_tick_state_same_as_without_clear():
    fig_ref, axs_ref = _make_grid(2, 2, clear=False, sharex=True, sharey=True)
    fig_test, axs_test = _make_grid(2, 2, clear=True, sharex=True, sharey=True)
    for ax_ref, ax_test in zip(axs_ref.flat, axs_test.flat):
        assert _tick_state(ax_test.xaxis) == _tick_state(ax_ref.xaxis)
        assert _tick_state(ax_test.yaxis) == _tick_state(ax_ref.yaxis)


def test_single_axes_no_extra_ticks_after_clear():
    fig_ref, axs_ref = _make_grid(1, 1, clear=False)
    fig_test, axs_test = _make_grid(1, 1, clear=True)
    ax_ref = axs_ref[0, 0]
    ax_test = axs_test[0, 0]
    assert _tick_state(ax_test.xaxis) == _tick_state(ax_ref.xaxis)
    assert _tick_state(ax_test.yaxis) == _tick_state(ax_ref.yaxis)


def test_explicit_no_top_right_ticks_after_clear():
    with mpl.rc_context({"xtick.top": False, "ytick.right": False,
                         "xtick.bottom": True, "ytick.left": True}):
        fig, ax = plt.subplots()
        ax.clear()
        ax.plot(X, Y)
        fig.canvas.draw()
        assert not any(t.tick2line.get_visible()
                       for t in ax.xaxis.get_major_ticks())
        assert not any(t.tick2line.get_visible()
                       for t in ax.yaxis.get_major_ticks())
        assert all(t.tick1line.get_visible()
                   for t in ax.xaxis.get_major_ticks())
        assert all(t.tick1line.get_visible()
                   for t in ax.yaxis.get_major_ticks())


def test_sharex_only_clear_keeps_top_labels_hidden():
    fig, axs = _make_grid(2, 1, clear=True, sharex=True)
    assert not any(_labels_visible(axs[0, 0].xaxis))
    assert all(_labels_visible(axs[1, 0].xaxis))
    assert all(_labels_visible(axs[0, 0].yaxis))
    assert all(_labels_visible(axs[1, 0].yaxis))


def test_sharey_only_clear_keeps_right_labels_hidden():
    fig, axs = _make_grid(1, 2, clear=True, sharey=True)
    assert all(_labels_visible(axs[0, 0].yaxis))
    assert not any(_labels_visible(axs[0, 1].yaxis))
    assert all(_labels_visible(axs[0, 0].xaxis))
    assert all(_labels_visible(axs[0, 1].xaxis))


def test_repeated_clear_keeps_shared_labels_hidden():
    fig = plt.figure()
    axs = fig.subplots(2, 2, sharex=True, sharey=True)
    for _ in range(3):
        for ax in axs.flat:
            ax.clear()
            ax.plot(X, Y)
    fig.canvas.draw()
    assert not any(_labels_visible(axs[0, 0].xaxis))
    assert not any(_labels_visible(axs[0, 1].yaxis))
    assert not any(_labels_visible(axs[1, 1].yaxis))
    assert all(_labels_visible(axs[1, 0].xaxis))
    assert all(_labels_visible(axs[1, 0].yaxis))


def test_axes_remain_linked_after_clear():
    fig, axs = _make_grid(2, 2, clear=True, sharex=True, sharey=True)
    axs[0, 0].set_xlim(1, 2)
    axs[1, 1].set_ylim(-0.5, 0.5)
    for ax in axs.flat:
        assert tuple(ax.get_xlim()) == (1, 2)
        assert tuple(ax.get_ylim()) == (-0.5, 0.5)


def test_grid_rcparam_respected_after_clear():
    with mpl.rc_context({"axes.grid": True, "axes.grid.which": "major"}):
        fig, ax = plt.subplots()
        ax.clear()
        ax.plot(X, Y)
        fig.canvas.draw()
        assert all(t.gridline.get_visible() for t in ax.xaxis.get_major_ticks())
        assert all(t.gridline.get_visible() for t in ax.yaxis.get_major_ticks())
    with mpl.rc_context({"axes.grid": False}):
        fig, ax = plt.subplots()
        ax.clear()
        ax.plot(X, Y)
        fig.canvas.draw()
        assert not any(t.gridline.get_visible()
                       for t in ax.xaxis.get_major_ticks())
        assert not any(t.gridline.get_visible()
                       for t in ax.yaxis.get_major_ticks())


def test_shared_minor_tick_state_same_as_without_clear():
    fig_ref, axs_ref = _make_grid(2, 2, clear=False, minor=True,
                                  sharex=True, sharey=True)
    fig_test, axs_test = _make_grid(2, 2, clear=True, minor=True,
                                    sharex=True, sharey=True)
    for ax_ref, ax_test in zip(axs_ref.flat, axs_test.flat):
        assert (_tick_state(ax_test.xaxis, "minor")
                == _tick_state(ax_ref.xaxis, "minor"))
        assert (_tick_state(ax_test.yaxis, "minor")
                == _tick_state(ax_ref.yaxis, "minor"))
