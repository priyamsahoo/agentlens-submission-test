import numpy as np
import pytest

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def test_log_ylim_inverted_via_limits():
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(10, 1)
    assert ax.get_ylim() == (10, 1)
    assert ax.yaxis_inverted()
    plt.close(fig)


def test_log_xlim_inverted_via_limits():
    fig, ax = plt.subplots()
    ax.set_xscale("log")
    ax.set_xlim(100, 1)
    assert ax.get_xlim() == (100, 1)
    assert ax.xaxis_inverted()
    plt.close(fig)


def test_issue_reproduction_log_and_linear():
    y = np.linspace(1000e2, 1, 100)
    x = np.exp(-np.linspace(0, 1, y.size))
    for yscale in ("linear", "log"):
        fig, ax = plt.subplots()
        ax.plot(x, y)
        ax.set_yscale(yscale)
        ax.set_ylim(y.max(), y.min())
        assert ax.yaxis_inverted(), yscale
        assert ax.get_ylim() == (y.max(), y.min())
        plt.close(fig)


def test_log_non_inverted_limits_stay_increasing():
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(1, 10)
    assert ax.get_ylim() == (1, 10)
    assert not ax.yaxis_inverted()
    plt.close(fig)


def test_log_inverted_via_keyword_arguments():
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_ylim(bottom=1000, top=10)
    ax.set_xlim(left=50, right=5)
    assert ax.get_ylim() == (1000, 10)
    assert ax.get_xlim() == (50, 5)
    plt.close(fig)


def test_log_inverted_via_tuple_argument():
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim((1e4, 1e-2))
    assert ax.get_ylim() == (1e4, 1e-2)
    plt.close(fig)


def test_linear_inversion_still_works():
    fig, ax = plt.subplots()
    ax.set_xlim(4, -5)
    ax.set_ylim(5, -3)
    assert ax.get_xlim() == (4, -5)
    assert ax.get_ylim() == (5, -3)
    plt.close(fig)


def test_invert_yaxis_on_log_scale():
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(1, 100)
    ax.invert_yaxis()
    assert ax.yaxis_inverted()
    assert ax.get_ylim() == (100, 1)
    plt.close(fig)


def test_inverted_log_axis_transform_direction():
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(1000, 1)
    top = ax.transData.transform((0.5, 1000))[1]
    bottom = ax.transData.transform((0.5, 1))[1]
    # Larger data value should be drawn lower in display space.
    assert top < bottom
    plt.close(fig)


def test_inverted_log_limits_survive_further_plotting():
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(1000, 1)
    ax.plot([1, 2, 3], [5, 50, 500])
    assert ax.get_ylim() == (1000, 1)
    plt.close(fig)


def test_inverted_log_limits_propagate_to_shared_axes():
    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
    ax1.set_yscale("log")
    ax1.set_ylim(100, 1)
    assert ax2.get_ylim() == (100, 1)
    plt.close(fig)


def test_3d_axes_limits_inverted():
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim3d(4, -5)
    ax.set_ylim3d(5, -3)
    ax.set_zlim3d(10, 1)
    assert tuple(ax.get_xlim3d()) == (4, -5)
    assert tuple(ax.get_ylim3d()) == (5, -3)
    assert tuple(ax.get_zlim3d()) == (10, 1)
    plt.close(fig)
