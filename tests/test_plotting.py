"""Tests for the shared plotting styles."""

import matplotlib as mpl
import numpy as np
import matplotlib.pyplot as plt
import pytest

from matplotlib.font_manager import FontProperties

from rydberg.plotting import (
    FONT_SIZE_KEYS,
    MathRomanFormatter,
    _as_math_roman,
    math_tick_labels,
    scale_fonts,
    thin_log,
    thin_points,
    use_style,
)


def test_use_style_applies_sheets_in_order() -> None:
    """Later sheets override earlier ones: poster_font replaces the serif font."""
    with mpl.rc_context():
        use_style("publication")
        assert mpl.rcParams["font.family"] == ["serif"]
        use_style(["poster", "poster_font"])
        assert mpl.rcParams["font.family"] == ["sans-serif"]
        assert mpl.rcParams["font.sans-serif"][0] == "Lato"
        assert mpl.rcParams["font.size"] == 12   # from poster, kept by poster_font
        assert mpl.rcParams["mathtext.fontset"] == "cm"
        assert mpl.rcParams["font.weight"] == 300   # Lato Light, not Hairline


def test_use_style_unknown_sheet_raises() -> None:
    """A missing sheet name raises FileNotFoundError."""
    with mpl.rc_context(), pytest.raises(FileNotFoundError):
        use_style(["publication", "no_such_style"])


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("0.5", r"$\mathrm{0.5}$"),
        ("\N{MINUS SIGN}1", r"$\mathrm{-1}$"),
        (r"$\mathdefault{10^{-5}}$", r"$\mathrm{10^{-5}}$"),
        ("", ""),
    ],
)
def test_as_math_roman(label: str, expected: str) -> None:
    """Plain and \\mathdefault tick labels become upright (Computer Modern) maths."""
    assert _as_math_roman(label) == expected


def test_math_tick_labels_wraps_once_and_keeps_values() -> None:
    """Every axis gets one wrapper; labels keep the inner formatter's values."""
    with mpl.rc_context():
        use_style(["publication", "poster", "poster_font"])
        fig, ax = plt.subplots()
        ax.loglog([1e-5, 1e-1], [1e-11, 1e-1])
        math_tick_labels(fig)
        math_tick_labels(fig)   # second call is a no-op
        formatter = ax.xaxis.get_major_formatter()
        assert isinstance(formatter, MathRomanFormatter)
        assert not isinstance(formatter.inner, MathRomanFormatter)
        fig.canvas.draw()
        labels = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert r"$\mathrm{10^{-3}}$" in labels
        plt.close(fig)


def test_scale_fonts_multiplies_all_sizes() -> None:
    """Every font size, including named ones, is scaled by the factor."""
    with mpl.rc_context():
        use_style(["publication", "poster"])
        mpl.rcParams["figure.titlesize"] = "large"   # a named size, 1.2 * font.size
        before = {key: FontProperties(size=mpl.rcParams[key]).get_size_in_points()
                  for key in FONT_SIZE_KEYS}
        scale_fonts(1.5)
        for key, size in before.items():
            assert mpl.rcParams[key] == pytest.approx(1.5 * size)


def test_scale_fonts_rejects_non_positive() -> None:
    """A zero or negative factor raises ValueError."""
    with mpl.rc_context(), pytest.raises(ValueError):
        scale_fonts(0.0)


@pytest.mark.parametrize(("n", "every", "expected"), [
    (10, 3, [0, 3, 6, 9]),       # last point already on the stride
    (11, 3, [0, 3, 6, 9, 10]),   # last point added
    (5, 1, [0, 1, 2, 3, 4]),     # no thinning
    (1, 4, [0]),                 # single point
])
def test_thin_points_keeps_both_ends(n: int, every: int, expected: list[int]) -> None:
    """Every ``every``-th point is kept, plus the last, in the original order."""
    x = np.arange(n, dtype=np.float64)
    kept_x, kept_y = thin_points(x, 2.0 * x, every)
    np.testing.assert_array_equal(kept_x, expected)
    np.testing.assert_array_equal(kept_y, 2.0 * np.asarray(expected))


def test_thin_points_rejects_zero_stride() -> None:
    """A stride below 1 raises ValueError."""
    with pytest.raises(ValueError):
        thin_points(np.zeros(3), np.zeros(3), 0)


def test_thin_log_keeps_nearest_point_per_target_and_both_ends() -> None:
    """Points nearest a 0.5-decade grid from the smallest x are kept, plus both ends."""
    x = np.array([1e-5, 1.6e-5, 3.2e-5, 1.1e-4, 2.9e-4, 1.2e-3, 2e-3])
    kept_x, kept_y = thin_log(x, 2.0 * x, 2.0)
    # Targets 1e-5, 10^-4.5, 1e-4, 10^-3.5, 1e-3 (2e-3 lies short of 10^-2.5).
    np.testing.assert_array_equal(kept_x, [1e-5, 3.2e-5, 1.1e-4, 2.9e-4, 1.2e-3, 2e-3])
    np.testing.assert_array_equal(kept_y, 2.0 * kept_x)


def test_thin_log_keeps_original_order() -> None:
    """Descending input stays descending."""
    x = np.logspace(0.0, -4.0, 41)
    kept_x, _ = thin_log(x, x, 1.0)
    np.testing.assert_allclose(kept_x, np.logspace(0.0, -4.0, 5))


def test_thin_log_rejects_nonpositive_density() -> None:
    """A density of zero raises ValueError."""
    with pytest.raises(ValueError):
        thin_log(np.ones(3), np.ones(3), 0.0)
