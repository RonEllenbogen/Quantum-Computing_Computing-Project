"""Shared plotting style and figure export.

All presented figures go through :func:`use_style` and :func:`save_figure` so
that the report, poster and slides share consistent fonts, sizes and colours.
"""

from collections.abc import Sequence
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import Formatter
from numpy.typing import NDArray

DEFAULT_FIGURE_DIR = Path("results/figures")


def use_style(name: str | Sequence[str] = "publication") -> None:
    """Activate one or more Matplotlib style sheets shipped with the package.

    Parameters
    ----------
    name : str or sequence of str, default "publication"
        Name of a ``.mplstyle`` file in ``rydberg/styles/`` (without suffix),
        or several names, applied in order so that later sheets override
        earlier ones (e.g. ``["poster", "poster_font"]`` on top of
        ``"publication"``).

    Raises
    ------
    FileNotFoundError
        If no style sheet with a given name exists. Sheets before it in the
        sequence have already been applied.
    """
    for single in [name] if isinstance(name, str) else name:
        resource = files("rydberg").joinpath("styles", f"{single}.mplstyle")
        with as_file(resource) as style_path:
            if not style_path.is_file():
                raise FileNotFoundError(f"Style sheet not found: {single}.mplstyle")
            plt.style.use(style_path)


FONT_SIZE_KEYS = (
    "font.size",
    "axes.titlesize",
    "axes.labelsize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
    "figure.titlesize",
)


def scale_fonts(factor: float) -> None:
    """Multiply every font size of the active style by ``factor``.

    Used for a figure that is shown wider than others on the same page: a
    figure saved ``factor`` times wider is shrunk ``factor`` times more when
    fitted to the same width, so scaling its fonts by ``factor`` makes its text
    appear the same size. Named sizes (e.g. "small") are first resolved to
    points relative to ``font.size``.

    Parameters
    ----------
    factor : float
        Positive scale factor (dimensionless).

    Raises
    ------
    ValueError
        If ``factor`` is not positive.
    """
    if factor <= 0:
        raise ValueError(f"factor must be positive, got {factor}.")
    # rcParams is typed with Literal keys; go through Any to index it with str.
    rc: Any = plt.rcParams
    sizes = {key: FontProperties(size=rc[key]).get_size_in_points()
             if key != "font.size" else float(rc[key]) for key in FONT_SIZE_KEYS}
    for key, size in sizes.items():
        rc[key] = size * factor


def thin_points(
    x: NDArray[np.float64], y: NDArray[np.float64], every: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Keep every ``every``-th point of a series, always including both ends.

    Parameters
    ----------
    x, y : numpy.ndarray
        Coordinates of the series (any units), of equal length.
    every : int
        Keep one point in ``every`` (1 keeps all).

    Returns
    -------
    tuple of numpy.ndarray
        The kept ``x`` and ``y``, in their original order, so the plotted range
        is not shortened by the thinning.
    """
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}.")
    keep = np.unique(np.append(np.arange(0, len(x), every), len(x) - 1))
    return x[keep], y[keep]


def thin_log(
    x: NDArray[np.float64], y: NDArray[np.float64], per_decade: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Keep about ``per_decade`` points per decade of ``x``, evenly spaced in log x.

    For data whose x values are not evenly spaced in log x, so that thinning
    by stride (:func:`thin_points`) leaves uneven gaps on a log axis. Targets
    are placed every 1 / ``per_decade`` decades from the smallest x upwards,
    and the point nearest (in log x) to each target is kept, together with
    both ends of the range.

    Parameters
    ----------
    x : numpy.ndarray
        Positive x coordinates (any units).
    y : numpy.ndarray
        y coordinates (any units), of the same length.
    per_decade : float
        Number of targets per decade of x; must be positive.

    Returns
    -------
    tuple of numpy.ndarray
        The kept ``x`` and ``y``, in their original order.
    """
    if not per_decade > 0:
        raise ValueError(f"per_decade must be positive, got {per_decade}.")
    log_x = np.log10(np.asarray(x, dtype=np.float64))
    lo, hi = float(np.min(log_x)), float(np.max(log_x))
    n_targets = int(np.floor((hi - lo) * per_decade + 1e-9)) + 1
    targets = lo + np.arange(n_targets) / per_decade
    nearest = np.abs(log_x[None, :] - targets[:, None]).argmin(axis=1)
    keep = np.unique(np.concatenate([nearest, [np.argmin(log_x), np.argmax(log_x)]]))
    return x[keep], y[keep]


def _as_math_roman(label: str) -> str:
    """Return a tick label rewritten as upright maths, e.g. "0.5" -> "$\\mathrm{0.5}$".

    Labels already in maths mode have ``\\mathdefault`` (which renders in the
    text font) replaced by ``\\mathrm`` (Computer Modern roman with the
    ``cm`` mathtext font set). Empty labels are returned unchanged.
    """
    if not label:
        return label
    if label.startswith("$") and label.endswith("$") and len(label) > 1:
        body = label[1:-1].replace(r"\mathdefault", r"\mathrm")
    else:
        body = r"\mathrm{" + label + "}"
    return "$" + body.replace("\N{MINUS SIGN}", "-") + "$"


class MathRomanFormatter(Formatter):
    """Tick formatter that renders another formatter's labels as upright maths.

    Used on poster figures, whose text is set in Lato but whose numbers (in
    LaTeX maths mode on the poster) are set in Latin Modern: tick numbers then
    match the numbers in the poster's text rather than its words.

    Parameters
    ----------
    inner : matplotlib.ticker.Formatter
        The formatter whose labels are converted (e.g. the axis's default).
    """

    def __init__(self, inner: Formatter) -> None:
        self.inner = inner

    def set_axis(self, axis: Any) -> None:  # noqa: D102 - as the base class (Axis or a stand-in)
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def set_locs(self, locs: list[float]) -> None:  # noqa: D102 - as the base class
        self.inner.set_locs(locs)

    def __call__(self, x: float, pos: int | None = None) -> str:  # noqa: D102 - as the base class
        return _as_math_roman(self.inner(x, pos))

    def get_offset(self) -> str:  # noqa: D102 - as the base class
        return _as_math_roman(self.inner.get_offset())


def math_tick_labels(fig: Figure) -> None:
    """Render every tick label of ``fig`` as upright maths (see :class:`MathRomanFormatter`).

    Call after the axes are fully set up (scales and formatters), before saving.
    Already-converted axes are left alone, so calling twice is harmless.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure whose axes are changed in place.
    """
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for get, set_ in ((axis.get_major_formatter, axis.set_major_formatter),
                              (axis.get_minor_formatter, axis.set_minor_formatter)):
                current = get()
                if not isinstance(current, MathRomanFormatter):
                    set_(MathRomanFormatter(current))


def save_figure(
    fig: Figure,
    name: str,
    outdir: str | Path = DEFAULT_FIGURE_DIR,
) -> tuple[Path, Path]:
    """Save a figure as both PDF (for LaTeX) and PNG (for the README).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        File stem, without suffix.
    outdir : str or pathlib.Path, default "results/figures"
        Output directory; created if it does not exist.

    Returns
    -------
    tuple of pathlib.Path
        Paths of the written PDF and PNG files.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / f"{name}.pdf"
    png_path = outdir / f"{name}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    return pdf_path, png_path
