"""The configuration label of a graph plot's edge, as the Qewton frontend
draws it: one thin frame per axes, joined by ``×``, with the sizes inside
and on the frame's top line a tag saying what the axes are about: the
variables of feature axes, else the kind's symbol (Ω geometry, 𝓕
features, 𝓑 batch). An ellipsis, any number of axes, is a dashed frame
around ``⋯``. For example ``[GeometryAxes([16]), FeatureAxes([2])]`` reads
``Ω 16 × 𝓕 2``.

Text is TeX source drawn in the math style of
:mod:`~qewton.visualization.text_outlines`. Sizes are in units of the
label's font size, taken from the frontend's label (13 px).
"""

import re
from dataclasses import dataclass

from qewton.config.axes import BatchAxes, FeatureAxes, GeometryAxes
from qewton.visualization import text_outlines as text
from qewton.visualization.plots.graph.result import LabelFrame, TextLayout

#: Room inside a frame, left, right, above and below the sizes.
PAD_LEFT, PAD_RIGHT, PAD_TOP, PAD_BOTTOM = 0.38, 0.54, 0.15, 0.08
#: Height of the line of sizes inside a frame.
LINE_HEIGHT = 1.23
#: Size of a tag, and how far its top stands out above its frame.
TAG_SCALE, TAG_OVERHANG = 0.85, 0.62
#: Where a tag's glyphs start, from the frame's left edge, and the free
#: line around them.
TAG_INSET, TAG_CLEARANCE = 0.23, 0.12
#: Room on both sides of the ``×`` between frames.
TIMES_MARGIN = 0.35
#: Room around the frames inside the label's background.
MARGIN_SIDE, MARGIN_BOTTOM = 0.31, 0.15

_TAGS = {BatchAxes: r"\mathcal{B}", FeatureAxes: r"\mathcal{F}", GeometryAxes: r"\Omega"}
_TIMES = r"\times"


@dataclass(frozen=True)
class AxesPart:
    """One axes of a configuration label.

    Args:
        tag: TeX on the frame's top line, or None.
        sizes: TeX of the sizes inside the frame.
        dashed: Whether the frame is dashed (an ellipsis).
    """

    tag: str | None
    sizes: str
    dashed: bool = False


def label_parts(configuration) -> list[AxesPart]:
    """The axes of `configuration` as label parts.

    Args:
        configuration: A data configuration.

    Returns:
        list of AxesPart: One part per axes.
    """
    return [_part(axes) for axes in configuration.axes]


def label_size(parts, size: float) -> tuple[float, float]:
    """Width and height of the label of `parts`, background included.

    Args:
        parts: The label's parts.
        size: Font size of the sizes in layout units.

    Returns:
        tuple of float: ``(width, height)``.
    """
    widths = [_frame_width(part, size) for part in parts]
    times = text.text_width(_TIMES, size, text.MATH) + 2 * TIMES_MARGIN * size
    width = sum(widths) + times * max(len(parts) - 1, 0) + 2 * MARGIN_SIDE * size
    return width, _height(size)


def place_label(parts, x0: float, y0: float, size: float):
    """The frames and texts of the label of `parts` with the top left of its
    background at ``(x0, y0)``.

    Args:
        parts: The label's parts.
        x0: Left of the background.
        y0: Top of the background.
        size: Font size of the sizes in layout units.

    Returns:
        tuple: ``(frames, texts)``, a list of
            :class:`~qewton.visualization.plots.graph.result.LabelFrame` and a
            list of :class:`~qewton.visualization.plots.graph.result.TextLayout`.
    """
    top = y0 + TAG_OVERHANG * size
    bottom = top + _frame_height(size)
    baseline = (top + bottom) / 2 + text.CAP_HEIGHT * size / 2
    tag_size = TAG_SCALE * size
    frames, texts = [], []
    x = x0 + MARGIN_SIDE * size
    for i, part in enumerate(parts):
        if i:
            x += TIMES_MARGIN * size
            texts.append(TextLayout(_TIMES, x, baseline, size, text.MATH))
            x += text.text_width(_TIMES, size, text.MATH) + TIMES_MARGIN * size
        width = _frame_width(part, size)
        gap = None
        if part.tag is not None:
            start = x + TAG_INSET * size
            texts.append(TextLayout(part.tag, start, top + 0.06 * size, tag_size, text.MATH))
            gap = (
                start - TAG_CLEARANCE * size,
                start + _tag_width(part.tag, size) + TAG_CLEARANCE * size,
            )
        texts.append(TextLayout(part.sizes, x + PAD_LEFT * size, baseline, size, text.MATH))
        frames.append(LabelFrame(box=(x, top, x + width, bottom), dashed=part.dashed, gap=gap))
        x += width
    return frames, texts


def _part(axes) -> AxesPart:
    if axes.is_ellipsis:
        return AxesPart(tag=None, sizes=r"\cdots", dashed=True)
    sizes = rf"\,{_TIMES}\,".join(_size(dim) for dim in axes.shape) or r"\cdot"
    names = [_math_name(name) for name in _variable_names(axes)] if isinstance(axes, FeatureAxes) else []
    tag = r",\,".join(names) if names else _TAGS.get(type(axes))
    return AxesPart(tag=tag, sizes=sizes)


def _size(dim) -> str:
    if dim.is_ellipsis:
        return r"\cdots"
    return "?" if dim.size is None else str(dim.size)


def _variable_names(axes) -> list[str]:
    # The variable along the axes, or the named components of an unnamed
    # composite.
    variable = axes.variables
    if variable is None or variable.is_empty:
        return []
    if variable.name:
        return [variable.name]
    return [child.name for child in variable.children if child.name]


def _math_name(name: str) -> str:
    # Variable names are TeX source (see `Variable.math_name`); one that is
    # no valid formula is set in typewriter letters.
    try:
        text.outline(name, text.MATH)
    except ValueError:
        escaped = re.sub(r"([_$%#&{}\\])", r"\\\1", name)
        return rf"\mathtt{{{escaped}}}"
    return name


def _tag_width(tag: str, size: float) -> float:
    return text.text_width(tag, TAG_SCALE * size, text.MATH)


def _frame_width(part: AxesPart, size: float) -> float:
    content = text.text_width(part.sizes, size, text.MATH)
    if part.tag is not None:
        # At least as wide as its tag, the tag clear of the right corner.
        content = max(content, TAG_INSET * size + _tag_width(part.tag, size) - PAD_LEFT * size)
    return content + (PAD_LEFT + PAD_RIGHT) * size


def _frame_height(size: float) -> float:
    return (PAD_TOP + LINE_HEIGHT + PAD_BOTTOM) * size


def _height(size: float) -> float:
    return TAG_OVERHANG * size + _frame_height(size) + MARGIN_BOTTOM * size
