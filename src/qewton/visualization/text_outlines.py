"""Text as glyph outlines, for drawings whose text must scale with them.

A renderer draws text in points, independent of the data units of the
shapes around it, so a label that fits its box at one figure size
overflows it at another. Drawn as outlines in data units instead, text
grows and shrinks with everything else, on any figure size and zoom, and
its width is known beforehand, so a layout can size boxes to fit it.

The faces are Computer Modern from Matplotlib's own fonts: roman
(``cmr10``) and typewriter (``cmtt10``). The TeX fonts keep their old
(OT1) encoding, in which the roman face has other glyphs at ``_ < > { }
| \\ "``; these come from the typewriter face, and characters beyond
ASCII from DejaVu. Formulas (:data:`MATH`) are TeX source typeset by
Matplotlib's mathtext in Computer Modern.
"""

import functools
import os
from dataclasses import dataclass

import matplotlib
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath, TextToPath

#: The text styles: roman for prose and titles, typewriter for code
#: (class and port names), math for TeX source such as ``16\times 2``.
ROMAN = "roman"
MONO = "mono"
MATH = "math"

#: Height of the capitals and of the lowercase x, in units of the font
#: size, to place text by its visible middle.
CAP_HEIGHT = 0.683
X_HEIGHT = 0.431

#: Size of the small capitals, relative to the font size.
SMALL_CAPS_SCALE = 0.8

_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
_FILES = {
    ROMAN: "cmr10.ttf",
    MONO: "cmtt10.ttf",
    "roman-fallback": "DejaVuSerif.ttf",
    "mono-fallback": "DejaVuSansMono.ttf",
}
_NOT_IN_ROMAN = frozenset('_<>{}|\\"')
# Fonts are measured at this size in points and scaled down to 1.
_MEASURE_SIZE = 100.0
_TO_PATH = TextToPath()
_MATH = FontProperties(math_fontfamily="cm")
_MATH_SIZED = FontProperties(math_fontfamily="cm", size=_MEASURE_SIZE)


@dataclass(frozen=True)
class TextOutline:
    """A text's glyph outlines at font size 1, from the start of its
    baseline, y upward.

    Args:
        segments: ``(code, coordinates)`` per path segment, with the
            codes of :class:`matplotlib.path.Path`.
        width: Advance width.

    Attributes:
        segments (tuple): The path segments.
        width (float): Advance width at font size 1.
    """

    segments: tuple
    width: float

    def svg_path(self, x: float, y: float, size: float, anchor: str = "start") -> str:
        """The outlines as an SVG path in a plot's frame, y growing upward.

        Args:
            x: Horizontal position of the anchor.
            y: Baseline.
            size: Font size in data units.
            anchor: Which part of the text is at `x`: ``"start"``,
                ``"middle"`` or ``"end"``.

        Returns:
            str: The path, empty for text without glyphs (e.g. spaces).
        """
        x0 = x - {"start": 0.0, "middle": 0.5, "end": 1.0}[anchor] * self.width * size
        parts = []
        for code, coordinates in self.segments:
            points = " ".join(
                f"{x0 + size * coordinates[i]:.4f},{y + size * coordinates[i + 1]:.4f}"
                for i in range(0, len(coordinates), 2)
            )
            if code == Path.MOVETO:
                parts.append("M" + points)
            elif code == Path.LINETO:
                parts.append("L" + points)
            elif code == Path.CURVE3:
                parts.append("Q" + points)
            elif code == Path.CURVE4:
                parts.append("C" + points)
            elif code == Path.CLOSEPOLY:
                parts.append("Z")
        return "".join(parts)


def text_width(text: str, size: float, style: str = ROMAN, small_caps: bool = False) -> float:
    """Advance width of `text` in data units.

    Args:
        text: The text.
        size: Font size in data units.
        style: :data:`ROMAN`, :data:`MONO` or :data:`MATH`.
        small_caps: Whether lowercase letters are drawn as small capitals;
            not for :data:`MATH`.

    Returns:
        float: The width.
    """
    return outline(text, style, small_caps).width * size


@functools.lru_cache(maxsize=4096)
def outline(text: str, style: str = ROMAN, small_caps: bool = False) -> TextOutline:
    """The glyph outlines of `text` at font size 1.

    Args:
        text: The text.
        style: :data:`ROMAN`, :data:`MONO` or :data:`MATH`.
        small_caps: Whether lowercase letters are drawn as small capitals;
            not for :data:`MATH`.

    Returns:
        TextOutline: Its outlines and width.

    Raises:
        ValueError: For an unknown style, or :data:`MATH` text that is no
            valid mathtext.
    """
    if style == MATH:
        return _math_outline(text)
    if style not in (ROMAN, MONO):
        raise ValueError(
            f"Unknown text style {style!r}; expected {ROMAN!r}, {MONO!r} or {MATH!r}."
        )
    segments, x = [], 0.0
    for chunk, font, scale in _runs(text, style, small_caps):
        # Matplotlib makes no path of blanks alone; they only advance.
        if chunk.strip():
            path = TextPath((0, 0), chunk, size=1.0, prop=_properties(font))
            for vertices, code in path.iter_segments(simplify=False, curves=True):
                coordinates = []
                for i in range(0, len(vertices), 2):
                    coordinates += [x + scale * vertices[i], scale * vertices[i + 1]]
                segments.append((int(code), tuple(coordinates)))
        width, _height, _descent = _TO_PATH.get_text_width_height_descent(
            chunk, _sized(font), ismath=False
        )
        x += scale * width / _MEASURE_SIZE
    return TextOutline(segments=tuple(segments), width=x)


def _math_outline(source: str) -> TextOutline:
    if not source.strip():
        return TextOutline(segments=(), width=0.0)
    formula = f"${source}$"
    path = TextPath((0, 0), formula, size=1.0, prop=_MATH)
    segments = tuple(
        (int(code), tuple(float(v) for v in vertices))
        for vertices, code in path.iter_segments(simplify=False, curves=True)
    )
    width, _height, _descent = _TO_PATH.get_text_width_height_descent(formula, _MATH_SIZED, ismath=True)
    return TextOutline(segments=segments, width=width / _MEASURE_SIZE)


def _runs(text: str, style: str, small_caps: bool):
    # Consecutive characters of one font and scale.
    runs: list[list] = []
    for char in text:
        font = _font_of(char, style)
        scale = 1.0
        if small_caps and char.islower():
            char, scale = char.upper(), SMALL_CAPS_SCALE
        if runs and runs[-1][1] == font and runs[-1][2] == scale:
            runs[-1][0] += char
        else:
            runs.append([char, font, scale])
    return [tuple(run) for run in runs]


def _font_of(char: str, style: str) -> str:
    if not " " <= char <= "~":
        return f"{style}-fallback"
    if style == ROMAN and char in _NOT_IN_ROMAN:
        return MONO
    return style


@functools.cache
def _properties(font: str) -> FontProperties:
    return FontProperties(fname=os.path.join(_FONT_DIR, _FILES[font]))


@functools.cache
def _sized(font: str) -> FontProperties:
    properties = _properties(font).copy()
    properties.set_size(_MEASURE_SIZE)
    return properties
