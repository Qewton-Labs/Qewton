"""Text as glyph outlines in data units (`text_outlines`)."""

import re

import pytest

from qewton.visualization.text_outlines import MATH, MONO, ROMAN, outline, text_width


def _numbers(path: str) -> list[tuple[float, float]]:
    values = [float(v) for v in re.findall(r"-?\d+\.\d+", path)]
    return list(zip(values[::2], values[1::2]))


def test_width_grows_with_the_font_size():
    assert text_width("Sampler", 0.2) == pytest.approx(2 * text_width("Sampler", 0.1))


def test_the_outlines_lie_within_the_width_above_and_around_the_baseline():
    points = _numbers(outline("Sampler").svg_path(1.0, 2.0, 0.5))
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    assert min(xs) >= 1.0 - 1e-6
    assert max(xs) <= 1.0 + text_width("Sampler", 0.5) + 1e-6
    # The capitals rise above the baseline at 2, y growing upward.
    assert max(ys) > 2.0 + 0.3
    assert min(ys) >= 2.0 - 0.15


@pytest.mark.parametrize("anchor, start", [("start", 0.0), ("middle", -0.5), ("end", -1.0)])
def test_the_anchor_says_which_part_of_the_text_is_at_x(anchor, start):
    width = text_width("ab", 1.0)
    points = _numbers(outline("ab").svg_path(0.0, 0.0, 1.0, anchor))
    assert min(p[0] for p in points) == pytest.approx(start * width, abs=0.1)


def test_small_capitals_are_narrower_than_capitals():
    assert text_width("net", 1.0, small_caps=True) < text_width("NET", 1.0)
    assert text_width("net", 1.0, small_caps=True) > text_width("net", 1.0)


def test_characters_the_roman_face_lacks_come_from_the_typewriter_face():
    # The old TeX encoding puts a dot accent where ASCII has "_".
    assert text_width("_", 1.0, ROMAN) == pytest.approx(text_width("_", 1.0, MONO))


def test_text_beyond_ascii_and_blanks_have_a_width():
    assert text_width("Ωä", 1.0) > 0
    assert text_width("a b", 1.0) > text_width("ab", 1.0)
    assert outline("  ").svg_path(0.0, 0.0, 1.0) == ""


def test_typewriter_letters_are_equally_wide():
    assert text_width("iiii", 1.0, MONO) == pytest.approx(text_width("mmmm", 1.0, MONO))


def test_an_unknown_style_is_refused():
    with pytest.raises(ValueError, match="style"):
        outline("x", "bold")


def test_formulas_are_typeset_from_tex_source():
    assert text_width(r"16\times 2", 1.0, MATH) > text_width("16", 1.0, MATH) > 0
    with pytest.raises(ValueError):
        outline(r"a_{b", MATH)
