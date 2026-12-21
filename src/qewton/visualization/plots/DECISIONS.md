# Plots: design decisions

Decisions of the plots component (P in
[../REQUIREMENTS.md](../REQUIREMENTS.md)) that concern the subpackage only.

## One Result per drawn primitive (P1)

Results describe primitives (cells, triangles, segments, markers, bars,
arrows), not plot types: a heatmap on a mesh and a surface share
`SurfaceResult`, so a renderer needs one artist per primitive and
dimension, not per plot type.

## Plot types declare, the base class decides (P2)

What a plot type draws is declared as class attributes (`results`, `dims`,
`channels`, ...); binding checks, the result type and `supports()` are
derived from them in `DataPlot`. A new plot type declares and implements
`build()`; nothing else has to know it.

## Point encoding instead of a fill flag (P7)

A plot states how it shows values at the points of its domain (color,
arrows, or not at all), not only whether it fills an area: two arrow
fields hide each other as two heatmaps do, while arrows over a heatmap
read well.

## Table columns are not Variables (P6, C3)

Columns are named by strings, written as plain text, and chosen by
Selectors of names. A control on a column draws the rows of one value,
so a facet over a categorical column gives one cell per category. Log and
categorical columns are drawn by log10 and codes, with ticks given per
state, so switching the column switches the ticks.

## Graph layout without an external engine (GI4)

`GraphLayout` implements a layered layout (longest-path ranks plus
barycenter ordering) instead of graphviz, which would add a system
binary. Qewton graphs are mostly chains with a few composites, for which
this suffices. Node categories are an enum, assigned by an explicit table
of node classes.

## Graph cards fit their text, edges go around cards

Cards look like those of Qewton's graph editor: the title in small
capitals, port names in rows below it if shown, Computer Modern
throughout. The layout measures every text (`text_outlines`) and sizes
the cards to it, so a card is no wider than its text needs and text never
leaves its card. An edge takes the direct curve unless that passes
another card of its level; then `routing` finds the shortest way through
the corners of the cards, grown by a clearance, and smooths it (the
editor's routing, without its memory of earlier courses). Edge labels
are the editor's configuration labels (`labels`): one thin frame per axes
with its sizes, tagged Ω, 𝓕, 𝓑 or by its variables, so
`[GeometryAxes([16]), FeatureAxes([2])]` reads `Ω 16 × 𝓕 2`; the hover
keeps the long form. Texts, frames and courses are part of the
`GraphLayoutResult`, so renderers draw them without knowing any sizes.

As in the editor, the ports of a side are stacked a row (`PORT_ROW`)
apart, and the nearest port keeps `PORT_CLEARANCE` from a card's top and
bottom: a notch reaching into a rounded corner, or into the next notch,
breaks the card's outline. Both constants hold the themes' notch and
corner radii. Clusters come outer before inner, so a renderer drawing
them in order draws a nested frame on top of the one around it.
