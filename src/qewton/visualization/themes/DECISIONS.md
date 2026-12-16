# Themes: design decisions

## Colormap roles vs. concrete colormaps vs. renderer strings

A ColorScale's `cmap` is one of three kinds. A role (`cmaps.sequential`,
`diverging`, `cyclic`) means "this kind of colormap, as the theme defines
it" and is resolved at draw time, so changing the theme changes every plot
that used a role. A concrete colormap (`cmaps.meadow`, ...) is fixed and
theme-independent. Strings and colorscale lists are never interpreted by
Qewton and go to the renderer as-is. A theme's `*_cmap` fields must be
concrete (or renderer-native), never roles, so resolution cannot loop.

## Colorscales are interpolated in OKLab

Colorscales are interpolated in OKLab between fixed palette anchors and
sampled at 64 stops. This keeps them perceptually even, which linear sRGB
interpolation between few stops does not; 64 stops keep the figure JSON
small.

## Chrome is per theme, palette colors are not

Background, text, line and grid colors differ between light and dark
themes. The color families and the categorical palette are the same in
every theme.

## Graph cards follow the editor's schemes

The cards of a graph plot are colored as in the Qewton editor. Light: the
category's color with a darker body, drawn in ink. Dark: a slightly
lightened canvas with a canvas body, the outlines, port dots and title in
the category's color. An unfolded node's frame is drawn like its card in a
faint tint of the category's color, so the cards on it stand out and
frames nested in it keep their outline. Each theme holds both sets as
`CardColors` per category (`card_colors`, `frame_colors`).

## Graph plots size their text in layout units

The texts of a graph plot are part of its layout, which sizes the cards
to fit them, so their sizes are layout constants, not theme fields. The
theme gives their colors (`CardColors.title`, `CardColors.text`).
