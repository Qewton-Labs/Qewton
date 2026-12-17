"""The Theme dataclass holding the visual settings of a Figure."""

from dataclasses import dataclass, field

from qewton.visualization.themes import cmaps
from qewton.visualization.themes.palette import (
    QEWTON_BORDER,
    QEWTON_CATEGORICAL_COLORS,
    QEWTON_FAMILIES,
    QEWTON_INK,
    QEWTON_NODE_COLORS,
    QEWTON_SURFACE_CANVAS,
    _mix_oklab_hex,
)


@dataclass(frozen=True)
class CardColors:
    """The colors of a computation-graph card of one node category.

    Args:
        face: Fill of the card's front.
        body: Fill of its 3D body.
        line: Outlines, creases and the outline of its output dots.
        port: Fill of its output dots.
        title: Its title.
        text: Its other texts: port names and the edge labels lying on it.
    """

    face: str
    body: str
    line: str
    port: str
    title: str
    text: str


#: The node categories of a computation-graph plot (the values of
#: :class:`~qewton.visualization.plots.graph.result.NodeCategory`) and the
#: palette colors of each.
_CATEGORY_COLORS = {"datanode": "data", "graphnode": "model", "constraint": "loss"}


def _card_colors(dark: bool) -> dict[str, CardColors]:
    # Light: the category's color with a darker body, drawn in ink. Dark: a
    # slightly lightened canvas with a canvas body, drawn in the category's
    # color.
    canvas, ink = QEWTON_SURFACE_CANVAS["dark" if dark else "light"], QEWTON_INK["dark" if dark else "light"]
    colors = {}
    for category, name in _CATEGORY_COLORS.items():
        tint = QEWTON_NODE_COLORS[name]["fill"]
        if dark:
            face = _mix_oklab_hex(canvas, ink, 0.07)
            colors[category] = CardColors(face, canvas, tint, tint, tint, ink)
        else:
            colors[category] = CardColors(tint, _darkened(tint, 0.87), ink, tint, ink, ink)
    return colors


def _frame_colors(dark: bool) -> dict[str, CardColors]:
    # An unfolded node's frame: drawn like its card in a faint tint of the
    # category's color, so the cards on it stand out.
    canvas, ink = QEWTON_SURFACE_CANVAS["dark" if dark else "light"], QEWTON_INK["dark" if dark else "light"]
    colors = {}
    for category, name in _CATEGORY_COLORS.items():
        tint = QEWTON_NODE_COLORS[name]["fill"]
        if dark:
            face = _mix_oklab_hex(canvas, tint, 0.08)
            colors[category] = CardColors(face, canvas, tint, tint, tint, ink)
        else:
            face = _mix_oklab_hex(canvas, tint, 0.22)
            colors[category] = CardColors(face, _mix_oklab_hex(canvas, tint, 0.4), ink, face, ink, ink)
    return colors


def _darkened(hex_color: str, factor: float) -> str:
    # `hex_color` (#rrggbb) with every channel scaled by `factor`.
    channels = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{min(255, round(c * factor)):02x}" for c in channels)


@dataclass(frozen=True)
class Theme:
    """Colors, fonts and sizes applied to every plot of a Figure.

    A Theme is immutable. Custom themes are created as ``Theme(...)`` with
    the fields to override; :data:`~qewton.visualization.themes.LIGHT_THEME`
    and :data:`~qewton.visualization.themes.DARK_THEME` are the standard
    ones. All parameters are stored as fields of the same name.

    Args:
        background_color: Figure background color.
        text_color: Figure text color.
        line_color: Color of non-data lines: borders, edges, wireframes.
        grid_color: Color of axis gridlines.
        font_family: Font stack for all figure text (Latin Modern by
            default). For TeX-rendered math, wrap a title or label in
            ``$...$``.
        font_size_title: Font size of the figure title in pixels.
        font_size_axes: Font size of axis, cell and colorbar titles in
            pixels.
        font_size_labels: Font size of tick labels and legend entries in
            pixels.
        plot_width: Width of the box a plot area fits into, in pixels.
        plot_height: Height of the box a plot area fits into, in pixels.
        show_grid: Whether axis gridlines are drawn.
        show_zero_line: Whether a line is drawn at 0 on a 2D axis whose
            range holds it.
        show_legend: Whether legends are shown.
        legend_box: Whether a legend is framed.
        show_axis_line: Whether axis lines with outward ticks are drawn.
        axis_box: Whether the axis lines are mirrored to all four sides of
            the plot area, and colorbars are framed; without, the axis
            lines are left and bottom only.
        marker_size: Default marker size of data marks.
        line_width: Default line width of data marks.
        opacity_default: Default opacity of data marks.
        surface_opacity: Opacity of geometry surfaces.
        wireframe_opacity: Opacity of geometry wireframes.
        geometry_color: Color of a geometry surface with no data to color
            by.
        vector_color: Color of uncolored arrow fields (MeshVectorPlot,
            QuiverPlot).
        primary_color_palette: Categorical colors, assigned to plots by
            ``color_index``.
        sequential_cmap: The concrete colormap the role
            :data:`~qewton.visualization.themes.cmaps.sequential` resolves
            to: a :class:`~qewton.visualization.themes.cmaps.QewtonColormap`
            or a renderer-native colormap (a Plotly colorscale name or
            list), never a role. Also used for a ColorScale without a cmap.
        diverging_cmap: The concrete colormap the role
            :data:`~qewton.visualization.themes.cmaps.diverging` resolves
            to (same kinds as `sequential_cmap`).
        cyclic_cmap: The concrete colormap the role
            :data:`~qewton.visualization.themes.cmaps.cyclic` resolves to
            (same kinds as `sequential_cmap`).
        card_colors: The :class:`CardColors` of the cards of a
            computation-graph plot per node category: ``"datanode"``
            (data/input), ``"graphnode"`` (model/algorithm, also used for a
            category without colors of its own) and ``"constraint"``
            (loss/residual).
        frame_colors: The :class:`CardColors` of the frame of an unfolded
            node per category, as `card_colors`.
        card_corner_radius: Corner radius of node cards, in graph-layout
            data units (as are the following card sizes).
        card_port_inner_radius: Radius of the port dot.
        card_port_outer_radius: Radius of the port notch cut into the card
            edge.
        card_port_ring_radius: Radius of the ring around wired outputs and
            constraint ports.
        card_depth: Offset of the 3D bevel.
        card_line_width: Card outline width in points.

    See Also:
        :mod:`qewton.visualization.themes.cmaps`
    """

    # Figure chrome: theme-dependent tokens, unlike the color families.
    background_color: str = QEWTON_SURFACE_CANVAS["light"]
    text_color: str = QEWTON_INK["light"]
    line_color: str = QEWTON_INK["light"]
    grid_color: str = QEWTON_BORDER["light"]

    # Typography - a Latin Modern stack, falling back to a generic serif.
    font_family: str = "Latin Modern Roman, CMU Serif, Georgia, serif"
    font_size_title: int = 16
    font_size_axes: int = 14
    font_size_labels: int = 12

    # The box a plot area fits into; the figure size follows from it.
    plot_width: int = 400
    plot_height: int = 320

    # Data-ink: no ink without data - no frame, grid or zero line, legends
    # without a box; axis lines left and bottom with outward ticks.
    show_grid: bool = False
    show_zero_line: bool = False
    show_legend: bool = True
    legend_box: bool = False
    show_axis_line: bool = True
    axis_box: bool = False

    # Plot-specific
    marker_size: int = 6
    line_width: float = 1.25
    opacity_default: float = 0.8

    # Geometry-specific
    surface_opacity: float = 0.9
    wireframe_opacity: float = 0.3
    geometry_color: str = QEWTON_FAMILIES["brown"]["A"]
    vector_color: str = QEWTON_INK["light"]

    # Color scheme - the categorical palette is theme-independent.
    primary_color_palette: list[str] = field(
        default_factory=lambda: list(QEWTON_CATEGORICAL_COLORS)
    )
    # What each colormap role resolves to - see resolve_cmap().
    sequential_cmap: "cmaps.QewtonColormap | str | list" = cmaps.meadow
    diverging_cmap: "cmaps.QewtonColormap | str | list" = cmaps.redblue
    cyclic_cmap: "cmaps.QewtonColormap | str | list" = cmaps.phase

    # Computation-graph plots (GraphPlot / NodeLinkArtist): the colors of
    # cards and unfolded frames per node category.
    card_colors: dict[str, CardColors] = field(default_factory=lambda: _card_colors(dark=False))
    frame_colors: dict[str, CardColors] = field(default_factory=lambda: _frame_colors(dark=False))

    # Card geometry (NodeLinkArtist's card drawing, see
    # renderers/plotly/card_geometry.py), in GraphLayout's data units (see
    # plots/graph/layout.py). Port notch positions come from PortLayout.y;
    # only their radii are set here.
    card_corner_radius: float = 0.12
    card_port_inner_radius: float = 0.056  # the solid port dot
    card_port_outer_radius: float = 0.096  # the notch cut into the card edge
    card_port_ring_radius: float = 0.072  # halo (wired output) / loss-ring (constraint) radius
    card_depth: float = 0.04  # 3D bevel offset
    card_line_width: float = 1.0  # Plotly line widths are in points, not data units

    @classmethod
    def default(cls):
        """Create the default light, paper-style theme (``LIGHT_THEME``).

        Returns:
            Theme: A theme with all default field values.
        """
        return cls()

    @classmethod
    def dark(cls):
        """Create the dark theme (``DARK_THEME``).

        Returns:
            Theme: A theme with dark chrome, dark-background colormaps and
                dark cards drawn in their category's color.
        """
        return cls(
            background_color=QEWTON_SURFACE_CANVAS["dark"],
            text_color=QEWTON_INK["dark"],
            line_color=QEWTON_INK["dark"],
            grid_color=QEWTON_BORDER["dark"],
            geometry_color=QEWTON_FAMILIES["brown"]["C"],
            vector_color=QEWTON_INK["dark"],
            sequential_cmap=cmaps.dusk,
            diverging_cmap=cmaps.orangeviolet_paper,
            card_colors=_card_colors(dark=True),
            frame_colors=_frame_colors(dark=True),
        )

    def resolve_cmap(self, cmap=None, steps: int | None = None):
        """Resolve a ColorScale's `cmap` to a renderer-ready colormap.

        Args:
            cmap (Colormap | str | list | None): None or a
                :class:`~qewton.visualization.themes.cmaps.ColormapRole`
                resolves to this theme's field for that role (None means
                sequential; ``cmaps.categorical`` means the palette). A
                :class:`~qewton.visualization.themes.cmaps.QewtonColormap`
                becomes its colorscale list; with `steps`, a list of colors
                one band per color, cycling. Anything else, e.g. a
                renderer's colormap name or colorscale list, is returned
                unchanged.
            steps: Number of equal bands, e.g. one per category: the
                palette's first colors (cycling), or a colormap sampled at
                the band centers. None: the palette in one band per color,
                a colormap continuous.

        Returns:
            str | list: The renderer-native colormap: ``[position, color]``
                stops, two per band for bands.

        Raises:
            ValueError: If this theme's field for the requested role is
                itself a role.
        """
        if cmap is None:
            cmap = cmaps.sequential
        if cmap == cmaps.categorical:
            palette = self.primary_color_palette
            return _bands([palette[i % len(palette)] for i in range(steps or len(palette))])
        if steps is not None and isinstance(cmap, list) and all(isinstance(c, str) for c in cmap):
            return _bands([cmap[i % len(cmap)] for i in range(steps)])
        if isinstance(cmap, cmaps.ColormapRole):
            resolved = getattr(self, f"{cmap.name}_cmap")
            if isinstance(resolved, cmaps.ColormapRole):
                raise ValueError(
                    f"Theme.{cmap.name}_cmap is the role {resolved!r} - a "
                    "theme's cmap fields must be concrete colormaps."
                )
            cmap = resolved
        if isinstance(cmap, cmaps.QewtonColormap):
            stops = [list(stop) for stop in cmap.colorscale]
            return stops if steps is None else _bands(_sampled(stops, steps))
        return cmap

    def get_color(self, index: int | None) -> str:
        """Get a categorical color by index, cycling through the palette.

        Args:
            index: Position in the palette, taken modulo its length; None for
                the line color, of marks that are no data (e.g. the edges of
                a graph).

        Returns:
            The color.
        """
        if index is None:
            return self.line_color
        palette = self.primary_color_palette
        return palette[index % len(palette)]


#: Width of the edge between two bands, as a fraction of the colormap.
_EDGE = 1e-9


def _bands(colors: list[str]) -> list[list]:
    # Stops of one equal band per color, with a sharp edge between bands;
    # positions increase strictly, as samplers interpolating between stops
    # require.
    n = len(colors)
    stops = []
    for i, c in enumerate(colors):
        stops += [[i / n + (_EDGE if i else 0.0), c], [(i + 1) / n, c]]
    return stops


def _sampled(stops: list[list], steps: int) -> list[str]:
    # The colors of the stops nearest to the centers of `steps` bands.
    positions = [float(p) for p, _ in stops]
    centers = [(i + 0.5) / steps for i in range(steps)]
    return [
        stops[min(range(len(stops)), key=lambda k: abs(positions[k] - c))][1]
        for c in centers
    ]
