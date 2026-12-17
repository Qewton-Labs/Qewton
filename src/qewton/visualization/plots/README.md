# Plots

Plot classes describe *what* is drawn: they bind references into their
input to channels and evaluate to renderer-neutral Results, one per drawn
copy. They never draw; a renderer's artists draw the Results (see the
[visualization README](../README.md)).

## Plot interface (`base.py`)

`Plot` is the base of every family. A Figure uses only this interface:
`evaluate()`, `train_scales(axes)`, `dim` (number of positions; 0 for a
plot that lays out its own axes), `controls`, `selectors`,
`channels_of(selector)`, `color_scales` (with a colorbar of the figure),
`active_color_scales`, `scales` (all to reset before training),
`n_copies`, `scaled_channels`, `point_encoding`, `margin` (beside the
drawn ranges; 0 for a plot ending at its domain), `axis_title(channel)`,
`axis_ticks(channel)`, `color_title` and `color_ticks(scale)` (of a
scale in every state).

## Families

- **`DataPlot`** (`data/`): data plus its `DataConfiguration`. A type
  declares `channels`, `required` channels, `results` per domain
  (structure and topological dimension), the numbers of positions `dims`,
  whether positions must come from the domain, and whether colors are
  mapped through a ColorScale; it implements `build(positions, color,
  features, visible)`, leaving out the points the mask hides.
  `supports(domain, n_positions)` answers from these
  declarations. Types: `HeatmapPlot`, `SurfacePlot`, `LinePlot`,
  `ScatterPlot`, `BarPlot`, `VectorPlot`, `ImagePlot`.
- **`TablePlot`** (`table/`): a table of named columns (a dict or a
  DataFrame); text and boolean columns are categorical. Channels take
  column names or Selectors of them; controls reference a column and draw
  the rows of one of its values; log columns are drawn by their log10
  with ticks labeled by values. Types: `TableScatter`, `TableLine` (rows
  joined in the order of x), `TableBar` (a bar per row from a start
  column or 0, vertical or horizontal), `TableHeatMap`,
  `ParallelCoordinatesPlot`.
- **`GeometryPlot`** (`geometry/`): a geometry without data: points,
  curves, surfaces with edges, volumes by their boundary.
- **`HierarchyPlot`** (`geometry/`): the levels of a mesh hierarchy
  (`Mesh.hierarchy`), one at a time: the edges and vertices of a level over
  the vertices of the level before, colored by their aggregate (a graph
  coloring, so neighbouring aggregates differ). Its one control chooses
  the level: a slider by default, a FacetAxis for every level side by
  side.
- **`GraphPlot`** (`graph/`): a computation graph as a node-link diagram,
  laid out by `GraphLayout`, whose cards are as wide as their texts
  (titles, port names, measured with `text_outlines`); `routing` leads an
  edge around the cards its direct course would cross. A node's colors
  follow its `NodeCategory`, which `node_category` reads from the node's
  class (also for a class without any node, e.g. to describe a node
  type).

## Results (`result.py`)

| Result | Drawn as | Produced by |
|---|---|---|
| `HeatmapResult` | colored cells of a rectilinear grid | `HeatmapPlot`, `TableHeatMap` |
| `SurfaceResult` | triangles, flat in 2D or a surface in 3D | `HeatmapPlot` (mesh), `SurfacePlot`, `GeometryPlot` |
| `LineResult` | segments through points | `LinePlot`, `TableLine`, `GeometryPlot` |
| `MarkerResult` | a marker per point | `ScatterPlot`, `TableScatter`, `GeometryPlot` |
| `BarResult` | a bar per point, from a start (0 by default), vertical or horizontal | `BarPlot`, `TableBar` |
| `ArrowResult` | an arrow per point | `VectorPlot` |
| `ImageResult` | colors on a uniform grid | `ImagePlot` |
| `ParallelCoordinatesResult` | a line per row through one axis per column | `ParallelCoordinatesPlot` |
| `GraphLayoutResult` (in `graph/result.py`, with its parts) | node cards, ports, edges with their label frames, clusters, placed texts | `GraphPlot` |

Every Result carries its legend entry, the index of its categorical
color, its color scale and title, and its opacity; `legend_entry` tells
whether a legend tells it apart (a label and one color of the theme).

`color_channel.py` holds the color scales of a color binding, shared by
data and table plots.

See [DECISIONS.md](DECISIONS.md) for design decisions.
