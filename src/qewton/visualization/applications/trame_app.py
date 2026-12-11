import qewton
from qewton.visualization.applications.base import RenderApplication
from qewton.visualization.plots.spec import PlotSpec, SliderSpec, SelectorSpec
from enum import IntEnum
from dataclasses import dataclass, field as dc_field
import asyncio
import time

# TRAME
from trame.app import TrameApp
from trame.decorators import change
from trame.ui.vuetify3 import SinglePageLayout, SinglePageWithDrawerLayout
from trame.widgets import plotly, vtk, trame, client, vuetify3 as v3

# VTK
from vtkmodules.vtkCommonCore import vtkPoints, vtkLookupTable
from vtkmodules.vtkCommonDataModel import (
    vtkCellArray,
    vtkCellLocator,
    vtkUnstructuredGrid,
    vtkPlane,
    vtkPolyData,
    VTK_TETRA,
    VTK_TRIANGLE,
    VTK_LINE,
)

from vtkmodules.vtkFiltersCore import (
    vtkCellCenters,
    vtkClipPolyData,
    vtkCutter,
    vtkPolyDataNormals,
    vtkTriangleFilter,
    vtkTubeFilter,
)
from vtkmodules.vtkFiltersGeneral import vtkTableBasedClipDataSet
from vtkmodules.vtkFiltersFlowPaths import vtkStreamTracer
from vtkmodules.vtkRenderingAnnotation import vtkCubeAxesActor, vtkScalarBarActor

from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkColorTransferFunction,
    vtkDataSetMapper,
    vtkMapper,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
)

# Required for interactor initialization
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleSwitch  # noqa

# Required for rendering initialization, not necessary for
# local rendering, but doesn't hurt to include it
import vtkmodules.vtkRenderingOpenGL2  # noqa

import numpy as np
from vtkmodules.util.numpy_support import (
    numpy_to_vtk,
    numpy_to_vtkIdTypeArray,
    vtk_to_numpy,
)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------


Representation = IntEnum(
    "Representation", ["Points", "Wireframe", "Surface", "SurfaceWithEdges"]
)


class VectorComponent(IntEnum):
    """Component of a vector field used for coloring.

    The values match the component index expected by VTK, where ``-1`` selects
    the vector magnitude.
    """

    Magnitude = -1
    X = 0
    Y = 1
    Z = 2


PLAYBACK_FPS = 20.0
PLAYBACK_MIN_YIELD = 0.01  # seconds; ensures the event loop can process I/O
PLAYBACK_LATE_YIELD = 0.05  # seconds; extra yield for slow frames

VECTOR_COMPONENTS_2D = [
    {"text": "Magnitude", "value": VectorComponent.Magnitude},
    {"text": "X", "value": VectorComponent.X},
    {"text": "Y", "value": VectorComponent.Y},
]
VECTOR_COMPONENTS_3D = VECTOR_COMPONENTS_2D + [
    {"text": "Z", "value": VectorComponent.Z},
]
COMPONENT_TEXT = {entry["value"]: entry["text"] for entry in VECTOR_COMPONENTS_3D}

STREAMLINE_SEED_OFFSET_FACTOR = 1e-4  # relative to bounding box diagonal
STREAMLINE_MAX_SEEDS = 500
STREAMLINE_DEFAULT_SEEDS = 100

STREAMLINE_TUBE_RADIUS_FACTOR = 1.5e-3  # relative to the bounding box diagonal
STREAMLINE_TUBE_SIDES = 24

SLICE_MODES = [
    {"text": "Off", "value": "off"},
    {"text": "Slice", "value": "slice"},
    {"text": "Clip", "value": "clip"},
]

AXIS_NORMALS = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
    "Custom": None,
}

# -----------------------------------------------------------------------------
# VTK STUFF
# -----------------------------------------------------------------------------


@dataclass
class VtkItem:
    name: str
    actor: vtkActor
    mapper: vtkMapper
    mesh: vtkPolyData | vtkUnstructuredGrid


@dataclass
class LUTData:
    name: str
    # HSV-based maps (hue/saturation/value). None if `colors` is set.
    hue_range: tuple[float, float] | None = None
    saturation_range: tuple[float, float] | None = None
    value_range: tuple[float, float] | None = None
    # Maps using multiple color stops, equally spaced
    colors: list[str] | None = None
    # Adjusts the range to be symmetric around 0
    symmetric: bool = False


# fmt: off
lookup_tables = [
    LUTData("Rainbow", (0.666, 0.0), (1.0, 1.0), (1.0, 1.0)),
    LUTData("Inv Rainbow", (0.0, 0.666), (1.0, 1.0), (1.0, 1.0)),
    LUTData("Blues", colors=["#eef4fd", "#b7d3f6", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"]),
    LUTData(
        "Cool/Warm",
        colors=["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f1a3a2", "#e34948", "#8a1f1f"], 
        symmetric=True,
    ),
    LUTData("Heat (Reds)", colors=["#fdf3e1", "#f9cf8f", "#f39a4a", "#d9622b", "#a83a1f", "#5e1a10"]),
    LUTData("Inferno", colors=["#000004", "#160b39", "#420a68", "#6a176e", "#932667", "#bc3754",
                               "#dd513a", "#f37819", "#fca50a", "#f6d746", "#fcffa4"]),
    LUTData("Greyscale", (0.0, 0.0), (0.0, 0.0), (0.0, 1.0)),
    LUTData("Inv Greyscale", (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)),
    LUTData("Red", (0.0, 0.0), (1.0, 1.0), (1.0, 1.0)),
    LUTData("Green", (0.333, 0.333), (1.0, 1.0), (1.0, 1.0)),
    LUTData("Blue", (0.666, 0.666), (1.0, 1.0), (1.0, 1.0)),
    LUTData("Yellow", (0.167, 0.0), (1.0, 1.0), (1.0, 1.0)),
    LUTData("Magenta", (0.833, 0.333), (1.0, 1.0), (1.0, 1.0)),
    LUTData("Cyan", (0.5, 0.666), (1.0, 1.0), (1.0, 1.0)),
]
# fmt: on

LUT_TABLE_SIZE = 256


def _hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


@dataclass
class ColorState:
    field: dict | None = None
    component: VectorComponent = VectorComponent.Magnitude
    preset: int = 0
    # Remembered colormap index per field name (components share one entry)
    field_presets: dict[str, int] = dc_field(default_factory=dict)


def extend_3d(values):
    """Extend 2D values (x, y) to 3D values (x, y, 0)"""
    if values.ndim < 2 or values.shape[-1] not in (2, 3):
        raise ValueError("Last axis must have size 2 or 3")
    if values.shape[-1] == 2:
        values = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(0, 1)])
    return values


def _update_and_has_cells(filter_):
    """Pull `filter_`; return True if it produced renderable geometry."""
    filter_.Update()
    output = filter_.GetOutput()
    return output is not None and output.GetNumberOfCells() > 0


class Streamlines:
    def __init__(self):
        self.enabled = False
        self.actor: vtkActor | None = None
        self.mapper: vtkMapper | None = None
        self.tracer: vtkStreamTracer | None = None
        self.tube: vtkTubeFilter | None = None
        self.tube_triangles: vtkTriangleFilter | None = None
        self.tube_clip: vtkClipPolyData | None = None
        self.seed_polydata = None
        self.vector_field = None
        self.seed_surface_id: int | None = None
        self.n_seeds = STREAMLINE_DEFAULT_SEEDS
        self.n_requested = STREAMLINE_DEFAULT_SEEDS
        self.n_available = 0

    def build(self, volume_mesh, plane: vtkPlane, diagonal: float):
        tracer = vtkStreamTracer()
        tracer.SetInputData(volume_mesh)
        tracer.SetIntegratorTypeToRungeKutta45()
        tracer.SetIntegrationDirectionToBoth()
        tracer.SetMaximumPropagation(diagonal * 10.0)
        tracer.SetInitialIntegrationStep(0.02)
        tracer.SetMaximumNumberOfSteps(5000)
        tracer.SetComputeVorticity(False)

        tube = vtkTubeFilter()
        tube.SetInputConnection(tracer.GetOutputPort())
        tube.SetRadius(diagonal * STREAMLINE_TUBE_RADIUS_FACTOR)
        tube.SetNumberOfSides(STREAMLINE_TUBE_SIDES)
        tube.SetCapping(True)
        tube.SetVaryRadiusToVaryRadiusOff()

        # The tube filter emits triangle strips, which vtkClipPolyData cannot
        # handle. Always triangulate, so clipped and unclipped tubes come from
        # the exact same geometry.
        triangles = vtkTriangleFilter()
        triangles.SetInputConnection(tube.GetOutputPort())

        tube_clip = vtkClipPolyData()
        tube_clip.SetInputConnection(triangles.GetOutputPort())
        tube_clip.SetClipFunction(plane)

        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(triangles.GetOutputPort())
        mapper.ScalarVisibilityOn()
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SetColorModeToMapScalars()
        mapper.InterpolateScalarsBeforeMappingOn()

        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetLineWidth(2)  # only for tracer instead of tube
        actor.SetVisibility(False)

        self.tracer = tracer
        self.tube = tube
        self.tube_triangles = triangles
        self.tube_clip = tube_clip
        self.mapper = mapper
        self.actor = actor

    def refresh(self, clip_enabled, invert):
        """Re-pull the tube geometry, optionally clipped. Returns True if shown."""
        if self.mapper is None or self.seed_polydata is None:
            return False
        self.tube_clip.SetInsideOut(invert)
        source = self.tube_clip if clip_enabled else self.tube_triangles
        self.mapper.SetInputConnection(source.GetOutputPort())
        return _update_and_has_cells(source)

    def disable(self):
        if self.actor is not None:
            self.actor.SetVisibility(False)
        if self.mapper is not None:
            self.mapper.RemoveAllInputConnections(0)


class MeshClip:
    """Per-mesh clip filter that can be switched in/out of the mapper input."""

    def __init__(self, item: VtkItem, plane: vtkPlane):
        self.item = item
        if isinstance(item.mesh, vtkPolyData):
            clip = vtkClipPolyData()
        else:
            clip = vtkTableBasedClipDataSet()
        clip.SetInputData(item.mesh)
        clip.SetClipFunction(plane)
        self.clip = clip

    def set_enabled(self, enabled, invert=False):
        self.clip.SetInsideOut(invert)
        if enabled:
            # Pull the filter first: the mapper can only bind its color array
            # against an input that already carries the point data arrays.
            self.clip.Update()
            self.item.mapper.SetInputConnection(self.clip.GetOutputPort())
        else:
            self.item.mapper.SetInputData(self.item.mesh)
        self.item.mapper.Update()


class ClipSlice:
    """Single plane used for slicing or clipping the scene."""

    def __init__(self):
        self.plane = vtkPlane()
        self.cutter: vtkCutter | None = None
        self.mapper: vtkPolyDataMapper | None = None
        self.actor: vtkActor | None = None
        self.mode = "off"
        self.invert = False
        self.bounds = (0, 1, 0, 1, 0, 1)
        self.center = (0.0, 0.0, 0.0)

    def set_bounds(self, bounds):
        """Store the reference bounds (union over all time steps), center the plane."""
        self.bounds = tuple(bounds)
        b = self.bounds
        self.center = (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5]))
        self.plane.SetOrigin(*self.center)
        self.plane.SetNormal(0.0, 0.0, 1.0)

    def build(self, volume_mesh):
        """Create the slice pipeline once; returns the new actor (or None)."""
        if self.cutter is not None:
            return None

        cutter = vtkCutter()
        cutter.SetInputData(volume_mesh)
        cutter.SetCutFunction(self.plane)
        cutter.GenerateTrianglesOn()

        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(cutter.GetOutputPort())
        mapper.ScalarVisibilityOn()
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SetColorModeToMapScalars()
        mapper.InterpolateScalarsBeforeMappingOn()

        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(0.3)
        actor.SetVisibility(False)

        self.cutter, self.mapper, self.actor = cutter, mapper, actor
        return actor

    def refresh(self):
        """Reconnect and re-pull the cut geometry. Returns True if it has cells."""
        if self.cutter is None:
            return False
        self.mapper.SetInputConnection(self.cutter.GetOutputPort())
        return _update_and_has_cells(self.cutter)

    def disable(self):
        """Hide the actor and disconnect the mapper so nothing is executed."""
        if self.actor is not None:
            self.actor.SetVisibility(False)
        if self.mapper is not None:
            self.mapper.RemoveAllInputConnections(0)

    def set_plane(self, normal, offset):
        """`normal` in world coords, `offset` in [-1, 1] along the normal."""
        n = np.asarray(normal, dtype=float)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            n, norm = np.array([0.0, 0.0, 1.0]), 1.0
        n /= norm

        b = self.bounds
        extent = np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4]])
        # half-width of the bounding box projected onto the normal
        half = 0.5 * float(np.abs(n) @ extent)
        origin = np.asarray(self.center) + n * (offset * half)

        self.plane.SetNormal(*n)
        self.plane.SetOrigin(*origin)
        self.plane.Modified()


def create_points(vertices):
    """Create a VTK points object from the given vertices"""
    vertices = np.ascontiguousarray(extend_3d(vertices), dtype=np.float64)
    points = vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    return points


def create_mesh(vertices, cells, cell_type):
    """Create a VTK object from given vertices and cell connectivity"""
    vtk_points = create_points(vertices)
    cells = np.ascontiguousarray(cells, dtype=np.int64)

    n_vertices_per_cell = cells.shape[1]
    n_cells = cells.shape[0]

    # Cell connectivity
    offsets = np.arange(n_cells + 1, dtype=np.int64) * n_vertices_per_cell
    connectivity = cells.ravel()

    vtk_cells = vtkCellArray()
    vtk_cells.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_to_vtkIdTypeArray(connectivity, deep=True),
    )

    # Choose the appropriate VTK data structure
    if cell_type == VTK_TETRA:
        assert n_vertices_per_cell == 4
        mesh = vtkUnstructuredGrid()
        mesh.SetPoints(vtk_points)
        mesh.SetCells(VTK_TETRA, vtk_cells)
    elif cell_type == VTK_TRIANGLE:
        assert n_vertices_per_cell == 3
        mesh = vtkPolyData()
        mesh.SetPoints(vtk_points)
        mesh.SetPolys(vtk_cells)
    elif cell_type == VTK_LINE:
        assert n_vertices_per_cell == 2
        mesh = vtkPolyData()
        mesh.SetPoints(vtk_points)
        mesh.SetLines(vtk_cells)
    else:
        raise ValueError(f"Unsupported cell type: {cell_type}")

    return mesh


def _bbox_diagonal(dataset):
    """Return the length of the bounding box diagonal of a VTK dataset."""
    b = dataset.GetBounds()
    return float(np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]]))


def _numpy_points_to_polydata(arr):
    """Wrap a numpy array of coordinates into a vtkPolyData point cloud."""
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(arr, dtype=np.float64)))
    pd = vtkPolyData()
    pd.SetPoints(points)
    return pd


def _count_inside(locator, points):
    """Count how many of the given points fall inside a cell of the located dataset."""
    return sum(1 for p in points if locator.FindCell(p.tolist()) >= 0)


def compute_seed_points(surface_mesh, volume_mesh, n_requested, norm_ofs, diagonal):
    """Build streamline seed points from the cells of a boundary surface.

    Seeds are placed at the cell centers of ``surface_mesh`` and pushed slightly
    into ``volume_mesh`` along the cell normals. The offset direction is
    determined geometrically by testing both candidate directions against the
    volume mesh, so the result does not depend on the normal orientation
    convention of the input file.

    Args:
        surface_mesh: vtkPolyData of the boundary patch used as seed source.
        volume_mesh: Volume mesh (e.g. tetrahedral) used for integration.
        n_requested: Desired number of seeds.
        norm_ofs: Offset to move seeds into surface normal direction
        diagonal: diagonal of bounding volume over time

    Returns:
        Tuple ``(polydata, n_used, n_available)`` where ``polydata`` is the seed
        point cloud (or ``None`` if no valid seed could be created), ``n_used``
        the number of seeds actually contained in the returned polydata and
        ``n_available`` the number of cells on the boundary surface.
    """
    # Cell centers of the boundary patch
    centers = vtkCellCenters()
    centers.SetInputData(surface_mesh)
    centers.VertexCellsOn()
    centers.Update()
    pts = vtk_to_numpy(centers.GetOutput().GetPoints().GetData())

    n_available = len(pts)
    if n_available == 0:
        return None, 0, 0

    # Cell normals: orientation is intentionally left undetermined
    nrm = None
    if norm_ofs > 0:
        nrm_filter = vtkPolyDataNormals()
        nrm_filter.SetInputData(surface_mesh)
        nrm_filter.ComputePointNormalsOff()
        nrm_filter.ComputeCellNormalsOn()
        nrm_filter.SplittingOff()
        nrm_filter.ConsistencyOn()
        nrm_filter.AutoOrientNormalsOff()  # meaningless for open patches
        nrm_filter.Update()

        cell_normals = nrm_filter.GetOutput().GetCellData().GetNormals()
        nrm = vtk_to_numpy(cell_normals) if cell_normals is not None else None

    # Deterministic subsampling to the requested seed count
    n_target = min(int(n_requested), n_available)
    if n_available > n_target:
        idx = np.linspace(0, n_available - 1, n_target, dtype=int)
        pts = pts[idx]
        if nrm is not None:
            nrm = nrm[idx]

    # Cell locator on the volume mesh
    locator = vtkCellLocator()
    locator.SetDataSet(volume_mesh)
    locator.BuildLocator()

    if nrm is None:
        # No normals available: fall back to the unshifted cell centers.
        seeds = pts
    else:
        offset = diagonal * norm_ofs
        cand_neg = pts - nrm * offset  # against the normals
        cand_pos = pts + nrm * offset  # along the normals

        # Pick the direction that places more points inside the volume mesh.
        if _count_inside(locator, cand_neg) >= _count_inside(locator, cand_pos):
            seeds = cand_neg
        else:
            seeds = cand_pos

    # Drop seeds that ended up outside the volume mesh
    valid = np.array([locator.FindCell(p.tolist()) >= 0 for p in seeds], dtype=bool)
    seeds = seeds[valid]

    n_used = len(seeds)
    if n_used == 0:
        return None, 0, n_available

    return _numpy_points_to_polydata(seeds), n_used, n_available


def init_renderer():
    renderer = vtkRenderer()
    renderWindow = vtkRenderWindow()
    renderWindow.AddRenderer(renderer)

    renderWindowInteractor = vtkRenderWindowInteractor()
    renderWindowInteractor.SetRenderWindow(renderWindow)
    renderWindowInteractor.GetInteractorStyle().SetCurrentStyleToTrackballCamera()
    return renderer, renderWindow


# -----------------------------------------------------------------------------
# Callbacks for VTK actors
# -----------------------------------------------------------------------------


# Representation Callback
def update_representation(actor, mode):
    property = actor.GetProperty()
    if mode == Representation.Points:
        property.SetRepresentationToPoints()
        property.SetPointSize(5)
        property.EdgeVisibilityOff()
    elif mode == Representation.Wireframe:
        property.SetRepresentationToWireframe()
        property.SetPointSize(1)
        property.EdgeVisibilityOff()
    elif mode == Representation.Surface:
        property.SetRepresentationToSurface()
        property.SetPointSize(1)
        property.EdgeVisibilityOff()
    elif mode == Representation.SurfaceWithEdges:
        property.SetRepresentationToSurface()
        property.SetPointSize(1)
        property.EdgeVisibilityOn()


def resolve_preset_index(name: str) -> int:
    """Resolve a colormap name (case-insensitive) to its index in `lookup_tables`."""
    for i, table in enumerate(lookup_tables):
        if table.name.lower() == str(name).lower():
            return i
    valid = ", ".join(t.name for t in lookup_tables)
    raise ValueError(f"Unknown colormap '{name}'. Available: {valid}")


def apply_lut_preset(lut, preset):
    """Configure a lookup table from the preset table."""
    if lut is None:
        return
    table = lookup_tables[int(preset)]
    lut.SetNumberOfTableValues(LUT_TABLE_SIZE)

    if table.colors is None:
        # HSV-based map: set the ranges and force the table to be regenerated.
        # Without ForceBuild(), VTK keeps the entries previously written via
        # SetTableValue() (from a multi-stop map) and ignores the new ranges.
        lut.SetHueRange(*table.hue_range)
        lut.SetSaturationRange(*table.saturation_range)
        lut.SetValueRange(*table.value_range)
        lut.SetAlphaRange(1.0, 1.0)
        lut.SetRampToLinear()
        lut.ForceBuild()
        lut.Modified()
        return

    # Multi-stop map: sample a color transfer function into the table
    ctf = vtkColorTransferFunction()
    ctf.SetColorSpaceToRGB()  # or SetColorSpaceToLab() for perceptually smoother ramps
    n = len(table.colors)
    for i, c in enumerate(table.colors):
        ctf.AddRGBPoint(i / (n - 1), *_hex_to_rgb(c))

    lut.Build()  # initialize the table; must come before SetTableValue
    for i in range(LUT_TABLE_SIZE):
        r, g, b = ctf.GetColor(i / (LUT_TABLE_SIZE - 1))
        lut.SetTableValue(i, r, g, b, 1.0)
    lut.Modified()


def _effective_range(rng, preset):
    """Return the scalar range, made symmetric around 0 if the preset requires it."""
    lo, hi = float(rng[0]), float(rng[1])
    if lookup_tables[int(preset)].symmetric:
        m = max(abs(lo), abs(hi))
        if m == 0.0:
            m = 1.0
        return (-m, m)
    return (lo, hi)


def apply_color_state(mapper, state: ColorState, lut):
    """Configure `mapper` to color by `state` using `lut`."""
    if mapper is None:
        return

    field = state.field
    if field is None or lut is None:
        mapper.ScalarVisibilityOff()
        return

    name = field["text"]
    mapper.SetLookupTable(lut)
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray(name)
    mapper.SetColorModeToMapScalars()
    mapper.InterpolateScalarsBeforeMappingOn()

    if field["type"] == "scalar":
        mapper.SetScalarRange(*_effective_range(field["range"], state.preset))
        lut.SetVectorModeToComponent()
        lut.SetVectorComponent(0)
    else:
        comp = state.component
        mapper.SetScalarRange(
            *_effective_range(field["component_ranges"][comp], state.preset)
        )
        if comp == VectorComponent.Magnitude:
            lut.SetVectorModeToMagnitude()
        else:
            lut.SetVectorModeToComponent()
            lut.SetVectorComponent(int(comp))
        mapper.ColorByArrayComponent(name, int(comp))

    mapper.ScalarVisibilityOn()


# -----------------------------------------------------------------------------
# Scene
# -----------------------------------------------------------------------------


class MeshScene:
    def __init__(self) -> None:
        self.actors = []
        self.geo_dim: int = 3

    def build(self, meshes, scalar_fields, vector_fields, color_presets=None):
        """`meshes`: list of MeshGeometry (one per time step, same topology).
        Fields have shape (T, N) / (T, N, dim)."""
        self.meshes = meshes
        self.num_timesteps = len(meshes)
        self.time_index = 0
        self.geo_dim = meshes[0].variable.dim
        self._init_cube_axes()
        self._init_meshes(meshes)  # creates the volume mesh, needed by field init
        tet_mesh = self.volume_mesh.mesh
        self._init_scalar_fields(tet_mesh, scalar_fields)
        self._init_vector_fields(tet_mesh, vector_fields)
        self.vtk_color_fields = self.vtk_vector_fields + self.vtk_scalar_fields
        self._init_colors(color_presets)
        self._init_clip_slice()
        self._init_streamlines()
        self._init_scalar_bar()

    def _init_cube_axes(self):
        self.cubeAxes = vtkCubeAxesActor()
        self.actors.append(self.cubeAxes)

        # Cube Axes: camera, and styling
        self.cubeAxes.SetXLabelFormat("%6.1f")
        self.cubeAxes.SetYLabelFormat("%6.1f")
        self.cubeAxes.SetZLabelFormat("%6.1f")
        self.cubeAxes.SetFlyModeToOuterEdges()

    def _init_scalar_bar(self):
        mapper = self.volume_mesh.mapper
        bar = vtkScalarBarActor()
        bar.SetLookupTable(mapper.GetLookupTable())
        bar.SetNumberOfLabels(5)
        bar.SetOrientationToVertical()
        bar.SetWidth(0.08)
        bar.SetHeight(0.45)
        bar.SetPosition(0.88, 0.5)
        bar.SetLabelFormat("%.3f")
        bar.SetTitle("")
        bar.GetTitleTextProperty().SetJustificationToLeft()
        bar.GetLabelTextProperty().SetJustificationToLeft()
        self.scalar_bar = bar
        self.actors.append(bar)

    def _init_meshes(self, meshes):
        ref = meshes[0]
        for m in meshes[1:]:
            if (
                not np.array_equal(m.mesh.cells, ref.mesh.cells)
                or m.mesh.vertices.shape != ref.mesh.vertices.shape
                or m.mesh.marker_labels != ref.mesh.marker_labels
            ):
                raise ValueError("Mesh topology must be identical for all time steps")

        # Vertices of every time step, per VtkItem (same order as self.vtk_meshes)
        self.mesh_vertices = []  # each (T, Nv, 3)

        vol_vertices = np.stack([extend_3d(m.mesh.vertices) for m in meshes])
        self.mesh_vertices.append(vol_vertices)

        # Fixed bounds over all steps: cube axes, clip plane, tube radius, seeds
        flat = vol_vertices.reshape(-1, 3)
        mn, mx = flat.min(axis=0), flat.max(axis=0)
        self.bounds = (mn[0], mx[0], mn[1], mx[1], mn[2], mx[2])
        self.diagonal = float(np.linalg.norm(mx - mn))
        self.cubeAxes.SetBounds(*self.bounds)

        cell_type = VTK_TETRA if self.geo_dim == 3 else VTK_TRIANGLE
        tet_mesh = create_mesh(vol_vertices[0], ref.mesh.cells, cell_type)
        tet_mapper = vtkDataSetMapper()
        tet_mapper.SetInputData(tet_mesh)
        tet_actor = vtkActor()
        tet_actor.SetMapper(tet_mapper)
        self.actors.append(tet_actor)

        self.volume_mesh = VtkItem("Mesh", tet_actor, tet_mapper, tet_mesh)
        self.vtk_meshes = [self.volume_mesh]

        submeshes = [
            name
            for name, value in ref.mesh.marker_labels.items()
            if value[1] == self.geo_dim - 1
        ]
        colors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)]
        for i, surf_name in enumerate(submeshes):
            geos = [m.boundary.get_submesh(surf_name) for m in meshes]
            cells0 = geos[0].mesh.cells
            for g in geos[1:]:
                if not np.array_equal(g.mesh.cells, cells0):
                    raise ValueError(
                        f"Submesh '{surf_name}' topology differs between time steps"
                    )
            verts = np.stack([extend_3d(g.mesh.vertices) for g in geos])
            self.mesh_vertices.append(verts)

            cell_type = VTK_TRIANGLE if self.geo_dim == 3 else VTK_LINE
            surface_mesh = create_mesh(verts[0], cells0, cell_type)
            surface_mapper = vtkDataSetMapper()
            surface_mapper.SetInputData(surface_mesh)
            surface_actor = vtkActor()
            surface_actor.SetMapper(surface_mapper)
            surface_actor.GetProperty().SetColor(*colors[i % 4])
            self.actors.append(surface_actor)
            self.vtk_meshes.append(
                VtkItem(surf_name, surface_actor, surface_mapper, surface_mesh)
            )

    def _init_scalar_fields(self, mesh, fields: dict):
        """`fields[name]` has shape (T, N)."""
        self.vtk_scalar_fields = []
        self.field_data = {}  # name -> (T, N) or (T, N, 3)
        for name, f in fields.items():
            values = np.asarray(f, dtype=np.float64)
            assert values.ndim == 2
            self.field_data[name] = values
            vtk_values = numpy_to_vtk(
                np.ascontiguousarray(values[0]), deep=True, array_type=None
            )
            vtk_values.SetName(name)
            mesh.GetPointData().AddArray(vtk_values)
            self.vtk_scalar_fields.append(
                {
                    "text": name,
                    "value": name,
                    "type": "scalar",
                    "range": [values.min(), values.max()],
                }
            )

    def _init_vector_fields(self, mesh, vector_fields: dict):
        """`vector_fields[name]` has shape (T, N, 2 or 3)."""
        self.vtk_vector_fields = []
        for name, v in vector_fields.items():
            values = np.asarray(v, dtype=np.float64)
            assert values.ndim == 3 and values.shape[2] in (2, 3)
            values = extend_3d(values)  # (T, N, 3)
            self.field_data[name] = values

            vtk_values = numpy_to_vtk(
                np.ascontiguousarray(values[0]), deep=True, array_type=None
            )
            vtk_values.SetNumberOfComponents(3)
            vtk_values.SetName(name)
            mesh.GetPointData().AddArray(vtk_values)

            magnitudes = np.linalg.norm(values, axis=2)
            component_ranges = {
                VectorComponent.X: [values[..., 0].min(), values[..., 0].max()],
                VectorComponent.Y: [values[..., 1].min(), values[..., 1].max()],
                VectorComponent.Z: [values[..., 2].min(), values[..., 2].max()],
                VectorComponent.Magnitude: [magnitudes.min(), magnitudes.max()],
            }
            self.vtk_vector_fields.append(
                {
                    "text": name,
                    "value": name,
                    "type": "vector",
                    "component_ranges": component_ranges,
                }
            )

    # -------------------------------------------------------------------------
    # Colors
    # -------------------------------------------------------------------------

    def _init_colors(self, color_presets: dict[str, str] | None = None):
        """One authoritative color state per mesh; mesh 0 drives derived actors."""
        initial = {
            name: resolve_preset_index(preset)
            for name, preset in (color_presets or {}).items()
        }
        known = {f["value"] for f in self.vtk_color_fields}
        unknown = set(initial) - known
        if unknown:
            raise ValueError(f"Unknown fields in color_presets: {sorted(unknown)}")

        default_name = self.vtk_color_fields[0]["value"]
        self.color_states = [ColorState() for _ in self.vtk_meshes]
        for mesh_id, state in enumerate(self.color_states):
            state.field_presets = dict(initial)
            state.preset = state.field_presets.get(default_name, state.preset)
            apply_lut_preset(
                self.vtk_meshes[mesh_id].mapper.GetLookupTable(), state.preset
            )

    def set_color_field(self, mesh_id, field, component=None) -> int:
        """Select the colored field (and vector component) of a mesh.

        If a colormap was remembered for this field, it is restored.
        Returns the preset index that is active afterwards.
        """
        state = self.color_states[mesh_id]
        state.field = field
        state.component = (
            VectorComponent(component)
            if component is not None
            else VectorComponent.Magnitude
        )
        remembered = state.field_presets.get(field["value"])
        if remembered is not None and remembered != state.preset:
            state.preset = remembered
            apply_lut_preset(
                self.vtk_meshes[mesh_id].mapper.GetLookupTable(), state.preset
            )
        self._apply_colors(mesh_id)
        return state.preset

    def set_color_preset(self, mesh_id, preset):
        """Select the colormap preset of a mesh and remember it for the current field."""
        state = self.color_states[mesh_id]
        state.preset = int(preset)
        if state.field is not None:
            state.field_presets[state.field["value"]] = state.preset
        apply_lut_preset(self.vtk_meshes[mesh_id].mapper.GetLookupTable(), state.preset)
        self._apply_colors(mesh_id)

    def _apply_colors(self, mesh_id):
        """Push the stored color state of a mesh into VTK and sync dependents."""
        item = self.vtk_meshes[mesh_id]
        state = self.color_states[mesh_id]
        # vtkDataSetMapper delegates to an internal poly data mapper behind a
        # geometry filter. Make sure the current input is resolved before the
        # color array is selected, and flag the mapper afterwards so the local
        # renderer re-serializes the scalar bindings together with the geometry.
        item.mapper.Update()
        apply_color_state(item.mapper, state, item.mapper.GetLookupTable())
        item.mapper.Modified()
        if mesh_id == 0:
            self.sync_derived_colors()
            self.update_scalar_bar()

    def _apply_all_colors(self):
        """Re-push every stored color state into VTK.

        Must be called as the last step of any operation that changes a mapper
        input: a mapper only resolves its color array against its *current*
        input, so swapping the input invalidates the previously applied state.
        """
        for mesh_id in range(len(self.vtk_meshes)):
            self._apply_colors(mesh_id)

    def sync_derived_colors(self):
        """Re-apply the volume mesh color state to visible slice + streamlines."""
        state = self.color_states[0]
        lut = self.volume_mesh.mapper.GetLookupTable()
        for actor, mapper in (
            (self.vtk_clip_slice.actor, self.vtk_clip_slice.mapper),
            (self.vtk_streamlines.actor, self.vtk_streamlines.mapper),
        ):
            if mapper is None or actor is None or not actor.GetVisibility():
                continue
            mapper.Update()
            apply_color_state(mapper, state, lut)
            mapper.Modified()

    def update_scalar_bar(self):
        """Sync scalar bar title and LUT with the volume mesh color state."""
        state = self.color_states[0]
        field = state.field
        if field is None:
            return

        if field["type"] == "scalar":
            title = field["text"]
        else:
            title = f"{field['text']} ({COMPONENT_TEXT[state.component]})"

        bar = self.scalar_bar
        bar.SetTitle(title)
        bar.SetLookupTable(self.volume_mesh.mapper.GetLookupTable())
        bar.Modified()

    # -------------------------------------------------------------------------
    # Streamlines
    # -------------------------------------------------------------------------

    def _init_streamlines(self):
        self.vtk_streamlines = Streamlines()

        # Boundary surfaces for seed selector
        self.vtk_seed_surfaces = [
            {"text": mesh.name, "value": idx}
            for idx, mesh in enumerate(self.vtk_meshes)
            if idx != 0  # Don't include volume mesh here
        ]
        self.vtk_seed_surfaces.append({"text": "interior", "value": 0})

    def _build_streamlines(self):
        """Create Tracer/Mapper/Actor once upon first use."""
        sl = self.vtk_streamlines
        if sl.tracer is not None:
            return None

        sl.build(self.volume_mesh.mesh, self.vtk_clip_slice.plane, self.diagonal)
        assert sl.actor
        self.actors.append(sl.actor)
        return sl.actor

    def update_streamlines(self, streamlines_enabled, field, surface_id, n_requested):
        sl = self.vtk_streamlines
        cs = self.vtk_clip_slice
        sl.enabled = bool(streamlines_enabled)
        sl.n_requested = int(n_requested)
        hint = None
        new_actor = None

        if not sl.enabled:
            sl.disable()
            return (hint, new_actor)

        new_actor = self._build_streamlines()

        if field is None or surface_id is None:
            sl.actor.SetVisibility(False)
            return (hint, new_actor)

        # Set active vector field for volume mesh
        volume_mesh = self.volume_mesh.mesh
        volume_mesh.GetPointData().SetActiveVectors(field)

        # Compute seeds
        surface_mesh = self.vtk_meshes[surface_id].mesh
        norm_ofs = STREAMLINE_SEED_OFFSET_FACTOR if surface_id > 0 else 0
        seed_pd, n_used, n_available = compute_seed_points(
            surface_mesh, volume_mesh, n_requested, norm_ofs, self.diagonal
        )

        sl.seed_polydata = seed_pd
        sl.vector_field = field
        sl.seed_surface_id = surface_id
        sl.n_seeds = n_used
        sl.n_available = n_available

        if seed_pd is None:
            sl.actor.SetVisibility(False)
            hint = "No seeds available"
            return (hint, new_actor)

        hint = f"{n_used} seeds from {n_available} faces"

        sl.tracer.SetSourceData(seed_pd)

        sl.actor.SetVisibility(sl.refresh(cs.mode == "clip", cs.invert))

        # refresh() may have re-connected the mapper input
        self.sync_derived_colors()
        return (hint, new_actor)

    # -------------------------------------------------------------------------
    # Slicing / clipping
    # -------------------------------------------------------------------------

    def _init_clip_slice(self):
        self.vtk_clip_slice = ClipSlice()
        self.vtk_clip_slice.set_bounds(self.bounds)
        self.mesh_clips = [
            MeshClip(item, self.vtk_clip_slice.plane) for item in self.vtk_meshes
        ]

    def update_clip_slice(self, mode, normal, offset, invert):
        """Apply slice/clip state. Returns a newly created actor or None."""
        cs = self.vtk_clip_slice
        cs.mode = mode
        # Inverting is only meaningful for clipping, where it selects the kept
        # side without moving the plane.
        cs.invert = bool(invert) and mode == "clip"
        new_actor = None

        if mode != "off":
            new_actor = cs.build(self.volume_mesh.mesh)

        cs.set_plane(normal, offset)

        # Clipping: real geometry, so it also works with local rendering
        clip_on = mode == "clip"
        for mesh_clip in self.mesh_clips:
            mesh_clip.set_enabled(clip_on, cs.invert)

        # Streamlines: only execute the pipeline if they are enabled
        sl = self.vtk_streamlines
        if sl.actor is not None:
            if sl.enabled:
                sl.actor.SetVisibility(sl.refresh(clip_on, cs.invert))
            else:
                sl.disable()

        # Slicing: only execute the cutter in slice mode, otherwise disconnect
        if cs.actor is not None:
            if mode == "slice":
                cs.actor.SetVisibility(cs.refresh())
            else:
                cs.disable()

        # Every mapper input swap above invalidated the color bindings, so the
        # centralized color state is pushed again as the very last step.
        self._apply_all_colors()

        return new_actor

    def set_time(self, index):
        """Overwrite vertices and fields with time step `index`, refresh derived
        pipelines. Returns (streamline hint, new actor) like `update_streamlines`."""
        index = int(np.clip(index, 0, self.num_timesteps - 1))
        if index == self.time_index:
            return None, None
        self.time_index = index

        # Vertices: overwrite the existing vtkPoints array in place
        for item, verts in zip(self.vtk_meshes, self.mesh_vertices):
            points = item.mesh.GetPoints()
            arr = points.GetData()
            vtk_to_numpy(arr)[:] = verts[index]  # view into VTK memory
            arr.Modified()
            points.Modified()
            item.mesh.Modified()

        # Fields (only the volume mesh carries point data)
        pd = self.volume_mesh.mesh.GetPointData()
        for name, values in self.field_data.items():
            arr = pd.GetArray(name)
            vtk_to_numpy(arr)[:] = values[index]
            arr.Modified()
        pd.Modified()
        self.volume_mesh.mesh.Modified()

        cs = self.vtk_clip_slice
        sl = self.vtk_streamlines

        # Clip: only needed if clipping is active. Otherwise the mappers read
        # the raw meshes directly, which were updated in place above.
        if cs.mode == "clip":
            for mesh_clip in self.mesh_clips:
                mesh_clip.set_enabled(True, cs.invert)

        # Streamlines: only recompute seeds and re-trace if enabled
        hint, new_actor = None, None
        if sl.enabled and sl.vector_field is not None:
            hint, new_actor = self.update_streamlines(
                True, sl.vector_field, sl.seed_surface_id, sl.n_requested
            )

        # Slice: only execute the cutter in slice mode
        if cs.actor is not None and cs.mode == "slice":
            cs.actor.SetVisibility(cs.refresh())

        # Re-push the (fixed-range) color state. Hidden derived actors are
        # skipped in sync_derived_colors, so this is cheap when they are off.
        self._apply_all_colors()
        return hint, new_actor


# -----------------------------------------------------------------------------
# GUI elements
# -----------------------------------------------------------------------------


class TrameApplication(TrameApp, RenderApplication):
    """Serves a Figure as a Trame app, supporting Plotly or VTK based backends"""

    def __init__(self, server=None):
        super().__init__(server, client_type="vue3")
        self.title = None
        self.state.setdefault("active_ui", None)
        self.geo_dim = 3

    # Interface for Figure support, to be done later
    # @staticmethod
    # def create(figure):
    #    """Builds a Trame app displaying `figure`"""
    #    # TODO: implement sliders / callbacks
    #    app = TrameApplication()
    #
    #    app._build_figure_ui(figure)
    #    # _build_ui._register_callbacks(figure)
    #    return app

    @staticmethod
    def createMesh(
        data_conf: qewton.DataConfiguration,
        data: np.ndarray,
        *,
        mesh: "qewton.geometries.MeshGeometry | list[qewton.geometries.MeshGeometry] | None" = None,
        time_values: np.ndarray | None = None,
        server=None,
        title="Mesh",
        color_presets: dict[str, str] | None = None,
    ):
        """Builds a Trame app displaying `mesh`, colored by `scalar_fields` or `vector_fields`"""
        app = TrameApplication(server)

        assert data_conf.geometry_axes
        if mesh is None:
            mesh = data_conf.geometry_axes.geometry
        app.geo_dim = data_conf.geometry_axes.variables.dim
        assert app.geo_dim == 2 or app.geo_dim == 3

        # Reduce stationary to instationary: one code path
        meshes = list(mesh) if isinstance(mesh, (list, tuple)) else [mesh]
        data = np.asarray(data)
        if data.ndim == 2:
            data = data[None, ...]
        if data.ndim != 3 or data.shape[0] != len(meshes):
            raise ValueError(
                f"data must have shape (T, N, F) with T == {len(meshes)} meshes, "
                f"got {data.shape}"
            )

        app.num_timesteps = len(meshes)
        app.instationary = app.num_timesteps > 1
        if time_values is None:
            time_values = np.arange(app.num_timesteps)
        time_values = np.asarray(time_values, dtype=float)
        if time_values.shape != (app.num_timesteps,):
            raise ValueError("time_values must have one entry per time step")
        app.time_values = time_values

        scalar_fields, vector_fields = app._fields_from_data_conf(data_conf, data)
        app._build_mesh_ui(meshes, scalar_fields, vector_fields, title, color_presets)
        return app

    def _fields_from_data_conf(
        self, data_conf: qewton.DataConfiguration, data: np.ndarray
    ):
        vars = data_conf.feature_axes.variables
        scalar_fields = {v.name: data[..., i] for i, v in enumerate(vars.leaves)}

        def find_vector_variables(v, ofs=0):
            if v.dim == self.geo_dim:
                return [(v, ofs, v.dim)], ofs + v.dim
            if v.is_leaf:
                return [], ofs + v.dim

            vars = []
            for c in v.children:
                assert c is not None
                child_vars, cofs = find_vector_variables(c, ofs)
                vars += child_vars
                ofs = cofs
            return vars, ofs

        vf, _ = find_vector_variables(vars)
        vector_fields = {v.name: data[..., ofs : ofs + dim] for v, ofs, dim in vf}
        return scalar_fields, vector_fields

    def _hide_kitware_link(self):
        # Inject CSS to hide ONLY the Kitware website link inside the footer
        client.Style(".v-footer a[href*='kitware.com'] { display: none !important; }")

    def _build_figure_ui(self, figure):
        # with SinglePageWithDrawerLayout(self.server, theme=("theme", "light"), hide_footer=True) as self.ui:
        with SinglePageLayout(self.server, full_height=True) as self.ui:
            self._hide_kitware_link()
            title = figure.title if figure.title else "Plot"
            self.ui.title.set_text("Qewton Viewer: " + title)
            self.state.trame__title = "Qewton"
            self.ui.icon.hide()

            with self.ui.content:
                pfig = plotly.Figure(
                    ctx_name="plotly_display",
                    display_logo=False,
                    display_mode_bar=True,
                )
                pfig.update(figure.draw())

    def _build_mesh_ui(
        self, mesh, scalar_fields, vector_fields, title, color_presets=None
    ):
        self._init_vtk()
        self._init_mesh(mesh, scalar_fields, vector_fields, color_presets)
        sc = self.scene

        with SinglePageWithDrawerLayout(self.server, theme=("theme", "light")) as self.ui:
            # with SinglePageLayout(self.server, theme=("theme", "light")) as self.ui:
            self.state.vtk_field_types = {
                f["value"]: f["type"] for f in sc.vtk_color_fields
            }

            self._hide_kitware_link()
            # title = "Mesh"  # mesh.title if mesh.title else "Mesh"
            self.ui.title.set_text("Qewton Scene Viewer: " + title)
            self.state.trame__title = "Qewton"

            with self.ui.toolbar:
                # toolbar components
                v3.VSpacer()
                self.playback_widget()
                v3.VDivider(vertical=True, classes="mx-2")
                self.standard_buttons()

            # with self.ui.footer as footer:
            #    v3.VLabel("Qewton Viewer")
            self.ui.footer.hide()

            with self.ui.content:
                # content components
                with v3.VContainer(
                    fluid=True,
                    classes="pa-0 fill-height",
                ):
                    # view = vtk.VtkRemoteView(self.renderWindow, interactive_ratio=1, interactive_quality=100, still_quality=100, still_ratio=1)
                    view = vtk.VtkLocalView(self.renderWindow)
                    # view = vtk.VtkRemoteLocalView(
                    #    self.renderWindow, namespace="view", mode="local", interactive_ratio=1
                    # )
                    self.ctrl.view_update = view.update
                    self.ctrl.view_reset_camera = view.reset_camera

            with self.ui.drawer as drawer:
                # drawer components
                drawer.width = 350
                self.pipeline_widget()
                v3.VDivider(classes="mb-2")
                for i, m in enumerate(sc.vtk_meshes):
                    vol_mesh = i == 0
                    self.mesh_card(
                        m.name,
                        i,
                        show_color=vol_mesh,
                        show_streamlines=True,  # vol_mesh,
                        show_slice=(vol_mesh and self.geo_dim == 3),
                    )

        self.actives_change([1])

    def _init_vtk(self):
        self.renderer, self.renderWindow = init_renderer()

    def _init_streamlines_state(self):
        sc = self.scene
        self.state.streamlines_enabled = False
        self.state.streamlines_field = (
            sc.vtk_vector_fields[0]["value"] if sc.vtk_vector_fields else None
        )
        self.state.streamlines_seed_surface = (
            sc.vtk_seed_surfaces[0]["value"] if sc.vtk_seed_surfaces else None
        )
        self.state.streamlines_n_seeds = STREAMLINE_DEFAULT_SEEDS
        self.state.streamlines_seed_hint = ""

    def _init_clip_slice_state(self):
        self.state.slice_mode = "off"
        self.state.slice_axis = "Z"
        self.state.slice_offset = 0.0
        self.state.slice_invert = False
        # Separate scalars: trame does not track in-place mutation of list items.
        self.state.slice_nx = 0.0
        self.state.slice_ny = 0.0
        self.state.slice_nz = 1.0

    def _init_time_state(self):
        self.state.num_timesteps = self.num_timesteps
        self.state.time_index = 0
        self.state.time_label = self._time_label(0)
        self.state.playing = False
        self._playback_task = None

    def _time_label(self, i):
        return f"t = {self.time_values[i]:.3f} s"

    def _init_mesh(
        self,
        qmesh: "qewton.geometries.MeshGeometry",
        scalar_fields,
        vector_fields,
        color_presets,
    ):
        self.scene = MeshScene()
        self.scene.build(qmesh, scalar_fields, vector_fields, color_presets)
        self.scene.cubeAxes.SetCamera(self.renderer.GetActiveCamera())
        self._init_streamlines_state()
        self._init_clip_slice_state()
        self._init_time_state()
        for actor in self.scene.actors:
            self.renderer.AddActor(actor)
        self.renderer.ResetCamera()

    # -----------------------------------------------------------------------------
    # Callbacks
    # -----------------------------------------------------------------------------

    @change("cube_axes_visibility")
    def update_cube_axes_visibility(self, cube_axes_visibility, **_):
        self.scene.cubeAxes.SetVisibility(cube_axes_visibility)
        self.ctrl.view_update()

    @change("colorbar_visible")
    def update_colorbar_visibility(self, colorbar_visible, **_):
        self.scene.scalar_bar.SetVisibility(colorbar_visible)
        self.ctrl.view_update()

    # Selection Change
    def actives_change(self, ids):
        id = ids[0]
        self.state.active_ui = f"card_id_{id}"

    # Visibility Change
    def visibility_change(self, event):
        id = event["id"]
        idx = int(id) - 1
        visibility = event["visible"]

        self.scene.vtk_meshes[idx].actor.SetVisibility(visibility)
        self.ctrl.view_update()

    def update_mesh_representation(self, mesh_id, mesh_representation, **_):
        mesh_actor = self.scene.vtk_meshes[mesh_id].actor
        update_representation(mesh_actor, mesh_representation)
        self.ctrl.view_update()

    def update_mesh_opacity(self, mesh_id, mesh_opacity, **_):
        mesh_actor = self.scene.vtk_meshes[mesh_id].actor
        mesh_actor.GetProperty().SetOpacity(mesh_opacity)
        self.ctrl.view_update()

    def update_mesh_color_preset(self, mesh_id, mesh_color_preset, **_):
        self.scene.set_color_preset(mesh_id, mesh_color_preset)
        self.ctrl.view_update()

    def update_mesh_color_array(
        self, mesh_id, mesh_color_field, mesh_color_component=None, **_
    ):
        preset = self.scene.set_color_field(
            mesh_id, mesh_color_field, mesh_color_component
        )
        # Reflect a restored colormap in the dropdown. The resulting preset
        # callback is idempotent (same index, same field).
        self.state[f"mesh_color_preset_{mesh_id + 1}"] = preset
        self.ctrl.view_update()

    @change("time_index")
    def update_time(self, time_index, **_):
        i = int(time_index)
        hint, new_actor = self.scene.set_time(i)
        if hint:
            self.state.streamlines_seed_hint = hint
        if new_actor:
            self.renderer.AddActor(new_actor)
        self.state.time_label = self._time_label(self.scene.time_index)
        self.ctrl.view_update()

    @change("playing")
    def update_playing(self, playing, **_):
        if playing:
            if self._playback_task is None or self._playback_task.done():
                self._playback_task = asyncio.ensure_future(self._playback_loop())
        elif self._playback_task is not None:
            self._playback_task.cancel()
            self._playback_task = None

    async def _playback_loop(self):
        frame_time = 1.0 / PLAYBACK_FPS
        last = self.num_timesteps - 1
        try:
            # Pressing play at the end restarts from the beginning
            if int(self.state.time_index) >= last:
                with self.state:
                    self.state.time_index = 0
                await self.server.network_completion

            while self.state.playing:
                start = time.perf_counter()

                idx = int(self.state.time_index)
                if idx >= last:
                    break  # stop at the end

                # The change handler (update_time) runs when the block exits
                with self.state:
                    self.state.time_index = idx + 1

                # Wait until the client has received this frame. This is the
                # back-pressure that prevents queued, never-shown updates.
                await self.server.network_completion
                if not self.state.playing:
                    break

                elapsed = time.perf_counter() - start
                late = elapsed > frame_time
                # When late, yield longer so queued client messages (pause click)
                # are processed before the next blocking update starts.
                pause = (
                    PLAYBACK_LATE_YIELD
                    if late
                    else max(PLAYBACK_MIN_YIELD, frame_time - elapsed)
                )
                await asyncio.sleep(pause)
                if not self.state.playing:
                    break
        except asyncio.CancelledError:
            return

        # Reached the end: stop and reset the button. Clear the task reference
        # first so that the "playing" handler doesn't cancel this running task.
        self._playback_task = None
        with self.state:
            self.state.playing = False

    @change(
        "streamlines_enabled",
        "streamlines_field",
        "streamlines_seed_surface",
        "streamlines_n_seeds",
    )
    def update_streamlines(self, **_):
        enabled = self.state.streamlines_enabled
        field = self.state.streamlines_field
        surface_id = self.state.streamlines_seed_surface
        n_requested = self.state.streamlines_n_seeds
        hint, new_actor = self.scene.update_streamlines(
            enabled, field, surface_id, n_requested
        )
        if hint:
            self.state.streamlines_seed_hint = hint
        if new_actor:
            self.renderer.AddActor(new_actor)
        self.ctrl.view_update()

    @change(
        "slice_mode",
        "slice_axis",
        "slice_nx",
        "slice_ny",
        "slice_nz",
        "slice_offset",
        "slice_invert",
    )
    def update_clip_slice(self, **_):
        axis = self.state.slice_axis
        preset = AXIS_NORMALS.get(axis)
        if preset is not None:
            normal = preset
            # Keep the custom fields in sync, so switching to "Custom"
            # starts from the currently shown plane.
            self.state.slice_nx, self.state.slice_ny, self.state.slice_nz = preset
        else:
            normal = (
                float(self.state.slice_nx or 0.0),
                float(self.state.slice_ny or 0.0),
                float(self.state.slice_nz or 0.0),
            )
        new_actor = self.scene.update_clip_slice(
            self.state.slice_mode,
            normal,
            float(self.state.slice_offset),
            bool(self.state.slice_invert),
        )
        if new_actor is not None:
            self.renderer.AddActor(new_actor)
        self.ctrl.view_update()

    def _make_representation_callback(self, mesh_id):
        def on_change(**kwargs):
            ui_id = str(mesh_id + 1)
            value = kwargs[f"mesh_representation_{ui_id}"]
            self.update_mesh_representation(mesh_id, value)

        return on_change

    def _make_opacity_callback(self, mesh_id):
        def on_change(**kwargs):
            ui_id = str(mesh_id + 1)
            value = kwargs[f"mesh_opacity_{ui_id}"]
            self.update_mesh_opacity(mesh_id, value)

        return on_change

    def _make_color_preset_callback(self, mesh_id):
        def on_change(**kwargs):
            ui_id = str(mesh_id + 1)
            value = kwargs[f"mesh_color_preset_{ui_id}"]
            self.update_mesh_color_preset(mesh_id, value)

        return on_change

    def _make_color_field_callback(self, mesh_id):
        def on_change(**kwargs):
            ui_id = str(mesh_id + 1)
            field_name = kwargs[f"mesh_color_field_{ui_id}"]
            component = kwargs.get(f"mesh_color_component_{ui_id}", None)
            field = next(
                f for f in self.scene.vtk_color_fields if f["value"] == field_name
            )
            # Explicitly set state variable to control visibility
            setattr(
                self.state, f"mesh_color_is_vector_{ui_id}", field["type"] == "vector"
            )
            self.update_mesh_color_array(mesh_id, field, component)

        return on_change

    # -----------------------------------------------------------------------------
    # GUI elements
    # -----------------------------------------------------------------------------

    def standard_buttons(self):
        v3.VCheckbox(
            v_model=("cube_axes_visibility", True),
            true_icon="mdi-cube-outline",
            false_icon="mdi-cube-off-outline",
            classes="mx-1",
            hide_details=True,
            density="compact",
        )
        v3.VCheckbox(
            v_model=("colorbar_visible", True),
            true_icon="mdi-palette",
            false_icon="mdi-palette-outline",
            classes="mx-1",
            hide_details=True,
            density="compact",
        )
        v3.VCheckbox(
            v_model="theme",
            true_value="dark",
            false_value="light",
            true_icon="mdi-lightbulb-off-outline",
            false_icon="mdi-lightbulb-outline",
            classes="mx-1",
            hide_details=True,
            density="compact",
        )
        v3.VCheckbox(
            v_model=("viewMode", "local"),
            true_icon="mdi-lan-disconnect",
            false_icon="mdi-lan-connect",
            true_value="local",
            false_value="remote",
            classes="mx-1",
            hide_details=True,
            density="compact",
        )
        v3.VBtn(icon="mdi-crop-free", click=self.ctrl.view_reset_camera)

    def playback_widget(self):
        with v3.VContainer(
            v_if="num_timesteps > 1",
            classes="pa-0 d-flex align-center",
            style="flex: 0 0 auto; width: 30%; min-width: 200px; max-width: 500px;",
        ):
            v3.VDivider(vertical=True, classes="mx-2")
            v3.VBtn(
                icon=("playing ? 'mdi-pause' : 'mdi-play'",),
                click="playing = !playing",
                variant="text",
                density="comfortable",
                classes="mr-2",
            )
            v3.VSlider(
                v_model=("time_index", 0),
                min=0,
                max=("num_timesteps - 1",),
                step=1,
                hide_details=True,
                density="compact",
            )
            v3.VLabel(
                "{{ time_label }}",
                classes="text-caption mr-3",
                style="white-space: nowrap; min-width: 90px;",
            )

    def pipeline_widget(self):
        assert len(self.scene.vtk_meshes) >= 1
        pipeline = []
        for i, m in enumerate(self.scene.vtk_meshes):
            # p = {"id": str(i+1), "parent": "0" if i == 0 else "1", "visible": 1, "name": m.name}
            p = {"id": str(i + 1), "parent": str(i), "visible": 1, "name": m.name}
            pipeline.append(p)
        trame.GitTree(
            sources=("pipeline", pipeline),
            actives=("actives", ["1"]),
            actives_change=(self.actives_change, "[$event]"),
            visibility_change=(self.visibility_change, "[$event]"),
        )

    def ui_card(self, title, ui_id):
        with v3.VCard(v_show=f"active_ui == 'card_id_{ui_id}'"):
            v3.VCardTitle(
                title,
                classes="grey lighten-1 py-1 grey--text text--darken-3",
                style="user-select: none; cursor: pointer",
                hide_details=True,
                density="compact",
            )
            content = v3.VCardText(classes="py-2")
        return content

    def mesh_card(self, title, mesh_id, show_color, show_streamlines, show_slice):
        ui_id = str(mesh_id + 1)
        sc = self.scene
        default_field = self.scene.vtk_color_fields[0]
        self.state[f"mesh_color_is_vector_{ui_id}"] = default_field["type"] == "vector"
        with self.ui_card(title=title, ui_id=ui_id):
            # Representation
            v3.VSelect(
                v_model=(f"mesh_representation_{ui_id}", Representation.Surface),
                items=(
                    "representations",
                    [
                        {"text": "Points", "value": Representation.Points},
                        {"text": "Wireframe", "value": Representation.Wireframe},
                        {"text": "Surface", "value": Representation.Surface},
                        {
                            "text": "SurfaceWithEdges",
                            "value": Representation.SurfaceWithEdges,
                        },
                    ],
                ),
                item_title="text",
                item_value="value",
                label="Representation",
                hide_details=True,
                density="compact",
                outlined=True,
                classes="pt-1",
            )
            if show_color:
                with v3.VRow(classes="pt-2", density="compact", no_gutters=True):
                    with v3.VCol(classes="pr-1", cols="6"):
                        # Color By
                        v3.VSelect(
                            label="Color by",
                            v_model=(
                                f"mesh_color_field_{ui_id}",
                                sc.vtk_color_fields[0]["value"],
                            ),
                            items=("color_field_list", sc.vtk_color_fields),
                            item_title="text",
                            item_value="value",
                            hide_details=True,
                            density="compact",
                            outlined=True,
                            classes="pt-1",
                        )
                    with v3.VCol(classes="pl-1", cols="6"):
                        comp = (
                            VECTOR_COMPONENTS_3D
                            if self.geo_dim == 3
                            else VECTOR_COMPONENTS_2D
                        )
                        v3.VSelect(
                            v_show=(f"mesh_color_is_vector_{ui_id}",),
                            label="Component",
                            v_model=(
                                f"mesh_color_component_{ui_id}",
                                VectorComponent.Magnitude,
                            ),
                            items=("component_list", comp),
                            item_title="text",
                            item_value="value",
                            hide_details=True,
                            density="compact",
                            outlined=True,
                            classes="pt-1",
                        )
                with v3.VRow(classes="pt-2", density="compact", no_gutters=True):
                    with v3.VCol(cols="6"):
                        # Color Map
                        v3.VSelect(
                            label="Colormap",
                            v_model=(
                                f"mesh_color_preset_{ui_id}",
                                self.scene.color_states[mesh_id].preset,
                            ),
                            items=(
                                "colormaps",
                                [
                                    {"text": lut.name, "value": i}
                                    for i, lut in enumerate(lookup_tables)
                                ],
                            ),
                            item_title="text",
                            item_value="value",
                            hide_details=True,
                            density="compact",
                            outlined=True,
                            classes="pt-1",
                        )
            v3.VSlider(
                # Opacity
                v_model=(f"mesh_opacity_{ui_id}", 1.0),
                min=0,
                max=1,
                step=0.1,
                label="Opacity",
                classes="mt-1",
                hide_details=True,
                density="compact",
            )
            if show_streamlines and sc.vtk_vector_fields and sc.vtk_seed_surfaces:
                v3.VDivider(classes="my-3")
                v3.VCheckbox(
                    v_model=("streamlines_enabled", False),
                    label="Show streamlines",
                    hide_details=True,
                    density="compact",
                )
                with v3.VSheet(
                    v_show=("streamlines_enabled",),
                    classes="pl-3 ml-1",
                    style="border-left: 2px solid rgba(128,128,128,0.35);",
                    elevation=0,
                ):
                    with v3.VRow(classes="pt-1", density="compact", no_gutters=True):
                        with v3.VCol(cols="6"):
                            v3.VSelect(
                                label="Vector field",
                                v_model=("streamlines_field",),
                                items=("vector_field_list", sc.vtk_vector_fields),
                                item_title="text",
                                item_value="value",
                                hide_details=True,
                                density="compact",
                                outlined=True,
                                classes="pt-1",
                            )
                        with v3.VCol(cols="6"):
                            v3.VSelect(
                                label="Seed surface",
                                v_model=("streamlines_seed_surface",),
                                items=("seed_surface_list", sc.vtk_seed_surfaces),
                                item_title="text",
                                item_value="value",
                                hide_details=True,
                                density="compact",
                                outlined=True,
                                classes="pt-1",
                            )
                    v3.VSlider(
                        label="Seeds",
                        v_model=("streamlines_n_seeds", STREAMLINE_DEFAULT_SEEDS),
                        min=10,
                        max=STREAMLINE_MAX_SEEDS,
                        step=10,
                        thumb_label=True,
                        hide_details=True,
                        density="compact",
                        classes="mt-3",
                    )
                    v3.VLabel(
                        "{{ streamlines_seed_hint }}",
                        classes="text-caption text-medium-emphasis",
                    )
            if show_slice:
                v3.VDivider(classes="my-3")
                v3.VSelect(
                    label="Slice / Clip",
                    v_model=("slice_mode",),
                    items=("slice_modes", SLICE_MODES),
                    item_title="text",
                    item_value="value",
                    hide_details=True,
                    density="compact",
                    outlined=True,
                )
                with v3.VSheet(
                    v_show="slice_mode !== 'off'",
                    classes="pl-3 ml-1 pt-2",
                    style="border-left: 2px solid rgba(128,128,128,0.35);",
                    elevation=0,
                ):
                    v3.VSelect(
                        label="Normal",
                        v_model=("slice_axis",),
                        items=("slice_axes_list", list(AXIS_NORMALS.keys())),
                        hide_details=True,
                        density="compact",
                        outlined=True,
                        classes="pt-1",
                    )
                    with v3.VRow(
                        v_show="slice_axis === 'Custom'",
                        classes="pt-2",
                        no_gutters=True,
                    ):
                        for lbl, var in (
                            ("nx", "slice_nx"),
                            ("ny", "slice_ny"),
                            ("nz", "slice_nz"),
                        ):
                            with v3.VCol(cols="4", classes="px-1"):
                                v3.VTextField(
                                    label=lbl,
                                    v_model_number=(var,),
                                    type="number",
                                    step="0.1",
                                    hide_details=True,
                                    density="compact",
                                )
                    v3.VSlider(
                        label="Position",
                        v_model=("slice_offset",),
                        min=-1.0,
                        max=1.0,
                        step=0.01,
                        thumb_label=True,
                        hide_details=True,
                        density="compact",
                        classes="mt-3",
                    )
                    v3.VCheckbox(
                        v_show="slice_mode === 'clip'",
                        v_model=("slice_invert",),
                        label="Invert clip side",
                        hide_details=True,
                        density="compact",
                    )

            callback = self._make_representation_callback(mesh_id)
            self.state.change(f"mesh_representation_{ui_id}")(callback)
            callback = self._make_color_field_callback(mesh_id)
            self.state.change(f"mesh_color_field_{ui_id}")(callback)
            self.state.change(f"mesh_color_component_{ui_id}")(callback)
            callback = self._make_color_preset_callback(mesh_id)
            self.state.change(f"mesh_color_preset_{ui_id}")(callback)
            callback = self._make_opacity_callback(mesh_id)
            self.state.change(f"mesh_opacity_{ui_id}")(callback)
