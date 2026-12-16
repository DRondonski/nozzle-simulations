"""NOZZLES | Native FreeCAD sketch, expressions and solid of revolution."""
from pathlib import Path
import sys

from study import ROOT, dimensions


def load_freecad():
    resources = Path(sys.executable).resolve().parents[1]
    sys.path.insert(0, str(resources / "lib"))
    import FreeCAD
    import Part
    import Sketcher
    return FreeCAD, Part, Sketcher


App, Part, Sketcher = load_freecad()

# Each expression below is stored natively in the FCStd. The macro is unnecessary
# for interactive editing in FreeCAD after the file is created.
INPUTS = (
    ("B3", "ThroatRadius", "Throat radius", "mm"),
    ("B4", "ExpansionRatio", "Exit-to-throat area ratio", ""),
    ("B5", "LengthFraction", "Length fraction of 15 deg cone", ""),
    ("B6", "ExitAngle", "Exit wall half-angle", "deg"),
    ("B7", "EnvelopeWall", "Illustrative radial envelope", "mm"),
    ("B8", "InletLength", "Upstream interface stub", "mm"),
    ("B9", "InletRadiusFactor", "Upstream-to-throat radius ratio", ""),
)
CALCULATIONS = (
    ("B12", "ExitRadius", "Exit radius", "=ThroatRadius * sqrt(ExpansionRatio)"),
    ("B13", "BellLength", "Throat-to-exit length",
     "=LengthFraction * (ExitRadius - ThroatRadius) / tan(15 deg)"),
    ("B14", "ExitTangent", "Exit tangent", "=tan(ExitAngle)"),
    ("B15", "TransitionX", "Upstream spline first pole x", "=-0.68 * InletLength"),
    ("B16", "TransitionY", "Upstream spline first pole r", "=ThroatRadius * InletRadiusFactor"),
    ("B17", "UpstreamX", "Upstream axial station", "=-InletLength"),
    ("B18", "ThroatLeadX", "Upstream spline last pole x", "=-0.27 * InletLength"),
    ("B19", "FirstX", "Bell first pole x", "=0.14 * BellLength"),
    ("B20", "SecondX", "Bell second pole x", "=0.68 * BellLength"),
    ("B21", "SecondY", "Bell second pole r", "=ExitRadius - 0.32 * BellLength * ExitTangent"),
)
BELL = (
    (None, "ThroatRadius"), ("FirstX", "ThroatRadius"),
    ("SecondX", "SecondY"), ("BellLength", "ExitRadius"),
)
INLET = (
    ("UpstreamX", "TransitionY"), ("TransitionX", "TransitionY"),
    ("ThroatLeadX", "ThroatRadius"), (None, "ThroatRadius"),
)


def number(value, unit=""):
    return f"{value:.10g}" + (f" {unit}" if unit else "")


def expression(sketch, constraint, formula):
    sketch.setExpression(f"Constraints[{constraint}]", " + ".join(
        f"DesignInputs.{term}" for term in formula.split(" + ")))


def coordinate_constraints(sketch, index, position, point, formulas):
    for axis, kind in enumerate(("DistanceX", "DistanceY")):
        formula = formulas[axis]
        if formula is None:
            sketch.addConstraint(Sketcher.Constraint("PointOnObject", index, position, -2))
        else:
            constraint = sketch.addConstraint(
                Sketcher.Constraint(kind, index, position, float(point[axis])))
            expression(sketch, constraint, formula)


def curve(sketch, points, formulas):
    shape = Part.BSplineCurve()
    shape.buildFromPolesMultsKnots([App.Vector(x, y, 0) for x, y in points],
                                  [4, 4], [0., 1.], False, 3)
    index = sketch.addGeometry(shape, False)
    construction_start = sketch.GeometryCount
    sketch.exposeInternalGeometry(index)
    for i, (point, formula) in enumerate(zip(points, formulas)):
        coordinate_constraints(sketch, construction_start + i, 3, point, formula)


def edge(sketch, points, formulas):
    index = sketch.addGeometry(
        Part.LineSegment(*(App.Vector(x, y, 0) for x, y in points)), False)
    for i, (point, formula) in enumerate(zip(points, formulas), 1):
        coordinate_constraints(sketch, index, i, point, formula)


def offset(points, formulas, wall):
    return ([(x, y + wall) for x, y in points],
            [(x, y + " + EnvelopeWall") for x, y in formulas])


def create(phase, design):
    doc = App.newDocument()
    doc.Label = "NOZZLES | " + phase.title
    doc.Company = "NOZZLES"
    doc.Comment = "Concept envelope. See Design Inputs and the NOZZLES research brief."
    branding = doc.addObject("App::FeaturePython", "NOZZLES")
    branding.Label = "NOZZLES | Concept study"
    sheet = doc.addObject("Spreadsheet::Sheet", "DesignInputs")
    sheet.Label = "Design Inputs"
    sheet.set("A1", "NOZZLES | " + phase.title.upper())
    sheet.set("A2", "Concept geometry • millimeters and degrees")
    sheet.set("A10", "Blue inputs are revised by the design loop")
    sheet.set("A11", "DERIVED PROFILE")
    sheet.set("A23", "Envelope only. Wall size is a visual placeholder.")
    sheet.setColumnWidth("A", 327)
    sheet.setColumnWidth("B", 121)
    for cell in ("A1:B1", "A2:B2", "A10:B10", "A11:B11", "A23:B23"):
        sheet.mergeCells(cell)
    sheet.setBackground("A1:B1", (0.11, .23, .31))
    sheet.setForeground("A1:B1", (1., 1., 1.))
    sheet.setStyle("A1:B1", "bold", "add")
    sheet.setBackground("B4:B6", (.70, .86, .94))
    sheet.setForeground("B4:B6", (.08, .20, .28))
    radius = phase.radius_mm
    wall = radius * .055
    stub = radius * 1.20
    for (cell, alias, label, unit), value in zip(INPUTS, (radius, *design, wall, stub, 1.28)):
        sheet.set("A" + cell[1:], label)
        sheet.set(cell, number(value, unit))
        sheet.setAlias(cell, alias)
    for cell, alias, label, formula in CALCULATIONS:
        sheet.set("A" + cell[1:], label)
        sheet.set(cell, formula)
        sheet.setAlias(cell, alias)
    doc.recompute()
    part = doc.addObject("App::Part", "Nozzle")
    part.Label = "Nozzle | " + phase.title
    sketch = doc.addObject("Sketcher::SketchObject", "Meridian")
    part.addObject(sketch)
    sketch.Label = "Meridian | driven spline profile"
    re, length, slope = dimensions(design, radius)
    throat = (0, radius)
    inlet = [(-stub, radius*1.28), (-.68*stub, radius*1.28), (-.27*stub, radius), throat]
    bell = [throat, (.14*length, radius), (.68*length, re-.32*length*slope), (length, re)]
    out_bell, out_bell_f = offset(bell, BELL, wall)
    out_inlet, out_inlet_f = offset(inlet, INLET, wall)
    curve(sketch, inlet, INLET)
    curve(sketch, bell, BELL)
    edge(sketch, (bell[-1], out_bell[-1]), (BELL[-1], out_bell_f[-1]))
    curve(sketch, out_bell[::-1], out_bell_f[::-1])
    curve(sketch, out_inlet[::-1], out_inlet_f[::-1])
    edge(sketch, (out_inlet[0], inlet[0]), (out_inlet_f[0], INLET[0]))
    revolution = doc.addObject("Part::Revolution", "Revolution")
    part.addObject(revolution)
    revolution.Label = "Hollow nozzle | Part Revolution"
    revolution.Source = sketch
    revolution.Axis = App.Vector(1, 0, 0)
    revolution.Angle = 360
    revolution.Solid = True
    section = doc.addObject("Part::Revolution", "Cutaway")
    part.addObject(section)
    section.Label = "Longitudinal cutaway | optional"
    section.Source = sketch
    section.Axis = App.Vector(1, 0, 0)
    section.Angle = 180
    section.Solid = True
    doc.recompute()
    sketch.Visibility = False
    section.Visibility = False
    revolution.Visibility = True
    return doc


def current_design(doc):
    sheet = doc.DesignInputs
    values = (sheet.ExpansionRatio, sheet.LengthFraction, sheet.ExitAngle)
    return tuple(float(value.Value if hasattr(value, "Value") else value) for value in values)


def edit(doc, design):
    for (cell, _, _, unit), value in zip(INPUTS[1:4], design):
        doc.DesignInputs.set(cell, number(value, unit))
    doc.recompute()
    return validate(doc)


def validate(doc):
    sketch = doc.Meridian
    shape = doc.Revolution.Shape
    if not doc.Revolution.isDerivedFrom("Part::Revolution") or doc.Revolution.Source != sketch:
        raise ValueError(f"Missing native Part Revolution or source sketch for {doc.Label}")
    if not sketch.FullyConstrained or shape.isNull() or not shape.isValid() or len(shape.Solids) != 1:
        raise ValueError(f"Invalid or underconstrained FreeCAD model {doc.Label}")
    section = doc.Cutaway.Shape
    if (section.isNull() or not section.isValid() or len(section.Solids) != 1 or
            abs(2*section.Volume / shape.Volume - 1) > 1e-6):
        raise ValueError(f"Invalid longitudinal cutaway for {doc.Label}")
    radius = doc.DesignInputs.ThroatRadius.Value
    design = current_design(doc)
    exit_radius, length, _ = dimensions(design, radius)
    wall = doc.DesignInputs.EnvelopeWall.Value
    stub = doc.DesignInputs.InletLength.Value
    # Mesh-derived bounds in the GUI may vary with tessellation. Ask OCC for the
    # exact bounding box without incorporating the display triangulation.
    bbox = shape.optimalBoundingBox(False, False)
    if any(abs(actual - wanted) > 1e-4 for actual, wanted in
           ((bbox.XLength, length + stub),
            (bbox.YLength, 2 * (exit_radius + wall)),
            (bbox.ZLength, 2 * (exit_radius + wall)))):
        raise ValueError(f"FreeCAD dimensions disagree with the inputs for {doc.Label}")
    return {"exit_diameter_mm": 2*exit_radius, "throat_diameter_mm": 2*radius,
            "bell_length_mm": length, "volume_mm3": shape.Volume,
            "topology": "one valid closed solid; fully constrained native sketch"}


def assert_round_trip(path, selected):
    doc = App.openDocument(str(path))
    try:
        result = validate(doc)
        if any(abs(a-b)>1e-5 for a,b in zip(current_design(doc), selected)):
            raise ValueError("Saved FreeCAD model did not retain the selected parameters")
        return result
    finally:
        App.closeDocument(doc.Name)


def present(doc, fit=True):
    import FreeCADGui as Gui
    doc.Nozzle.ViewObject.Visibility = True
    doc.Revolution.ViewObject.Visibility = True
    doc.Meridian.ViewObject.Visibility = False
    doc.Cutaway.ViewObject.Visibility = False
    for obj in (doc.Revolution, doc.Cutaway):
        provider = obj.ViewObject
        provider.DisplayMode = "Flat Lines"
        provider.ShapeColor = (0.68, 0.76, 0.81)
        provider.LineColor = (0.15, 0.23, 0.28)
        provider.LineWidth = 1.4
        provider.Deviation = 0.08
        provider.AngularDeflection = 10
    Gui.activeDocument().activeView().viewAxonometric()
    if fit:
        Gui.activeDocument().activeView().fitAll()


def check_display(doc):
    from zipfile import ZipFile
    if not all(getattr(doc, name).ViewObject.Visibility for name in ("Nozzle", "Revolution")):
        raise ValueError(f"Hidden nozzle in {doc.Label}")
    if doc.Meridian.ViewObject.Visibility or doc.Cutaway.ViewObject.Visibility:
        raise ValueError(f"Source sketch and cutaway should be hidden by default in {doc.Label}")
    with ZipFile(doc.FileName) as archive:
        if "GuiDocument.xml" not in archive.namelist():
            raise ValueError("The file does not contain native GUI state")
