// All mesh distances are in m. inletZ and lipZ come from CAD; outletZ is the lip plus the downstream buffer.
// Box coordinates specify corner and side lengths, so z length = outletZ - inletZ. eps is a bounding-box classification tolerance in m.
// MeshSizeMin/Max bound the target cell size. Size fields prescribe the finer passage, throat or plume regions; VIn/VOut are sizes in m and Thickness is a transition distance in m.
// Physical IDs group CFD regions and faces. Algorithm numbers select Gmsh methods; ElementOrder is the interpolation order and MshFileVersion selects the mesh format.
inletZ = -0.1457610319;
lipZ = 0.72339111680878;
outletZ = lipZ + 12;

// NOZZLES | Inlet-flush domain. CAD STEP inputs in mm and mesh in m.
SetFactory("OpenCASCADE");
Geometry.OCCImportLabels = 0;
Geometry.OCCTargetUnit = "M";
Geometry.OCCBoundsUseStl = 1;
bore() = ShapeFromFile("source/nozzleGas_mm.step");
envelope() = ShapeFromFile("source/nozzleOuterEnvelope_mm.step");
box = newv;
Box(box) = {-5, -5, inletZ, 10, 10, outletZ-inletZ};
ambient() = BooleanDifference{ Volume{box}; Delete; }{ Volume{envelope()}; Delete; };
fluid() = BooleanFragments{ Volume{bore()}; Delete; }{ Volume{ambient()}; Delete; };
eps = 0.00001;
passage() = {};
outside() = {};
For i In {0:#fluid()-1}
    bb() = BoundingBox Volume{fluid(i)};
    If (Abs(bb(5)-lipZ) < eps)
        passage() += {fluid(i)};
    ElseIf (Abs(bb(5)-outletZ) < eps)
        outside() += {fluid(i)};
    EndIf
EndFor

allFaces() = CombinedBoundary{ Volume{fluid()}; };
wall() = {};
inlet() = {};
far() = {};
outlet() = {};
For i In {0:#allFaces()-1}
    tag = Abs(allFaces(i));
    bb() = BoundingBox Surface{tag};
    If (Abs(bb(2)-outletZ) < eps && Abs(bb(5)-outletZ) < eps)
        outlet() += {tag};
    ElseIf (Abs(bb(2)-inletZ) < eps && Abs(bb(5)-inletZ) < eps)
        If (bb(0) > -1 && bb(3) < 1 && bb(1) > -1 && bb(4) < 1)
            inlet() += {tag};
        Else
            far() += {tag};
        EndIf
    ElseIf ((Abs(bb(0)+5) < eps && Abs(bb(3)+5) < eps)
         || (Abs(bb(0)-5) < eps && Abs(bb(3)-5) < eps)
         || (Abs(bb(1)+5) < eps && Abs(bb(4)+5) < eps)
         || (Abs(bb(1)-5) < eps && Abs(bb(4)-5) < eps))
        far() += {tag};
    Else
        wall() += {tag};
    EndIf
EndFor
If (#fluid() != 2 || #passage() != 1 || #outside() != 1 || #inlet() != 1 || #outlet() != 1 || #far() != 5 || #wall() < 5)
    Printf("Counts fluid %g, passage %g, outside %g, inlet %g, outlet %g, far %g, wall %g", #fluid(), #passage(), #outside(), #inlet(), #outlet(), #far(), #wall());
    Error("Unexpected geometry for the inlet-flush domain.");
    Abort;
EndIf
Physical Volume("nozzlePassage", 20) = {passage()};
Physical Volume("plumeAndAmbient", 21) = {outside()};
Physical Surface("inlet", 1) = {inlet()};
Physical Surface("nozzleWallRaw", 2) = {wall()};
Physical Surface("farfield", 3) = {far()};
Physical Surface("downstream", 4) = {outlet()};

Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeMin = 0.012;
Mesh.MeshSizeMax = 0.85;
Mesh.Algorithm = 6;
Mesh.Algorithm3D = 1;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
Mesh.Optimize = 1;
Field[1] = Box;
Field[1].XMin = -0.60;
Field[1].XMax = 0.60;
Field[1].YMin = -0.90;
Field[1].YMax = 0.90;
Field[1].ZMin = inletZ-0.005;
Field[1].ZMax = lipZ;
Field[1].VIn = 0.022;
Field[1].VOut = 0.85;
Field[1].Thickness = 0.40;
Field[2] = Box;
Field[2].XMin = -0.24;
Field[2].XMax = 0.24;
Field[2].YMin = -0.24;
Field[2].YMax = 0.24;
Field[2].ZMin = -0.10;
Field[2].ZMax = 0.10;
Field[2].VIn = 0.013;
Field[2].VOut = 0.85;
Field[2].Thickness = 0.08;
Field[3] = Cylinder;
Field[3].XCenter = 0;
Field[3].YCenter = 0;
Field[3].ZCenter = lipZ+2;
Field[3].ZAxis = 4;
Field[3].Radius = 1.30;
Field[3].VIn = 0.09;
Field[3].VOut = 0.85;
Field[4] = Cylinder;
Field[4].XCenter = 0;
Field[4].YCenter = 0;
Field[4].ZCenter = lipZ+5;
Field[4].ZAxis = 10;
Field[4].Radius = 2.45;
Field[4].VIn = 0.29;
Field[4].VOut = 0.85;
Field[5] = Min;
Field[5].FieldsList = {1, 2, 3, 4};
Background Field = 5;
