"""NOZZLES: CAD-derived meridian and declarative block topology. No OpenFOAM calls."""
from collections import Counter
import math
import re


def read_revolved_beziers(path):
    text = path.read_text()
    entities = {int(n): value for n, value in re.findall(r'#(\d+)\s*=\s*(.*?);', text, re.S)}
    curves = []
    for value in entities.values():
        rev = re.match(r"SURFACE_OF_REVOLUTION\('',#(\d+),", value)
        if not rev:
            continue
        curve = entities[int(rev[1])]
        match = re.match(r"B_SPLINE_CURVE_WITH_KNOTS\('',3,\(([^)]+)\)", curve)
        if not match or '(4,4),(0.,1.)' not in curve.replace('\n', '').replace(' ', ''):
            raise ValueError('Expected a cubic Bezier meridian in the supplied STEP')
        poles = []
        for ref in re.findall(r'#(\d+)', match[1]):
            point = re.search(r"CARTESIAN_POINT\('',\((.*?)\)\s*\)", entities[int(ref)], re.S)
            if point is None:
                raise ValueError(f'Unsupported STEP control point #{ref}')
            xyz = [float(v) * .001 for v in point[1].split(',')]
            if abs(xyz[0]) > 1e-10:
                raise ValueError('The supplied meridian is not in its documented YZ plane')
            poles.append((xyz[2], xyz[1]))
        if len(poles)==4 and all(b[0]<a[0] for a,b in zip(poles,poles[1:])):
            poles.reverse()
        if len(poles) != 4 or any(b[0] <= a[0] for a, b in zip(poles, poles[1:])):
            raise ValueError('Non-monotone or unsupported CAD meridian')
        curves.append(poles)
    curves.sort(key=lambda poles: poles[0][0])
    if len(curves) != 2:
        raise ValueError('Expected exactly two revolved Bezier surfaces')
    return curves


def bezier(poles, t):
    weights = ((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3)
    return tuple(sum(w*p[i] for w, p in zip(weights, poles)) for i in range(2))


def cad_radius(curves, z):
    curve = curves[0] if z <= curves[0][-1][0] else curves[1]
    if not curve[0][0]-1e-10 <= z <= curve[-1][0]+1e-10:
        raise ValueError(f'Station outside the CAD meridian: {z}')
    lo, hi = 0., 1.
    for _ in range(70):
        mid = (lo+hi)/2
        if bezier(curve, mid)[0] < z:
            lo = mid
        else:
            hi = mid
    return bezier(curve, (lo+hi)/2)[1]


def nasa_radius(z):
    x = z / .0254
    area_in2 = (1.75-.75*math.cos((.2*x-1)*math.pi) if x <= 5
                else 1.25-.25*math.cos((.2*x-1)*math.pi))
    return math.sqrt(area_in2 * .0254**2 / math.pi)


def full_scale(angle_degrees):
    """Exact projected disk-area factor for the straight-sided wedge cross section."""
    return 2*math.pi/math.sin(math.radians(angle_degrees))


def grading_coordinates(n, ratio):
    if n <= 0 or ratio <= 0:
        raise ValueError('Invalid cell count or grading')
    if n == 1 or abs(ratio-1) < 1e-12:
        return [i/n for i in range(n+1)]
    q = ratio**(1/(n-1))
    widths = [q**i for i in range(n)]
    total = sum(widths)
    result = [0.]
    for width in widths:
        result.append(result[-1]+width/total)
    result[-1] = 1.
    return result


class Mesh:
    def __init__(self, angle):
        self.angle = angle
        self.vertices, self.blocks, self.edges = [], [], {}
        self.lookup = {}
        self.patches = {k: [] for k in ('inlet', 'nozzleWall', 'farfield', 'downstream', 'wedgeMinus', 'wedgePlus')}

    def vertex(self, z, r, side):
        a = math.radians(self.angle/2)
        xyz = (r*math.cos(a), side*r*math.sin(a), z)
        key = tuple(round(v, 14) for v in xyz)
        if key not in self.lookup:
            self.lookup[key] = len(self.vertices)
            self.vertices.append(xyz)
        return self.lookup[key]

    def block(self, z0, z1, low0, low1, high0, high1, nx, nr, zone,
              inner=None, outer=None, front=None, back=None, grading=1., curve_low=None, curve_high=None):
        if not (z1 > z0 and 0 <= low0 < high0 and 0 <= low1 < high1):
            raise ValueError('Inverted meridian block')
        v = [self.vertex(z0, low0, -1), self.vertex(z1, low1, -1),
             self.vertex(z1, high1, -1), self.vertex(z0, high0, -1),
             self.vertex(z0, low0, 1), self.vertex(z1, low1, 1),
             self.vertex(z1, high1, 1), self.vertex(z0, high0, 1)]
        faces = dict(front=[v[i] for i in (0,4,7,3)], back=[v[i] for i in (1,2,6,5)],
                     inner=[v[i] for i in (0,1,5,4)], outer=[v[i] for i in (3,7,6,2)],
                     wedgeMinus=[v[i] for i in (0,3,2,1)], wedgePlus=[v[i] for i in (4,5,6,7)])
        for label, patch in (('front', front), ('back', back), ('inner', inner), ('outer', outer),
                             ('wedgeMinus', 'wedgeMinus'), ('wedgePlus', 'wedgePlus')):
            if patch:
                self.patches[patch].append(faces[label])
        for radius, pairs in ((curve_low, ((0,1,-1),(4,5,1))), (curve_high, ((3,2,-1),(7,6,1)))):
            if radius is None:
                continue
            for first, last, side in pairs:
                key = tuple(sorted((v[first], v[last])))
                samples = []
                for i in range(1,65):
                    z = z0+(z1-z0)*i/65
                    r = radius(z)
                    if r < 0:
                        raise ValueError('Negative sampled radius')
                    a = math.radians(self.angle/2)
                    samples.append((r*math.cos(a), side*r*math.sin(a), z))
                self.edges[key] = (v[first], v[last], samples)
        self.blocks.append(dict(vertices=v, nx=nx, nr=nr, grading=grading, zone=zone,
                                z0=z0, z1=z1, low0=low0, low1=low1, high0=high0, high1=high1,
                                faces=faces))

    def static_check(self):
        counts = Counter()
        for block in self.blocks:
            for face in block['faces'].values():
                if len(set(face)) >= 3:
                    counts[tuple(sorted(set(face)))] += 1
        boundary = [tuple(sorted(set(face))) for faces in self.patches.values() for face in faces if len(set(face)) >= 3]
        if len(boundary) != len(set(boundary)):
            raise ValueError('A boundary face was assigned twice')
        if {key for key,n in counts.items() if n == 1} != set(boundary):
            raise ValueError('Unassigned or non-boundary patch face')
        if any(n > 2 for n in counts.values()):
            raise ValueError('Non-manifold macro-block connectivity')
        # Shared cross-section faces must carry matching radial counts and grading.
        interfaces = {}
        for b in self.blocks:
            for end in ('front', 'back'):
                key = tuple(sorted(set(b['faces'][end])))
                spec = (b['nr'], b['grading'])
                if key in interfaces and interfaces[key] != spec:
                    raise ValueError('Non-conformal radial interface')
                interfaces[key] = spec
        cells = sum(b['nx']*b['nr'] for b in self.blocks)
        return dict(expected_cells=cells, macro_blocks=len(self.blocks),
                    macro_connectivity='closed and conformal', circumferential_cells=1,
                    wedge_angle_degrees=self.angle, full_nozzle_projection_scale=full_scale(self.angle),
                    runtime_mesh_check='NOT RUN: blockMesh and checkMesh are operator-only')

    def dictionary(self):
        lines = ['// NOZZLES | CAD-derived axisymmetric block mesh | OpenCFD v2412',
                 'FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }',
                 'mergeType points;', 'scale 1;', 'vertices', '(']
        vec = lambda p: '('+' '.join(f'{v:.14g}' for v in p)+')'
        lines += ['    '+vec(p) for p in self.vertices]
        lines += [');', 'blocks', '(']
        for b in self.blocks:
            ids = ' '.join(map(str,b['vertices']))
            lines.append(f"    hex ({ids}) {b['zone']} ({b['nx']} {b['nr']} 1) simpleGrading (1 {b['grading']:.12g} 1)")
        lines += [');', 'edges', '(']
        for first,last,samples in self.edges.values():
            lines += [f'    polyLine {first} {last}', '    (']
            lines += ['        '+vec(p) for p in samples]
            lines.append('    )')
        lines += [');', 'boundary', '(']
        for patch, faces in self.patches.items():
            if not faces:
                continue
            kind = 'wedge' if patch.startswith('wedge') else 'wall' if patch=='nozzleWall' else 'patch'
            lines += [f'    {patch}', '    {', f'        type {kind};', '        faces', '        (']
            lines += ['            ('+' '.join(map(str,face))+')' for face in faces]
            lines += ['        );', '    }']
        lines += [');', 'mergePatchPairs ();', '']
        return '\n'.join(lines)


def bell_mesh(curves, wall, level, angle=5.):
    scale = {'coarse':1., 'medium':1.5, 'fine':2.25}[level]
    mesh = Mesh(angle)
    inlet, lip = curves[0][0][0], curves[1][-1][0]
    radius = lambda z: cad_radius(curves,z)
    stations = [inlet,-.10,-.05,-.02,0.,.02,.06,.12,.22,.36,.52,lip]
    axial = [8,12,8,8,8,12,12,16,16,16,20]
    nr, no, rim = [int(n*scale) for n in (32,16,4)]
    for i,(z0,z1,n) in enumerate(zip(stations,stations[1:],axial)):
        mesh.block(z0,z1,0,0,radius(z0),radius(z1),int(n*scale),nr,'nozzlePassage',
                   front='inlet' if i==0 else None,outer='nozzleWall',grading=.125,curve_high=radius)
        mesh.block(z0,z1,radius(z0)+wall,radius(z1)+wall,5,5,int(n*scale),no,'plumeAndAmbient',
                   front='farfield' if i==0 else None,inner='nozzleWall',outer='farfield',grading=8.,
                   curve_low=lambda z:radius(z)+wall)
    zs = [lip+d for d in (0,.05,.20,.50,1.,2.,4.,8.,12.)]
    a = [radius(lip),.46,.49,.54,.64,.80,1.10,1.40,1.60]
    b = [radius(lip)+wall,.50,.56,.67,.86,1.10,1.50,2.00,2.40]
    ns = [8,12,12,12,16,16,20,20]
    for i,(z0,z1,n) in enumerate(zip(zs,zs[1:],ns)):
        rings0, rings1 = (0,a[i],b[i],5), (0,a[i+1],b[i+1],5)
        for j,(count,grade) in enumerate(((nr,.125),(rim,1.),(no,8.))):
            mesh.block(z0,z1,rings0[j],rings1[j],rings0[j+1],rings1[j+1],int(n*scale),count,'plumeAndAmbient',
                       front='nozzleWall' if i==0 and j==1 else None,
                       back='downstream' if i==len(ns)-1 else None,
                       outer='farfield' if j==2 else None,grading=grade)
    return mesh


def nasa_mesh(level, angle=5.):
    scale = {'coarse':1.,'medium':1.5,'fine':2.25}[level]
    mesh = Mesh(angle)
    for i in range(10):
        z0,z1 = i*.0254,(i+1)*.0254
        mesh.block(z0,z1,0,0,nasa_radius(z0),nasa_radius(z1),int(12*scale),int(24*scale),
                   'nozzlePassage',front='inlet' if i==0 else None,
                   back='downstream' if i==9 else None,outer='nozzleWall',curve_high=nasa_radius)
    return mesh
