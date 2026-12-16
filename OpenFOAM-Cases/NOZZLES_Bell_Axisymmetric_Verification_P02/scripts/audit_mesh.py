"""NOZZLES: audit an operator-generated ASCII polyMesh without executing OpenFOAM."""
import argparse
import json
import math
from pathlib import Path
import re

from geometry import full_scale


def data_list(path):
    text=path.read_text()
    if re.search(r'\bformat\s+binary\s*;',text):
        raise ValueError('The mesh audit expects ASCII mesh files; retain the supplied writeFormat ascii')
    text=re.sub(r'/\*.*?\*/','',text,flags=re.S)
    text=re.sub(r'//[^\n]*','',text)
    text=re.sub(r'FoamFile\s*\{.*?\}','',text,count=1,flags=re.S)
    match=re.search(r'\b(\d+)\s*\(',text)
    if not match:
        raise ValueError(f'Missing OpenFOAM list in {path}')
    start=match.end(); depth=1
    for end in range(start,len(text)):
        depth += (text[end]=='(')-(text[end]==')')
        if depth==0:
            return int(match[1]),text[start:end]
    raise ValueError(f'Unclosed OpenFOAM list in {path}')


def points(path):
    n,body=data_list(path)
    result=[tuple(map(float,p.split())) for p in re.findall(r'\(([^()]*)\)',body)]
    if len(result)!=n or any(len(p)!=3 for p in result):
        raise ValueError('Invalid mesh point list')
    return result


def faces(path):
    n,body=data_list(path)
    result=[]
    for count,labels in re.findall(r'(\d+)\s*\(([^()]*)\)',body):
        face=list(map(int,labels.split()))
        if len(face)!=int(count):
            raise ValueError('Invalid face size')
        result.append(face)
    if len(result)!=n:
        raise ValueError('Invalid mesh face count')
    return result


def labels(path):
    n,body=data_list(path)
    values=[int(v) for v in body.split()]
    if len(values)!=n:
        raise ValueError('Invalid mesh label count')
    return values


def dictionaries(path):
    n,body=data_list(path)
    items={}; position=0
    while True:
        match=re.search(r'([A-Za-z_][\w-]*)\s*\{',body[position:])
        if not match:
            break
        start=position+match.end(); depth=1
        for end in range(start,len(body)):
            depth+=(body[end]=='{')-(body[end]=='}')
            if depth==0:
                items[match[1]]=body[start:end]; position=end+1; break
        else:
            raise ValueError('Unclosed mesh dictionary')
    if len(items)!=n:
        raise ValueError(f'Unexpected dictionary count in {path}')
    return items


def face_area(face,xyz):
    result=[0.,0.,0.]
    for first,second in zip(face,face[1:]+face[:1]):
        a,b=xyz[first],xyz[second]
        result[0]+=(a[1]*b[2]-a[2]*b[1])/2
        result[1]+=(a[2]*b[0]-a[0]*b[2])/2
        result[2]+=(a[0]*b[1]-a[1]*b[0])/2
    return result


def audit(case):
    meta=json.loads((case/'case_metadata.json').read_text())
    mesh=case/'constant/polyMesh'
    xyz,fs=points(mesh/'points'),faces(mesh/'faces')
    owner=labels(mesh/'owner'); neighbour=labels(mesh/'neighbour')
    ncell=max(owner+neighbour)+1
    if ncell!=meta['expected_cells']:
        raise ValueError(f"Expected {meta['expected_cells']} cells; got {ncell}")
    patches=dictionaries(mesh/'boundary')
    for name in ('wedgeMinus','wedgePlus'):
        patch=patches[name]
        if not re.search(r'\btype\s+wedge;',patch):
            raise ValueError(f'{name} is not a wedge patch')
        count=int(re.search(r'\bnFaces\s+(\d+)',patch)[1])
        if count!=ncell:
            raise ValueError(f'{name}: expected one face per cell ({ncell}), got {count}')
    if 'defaultFaces' in patches and int(re.search(r'\bnFaces\s+(\d+)',patches['defaultFaces'])[1]):
        raise ValueError('Unassigned nonzero-area defaultFaces: inspect the mesh topology')
    tangent=math.tan(math.radians(meta['angle_degrees']/2))
    error=max(abs(abs(y)-x*tangent) for x,y,z in xyz)
    if error>2e-8:
        raise ValueError(f'Points do not lie on the two wedge planes: {error}')
    zone=dictionaries(mesh/'faceZones')['nozzleExit']
    def zone_list(key):
        m=re.search(r'\b'+key+r'\s+(?:List<\w+>\s+)?(\d+)\s*(?:\((.*?)\)|\{(.*?)\})',zone,re.S)
        if not m:
            raise ValueError(f'Missing {key} on nozzleExit')
        result=m[2].split() if m[2] is not None else m[3].split()*int(m[1])
        if len(result)!=int(m[1]):
            raise ValueError('Invalid face-zone list')
        return result
    ids=list(map(int,zone_list('faceLabels')))
    flip=[value in ('1','true') for value in zone_list('flipMap')]
    expected=int((32 if meta['family']=='bell' else 24)*{'coarse':1,'medium':1.5,'fine':2.25}[meta['level']])
    if len(ids)!=expected or len(flip)!=len(ids):
        raise ValueError(f'Exit zone contains {len(ids)} faces; expected {expected}')
    projected=0.
    for index,reverse in zip(ids,flip):
        area=face_area(fs[index],xyz)
        oriented=area[2]*(-1 if reverse else 1)
        if oriented<=0 or any(abs(xyz[v][2]-meta['lip_z_m'])>2e-8 for v in fs[index]):
            raise ValueError('Exit zone must lie at the lip and point in +Z')
        projected+=oriented
    physical=projected*full_scale(meta['angle_degrees'])
    relative=physical/meta['nominal_exit_area_m2']-1
    if abs(relative)>2e-6:
        raise ValueError(f'Exit zone does not recover the CAD full disk area: relative error {relative}')
    return dict(actual_cells=ncell,expected_cells=meta['expected_cells'],exit_faces=len(ids),
                exit_full_area_m2=physical,exit_area_relative_error=relative,
                wedge_plane_max_error_m=error,exit_orientation='+Z',status='MESH_AUDIT_PASSED',
                limitation='This audit and checkMesh are not flow validation.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path)
    args=parser.parse_args()
    result=audit(args.case.resolve())
    (args.case/'MESH_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
