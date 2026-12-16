"""NOZZLES: static geometry/reporting tests only. No OpenFOAM commands."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from geometry import read_revolved_beziers,cad_radius,bell_mesh,nasa_mesh,full_scale
from audit_mesh import data_list,dictionaries,face_area,audit
from compare import grid_metrics


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves=read_revolved_beziers(ROOT/'geometry/source/nozzleGas_mm.step')
        cls.provenance=json.loads((ROOT/'geometry/provenance.json').read_text())
        cls.wall=cls.provenance['envelope_wall_m']

    def test_cad_dimensions_match_original_case(self):
        basis=json.loads((ROOT/'geometry/source/geometry-basis.json').read_text())
        self.assertAlmostEqual(math.pi*cad_radius(self.curves,0)**2,basis['throat_area_m2'],places=10)
        self.assertAlmostEqual(math.pi*cad_radius(self.curves,basis['lip_z_m'])**2,basis['exit_area_m2'],places=10)
        self.assertAlmostEqual(self.curves[0][0][0],basis['inlet_z_m'],places=12)

    def test_original_outer_envelope_is_preserved(self):
        outer=read_revolved_beziers(ROOT/'geometry/source/nozzleOuterEnvelope_mm.step')
        for z in (-.145, -.05,0.,.10,.40,.70):
            self.assertAlmostEqual(cad_radius(outer,z)-cad_radius(self.curves,z),self.wall,places=10)

    def test_source_copies_match_recorded_hashes(self):
        for name,digest in self.provenance['source_hashes'].items():
            self.assertEqual(hashlib.sha256((ROOT/'geometry/source'/name).read_bytes()).hexdigest(),digest)

    def test_cell_counts_and_macro_topology(self):
        for level,expected in [('coarse',12560),('medium',28260),('fine',63585)]:
            mesh=bell_mesh(self.curves,self.wall,level)
            self.assertEqual(mesh.static_check()['expected_cells'],expected)
        for level,expected in [('coarse',2880),('medium',6480),('fine',14580)]:
            self.assertEqual(nasa_mesh(level).static_check()['expected_cells'],expected)

    def test_all_macro_block_center_jacobians_are_positive(self):
        for mesh in (bell_mesh(self.curves,self.wall,'coarse'),nasa_mesh('coarse')):
            for block in mesh.blocks:
                v=[mesh.vertices[i] for i in block['vertices']]
                signs=((-1,1,1,-1,-1,1,1,-1),(-1,-1,1,1,-1,-1,1,1),(-1,-1,-1,-1,1,1,1,1))
                d=[[sum(s*p[k] for s,p in zip(sign,v))/4 for k in range(3)] for sign in signs]
                cross=(d[1][1]*d[2][2]-d[1][2]*d[2][1],d[1][2]*d[2][0]-d[1][0]*d[2][2],d[1][0]*d[2][1]-d[1][1]*d[2][0])
                self.assertGreater(sum(a*b for a,b in zip(d[0],cross)),0)

    def test_sector_projection_recovers_full_disk(self):
        for angle in (2.5,5.):
            for r in (.12,.45):
                sector=.5*r*r*math.sin(math.radians(angle))
                self.assertAlmostEqual(sector*full_scale(angle),math.pi*r*r,places=12)

    def test_wedge_planes_are_symmetric(self):
        mesh=bell_mesh(self.curves,self.wall,'coarse',2.5)
        tangent=math.tan(math.radians(1.25))
        self.assertLess(max(abs(abs(y)-x*tangent) for x,y,z in mesh.vertices),1e-12)

    def test_generated_files_have_balanced_delimiters(self):
        pairs={')':'(',']':'[','}':'{'}
        files=list((ROOT/'cases').glob('*/0/*'))+list((ROOT/'cases').glob('*/system/*'))+list((ROOT/'cases').glob('*/constant/*'))
        for path in files:
            if not path.is_file(): continue
            text=re.sub(r'//[^\n]*','',path.read_text()); text=re.sub(r'"[^"\n]*"','',text)
            stack=[]
            for char in text:
                if char in '([{': stack.append(char)
                elif char in ')]}':
                    self.assertTrue(stack,str(path)); self.assertEqual(stack.pop(),pairs[char],str(path))
            self.assertEqual(stack,[],str(path))

    def test_all_field_wedge_constraints_and_material_gamma(self):
        for case in (ROOT/'cases').iterdir():
            meta=json.loads((case/'case_metadata.json').read_text())
            R=8314.46261815324/meta['molWeight']
            self.assertAlmostEqual(meta['Cp']/(meta['Cp']-R),meta['gamma'],places=9)
            for field in ('p','T','U'):
                text=(case/'0'/field).read_text()
                for patch in ('wedgeMinus','wedgePlus'):
                    self.assertRegex(text,patch+r'\s*\{\s*type\s+wedge;')

    def test_variants_isolate_the_intended_control(self):
        base=json.loads((ROOT/'cases/bell-medium/case_metadata.json').read_text())
        for name,key,value in [('bell-medium-angle2p5','angle_degrees',2.5),('bell-medium-co015','maxCo',.15),('bell-medium-second','order','second')]:
            meta=json.loads((ROOT/'cases'/name/'case_metadata.json').read_text())
            self.assertEqual(meta[key],value)
            self.assertEqual(meta['expected_cells'],base['expected_cells'])
            for shared in ('p0_Pa','T0_K','ambient_Pa','throat_radius_m','exit_radius_m','gamma'):
                self.assertEqual(meta[shared],base[shared])

    def test_nasa_startup_has_a_pressure_driver_and_characteristic_outlet(self):
        case=ROOT/'cases/nasa-medium'
        meta=json.loads((case/'case_metadata.json').read_text())
        text=(case/'system/setFieldsDict').read_text()
        self.assertNotIn('zoneToCell',text)
        initial=float(re.search(r'volScalarFieldValue p\s+([\d.eE+-]+)',text)[1])
        self.assertAlmostEqual(initial/meta['p0_Pa'],.16,places=12)
        pressure=(case/'0/p').read_text()
        self.assertRegex(pressure,r'downstream\s*\{\s*type waveTransmissive;')

    def test_ascii_parser_handles_uniform_flip_map(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'faceZones'
            path.write_text('FoamFile { format ascii; }\n1\n( nozzleExit { type faceZone; faceLabels List<label> 2(3 4); flipMap List<bool> 2{0}; } )')
            self.assertIn('2{0}',dictionaries(path)['nozzleExit'])

    def test_exit_polygon_orientation(self):
        area=face_area([0,1,2],[(0,0,1),(1,0,1),(0,1,1)])
        self.assertEqual(area,[0.,0.,.5])

    def test_gci_detects_known_first_order_limit(self):
        entries=[dict(expected_cells=n,tail_mean_thrust_N=10+error) for n,error in [(100,1),(225,1/1.5),(506.25,1/2.25)]]
        result=grid_metrics(*entries,'tail_mean_thrust_N')
        self.assertAlmostEqual(result['observed_order'],1,places=10)
        self.assertAlmostEqual(result['extrapolated_value'],10,places=10)

    def test_gci_rejects_oscillatory_sequence(self):
        entries=[dict(expected_cells=n,tail_mean_thrust_N=v) for n,v in [(100,11),(225,9),(506.25,10)]]
        self.assertIsNone(grid_metrics(*entries,'tail_mean_thrust_N')['GCI_fine_pct'])

    def test_uniform_flux_thrust_integration(self):
        import numpy as np
        from report import section_values
        angle=5.; r=.45; a=math.radians(angle/2)
        xyz=np.array([[0,0,0],[r*math.cos(a),-r*math.sin(a),0],[r*math.cos(a),r*math.sin(a),0]])
        answer=section_values(xyz,[[0,1,2]],[2.],[200000.],[[0,0,3000.]],[1800.],100000.,full_scale(angle),1.2,24.)
        area=math.pi*r*r
        self.assertAlmostEqual(answer['full_area_m2'],area,places=12)
        self.assertAlmostEqual(answer['gross_thrust_N'],(2*3000**2+100000)*area,places=6)
        self.assertEqual(answer['backflow_area_pct'],0.)

    def synthetic_mesh(self,root,reverse=False):
        """An independently assembled straight pipe, not generated by blockMesh."""
        count=32; radius=.45; half=math.radians(2.5)
        xyz=[]; lookup={}
        def point(z,r,side):
            key=(r*math.cos(half),side*r*math.sin(half),z)
            if key not in lookup:
                lookup[key]=len(xyz); xyz.append(key)
            return lookup[key]
        records={}; boundary={k:[] for k in ('inlet','nozzleWall','downstream','wedgeMinus','wedgePlus')}
        for cell in range(count):
            low,high=radius*cell/count,radius*(cell+1)/count
            v=[point(0,low,-1),point(1,low,-1),point(1,high,-1),point(0,high,-1),point(0,low,1),point(1,low,1),point(1,high,1),point(0,high,1)]
            for name,indices in [('inlet',(0,4,7,3)),('downstream',(1,2,6,5)),('inner',(0,1,5,4)),('nozzleWall',(3,7,6,2)),('wedgeMinus',(0,3,2,1)),('wedgePlus',(4,5,6,7))]:
                face=[]
                for i in indices:
                    if v[i] not in face: face.append(v[i])
                if len(face)<3: continue
                key=tuple(sorted(face))
                if key in records: records[key]['neighbour']=cell
                else: records[key]=dict(face=face,owner=cell,patch=name)
        internal=[r for r in records.values() if 'neighbour' in r]
        grouped={name:[r for r in records.values() if 'neighbour' not in r and r['patch']==name] for name in boundary}
        ordered=internal+[r for group in grouped.values() for r in group]
        mesh=root/'constant/polyMesh'; mesh.mkdir(parents=True)
        def write(name,items):
            (mesh/name).write_text('FoamFile { format ascii; }\n'+str(len(items))+'\n(\n'+'\n'.join(items)+'\n)\n')
        write('points',['('+' '.join(map(str,p))+')' for p in xyz])
        write('faces',[str(len(r['face']))+'('+' '.join(map(str,r['face']))+')' for r in ordered])
        write('owner',[str(r['owner']) for r in ordered]); write('neighbour',[str(r['neighbour']) for r in internal])
        start=len(internal); patches=[]
        for name,group in grouped.items():
            patches.append(f'{name} {{ type {"wedge" if name.startswith("wedge") else "patch"}; nFaces {len(group)}; startFace {start}; }}')
            start+=len(group)
        write('boundary',patches)
        ids=[str(i) for i,r in enumerate(ordered) if r in grouped['downstream']]
        write('faceZones',[f'nozzleExit {{ type faceZone; faceLabels List<label> {len(ids)} ('+' '.join(ids)+f'); flipMap List<bool> {len(ids)}'+'{'+('1' if reverse else '0')+'}; }'])
        (root/'case_metadata.json').write_text(json.dumps(dict(expected_cells=count,angle_degrees=5.,family='bell',level='coarse',lip_z_m=1.,nominal_exit_area_m2=math.pi*radius**2)))

    def test_runtime_audit_on_independent_synthetic_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); self.synthetic_mesh(root)
            result=audit(root)
            self.assertEqual(result['actual_cells'],32)
            self.assertAlmostEqual(result['exit_area_relative_error'],0,places=12)

    def test_runtime_audit_rejects_reversed_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); self.synthetic_mesh(root,reverse=True)
            with self.assertRaisesRegex(ValueError,'point in .Z'):
                audit(root)


if __name__=='__main__':
    unittest.main()
