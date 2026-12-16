"""NOZZLES: generate dictionaries, not meshes or solver results. Python standard library only."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

from geometry import bell_mesh, nasa_mesh, read_revolved_beziers, cad_radius, full_scale

ROOT = Path(__file__).resolve().parents[1]


def header(name, kind='dictionary'):
    return f'// NOZZLES | Axisymmetric verification P02 | OpenCFD v2412\nFoamFile {{ version 2.0; format ascii; class {kind}; object {name}; }}\n\n'


def monitor(name, region, operation, fields, kind='patch'):
    return f'''    {name}
    {{
        type surfaceFieldValue;
        libs ("libfieldFunctionObjects.so");
        regionType {kind};
        name {region};
        operation {operation};
        fields ({fields});
        writeFields false;
        executeControl writeTime;
        writeControl writeTime;
    }}
'''


def generate_case(name, family, level, curves, wall, angle=5., max_co=.3, order='first'):
    folder = ROOT/'cases'/name
    if (folder/'constant/polyMesh').exists() or list(folder.glob('log.*')):
        raise ValueError(f'Refusing to regenerate a case with mesh/logs: {folder}')
    for d in ('0','constant','system'):
        (folder/d).mkdir(parents=True,exist_ok=True)
    mesh = bell_mesh(curves,wall,level,angle) if family=='bell' else nasa_mesh(level,angle)
    check = mesh.static_check()
    if family=='bell':
        p0,t0,pa,ta,gamma,mw,cp,mu,pr = (26693828.,3889.78133466,101325.,288.15,
                                         1.20059630601,24.6680332421,2017.31506438,.000114348746684,.661242571053)
        inlet,throat,lip = curves[0][0][0],0.,curves[1][-1][0]
        rt, re = cad_radius(curves,throat),cad_radius(curves,lip)
        end,interval = .02,.001
        cut = lip-.002
    else:
        p0,t0,pa,ta,gamma = 6894.757293168,100*5/9,6894.757293168*.16,100*5/9,1.4
        mw = 8314.46261815324/287.05
        cp,mu,pr = gamma*287.05/(gamma-1),0.,.7
        inlet,throat,lip = 0.,.127,.254
        rt,re = math.sqrt(.0254**2/math.pi),math.sqrt(1.5*.0254**2/math.pi)
        end,interval = .01,.0005
        cut = lip-1e-6
    meta = dict(name=name,family=family,level=level,order=order,angle_degrees=angle,maxCo=max_co,
                inlet_z_m=inlet,throat_z_m=throat,lip_z_m=lip,thrust_cut_z_m=cut,
                throat_radius_m=rt,exit_radius_m=re,nominal_throat_area_m2=math.pi*rt*rt,
                nominal_exit_area_m2=math.pi*re*re,exit_to_throat=(re/rt)**2,
                p0_Pa=p0,T0_K=t0,ambient_Pa=pa,ambient_K=ta,gamma=gamma,molWeight=mw,Cp=cp,
                mu=mu,Pr=pr,endTime_s=end,writeInterval_s=interval,**check)
    (folder/'case_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (folder/'.nozzles-axisymmetric-case').write_text(name+'\n')
    (folder/f'NOZZLES_{name}.foam').touch()
    (folder/'system/blockMeshDict').write_text(mesh.dictionary())
    # Topological exit flux is selected at an existing block interface and oriented out of the nozzle cell set.
    tol=1e-8
    topo=header('topoSetDict')+f'''actions
(
    {{ name nozzleCells; type cellSet; action new; source zoneToCell; zone nozzlePassage; }}
    {{
        name exitFaces; type faceSet; action new; source boxToFace;
        box ({-re:.14g} {-re:.14g} {lip-tol:.14g}) ({re:.14g} {re:.14g} {lip+tol:.14g});
    }}
    {{
        name nozzleExit; type faceZoneSet; action new; source setsToFaceZone;
        faceSet exitFaces;
        cellSet nozzleCells;
        flip false;
    }}
);
'''
    (folder/'system/topoSetDict').write_text(topo)
    setting=header('operatingPoint')+''.join(f'{key:<16} {value:.14g};\n' for key,value in
          [('pTotal',p0),('tTotal',t0),('pAmbient',pa),('tAmbient',ta),('gammaModel',gamma)])
    (folder/'system/operatingPoint').write_text(setting)
    functions = monitor('inletMassFlux','inlet','sum','phi')+monitor('exitMassFlux','nozzleExit','sum','phi','faceZone')
    functions += monitor('downstreamMassFlux','downstream','sum','phi')
    if family=='bell':
        functions+=monitor('farfieldMassFlux','farfield','sum','phi')
    functions += '''    nozzleStoredMass
    {
        type volFieldValue;
        libs ("libfieldFunctionObjects.so");
        regionType cellZone;
        name nozzlePassage;
        operation volIntegrate;
        fields (rho);
        writeFields false;
        executeControl writeTime;
        writeControl writeTime;
    }
    fieldHealth
    {
        type fieldMinMax;
        libs ("libfieldFunctionObjects.so");
        fields (p T rho U);
        mode magnitude;
        location true;
        executeControl writeTime;
        writeControl writeTime;
    }
'''
    control=header('controlDict')+f'''application rhoCentralFoam;
startFrom latestTime;
startTime 0;
stopAt endTime;
endTime {end};
deltaT 1e-8;
adjustTimeStep yes;
maxCo {max_co};
maxDeltaT 2e-6;
writeControl adjustableRunTime;
writeInterval {interval};
purgeWrite 0;
writeFormat ascii;
writePrecision 10;
writeCompression off;
timeFormat general;
timePrecision 10;
runTimeModifiable false;
functions
{{
{functions}}}
'''
    (folder/'system/controlDict').write_text(control)
    reconstruction='upwind' if order=='first' else 'vanLeer'
    schemes=header('fvSchemes')+f'''fluxScheme Kurganov;
ddtSchemes {{ default Euler; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{ default none; div(tauMC) Gauss linear; }}
laplacianSchemes {{ default Gauss linear limited 0.5; }}
interpolationSchemes
{{
    default linear;
    reconstruct(rho) {reconstruction};
    reconstruct(U) {reconstruction};
    reconstruct(T) {reconstruction};
}}
snGradSchemes {{ default limited 0.5; }}
'''
    (folder/'system/fvSchemes').write_text(schemes)
    (folder/'system/fvSolution').write_text(header('fvSolution')+'''solvers
{
    "(rho|rhoU|rhoE)" { solver diagonal; }
    "(U|e)" { solver smoothSolver; smoother symGaussSeidel; nSweeps 2; tolerance 1e-9; relTol 0.01; }
}
''')
    initialization_regions = f'''    zoneToCell
    {{
        zone nozzlePassage;
        fieldValues (volScalarFieldValue p {p0:.14g} volScalarFieldValue T {t0:.14g});
    }}''' if family=='bell' else ''
    (folder/'system/setFieldsDict').write_text(header('setFieldsDict')+f'''defaultFieldValues
(
    volScalarFieldValue p {pa:.14g}
    volScalarFieldValue T {ta if family=='bell' else t0:.14g}
    volVectorFieldValue U (0 0 0)
);
regions
(
{initialization_regions}
);
''')
    thermo=header('thermophysicalProperties')+f'''thermoType
{{
    type hePsiThermo;
    mixture pureMixture;
    transport const;
    thermo hConst;
    equationOfState perfectGas;
    specie specie;
    energy sensibleInternalEnergy;
}}
mixture
{{
    specie {{ molWeight {mw:.14g}; }}
    thermodynamics {{ Cp {cp:.14g}; Hf 0; }}
    transport {{ mu {mu:.14g}; Pr {pr:.14g}; }}
}}
'''
    (folder/'constant/thermophysicalProperties').write_text(thermo)
    (folder/'constant/turbulenceProperties').write_text(header('turbulenceProperties')+'simulationType laminar;\n')
    wedge='    wedgeMinus { type wedge; }\n    wedgePlus { type wedge; }\n    defaultFaces { type empty; }\n'
    p=header('p','volScalarField')+f'''dimensions [1 -1 -2 0 0 0 0];
internalField uniform {pa:.14g};
boundaryField
{{
    inlet {{ type totalPressure; psi thermo:psi; gamma {gamma:.14g}; p0 uniform {p0:.14g}; value uniform {p0:.14g}; }}
    nozzleWall {{ type zeroGradient; }}
'''
    if family=='bell':
        p+=f'''    farfield {{ type totalPressure; psi thermo:psi; gamma {gamma:.14g}; p0 uniform {pa:.14g}; value uniform {pa:.14g}; }}
    downstream {{ type waveTransmissive; psi thermo:psi; gamma {gamma:.14g}; fieldInf {pa:.14g}; lInf 12; value uniform {pa:.14g}; }}
'''
    else:
        p+=f'    downstream {{ type waveTransmissive; psi thermo:psi; gamma {gamma:.14g}; fieldInf {pa:.14g}; lInf 0.254; value uniform {pa:.14g}; }}\n'
    (folder/'0/p').write_text(p+wedge+'}\n')
    t=header('T','volScalarField')+f'''dimensions [0 0 0 1 0 0 0];
internalField uniform {ta if family=='bell' else t0:.14g};
boundaryField
{{
    inlet {{ type totalTemperature; psi thermo:psi; gamma {gamma:.14g}; T0 uniform {t0:.14g}; value uniform {t0:.14g}; }}
    nozzleWall {{ type zeroGradient; }}
'''
    for patch in ('farfield','downstream') if family=='bell' else ('downstream',):
        t+=f'    {patch} {{ type inletOutlet; inletValue uniform {ta:.14g}; value uniform {ta:.14g}; }}\n'
    (folder/'0/T').write_text(t+wedge+'}\n')
    u=header('U','volVectorField')+'''dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
    inlet { type pressureInletOutletVelocity; value uniform (0 0 0); }
'''
    u+=f"    nozzleWall {{ type {'noSlip' if family=='bell' else 'slip'}; }}\n"
    for patch in ('farfield','downstream') if family=='bell' else ('downstream',):
        u+=f'    {patch} {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}\n'
    (folder/'0/U').write_text(u+wedge+'}\n')
    (folder/'STATIC_CHECK.json').write_text(json.dumps(check,indent=2)+'\n')
    return meta


def main():
    curves=read_revolved_beziers(ROOT/'geometry/source/nozzleGas_mm.step')
    provenance=json.loads((ROOT/'geometry/provenance.json').read_text())
    wall=provenance['envelope_wall_m']
    entries=[]
    for family in ('nasa','bell'):
        for level in ('coarse','medium','fine'):
            entries.append(generate_case(f'{family}-{level}',family,level,curves,wall))
    entries.append(generate_case('bell-medium-angle2p5','bell','medium',curves,wall,angle=2.5))
    entries.append(generate_case('bell-medium-co015','bell','medium',curves,wall,max_co=.15))
    entries.append(generate_case('bell-medium-second','bell','medium',curves,wall,order='second'))
    (ROOT/'case_manifest.json').write_text(json.dumps(entries,indent=2)+'\n')
    with (ROOT/'geometry/meridian.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['z_m','gas_radius_m','outer_envelope_radius_m'])
        inlet,lip=curves[0][0][0],curves[-1][-1][0]
        for i in range(1001):
            z=inlet+(lip-inlet)*i/1000
            radius=cad_radius(curves,z)
            writer.writerow([z,radius,radius+wall])
    for e in entries:
        print(e['name'],e['expected_cells'],'planned cells; OpenFOAM not executed')


if __name__=='__main__':
    main()
