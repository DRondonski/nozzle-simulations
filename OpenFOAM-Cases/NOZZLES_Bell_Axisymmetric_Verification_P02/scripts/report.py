"""NOZZLES: post-process operator-generated saved fields; no OpenFOAM executable is invoked."""
import argparse
import csv
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from geometry import full_scale

ROOT=Path(__file__).resolve().parents[1]


def scalar_history(case,name):
    result={}
    for path in sorted((case/'postProcessing'/name).glob('*/*.dat')):
        for line in path.read_text().splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            words=line.split()
            if len(words)!=2:
                raise ValueError(f'Expected a scalar time history: {path}')
            stamp,value=map(float,words)
            result[stamp]=value
    return result


def history_value(history,time):
    return next((value for stamp,value in history.items() if math.isclose(time,stamp,rel_tol=1e-7,abs_tol=1e-10)),None)


def section_values(xyz,triangles,rho,pressure,velocity,temperature,ambient,scale,gamma,mw):
    xyz=np.asarray(xyz,dtype=float)[np.asarray(triangles)]
    area=np.abs(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])[:,2])/2
    rho,pressure,velocity,temperature=[np.asarray(a,dtype=float) for a in (rho,pressure,velocity,temperature)]
    if not all(np.isfinite(a).all() for a in (rho,pressure,velocity,temperature)) or np.any(rho<=0) or np.any(pressure<=0) or np.any(temperature<=0):
        raise ValueError('Nonphysical section fields')
    if area.sum()<=0:
        raise ValueError('Zero section area')
    uz=velocity[:,2]
    mach=np.linalg.norm(velocity,axis=1)/np.sqrt(gamma*(8314.46261815324/mw)*temperature)
    momentum=float(np.sum(rho*uz*uz*area)*scale)
    pressure_force=float(np.sum((pressure-ambient)*area)*scale)
    return dict(full_area_m2=float(area.sum()*scale),cut_mdot_kg_s=float(np.sum(rho*uz*area)*scale),
                momentum_N=momentum,pressure_N=pressure_force,gross_thrust_N=momentum+pressure_force,
                backflow_area_pct=float(area[uz<0].sum()/area.sum()*100),
                mach_area_mean=float(np.sum(mach*area)/area.sum()),mach_min=float(mach.min()),mach_max=float(mach.max()),
                p_area_mean_Pa=float(np.sum(pressure*area)/area.sum()),T_area_mean_K=float(np.sum(temperature*area)/area.sum()))


def find_block(block,name):
    if not hasattr(block,'GetNumberOfBlocks'):
        return None
    for i in range(block.GetNumberOfBlocks()):
        child=block.GetBlock(i)
        if child is None:
            continue
        label=block.GetMetaData(i).Get(block.NAME())
        if label==name:
            return child
        found=find_block(child,name)
        if found is not None:
            return found
    return None


def cut_values(mesh,z,meta):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter
    plane=vtkPlane(); plane.SetOrigin(0,0,z); plane.SetNormal(0,0,1)
    cutter=vtkCutter(); cutter.SetCutFunction(plane); cutter.SetInputData(mesh); cutter.GenerateTrianglesOn(); cutter.Update()
    cut=cutter.GetOutput()
    if not cut.GetNumberOfCells() or cut.GetNumberOfCells()!=cut.GetNumberOfPolys():
        raise ValueError('Empty or non-polygonal section')
    cells=cut.GetPolys()
    if not np.all(np.diff(vtk_to_numpy(cells.GetOffsetsArray()))==3):
        raise ValueError('Section did not triangulate')
    fields=[]
    for key in ('rho','p','U','T'):
        array=cut.GetCellData().GetArray(key)
        if array is None:
            raise ValueError(f'Missing saved field {key}')
        fields.append(vtk_to_numpy(array))
    return section_values(vtk_to_numpy(cut.GetPoints().GetData()),
                          vtk_to_numpy(cells.GetConnectivityArray()).reshape(-1,3),*fields,
                          meta['ambient_Pa'],full_scale(meta['angle_degrees']),meta['gamma'],meta['molWeight'])


def near_axis_profile(mesh,meta):
    from vtkmodules.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkProbeFilter
    z=np.unique(np.r_[np.linspace(meta['inlet_z_m']+1e-6,meta['thrust_cut_z_m'],301),meta['throat_z_m']])
    xyz=np.column_stack((np.full_like(z,meta['throat_radius_m']*.001),np.zeros_like(z),z))
    points=vtkPoints(); points.SetData(numpy_to_vtk(xyz,deep=True))
    line=vtkPolyData(); line.SetPoints(points)
    source=mesh.NewInstance(); source.ShallowCopy(mesh); source.GetPointData().Initialize()
    probe=vtkProbeFilter(); probe.SetInputData(line); probe.SetSourceData(source); probe.Update()
    data=probe.GetOutput().GetPointData()
    valid=vtk_to_numpy(data.GetArray('vtkValidPointMask')).astype(bool)
    u=vtk_to_numpy(data.GetArray('U')).astype(float)
    p=vtk_to_numpy(data.GetArray('p')).astype(float)
    t=vtk_to_numpy(data.GetArray('T')).astype(float)
    mach=np.linalg.norm(u,axis=1)/np.sqrt(meta['gamma']*(8314.46261815324/meta['molWeight'])*t)
    rows=[]
    for i,station in enumerate(z):
        rows.append(dict(z_m=float(station),valid=int(valid[i]),Mach=float(mach[i]) if valid[i] else None,
                         p_Pa=float(p[i]) if valid[i] else None,T_K=float(t[i]) if valid[i] else None,
                         speed_m_s=float(np.linalg.norm(u[i])) if valid[i] else None))
    return rows


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def nasa_table(name):
    values=[]
    for line in (ROOT/'references'/name).read_text().splitlines():
        words=line.split()
        if len(words)==2:
            try: values.append(tuple(map(float,words)))
            except ValueError: pass
    if len(values)!=51:
        raise ValueError('NASA reference table must have 51 samples')
    return np.asarray(values)


def create_report(case):
    if (case/'.operator.lock').exists():
        raise ValueError('Case is running; wait until it finishes before reporting')
    meta=json.loads((case/'case_metadata.json').read_text())
    if not (case/'MESH_AUDIT.json').is_file():
        raise ValueError('Run the operator mesh check first; MESH_AUDIT.json is missing')
    from vtkmodules.vtkIOGeometry import vtkOpenFOAMReader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    reader=vtkOpenFOAMReader(); reader.SetFileName(str(case/f"NOZZLES_{meta['name']}.foam"))
    reader.ReadZonesOn(); reader.CopyDataToCellZonesOn(); reader.UpdateInformation()
    reader.DisableAllCellArrays()
    for name in ('p','T','U','rho'): reader.SetCellArrayStatus(name,1)
    reader.DisableAllPatchArrays(); reader.SetPatchArrayStatus('internalMesh',1)
    time_array=reader.GetTimeValues()
    times=sorted(float(v) for v in vtk_to_numpy(time_array) if float(v)>0) if time_array is not None else []
    if not times:
        raise ValueError('No positive saved times. No solver was run by case preparation.')
    histories={name:scalar_history(case,name) for name in ('inletMassFlux','exitMassFlux','nozzleStoredMass')}
    scale=full_scale(meta['angle_degrees'])
    rows=[]; profile=None
    for index,time in enumerate(times):
        print(f'Reading saved time {time:g} s',flush=True)
        reader.UpdateTimeStep(time)
        nozzle=find_block(reader.GetOutput(),'nozzlePassage')
        if nozzle is None:
            raise ValueError('Reader did not expose nozzlePassage. Enable zone loading; do not substitute the ambient domain.')
        fields={name:vtk_to_numpy(nozzle.GetCellData().GetArray(name)).astype(float) for name in ('p','T','rho')}
        if any(not np.isfinite(values).all() or np.any(values<=0) for values in fields.values()):
            raise ValueError(f'Nonpositive/nonfinite nozzle fields at {time:g} s')
        result=cut_values(nozzle,meta['thrust_cut_z_m'],meta)
        throat=cut_values(nozzle,meta['throat_z_m'],meta)
        native={key:history_value(history,time) for key,history in histories.items()}
        if any(value is None for value in native.values()):
            raise ValueError('Missing native inlet/exit/storage history at a saved time; preserve postProcessing with the case')
        inlet=-native['inletMassFlux']*scale
        exit_flux=native['exitMassFlux']*scale
        mass=native['nozzleStoredMass']*scale
        row=dict(time_s=time,**result,native_inlet_mdot_kg_s=inlet,native_exit_mdot_kg_s=exit_flux,
                 nozzle_stored_mass_kg=mass,gross_Isp_s=result['gross_thrust_N']/inlet/9.80665 if inlet>0 else None,
                 Cf=result['gross_thrust_N']/meta['p0_Pa']/meta['nominal_throat_area_m2'],
                 throat_mach_area_mean=throat['mach_area_mean'],throat_mach_min=throat['mach_min'],
                 throat_mach_max=throat['mach_max'],native_mass_balance_defect_pct=None)
        rows.append(row)
        if index==len(times)-1:
            profile=near_axis_profile(nozzle,meta)
    if len(rows)>=2:
        rate=np.gradient([r['nozzle_stored_mass_kg'] for r in rows],times)
        for row,storage in zip(rows,rate):
            row['native_mass_balance_defect_pct']=(100*(storage+row['native_exit_mdot_kg_s']-row['native_inlet_mdot_kg_s'])/row['native_inlet_mdot_kg_s'] if row['native_inlet_mdot_kg_s']>0 else None)
    tail=[r for r in rows if r['time_s']>=times[-1]-.2*(times[-1]-times[0])-1e-12]
    mean_force=float(np.mean([r['gross_thrust_N'] for r in tail]))
    metrics=dict(name=meta['name'],family=meta['family'],level=meta['level'],order=meta['order'],
                 angle_degrees=meta['angle_degrees'],maxCo=meta['maxCo'],expected_cells=meta['expected_cells'],
                 first_time_s=times[0],last_time_s=times[-1],samples=len(rows),tail_samples=len(tail),
                 tail_mean_thrust_N=mean_force,tail_mean_mdot_kg_s=float(np.mean([r['native_inlet_mdot_kg_s'] for r in tail])),
                 tail_thrust_peak_to_peak_pct=100*float(np.ptp([r['gross_thrust_N'] for r in tail]))/abs(mean_force) if abs(mean_force)>1e-12 else None,
                 positive_endpoint_flow=rows[-1]['native_inlet_mdot_kg_s']>0 and rows[-1]['native_exit_mdot_kg_s']>0,
                 last=rows[-1],normal_solver_end=bool(re.search(r'^End\s*$',(case/'log.rhoCentralFoam').read_text(),re.M)),
                 mesh_audit=json.loads((case/'MESH_AUDIT.json').read_text()),
                 verdict='PRELIMINARY: use mesh, timestep and angle comparisons before accepting quantitative performance')
    if meta['family']=='nasa':
        mref=nasa_table('NASA_CDV_analytic_mach.gen'); pref=nasa_table('NASA_CDV_analytic_pressure.gen')
        valid=[r for r in profile if r['valid']]
        x=np.array([r['z_m']/.0254 for r in valid])
        dm=np.array([r['Mach'] for r in valid])-np.interp(x,mref[:,0],mref[:,1])
        dp=np.array([r['p_Pa']/meta['p0_Pa'] for r in valid])-np.interp(x,pref[:,0],pref[:,1])
        metrics['NASA_Mach_normalized_RMSE_pct']=float(np.sqrt(np.mean(dm*dm))/max(mref[:,1])*100)
        metrics['NASA_pressure_over_p0_RMSE']=float(np.sqrt(np.mean(dp*dp)))
        metrics['NASA_screening_targets_met']=(metrics['NASA_Mach_normalized_RMSE_pct']<=3 and metrics['NASA_pressure_over_p0_RMSE']<=.02)
    else:
        baseline=list(csv.DictReader((ROOT/'references/P01_thrust.csv').open()))
        matched=[]
        for old in baseline:
            new=next((r for r in rows if math.isclose(r['time_s'],float(old['time_s']),abs_tol=1e-9)),None)
            if new:
                matched.append(dict(time_s=new['time_s'],P01_thrust_N=float(old['gross_axial_thrust_N']),
                                    wedge_thrust_N=new['gross_thrust_N'],difference_pct=100*(new['gross_thrust_N']/float(old['gross_axial_thrust_N'])-1)))
        metrics['P01_matched_saved_times']=matched
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output=case/'reports'/stamp; output.mkdir(parents=True,exist_ok=False)
    write_csv(output/'performance.csv',rows); write_csv(output/'near_axis_profile.csv',profile)
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import image as mpl_image
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    logo = None
    def frame(title):
        fig,ax=plt.subplots(figsize=(10,6)); fig.subplots_adjust(top=.73,bottom=.16,left=.13,right=.96)
        fig.text(.16,.89,title,fontsize=19,weight='bold'); fig.text(.16,.82,meta['name']+' | Full-nozzle equivalents',fontsize=10)
        return fig,ax
    def graph(filename,title,ylabel,series):
        fig,ax=frame(title)
        for key,label,style in series:
            values=[np.nan if r[key] is None else r[key] for r in rows]
            ax.plot(times,values,style,label=label)
        ax.set(xlabel='Saved simulation time (s)',ylabel=ylabel); ax.grid(alpha=.25); ax.legend(frameon=False)
        fig.text(.13,.04,'NOZZLES | Sampled CFD results; mesh independence and physical validation are separate checks.',fontsize=9)
        fig.savefig(output/filename,dpi=180); plt.close(fig)
    graph('01_thrust.png','Gross axial thrust','Thrust (N)',[('gross_thrust_N','Gross thrust','k-o')])
    graph('02_Isp.png','Gross specific impulse','Specific impulse (s)',[('gross_Isp_s','Isp using native inlet flux','k-o')])
    graph('03_mass_flow.png','Native face-flux mass flow','Mass flow (kg/s)',[('native_inlet_mdot_kg_s','Inlet','k-'),('native_exit_mdot_kg_s','Oriented exit zone','k--'),('cut_mdot_kg_s','Reconstructed near-lip cut','k:')])
    graph('04_native_mass_balance.png','Native flux with sampled storage','Mass-balance defect (%)',[('native_mass_balance_defect_pct','(dM/dt + exit - inlet) / inlet','k-o')])
    graph('05_Mach.png','Throat and near-exit Mach','Mach number (-)',[('throat_mach_area_mean','Throat area mean','k-'),('mach_area_mean','Near-exit area mean','k--')])
    fig,axes=plt.subplots(2,1,figsize=(10,9)); fig.subplots_adjust(top=.79,bottom=.12,hspace=.30)
    fig.text(.15,.91,'Near-axis profile and reference',fontsize=18,weight='bold')
    fig.text(.15,.86,meta['name']+' | Cell probes at r = 0.001 throat radius',fontsize=10)
    z=np.array([r['z_m'] for r in profile]); valid=np.array([bool(r['valid']) for r in profile])
    for ax,key,label in zip(axes,('Mach','p_Pa'),('Mach (-)','Static pressure / inlet total pressure (-)')):
        values=np.array([np.nan if r[key] is None else r[key] for r in profile])
        if key=='p_Pa': values/=meta['p0_Pa']
        ax.plot(z,np.where(valid,values,np.nan),'k-',label='CFD near-axis cell probes')
        if meta['family']=='nasa':
            ref=nasa_table('NASA_CDV_analytic_mach.gen' if key=='Mach' else 'NASA_CDV_analytic_pressure.gen')
            ax.plot(ref[:,0]*.0254,ref[:,1],color='#888888',linestyle='--',label='NASA CDV 1-D analytic')
        ax.axvline(meta['throat_z_m'],color='#777777',linestyle=':'); ax.set(xlabel='Axial coordinate z (m)',ylabel=label); ax.grid(alpha=.2); ax.legend(frameon=False)
    fig.text(.12,.035,'NOZZLES | NASA air benchmark is mathematical verification, not hot-fire validation.',fontsize=9)
    fig.savefig(output/'06_profile.png',dpi=180); plt.close(fig)
    images=''.join(f'<figure><img src="{p.name}" alt="{p.stem}"></figure>' for p in sorted(output.glob('*.png')))
    page=f'''<!doctype html><meta charset="utf-8"><title>NOZZLES | {meta['name']} report</title>
<style>body{{font:16px/1.5 system-ui;color:#111;max-width:1050px;margin:35px auto;padding:20px}}img{{max-width:100%}}header{{display:flex;align-items:center;gap:20px}}header img{{width:90px}}pre{{white-space:pre-wrap;background:#f5f5f5;padding:20px}}</style>
<header><h1>{meta['name']}: saved-results report</h1></header>
<p>[Certain] Angular symmetry is imposed. Thrust, flow and storage are scaled to a full circular nozzle. The straight-sided sector projection factor is {scale:.9g}, not blindly 360/angle.</p>
<p>[Certain] Native conservation uses solver phi on the oriented exit face zone and solver-integrated nozzle gas storage. The storage derivative is still sampled in time. Gross thrust uses a reconstructed section inside the lip.</p>
<p>[Certain] This report alone is not a validity declaration. Use Allcompare after the benchmark, grid and angle/timestep controls.</p>
<a href="metrics.json">Metrics JSON</a> | <a href="performance.csv">Performance CSV</a> | <a href="near_axis_profile.csv">Near-axis profile CSV</a>
<pre>{html.escape(json.dumps(metrics,indent=2))}</pre>{images}'''
    (output/'index.html').write_text(page)
    (case/'latest_report.json').write_text(json.dumps(dict(report=str(output.relative_to(case)),metrics=metrics),indent=2)+'\n')
    print('Report:',output/'index.html')
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('case',type=Path); args=parser.parse_args()
    try:
        create_report(args.case.resolve())
    except (ValueError,OSError,ImportError) as exc:
        parser.exit(2,str(exc)+'\n')
