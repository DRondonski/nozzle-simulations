"""NOZZLES: compare existing report metrics; no CFD or mesher calls."""
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def grid_metrics(coarse,medium,fine,quantity):
    values=[entry[quantity] for entry in (coarse,medium,fine)]
    r=math.sqrt(medium['expected_cells']/coarse['expected_cells'])
    r2=math.sqrt(fine['expected_cells']/medium['expected_cells'])
    if abs(r-r2)>1e-9:
        raise ValueError('This GCI calculation requires equal systematic refinement ratios')
    a,b,c=values
    result=dict(values=values,effective_spacing_ratio=r,medium_to_fine_change_pct=100*abs(c-b)/abs(c),
                GCI_fine_pct=None,observed_order=None,extrapolated_value=None)
    if abs(a-b)<1e-12*max(map(abs,values)) or abs(b-c)<1e-12*max(map(abs,values)):
        result['GCI_status']='Differences too small for a reliable observed order'
    elif (a-b)*(b-c)<=0:
        result['GCI_status']='Non-monotonic sequence; ordinary three-grid GCI not applied'
    else:
        p=math.log(abs((a-b)/(b-c)))/math.log(r)
        if p<=0:
            result['GCI_status']='Not approaching a limit under refinement'
        else:
            result.update(observed_order=p,GCI_fine_pct=1.25*abs((c-b)/c)/(r**p-1)*100,
                          extrapolated_value=c+(c-b)/(r**p-1),
                          GCI_status='Three-grid estimate; asymptotic behavior still requires engineering review')
    return result


def compare():
    metrics={}
    for path in (ROOT/'cases').glob('*/latest_report.json'):
        metrics[path.parent.name]=json.loads(path.read_text())['metrics']
    checks={}
    for family in ('nasa','bell'):
        names=[f'{family}-{level}' for level in ('coarse','medium','fine')]
        if not all(n in metrics for n in names):
            checks[family+'_grid']={'status':'PENDING','missing':[n for n in names if n not in metrics]}; continue
        entries=[metrics[n] for n in names]
        if any(not e['normal_solver_end'] for e in entries):
            checks[family+'_grid']={'status':'INCOMPLETE_RUN','reason':'A required solver log has no normal End marker'}; continue
        if any(not e['positive_endpoint_flow'] or e['tail_mean_thrust_N']<=0 or e['tail_mean_mdot_kg_s']<=0 for e in entries):
            checks[family+'_grid']={'status':'NOT_READY','reason':'A required case has not established positive endpoint flow and positive tail thrust/mass flow'}; continue
        if max(e['last_time_s'] for e in entries)-min(e['last_time_s'] for e in entries)>1e-9:
            checks[family+'_grid']={'status':'NOT_COMPARABLE','reason':'End times differ'}; continue
        checks[family+'_grid']={q:grid_metrics(*entries,q) for q in ('tail_mean_thrust_N','tail_mean_mdot_kg_s')}
        if family=='nasa':
            checks['NASA_reference']={n:dict(Mach_RMSE_pct=metrics[n]['NASA_Mach_normalized_RMSE_pct'],
                                           pressure_ratio_RMSE=metrics[n]['NASA_pressure_over_p0_RMSE'],
                                           screening_targets_met=metrics[n]['NASA_screening_targets_met']) for n in names}
    for variant in ('bell-medium-angle2p5','bell-medium-co015','bell-medium-second'):
        if variant not in metrics or 'bell-medium' not in metrics:
            checks[variant]={'status':'PENDING'}; continue
        a,b=metrics['bell-medium'],metrics[variant]
        if not (a['normal_solver_end'] and b['normal_solver_end'] and a['positive_endpoint_flow'] and b['positive_endpoint_flow'] and a['tail_mean_thrust_N']>0 and b['tail_mean_thrust_N']>0 and a['tail_mean_mdot_kg_s']>0):
            checks[variant]={'status':'NOT_READY','reason':'Requires completed runs with positive flow and thrust'}; continue
        if abs(a['last_time_s']-b['last_time_s'])>1e-9:
            checks[variant]={'status':'NOT_COMPARABLE','reason':'End times differ'}; continue
        checks[variant]=dict(thrust_change_pct=100*(b['tail_mean_thrust_N']/a['tail_mean_thrust_N']-1),
                             mass_flow_change_pct=100*(b['tail_mean_mdot_kg_s']/a['tail_mean_mdot_kg_s']-1))
    output=ROOT/'comparison'; output.mkdir(exist_ok=True)
    results=dict(status='VERIFICATION EVIDENCE ONLY; no automatic engine-validation declaration',
                 proposed_screening_targets=dict(NASA_Mach_normalized_RMSE_pct=3,
                 NASA_pressure_over_p0_RMSE=.02,medium_fine_thrust_change_pct=1,
                 medium_fine_mass_flow_change_pct=1,angle_thrust_change_pct=.5,
                 native_sampled_mass_balance_defect_pct=.1),checks=checks)
    (output/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    import html
    (output/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>NOZZLES verification comparison</title>
<style>body{font:16px/1.5 system-ui;max-width:1050px;margin:40px auto;padding:20px;color:#111}img{width:100px}pre{white-space:pre-wrap;background:#f5f5f5;padding:20px}</style>
<h1>Verification comparison</h1>
<p>[Certain] Pending means the required operator-generated reports do not exist. Passing a proposed numerical screening target is not hot-fire validation.</p><pre>'''+html.escape(json.dumps(results,indent=2))+'</pre>')
    print(json.dumps(results,indent=2))
    print('Saved comparison:',output/'index.html')
    return results


if __name__=='__main__':
    compare()
