"""NOZZLES | Synthetic checks only: no real CFD cases, utilities or solvers."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import flow_diagnostics as diagnostics


class ArithmeticTests(unittest.TestCase):
    def test_mach_uses_hot_gas_model_and_units(self):
        gamma, mw, temperature = 1.2, 24.0, 1200.0
        sound = np.sqrt(gamma * diagnostics.R_UNIVERSAL / mw * temperature)
        result = diagnostics.mach_number([[0, 0, sound], [0, 0, 3 * sound]], [temperature] * 2, gamma, mw)
        np.testing.assert_allclose(result, [1, 3])

    def test_nonpositive_temperature_is_not_a_false_mach(self):
        result = diagnostics.mach_number([[0, 0, 10]], [0], 1.2, 24)
        self.assertTrue(np.isnan(result[0]))

    def test_storage_correction_handles_unsteady_nonuniform_times(self):
        # M=4+2t, inlet=5, outlet=3 => exact mass balance.
        times = np.array([.002, .004, .01])
        rate, defect = diagnostics.storage_balance(times, 4 + 2 * times, [5] * 3, [3] * 3)
        np.testing.assert_allclose(rate, 2, atol=1e-12)
        np.testing.assert_allclose(defect, 0, atol=1e-10)

    def test_one_time_does_not_claim_a_storage_derivative(self):
        rate, defect = diagnostics.storage_balance([.002], [4], [5], [3])
        self.assertTrue(np.isnan(rate[0]) and np.isnan(defect[0]))

    def test_zero_inlet_does_not_divide_by_zero(self):
        _, defect = diagnostics.storage_balance([1, 2], [4, 4], [0, 0], [0, 0])
        self.assertTrue(np.isnan(defect).all())

    def test_log_parser_ignores_diagonal_zeros_and_handles_restart(self):
        text = '''deltaT = 1e-7
Mean and max Courant Numbers = 0.01 0.3
Time = 0.002
diagonal: Solving for rho, Initial residual = 0, Final residual = 0, No Iterations 0
smoothSolver: Solving for Ux, Initial residual = 2e-8, Final residual = 1e-9, No Iterations 2
ExecutionTime = 10 s  ClockTime = 12 s
deltaT = 2e-7
Mean and max Courant Numbers = 0.02 0.31
Time = 0.004
smoothSolver: Solving for e, Initial residual = 1e-7, Final residual = 1e-9, No Iterations 1
Time = 0.002
smoothSolver: Solving for Ux, Initial residual = 3e-8, Final residual = 1e-9, No Iterations 2
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'synthetic.log'
            path.write_text(text)
            rows = diagnostics.parse_solver_log(path)
        self.assertEqual([row['time_s'] for row in rows], [.002, .004])
        self.assertEqual(rows[0]['Ux_initial_residual'], 3e-8)
        self.assertEqual(rows[1]['deltaT_s'], 2e-7)
        self.assertFalse(any('rho' in key for row in rows for key in row))


@unittest.skipUnless(importlib.util.find_spec('vtkmodules'), 'VTK unavailable in this Python')
class GeometryTests(unittest.TestCase):
    def setUp(self):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonDataModel import vtkImageData, vtkUnstructuredGrid
        from vtkmodules.vtkFiltersGeneral import vtkDataSetTriangleFilter
        image = vtkImageData()
        image.SetDimensions(3, 3, 3)
        image.SetOrigin(-.5, -.5, 0)
        image.SetSpacing(.5, .5, .5)
        triangulate = vtkDataSetTriangleFilter()
        triangulate.SetInputData(image)
        triangulate.Update()
        self.mesh = vtkUnstructuredGrid()
        self.mesh.DeepCopy(triangulate.GetOutput())
        n = self.mesh.GetNumberOfCells()
        self.gamma, self.mw = 1.2, 24.0
        for key, value in {'rho': np.full(n, 2.), 'T': np.full(n, 300.),
                           'p': np.full(n, 2 * diagnostics.R_UNIVERSAL / self.mw * 300),
                           'U': np.tile([0., 0., 1000.], (n, 1))}.items():
            array = numpy_to_vtk(value, deep=True)
            array.SetName(key)
            self.mesh.GetCellData().AddArray(array)

    def test_storage_uses_volume_clipped_to_flux_plane(self):
        weights = diagnostics.clipped_cell_volumes(self.mesh, .75)
        self.assertAlmostEqual(weights.sum(), .75, places=10)
        self.assertAlmostEqual(float(np.sum(weights * 2)), 1.5, places=10)
        self.assertIsNone(self.mesh.GetCellData().GetArray('nozzles_original_cell'))

    def test_section_statistics(self):
        stats = diagnostics.section_statistics(self.mesh, .5, self.gamma, self.mw)
        self.assertAlmostEqual(stats['speed_area_mean_m_s'], 1000)
        expected = 1000 / np.sqrt(self.gamma * diagnostics.R_UNIVERSAL / self.mw * 300)
        self.assertAlmostEqual(stats['mach_area_mean'], expected)
        self.assertEqual(stats['supersonic_area_fraction'], 1.)

    def test_existing_thrust_integral_is_preserved(self):
        import report_thrust
        ambient = 2 * diagnostics.R_UNIVERSAL / self.mw * 300
        result = report_thrust.integrate_section(self.mesh, .75, ambient)
        self.assertAlmostEqual(result['section_area_m2'], 1)
        self.assertAlmostEqual(result['near_lip_net_mdot_kg_s'], 2000)
        self.assertAlmostEqual(result['gross_axial_thrust_N'], 2e6)

    def test_centerline_and_slice(self):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        # Deliberately inconsistent reader-generated point data must not replace
        # the saved cell values used by the diagnostic's centerline probes.
        point_temperature = numpy_to_vtk(np.full(self.mesh.GetNumberOfPoints(), 1.), deep=True)
        point_temperature.SetName('T')
        self.mesh.GetPointData().AddArray(point_temperature)
        geometry = {'inlet_z_m': 0, 'throat_z_m': .5}
        profile = diagnostics.axis_profile(self.mesh, geometry, .75, self.gamma, self.mw)
        self.assertTrue(all(row['valid'] for row in profile))
        np.testing.assert_allclose([row['speed_m_s'] for row in profile], 1000)
        np.testing.assert_allclose([row['T_K'] for row in profile], 300)
        self.assertIsNotNone(self.mesh.GetPointData().GetArray('T'))
        xyz, triangles, fields = diagnostics.cut_arrays(self.mesh, (0, 0, 0), (0, 1, 0))
        self.assertGreater(len(triangles), 0)
        self.assertEqual(len(fields['T']), len(triangles))

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'matplotlib unavailable')
    def test_render_diagnostics_with_synthetic_fields_only(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        geometry = {'inlet_z_m': 0, 'throat_z_m': .5}
        stats = diagnostics.section_statistics(self.mesh, .5, self.gamma, self.mw)
        row = {'stored_gas_kg': 1.5, 'near_exit_pressure_over_ambient': 1.0}
        for section in ('throat', 'near_exit'):
            row.update({f'{section}_{key}': value for key, value in stats.items()})
        for key, value in [('p', 207861.565), ('T', 300), ('rho', 2)]:
            row.update({f'{key}_min': value, f'{key}_max': value, f'{key}_invalid_cells': 0})
        collector = SimpleNamespace(rows={.002: row, .004: row}, warnings=[], geometry=geometry,
            gamma=self.gamma, mol_weight=self.mw, max_co=.3, last_time=.004,
            profile=diagnostics.axis_profile(self.mesh, geometry, .75, self.gamma, self.mw),
            slice=diagnostics.cut_arrays(self.mesh, (0, 0, 0), (0, 1, 0)),
            log=[{'time_s': t, 'max_Co': .3, 'mean_Co': .01, 'deltaT_s': 1e-7,
                  'Ux_initial_residual': 1e-8, 'e_initial_residual': 1e-9} for t in [.002, .004]])
        base = [{'time_s': t, 'inlet_net_mdot_kg_s': 2000., 'near_lip_net_mdot_kg_s': 2000.} for t in [.002, .004]]
        package = Path(__file__).resolve().parents[1]
        logo = None
        with tempfile.TemporaryDirectory(prefix='nozzles-synthetic-graphs-') as folder:
            output = Path(folder)
            written, skipped, notes = diagnostics.write_graphs(collector, base, output, output, logo,
                'SYNTHETIC TEST — NOT CFD RESULTS', 'unit test', plt)
            self.assertEqual(len(written), 14)
            self.assertFalse(skipped)
            self.assertTrue((output / 'flow_diagnostics.csv').is_file())
            # Check saved images decode and have the intended high-resolution canvas.
            for name in written:
                image = plt.imread(output / name)
                self.assertGreater(image.shape[0], 1200)
                self.assertGreater(image.shape[1], 2000)


if __name__ == '__main__':
    unittest.main(verbosity=2)
