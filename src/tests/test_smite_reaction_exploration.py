"""Smite integration tests. Run with unittest or pytest from an overlaid checkout."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

from optimizer.conformer_search import (
    ConformerOptions, inferred_bonds, optimize_conformers, prepare_genes,
)
from optimizer.reaction_neb import Explorer, Options, demo, read_xyz


EXAMPLE = Path(__file__).resolve().parents[2]/"examples"/"reaction_exploration"
CONFIG = {"qchem": "PES", "pes_path": str(EXAMPLE)}
FAST = ConformerOptions(initial_attempts=18, generations=1, max_relaxations=4)


class ReactionExplorationTests(unittest.TestCase):
    def test_native_smite_ensemble_and_torsional_barrier(self):
        xyz = EXAMPLE/"reactant.xyz"
        ensemble = optimize_conformers(CONFIG, xyz, options=FAST)
        self.assertEqual(len(ensemble.conformers), 2)
        self.assertEqual(len(ensemble.genes), 1)
        self.assertLess(max(abs(p.energy) for p in ensemble.conformers), 1e-7)
        # Start without a product. Interconversion itself needs a validated NEB.
        symbols, x = read_xyz(xyz)
        engine = Explorer.from_smite(symbols, CONFIG, conformers=FAST)
        cutoff = .2
        graph = engine.explore(x, trials_per_well=0, global_cutoff=cutoff)
        self.assertEqual(graph["reachable_wells"], [0, 1])
        self.assertEqual(len(graph["edges"]), 1)
        edge = graph["edges"][0]
        expected = .24*(-1-np.cos(np.deg2rad(105)))**2
        self.assertAlmostEqual(edge["forward_barrier_eV"], expected, places=6)
        self.assertTrue(edge["same_conformer_family"])
        self.assertEqual(edge["perceived_bonds_formed"], [])
        self.assertGreater(graph["optimizer_calls"]["transition_state"], 0)
        # Known conformers with no validated connecting saddle remain separate.
        unsolved = engine.explore(x, trials_per_well=0, max_conformer_links=0)
        self.assertEqual(len(unsolved["wells"]), 2)
        self.assertEqual(unsolved["reachable_wells"], [0])
        self.assertEqual(unsolved["edges"], [])

    def test_curvature_polish_with_conformers_disabled(self):
        symbols, reactant = read_xyz(EXAMPLE / "reactant.xyz")
        _, product = read_xyz(EXAMPLE / "product.xyz")
        engine = Explorer.from_smite(
            symbols, CONFIG, options=Options(images=9, curvature_polish=True),
            conformers=ConformerOptions(enabled=False),
        )
        network = engine.explore(reactant, paths=[[product]], trials_per_well=0)
        self.assertEqual(network["reachable_wells"], [0, 1])
        self.assertTrue(all(not family["genes"] for family in network["conformer_searches"]))
        self.assertGreater(network["curvature_polish_steps"], 0)
        self.assertEqual(len(network["edges"]), 1)
        self.assertLess(network["edges"][0]["saddle_fmax_eV_A"], engine.opt.saddle_tol)

    def test_flexible_intermediate_discovered_from_band(self):
        spec = importlib.util.spec_from_file_location("test_peroxide_pes", EXAMPLE/"pes_interface.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def three_wells(x):
            axis = x[..., 2, :]-x[..., 1, :]
            delta = np.sqrt((axis*axis).sum(axis=-1))-1.46
            z = delta/.25
            # Replace the peroxide model's single O-O stretching well by three.
            return module.energy_surface(x)-8*delta**2+.45*(z*(z*z-1))**2

        def energy_forces(symbols, x):
            shifts = np.eye(x.size).reshape(x.size, *x.shape)
            grad = three_wells(x+1e-24j*shifts).imag/1e-24
            return three_wells(x), -grad.reshape(x.shape)

        symbols, middle = read_xyz(EXAMPLE/"product.xyz")
        reactant, product = middle.copy(), middle.copy()
        reactant[2:, 0] -= .25
        product[2:, 0] += .25
        engine = Explorer(symbols, energy_forces, conformers=FAST, max_pairs=1)
        graph = engine.explore(reactant, paths=[[product]], trials_per_well=0,
                               max_conformer_links=0, global_cutoff=.09)
        self.assertEqual(len(graph["conformer_searches"]), 3)
        self.assertEqual(len(graph["edges"]), 2)
        self.assertEqual(len(graph["reachable_wells"]), 3)
        for search in graph["conformer_searches"]:
            self.assertEqual(len(search["members"]), 2)
        inside = next(row for row in graph["conformer_searches"]
                      if row["source"] not in graph["anchor_wells"])
        coords = np.array(graph["wells"][inside["source"]]["positions_A"])
        self.assertAlmostEqual(np.linalg.norm(coords[1]-coords[2]), 1.46, places=3)
        for edge in graph["edges"]:
            self.assertIn(inside["source"], edge["wells"])
            self.assertAlmostEqual(edge["forward_barrier_eV"], .45*4/27, places=6)

    def test_epoxide_bonds_are_excluded_from_automatic_torsions(self):
        xyz = np.array([[0., 0., 0.], [1.45, 0., 0.], [.72, 1.2, 0.]])
        symbols = ["C", "C", "O"]
        bonds = [(0, 1), (0, 2), (1, 2)]
        self.assertEqual(prepare_genes(symbols, xyz, bonds, ConformerOptions()), [])

    def test_ring_puckers_and_substituent_motion(self):
        for n, expected in [(5, 20), (6, 38)]:
            t = np.arange(n)*2*np.pi/n
            xyz = np.vstack((np.column_stack((1.45*np.cos(t), 1.45*np.sin(t), np.zeros(n))),
                             [2.42, 0., 0.]))
            symbols = ["C"]*n+["H"]
            genes = prepare_genes(symbols, xyz, inferred_bonds(symbols, xyz), ConformerOptions())
            self.assertEqual([g.kind for g in genes], ["ring"])
            ring = genes[0]
            self.assertEqual(len(ring.targets), expected)
            for template in range(expected):
                trial = xyz.copy()
                ring.apply(trial, template)
                self.assertEqual(ring.measure(trial), template)
                self.assertAlmostEqual(np.linalg.norm(trial[0]-trial[-1]), .97)

    def test_one_ended_two_ended_and_ordered_anchors(self):
        network = demo()
        self.assertEqual(len(network["conformer_searches"]), 3)
        self.assertEqual(len(network["accepted_directions"]), 4)


if __name__ == "__main__":
    unittest.main()
