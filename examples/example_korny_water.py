"""Run in a working directory for the output files: python example_korny_water.py MODEL.npz"""
import argparse
from pathlib import Path

import numpy as np

from core.molecule import Molecule
from normalmode.hessian import getHessian
from normalmode.normalmode import getNormalmode
from optimizer import scan_bond
from qchem_interfaces.qchem_validation import validate_qchem_input
from utils.atomic_masses import get_mass_vector
from utils.constants import ANGSTROM_TO_BOHR, AU_ANGULAR_FREQUENCY_TO_CM1
from utils.format_and_print import makeXYZ, parseXYZ


def run(checkpoint, dispersion="off", volumes=None):
    qc = validate_qchem_input(dict(qchem="PES", pes_name="Korny",
                                   korny_model=str(checkpoint.resolve()), charge=0,
                                   korny_dispersion=dispersion,
                                   korny_volumes=str(volumes.resolve()) if volumes else None))
    xyz = "O 0 0 0\nH 0.975 0 0\nH -0.247 0.935 0"
    _, atoms, r = parseXYZ(xyz)
    mol = Molecule(atoms, get_mass_vector(atoms), r*ANGSTROM_TO_BOHR, np.zeros(r.size))
    mol.fname, mol.qchem = "korny_water", qc

    scan = scan_bond(qc, xyz, (0, 1), values=[.92, .96, 1.00, 1.04], unit="angstrom",
                     relaxed=False, energy_profile_plot=None)
    opt = mol.optimize_geometry(coordinates="cartesian", max_gradient=1e-6, rms_gradient=1e-6)
    if not opt.converged:
        raise RuntimeError(opt.message)
    hessian = getHessian(qc, "korny_water.hess", makeXYZ(atoms, mol.q))
    modes, _, _ = getNormalmode(mol.mass, hessian, q_eq=mol.q)
    frequencies = np.array(modes)*AU_ANGULAR_FREQUENCY_TO_CM1
    print("Harmonic frequencies (cm^-1)", frequencies)
    # Give the two hydrogens equal and opposite initial momenta in atomic units.
    mol.p[3], mol.p[6] = .5, -.5
    initial = mol.get_energy()[-1]
    mol.run_trajectory(integrator="verlet", timestep=.1, maxstep=100, iprint=10, Rstop=5.)
    final = mol.get_energy()[-1]
    print("Final minus initial NVE energy (Hartree)", final-initial)
    return scan, opt, frequencies, final-initial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dispersion", choices=["off", "ts", "d3"], default="off")
    parser.add_argument("--volumes", type=Path, help="Hirshfeld-volume checkpoint for TS")
    args = parser.parse_args()
    run(args.checkpoint, args.dispersion, args.volumes)
