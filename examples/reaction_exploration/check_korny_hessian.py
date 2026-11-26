"""Compare Smite's analytic Korny-H Hessian against central differences of forces."""
import argparse
import json
from pathlib import Path

import numpy as np

from optimizer.reaction_neb import read_xyz
from qchem_interfaces.pesrun import PES_Force, PES_Hessian, _calculator
from utils.constants import ANGSTROM_TO_BOHR


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('qcinput', type=Path)
    p.add_argument('reactant', type=Path)
    p.add_argument('network', type=Path)
    args = p.parse_args()
    qc = json.loads(args.qcinput.read_text())
    symbols, reactant = read_xyz(args.reactant)
    network = json.loads(args.network.read_text())
    if network['symbols'] != list(symbols) or not network['edges']:
        raise ValueError('Supply a network with verified saddles and the same atom order')
    if not callable(getattr(_calculator(qc), 'hessian', None)):
        raise ValueError('Select an analytic Korny-H Hessian checkpoint')
    geometries = [('reactant', reactant)]
    geometries.extend((f'TS {i}', edge['saddle']['positions_A']) for i, edge in enumerate(network['edges']))
    for name, positions in geometries:
        q = np.asarray(positions).ravel() * ANGSTROM_TO_BOHR
        analytic = PES_Hessian(q, symbols, qc)
        step = 0.0002  # bohr
        columns = []
        for direction in np.eye(q.size):
            plus = PES_Force(q + step * direction, symbols, qc)
            minus = PES_Force(q - step * direction, symbols, qc)
            columns.append((minus - plus) / (2 * step))
        numeric = np.column_stack(columns)
        np.testing.assert_allclose(analytic, analytic.T, atol=1e-8, rtol=0)
        np.testing.assert_allclose(analytic, numeric, atol=2e-5, rtol=0)
        print(f'{name}: {np.max(np.abs(analytic - numeric)):.3g} Hartree/bohr² max absolute difference')


if __name__ == '__main__':
    main()
