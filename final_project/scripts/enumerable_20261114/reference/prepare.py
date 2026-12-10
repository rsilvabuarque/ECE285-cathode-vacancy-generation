"""Prepare an ideal-parent N12/N24 exhaustive catalogue without energy access."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

from cathode_cvae.data import deletion_atoms, prepare_parent, sha256
from cathode_cvae.enumerable_reference import burnside_counts, enumerate_catalogue
from cathode_cvae.runtime import require_compute_allocation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-parent', type=Path, required=True,
                   help='Existing idealized N12 parent; labels are not read')
    p.add_argument('--sites', type=int, choices=(12, 24), required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--export-half-structures', action='store_true')
    a = p.parse_args()
    require_compute_allocation()
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    started = time.time()
    with np.load(a.source_parent, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
    if len(old['target_indices']) != 12:
        raise ValueError('Source must have exactly twelve mobile sites')
    atoms = Atoms(numbers=old['numbers'], positions=old['positions_A'],
                  cell=old['cell_A'], pbc=True).repeat((1, 1, a.sites // 12))
    a.output_dir.mkdir(parents=True)
    source = a.output_dir / f'ideal_O3_N{a.sites}.extxyz'
    write(source, atoms, format='extxyz')
    parent_path = a.output_dir / 'parent.npz'
    if a.sites == 12:
        shutil.copy2(a.source_parent, parent_path)
    else:
        prepare_parent(source, 'Li', parent_path, 1e-5)
    with np.load(parent_path, allow_pickle=False) as z:
        parent = {k: z[k] for k in z.files}
    catalogue = enumerate_catalogue(parent['permutations'])
    independent = burnside_counts(parent['permutations'])
    observed = [row['symmetry_orbits'] for row in catalogue['counts']]
    if not np.array_equal(independent, observed):
        raise AssertionError('Enumeration and independent Burnside count differ')
    expected_total, expected_half = ((87, 17) if a.sites == 12 else (66336, 10496))
    if len(catalogue['occupancy']) != expected_total or observed[a.sites // 2] != expected_half:
        raise AssertionError('Parent geometry differs from audited target action')
    ids = np.array([f'mask{a.sites}_{int(code):0{(a.sites+3)//4}x}'
                    for code in catalogue['canonical_vacancy_codes']])
    arrays = {k: v for k, v in catalogue.items() if k not in ('counts', 'raw_to_orbit')}
    arrays.update(structure_ids=ids, parent_sha256=np.array(sha256(parent_path)))
    np.savez_compressed(a.output_dir / 'orbit_representatives.npz', **arrays)
    np.save(a.output_dir / 'raw_to_orbit.npy', catalogue['raw_to_orbit'], allow_pickle=False)
    half = catalogue['n_target'] == a.sites // 2
    np.savez_compressed(a.output_dir / 'half_orbit_representatives.npz',
                       **{k: v[half] if isinstance(v, np.ndarray) and v.ndim and
                          len(v) == len(ids) else v for k, v in arrays.items()})
    if a.export_half_structures:
        export = a.output_dir / 'half_structures'
        export.mkdir()
        manifest = []
        for i in np.flatnonzero(half):
            frame, slots = deletion_atoms(parent, catalogue['occupancy'][i])
            path = export / (str(ids[i]) + '.vasp')
            write(path, frame, format='vasp', sort=True, direct=True, vasp5=True)
            manifest.append(dict(structure_id=str(ids[i]), file=str(path),
                                 sha256=sha256(path), n_atoms=len(frame),
                                 multiplicity=int(catalogue['multiplicity'][i])))
        (export / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    receipt = dict(status='PASS_COMPLETE_GEOMETRIC_CATALOGUE', sites=a.sites,
        source_parent=str(a.source_parent), source_parent_sha256=sha256(a.source_parent),
        source_repeat=(1, 1, a.sites // 12), parent_sha256=sha256(parent_path),
        operations=len(parent['permutations']), orbits=len(ids),
        half_orbits=int(half.sum()), counts=catalogue['counts'],
        independent_Burnside_counts=independent.tolist(),
        raw_mask_lookup_entries=len(catalogue['raw_to_orbit']),
        started_unix=started, finished_unix=time.time(),
        energy_labels_read=False,
        scope='Fixed idealized periodic O3 occupation catalogue; no relaxation, spin, phase, energy, or global continuous-space assertion',
        outputs={str(f.relative_to(a.output_dir)): sha256(f)
                 for f in a.output_dir.iterdir() if f.is_file()})
    (a.output_dir / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('status', 'sites', 'orbits', 'half_orbits',
                                             'operations', 'finished_unix')}))


if __name__ == '__main__':
    main()
