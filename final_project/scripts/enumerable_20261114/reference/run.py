"""Registered, one-GPU fixed-cell reference relaxations with complete coverage checks.

No scheduler is created. Padded atom arrays use original parent slots and zero
for absent mobile atoms; present_parent must be applied before physical use.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import traceback

import numpy as np

from cathode_cvae.data import deletion_atoms, sha256
from cathode_cvae.mlip.registry import MODELS
from cathode_cvae.runtime import require_compute_allocation


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def input_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def register(a):
    if a.root.exists():
        raise FileExistsError(a.root)
    a.root.mkdir(parents=True)
    data = input_arrays(a.input)
    parent = input_arrays(a.parent)
    n = len(parent['target_indices'])
    occupancy = data['occupancy']
    if occupancy.ndim != 2 or occupancy.shape[1] != n or not np.isin(occupancy, [0, 1]).all():
        raise ValueError('Input occupancy differs from parent mobile sites')
    ids = data['structure_ids'].astype(str)
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated registered structure ID')
    if str(data['parent_sha256'].item()) != sha256(a.parent):
        raise ValueError('Embedded parent hash mismatch')
    stages = sorted(set(a.fmax_stages), reverse=True)
    if not stages or min(stages) <= 0 or a.chunk_size < 1:
        raise ValueError('Positive force targets and chunk size required')
    tasks = []
    for model in a.models:
        for start in range(0, len(ids), a.chunk_size):
            index = list(range(start, min(start + a.chunk_size, len(ids))))
            tasks.append(dict(task_id=f'{model}_{start:07d}', model=model,
                indices=index, structure_ids=ids[index].tolist(),
                input_npz=str(a.input.resolve()), input_sha256=sha256(a.input),
                parent_npz=str(a.parent.resolve()), parent_sha256=sha256(a.parent),
                fmax_stages_eV_A=stages, maximum_steps=a.max_steps,
                maximum_step_A=a.maxstep_A, case_wall_seconds=a.case_wall_seconds))
    protocol = dict(status='REGISTERED_FROZEN_REFERENCE_TASKS', created_unix=time.time(),
        input_sha256=sha256(a.input), parent_sha256=sha256(a.parent),
        input_npz=str(a.input.resolve()), parent_npz=str(a.parent.resolve()),
        models=a.models, structures=len(ids), tasks=len(tasks),
        geometry='canonical pristine-derived deletion; fixed cell; FIRE ionic relaxation',
        optimizer='FIRE', fmax_stages_eV_A=stages, maximum_steps=a.max_steps,
        maximum_step_A=a.maxstep_A, case_wall_seconds=a.case_wall_seconds,
        force_target_provenance='Provisional numerical force stopping levels; energy/ranking refinement is assessed separately. Force convergence does not certify a stable or global minimum.',
        frame_retention='Initial, final, force-stage endpoints and optimizer steps 1,2,4,8,16,32,64,128,256,512,1000; full energy/fmax step curves. Other force/position frames are not retained.',
        precision='MLIP FP32, TF32 disabled; ASE coordinates and collected energies float64',
        stress='ASE tensile-positive Voigt xx yy zz yz xz xy, eV/A^3',
        source_sha256=sha256(__file__), teacher_specs={m: MODELS[m] for m in a.models},
        assertion_scope='Complete finite mask-input catalogue under this relaxation protocol, not all continuous-space minima, spin states, phases or larger periodicities')
    write_json(a.root / 'protocol.json', protocol)
    write_json(a.root / 'registry.json', dict(protocol_sha256=sha256(a.root / 'protocol.json'), tasks=tasks))
    (a.root / 'tasks.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in tasks))
    print(json.dumps({'structures': len(ids), 'tasks': len(tasks), 'root': str(a.root)}))


def relax_case(calculator, parent, occupancy, task):
    from ase.optimize import FIRE
    atoms, slots = deletion_atoms(parent, occupancy)
    atoms.calc = calculator
    calculator.reset()
    started = time.perf_counter()
    full_n = len(parent['numbers'])

    def pad(value):
        result = np.zeros((full_n, 3), dtype=float)
        result[slots] = value
        return result

    def values():
        e = float(atoms.get_potential_energy())
        f = np.asarray(atoms.get_forces(), float)
        s = np.asarray(atoms.get_stress(), float)
        if not all(np.isfinite(v).all() for v in (e, f, s, atoms.positions)):
            raise ValueError('Nonfinite MLIP output or coordinates')
        return e, f, s

    e0, f0, s0 = values()
    present = np.zeros(full_n, bool)
    present[slots] = True
    curves, frames = [], []
    seen_steps = set()
    selected_steps = {0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000}
    optimizer = FIRE(atoms, logfile=None, maxstep=task['maximum_step_A'])

    def capture(force=False):
        step = optimizer.nsteps
        if time.perf_counter() - started > task['case_wall_seconds']:
            raise TimeoutError('Per-geometry wall guard reached')
        e = float(atoms.get_potential_energy())
        f = np.asarray(atoms.get_forces(), float)
        fmax = float(np.linalg.norm(f, axis=1).max())
        if not np.isfinite(e) or not np.isfinite(fmax):
            raise ValueError('Nonfinite optimization state')
        if not curves or curves[-1][0] != step:
            curves.append((step, e, fmax))
        if (force or step in selected_steps) and step not in seen_steps:
            e, f, s = values()
            frames.append(dict(step=step, energy_eV=e, positions_parent_A=pad(atoms.positions),
                               forces_parent_eV_A=pad(f), stress_eV_A3=s))
            seen_steps.add(step)

    optimizer.attach(capture, interval=1)
    stage_e, stage_f, stage_steps, stage_pass = [], [], [], []
    failure = None
    try:
        for target in task['fmax_stages_eV_A']:
            remaining = max(0, task['maximum_steps'] - optimizer.nsteps)
            optimizer.run(fmax=target, steps=remaining)
            capture(force=True)
            e, f, s = values()
            maximum = float(np.linalg.norm(f, axis=1).max())
            stage_e.append(e); stage_f.append(maximum); stage_steps.append(optimizer.nsteps)
            stage_pass.append(maximum <= target)
    except Exception as error:
        failure = dict(error_type=type(error).__name__, error=str(error),
                       traceback=traceback.format_exc())
    try:
        ef, ff, sf = values()
    except Exception:
        ef, ff, sf = np.nan, np.full((len(atoms), 3), np.nan), np.full(6, np.nan)
    if not failure:
        capture(force=True)
    elif np.isfinite(ef) and optimizer.nsteps not in seen_steps:
        # Retain the last numerically available state even when the wall/step
        # sequence failed. It remains labelled failed and never becomes truth.
        frames.append(dict(step=optimizer.nsteps, energy_eV=ef,
            positions_parent_A=pad(atoms.positions), forces_parent_eV_A=pad(ff),
            stress_eV_A3=sf))
    while len(stage_e) < len(task['fmax_stages_eV_A']):
        stage_e.append(np.nan); stage_f.append(np.nan)
        stage_steps.append(optimizer.nsteps); stage_pass.append(False)
    result = dict(initial_energy_eV=e0, initial_forces_parent_eV_A=pad(f0),
        initial_stress_eV_A3=s0, final_energy_eV=ef,
        final_positions_parent_A=pad(atoms.positions), final_forces_parent_eV_A=pad(ff),
        final_stress_eV_A3=sf, present_parent=present,
        initial_fmax_eV_A=float(np.linalg.norm(f0, axis=1).max()),
        final_fmax_eV_A=float(np.linalg.norm(ff, axis=1).max()),
        n_atoms=len(atoms), n_Li=int(occupancy.sum()), optimizer_steps=optimizer.nsteps,
        stage_energy_eV=stage_e, stage_fmax_eV_A=stage_f,
        stage_steps=stage_steps, stage_converged=stage_pass,
        status='failed' if failure else ('converged' if stage_pass[-1] else 'step_limited'),
        seconds=time.perf_counter()-started, curves=curves, frames=frames)
    if failure:
        result.update(failure)
    return result


def save_chunk(path, records, ids, occupancy, full_n, task):
    scalar = ['initial_energy_eV', 'final_energy_eV', 'initial_fmax_eV_A',
              'final_fmax_eV_A', 'seconds', 'n_atoms', 'n_Li', 'optimizer_steps']
    atoms = ['initial_forces_parent_eV_A', 'final_positions_parent_A',
             'final_forces_parent_eV_A']
    stress = ['initial_stress_eV_A3', 'final_stress_eV_A3']
    arrays = dict(structure_ids=np.asarray(ids), occupancy=occupancy,
                  status=np.array([r['status'] for r in records]))
    for key in scalar:
        arrays[key] = np.asarray([r.get(key, np.nan) for r in records])
    for key in atoms:
        arrays[key] = np.asarray([r.get(key, np.full((full_n, 3), np.nan)) for r in records])
    for key in stress:
        arrays[key] = np.asarray([r.get(key, np.full(6, np.nan)) for r in records])
    arrays['present_parent'] = np.asarray([r.get('present_parent', np.zeros(full_n, bool)) for r in records])
    for key in ['stage_energy_eV', 'stage_fmax_eV_A', 'stage_steps', 'stage_converged']:
        arrays[key] = np.asarray([r.get(key, np.full(len(task['fmax_stages_eV_A']), np.nan)) for r in records])
    frame_rows, frame_steps, frame_e, frame_p, frame_f, frame_s = [], [], [], [], [], []
    curve_rows, curve_values = [], []
    for row, record in enumerate(records):
        for frame in record.get('frames', []):
            frame_rows.append(row); frame_steps.append(frame['step']); frame_e.append(frame['energy_eV'])
            frame_p.append(frame['positions_parent_A']); frame_f.append(frame['forces_parent_eV_A'])
            frame_s.append(frame['stress_eV_A3'])
        for curve in record.get('curves', []):
            curve_rows.append(row); curve_values.append(curve)
    arrays.update(frame_row=np.asarray(frame_rows, int), frame_step=np.asarray(frame_steps, int),
        frame_energy_eV=np.asarray(frame_e),
        frame_positions_parent_A=np.asarray(frame_p).reshape(-1, full_n, 3),
        frame_forces_parent_eV_A=np.asarray(frame_f).reshape(-1, full_n, 3),
        frame_stress_eV_A3=np.asarray(frame_s).reshape(-1, 6),
        curve_row=np.asarray(curve_rows, int), curve_step_energy_fmax=np.asarray(curve_values).reshape(-1, 3))
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def worker(a):
    from cathode_cvae.mlip.calculators import make_calculator
    import torch
    if a.device == 'cuda' and torch.cuda.device_count() != 1:
        raise RuntimeError('Reference workers require exactly one visible GPU')
    for directory in ('claims', 'workers', 'scores'):
        (a.root / directory).mkdir(exist_ok=True)
    (a.root / 'scores' / a.model).mkdir(exist_ok=True)
    identity = f'{os.environ.get("SLURM_JOB_ID","local")}_{socket.gethostname()}_{os.getpid()}'
    calculator, metadata = make_calculator(a.model, a.checkpoint, a.device, a.threads)
    protocol = json.loads((a.root / 'protocol.json').read_text())
    if protocol['source_sha256'] != sha256(__file__):
        raise ValueError('Worker source differs from the prospectively registered code')
    metadata.update(worker=identity, worker_source_sha256=sha256(__file__), started_unix=time.time())
    write_json(a.root / 'workers' / (identity + '.json'), metadata)
    parents, inputs = {}, {}
    idle_since = time.monotonic()
    while not (a.root / 'STOP').exists():
        tasks = [json.loads(line) for line in (a.root / 'tasks.jsonl').read_text().splitlines() if line]
        claimed = {p.name for p in (a.root / 'claims').iterdir()}
        available = [t for t in tasks if t['model'] == a.model and t['task_id'] not in claimed]
        if not available:
            if time.monotonic() - idle_since >= a.idle_exit_seconds:
                break
            time.sleep(1)
            continue
        task = available[int.from_bytes(os.urandom(4), 'little') % len(available)]
        claim = a.root / 'claims' / task['task_id']
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        idle_since = time.monotonic()
        started = time.time()
        write_json(claim / 'owner.json', dict(worker=identity, task=task, started_unix=started))
        try:
            for key, dest in [('parent_npz', parents), ('input_npz', inputs)]:
                filename = task[key]
                expected = task[key.replace('_npz', '_sha256')]
                if filename not in dest:
                    if sha256(filename) != expected:
                        raise ValueError('Frozen input bytes changed: ' + filename)
                    dest[filename] = input_arrays(filename)
            parent = parents[task['parent_npz']]; data = inputs[task['input_npz']]
            records = []
            for index in task['indices']:
                case_started = time.perf_counter()
                try:
                    result = relax_case(calculator, parent, data['occupancy'][index], task)
                except Exception as error:
                    result = dict(status='failed', error_type=type(error).__name__, error=str(error),
                                  traceback=traceback.format_exc(), seconds=time.perf_counter()-case_started)
                records.append(result)
            ids = data['structure_ids'][task['indices']].astype(str)
            if ids.tolist() != task['structure_ids']:
                raise ValueError('Registered IDs changed')
            output = a.root / 'scores' / a.model / (task['task_id'] + '.npz')
            save_chunk(output, records, ids, data['occupancy'][task['indices']], len(parent['numbers']), task)
            clean = [{k: v for k, v in r.items() if k in ('status', 'error_type', 'error', 'traceback', 'seconds', 'optimizer_steps', 'n_atoms', 'n_Li')} for r in records]
            receipt = dict(status='COMPLETE', task=task, worker=identity,
                started_unix=started, finished_unix=time.time(), output_sha256=sha256(output), rows=clean,
                converged=sum(r['status']=='converged' for r in records),
                step_limited=sum(r['status']=='step_limited' for r in records),
                failed=sum(r['status']=='failed' for r in records))
            write_json(output.with_suffix('.json'), receipt)
            print('COMPLETE', task['task_id'], receipt['converged'], receipt['step_limited'], receipt['failed'], flush=True)
        except Exception as error:
            write_json(claim / 'failure.json', dict(status='TASK_FAILED', worker=identity,
                       error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
            print('TASK_FAILED', task['task_id'], str(error), flush=True)
    print('REFERENCE_WORKER_STOP', identity, flush=True)


def collect(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    registry = json.loads((a.root / 'registry.json').read_text())
    if registry['protocol_sha256'] != sha256(a.root / 'protocol.json'):
        raise ValueError('Reference protocol changed after registration')
    missing, failures, model_counts = [], [], {}
    inputs = {}
    fields = ['structure_ids', 'occupancy', 'status', 'initial_energy_eV', 'final_energy_eV',
        'initial_forces_parent_eV_A', 'final_positions_parent_A', 'final_forces_parent_eV_A',
        'initial_stress_eV_A3', 'final_stress_eV_A3', 'present_parent', 'initial_fmax_eV_A',
        'final_fmax_eV_A', 'n_atoms', 'n_Li', 'optimizer_steps', 'seconds', 'stage_energy_eV',
        'stage_fmax_eV_A', 'stage_steps', 'stage_converged']
    for model in sorted({t['model'] for t in registry['tasks']}):
        pieces, expected_ids = [], []
        statuses = []
        for task in registry['tasks']:
            if task['model'] != model:
                continue
            expected_ids += task['structure_ids']
            file = a.root / 'scores' / model / (task['task_id'] + '.npz')
            if not file.exists() or not file.with_suffix('.json').exists():
                missing.append(task['task_id']); continue
            receipt = json.loads(file.with_suffix('.json').read_text())
            if receipt['task'] != task or receipt['output_sha256'] != sha256(file):
                raise ValueError('Raw task/hash contract failed')
            with np.load(file, allow_pickle=False) as z:
                values = {k: z[k] for k in fields}
            if values['structure_ids'].astype(str).tolist() != task['structure_ids']:
                raise ValueError('Raw scored identity/order differs from registry')
            if task['input_npz'] not in inputs:
                if sha256(task['input_npz']) != task['input_sha256'] or sha256(task['parent_npz']) != task['parent_sha256']:
                    raise ValueError('Registered source bytes changed after scoring')
                inputs[task['input_npz']] = input_arrays(task['input_npz'])
            original = inputs[task['input_npz']]
            if not np.array_equal(values['occupancy'], original['occupancy'][task['indices']]):
                raise ValueError('Scored occupation differs from registered geometry')
            good = values['status'].astype(str) == 'converged'
            if good.any():
                finite = ['initial_energy_eV', 'final_energy_eV', 'initial_forces_parent_eV_A',
                          'final_positions_parent_A', 'final_forces_parent_eV_A',
                          'initial_stress_eV_A3', 'final_stress_eV_A3']
                if any(not np.isfinite(values[k][good]).all() for k in finite):
                    raise ValueError('Converged reference contains nonfinite values')
                if np.any(values['final_fmax_eV_A'][good] > task['fmax_stages_eV_A'][-1]):
                    raise ValueError('Converged reference fails its actual force target')
            pieces.append(values); statuses += values['status'].astype(str).tolist()
        if pieces:
            merged = {k: np.concatenate([part[k] for part in pieces]) for k in fields}
            if len(set(merged['structure_ids'].astype(str))) != len(merged['structure_ids']):
                raise ValueError('Repeated physical geometry in collected reference')
            np.savez_compressed(a.output / (model + '.npz'), **merged)
        model_counts[model] = dict(expected=len(expected_ids), observed=len(statuses),
            converged=statuses.count('converged'), step_limited=statuses.count('step_limited'),
            failed=statuses.count('failed'))
        failures += [dict(model=model, status=status) for status in statuses if status != 'converged']
    receipt = dict(status='PASS_ALL_CONVERGED' if not missing and not failures else
                   ('COMPLETE_WITH_UNCONVERGED' if not missing else 'INCOMPLETE'),
                   registry_sha256=sha256(a.root/'registry.json'),
                   protocol_sha256=sha256(a.root/'protocol.json'), missing_tasks=missing,
                   model_counts=model_counts, nonconverged_records=len(failures),
                   scope='Exact registered finite catalogue coverage; numerical stopping and physical minimum/global stability are separate')
    write_json(a.output / 'receipt.json', receipt)
    print(json.dumps(receipt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('register'); r.add_argument('--root', type=Path, required=True)
    r.add_argument('--input', type=Path, required=True); r.add_argument('--parent', type=Path, required=True)
    r.add_argument('--models', nargs='+', choices=('uma', 'mace'), default=['uma', 'mace'])
    r.add_argument('--chunk-size', type=int, default=16)
    r.add_argument('--fmax-stages', nargs='+', type=float, default=[.02])
    r.add_argument('--max-steps', type=int, default=1000); r.add_argument('--maxstep-A', type=float, default=.15)
    r.add_argument('--case-wall-seconds', type=float, default=180)
    w = sub.add_parser('worker'); w.add_argument('--root', type=Path, required=True)
    w.add_argument('--model', choices=('uma', 'mace'), required=True); w.add_argument('--checkpoint', required=True)
    w.add_argument('--device', default='cuda'); w.add_argument('--threads', type=int, default=4)
    w.add_argument('--idle-exit-seconds', type=float, default=15)
    c = sub.add_parser('collect'); c.add_argument('--root', type=Path, required=True)
    c.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); require_compute_allocation()
    {'register': register, 'worker': worker, 'collect': collect}[a.command](a)


if __name__ == '__main__':
    main()
