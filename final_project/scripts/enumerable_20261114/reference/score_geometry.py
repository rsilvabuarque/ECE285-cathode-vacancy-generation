"""Evaluate a different teacher on exactly the frozen relaxed coordinates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import traceback

import numpy as np
from ase import Atoms

from cathode_cvae.data import sha256
from cathode_cvae.mlip.registry import MODELS
from cathode_cvae.runtime import require_compute_allocation
from run import input_arrays, write_json


def geometry_hash(numbers, positions, cell):
    h = hashlib.sha256()
    for values, dtype in ((numbers, '<i4'), (positions, '<f8'), (cell, '<f8')):
        h.update(np.ascontiguousarray(values, dtype=dtype).tobytes())
    return h.hexdigest()


def register(a):
    if a.root.exists():
        raise FileExistsError(a.root)
    source_protocol = json.loads((a.source_queue / 'protocol.json').read_text())
    source_registry = json.loads((a.source_queue / 'registry.json').read_text())
    if source_registry['protocol_sha256'] != sha256(a.source_queue / 'protocol.json'):
        raise ValueError('Source protocol changed')
    tasks = []
    for old in source_registry['tasks']:
        if old['model'] != a.source_model:
            continue
        filename = a.source_queue / 'scores' / a.source_model / (old['task_id'] + '.npz')
        if not filename.is_file() or not filename.with_suffix('.json').is_file():
            raise ValueError('Source queue is incomplete: ' + old['task_id'])
        receipt = json.loads(filename.with_suffix('.json').read_text())
        if receipt['task'] != old or receipt['output_sha256'] != sha256(filename):
            raise ValueError('Source raw task differs')
        with np.load(filename, allow_pickle=False) as z:
            status = z['status'].astype(str)
            if not np.all(status == 'converged'):
                raise ValueError('Primary cross-teacher reference requires all source endpoints converged')
            if z['structure_ids'].astype(str).tolist() != old['structure_ids']:
                raise ValueError('Source IDs disagree with original registry')
        tasks.append(dict(task_id=a.model + '_on_' + old['task_id'], model=a.model,
            source_model=a.source_model, source_npz=str(filename.resolve()),
            source_sha256=sha256(filename), source_receipt_sha256=sha256(filename.with_suffix('.json')),
            parent_npz=old['parent_npz'], parent_sha256=old['parent_sha256'],
            structure_ids=old['structure_ids']))
    if not tasks:
        raise ValueError('No source geometries registered')
    a.root.mkdir(parents=True)
    protocol = dict(status='REGISTERED_EXACT_RELAXED_GEOMETRY_SCORING',
        created_unix=time.time(), source_queue=str(a.source_queue.resolve()),
        source_registry_sha256=sha256(a.source_queue/'registry.json'),
        source_protocol_sha256=sha256(a.source_queue/'protocol.json'),
        source_model=a.source_model, model=a.model, teacher_spec=MODELS[a.model],
        source_sha256=sha256(__file__), tasks=len(tasks),
        geometries=sum(len(t['structure_ids']) for t in tasks),
        geometry='Exactly the source teacher fixed-cell final coordinates; no relaxation',
        precision='FP32 MLIP, TF32 off; source coordinates retained float64',
        parent_npz=source_protocol['parent_npz'], parent_sha256=source_protocol['parent_sha256'],
        stress='ASE tensile-positive xx yy zz yz xz xy, eV/A^3')
    write_json(a.root/'protocol.json', protocol)
    write_json(a.root/'registry.json', dict(protocol_sha256=sha256(a.root/'protocol.json'), tasks=tasks))
    (a.root/'tasks.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in tasks))
    print(json.dumps({'root': str(a.root), 'tasks': len(tasks), 'geometries': protocol['geometries']}))


def worker(a):
    import torch
    from cathode_cvae.mlip.calculators import make_calculator, evaluate
    if a.device == 'cuda' and torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible GPU required')
    protocol = json.loads((a.root/'protocol.json').read_text())
    if protocol['source_sha256'] != sha256(__file__):
        raise ValueError('Cross-geometry worker changed after registration')
    for name in ('claims', 'workers', 'scores'):
        (a.root/name).mkdir(exist_ok=True)
    (a.root/'scores'/a.model).mkdir(exist_ok=True)
    identity = f'{os.environ.get("SLURM_JOB_ID","local")}_{socket.gethostname()}_{os.getpid()}'
    calc, metadata = make_calculator(a.model, a.checkpoint, a.device, a.threads)
    metadata.update(worker=identity, source_sha256=sha256(__file__))
    write_json(a.root/'workers'/(identity+'.json'), metadata)
    parent = input_arrays(protocol['parent_npz'])
    if sha256(protocol['parent_npz']) != protocol['parent_sha256']:
        raise ValueError('Source parent changed')
    idle = time.monotonic()
    while not (a.root/'STOP').exists():
        tasks = [json.loads(s) for s in (a.root/'tasks.jsonl').read_text().splitlines() if s]
        claims = {p.name for p in (a.root/'claims').iterdir()}
        available = [t for t in tasks if t['model']==a.model and t['task_id'] not in claims]
        if not available:
            if time.monotonic()-idle >= a.idle_exit_seconds:
                break
            time.sleep(1); continue
        task = available[int.from_bytes(os.urandom(4),'little') % len(available)]
        claim = a.root/'claims'/task['task_id']
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        idle=time.monotonic(); started=time.time()
        write_json(claim/'owner.json', dict(worker=identity, task=task, started_unix=started))
        try:
            if sha256(task['source_npz']) != task['source_sha256']:
                raise ValueError('Frozen endpoint chunk changed')
            if sha256(Path(task['source_npz']).with_suffix('.json')) != task['source_receipt_sha256']:
                raise ValueError('Frozen endpoint receipt changed')
            source=input_arrays(task['source_npz']); rows=[]; forces=[]; hashes=[]
            for i,sid in enumerate(source['structure_ids'].astype(str)):
                take=source['present_parent'][i]
                atoms=Atoms(numbers=parent['numbers'][take],
                    positions=source['final_positions_parent_A'][i,take], cell=parent['cell_A'],pbc=True)
                hashes.append(geometry_hash(atoms.numbers,atoms.positions,atoms.cell.array))
                begin=time.perf_counter()
                try:
                    e,f,s=evaluate(calc,atoms)
                    padded=np.zeros((len(parent['numbers']),3));padded[take]=f;forces.append(padded)
                    rows.append(dict(structure_id=sid,status='success',energy_eV=e,
                                     stress_eV_A3=s.tolist(),seconds=time.perf_counter()-begin))
                except Exception as error:
                    forces.append(np.full((len(parent['numbers']),3),np.nan))
                    rows.append(dict(structure_id=sid,status='failed',error_type=type(error).__name__,
                                     error=str(error),seconds=time.perf_counter()-begin))
            if [r['structure_id'] for r in rows] != task['structure_ids']:
                raise ValueError('Cross-geometry IDs changed')
            output=a.root/'scores'/a.model/(task['task_id']+'.npz')
            temporary=output.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,structure_ids=source['structure_ids'],occupancy=source['occupancy'],
                source_status=source['status'],status=np.array([r['status'] for r in rows]),
                energy_eV=np.array([r.get('energy_eV',np.nan) for r in rows]),
                forces_parent_eV_A=np.asarray(forces),
                stress_eV_A3=np.array([r.get('stress_eV_A3',[np.nan]*6) for r in rows]),
                positions_parent_A=source['final_positions_parent_A'],present_parent=source['present_parent'],
                geometry_sha256=np.asarray(hashes),n_atoms=source['n_atoms'],n_Li=source['n_Li'],
                seconds=np.array([r['seconds'] for r in rows]))
            temporary.replace(output)
            write_json(output.with_suffix('.json'),dict(status='COMPLETE',task=task,worker=identity,
                rows=rows,output_sha256=sha256(output),started_unix=started,finished_unix=time.time()))
            print('SCORED',task['task_id'],len(rows),flush=True)
        except Exception as error:
            write_json(claim/'failure.json',dict(status='FAILED',error_type=type(error).__name__,
                       error=str(error),traceback=traceback.format_exc()))
            print('TASK_FAILED',task['task_id'],str(error),flush=True)


def collect(a):
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    registry=json.loads((a.root/'registry.json').read_text())
    if registry['protocol_sha256']!=sha256(a.root/'protocol.json'):
        raise ValueError('Cross-geometry protocol changed')
    protocol=json.loads((a.root/'protocol.json').read_text())
    parent=input_arrays(protocol['parent_npz'])
    if sha256(protocol['parent_npz'])!=protocol['parent_sha256']:
        raise ValueError('Reference parent changed')
    fields=['structure_ids','occupancy','source_status','status','energy_eV','forces_parent_eV_A',
            'stress_eV_A3','positions_parent_A','present_parent','geometry_sha256','n_atoms','n_Li','seconds']
    pieces=[];missing=[];failed=[]
    for task in registry['tasks']:
        file=a.root/'scores'/task['model']/(task['task_id']+'.npz')
        if not file.exists() or not file.with_suffix('.json').exists():
            missing.append(task['task_id']);continue
        receipt=json.loads(file.with_suffix('.json').read_text())
        if receipt['task']!=task or receipt['output_sha256']!=sha256(file):
            raise ValueError('Cross-geometry raw output changed')
        if sha256(task['source_npz'])!=task['source_sha256'] or sha256(Path(task['source_npz']).with_suffix('.json'))!=task['source_receipt_sha256']:
            raise ValueError('Cross-geometry original endpoint bytes changed')
        with np.load(file,allow_pickle=False) as z:d={k:z[k] for k in fields}
        if d['structure_ids'].astype(str).tolist()!=task['structure_ids']:
            raise ValueError('Cross-geometry scored identity/order differs')
        with np.load(task['source_npz'],allow_pickle=False) as z:
            if not np.array_equal(d['positions_parent_A'],z['final_positions_parent_A']):
                raise ValueError('Cross-geometry positions differ from actual source endpoint')
            if not np.array_equal(d['present_parent'],z['present_parent']) or not np.array_equal(d['occupancy'],z['occupancy']):
                raise ValueError('Cross-geometry species/presence/occupation differ')
        for i,sid in enumerate(d['structure_ids'].astype(str)):
            take=d['present_parent'][i]
            actual=geometry_hash(parent['numbers'][take],d['positions_parent_A'][i,take],parent['cell_A'])
            if actual!=str(d['geometry_sha256'][i]):raise ValueError('Cross-geometry identity hash differs')
            if d['status'][i]!='success':failed.append(sid)
            elif any(not np.isfinite(d[k][i]).all() for k in ['energy_eV','forces_parent_eV_A','stress_eV_A3']):
                raise ValueError('Successful cross-geometry score is nonfinite')
        pieces.append(d)
    if pieces:
        merged={k:np.concatenate([d[k] for d in pieces]) for k in fields}
        if len(set(merged['structure_ids'].astype(str)))!=len(merged['structure_ids']):
            raise ValueError('Repeated cross-geometry ID')
        np.savez_compressed(a.output/(protocol['model']+'_on_'+protocol['source_model']+'.npz'),**merged)
    result=dict(status='PASS' if not missing and not failed else 'INCOMPLETE_REFERENCE',
        registry_sha256=sha256(a.root/'registry.json'),protocol_sha256=sha256(a.root/'protocol.json'),
        expected=protocol['geometries'],observed=sum(len(p['structure_ids']) for p in pieces),
        missing_tasks=missing,failed_structure_ids=failed,
        scope='Exact same parent-slot coordinates/species/cell, independent frozen teacher; no structural relaxation')
    write_json(a.output/'receipt.json',result);print(json.dumps(result))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('register');r.add_argument('--root',type=Path,required=True)
    r.add_argument('--source-queue',type=Path,required=True);r.add_argument('--source-model',choices=('uma','mace'),required=True)
    r.add_argument('--model',choices=('uma','mace'),required=True)
    w=sub.add_parser('worker');w.add_argument('--root',type=Path,required=True)
    w.add_argument('--model',choices=('uma','mace'),required=True);w.add_argument('--checkpoint',required=True)
    w.add_argument('--device',default='cuda');w.add_argument('--threads',type=int,default=4)
    w.add_argument('--idle-exit-seconds',type=float,default=15)
    c=sub.add_parser('collect');c.add_argument('--root',type=Path,required=True)
    c.add_argument('--output',type=Path,required=True)
    a=p.parse_args();require_compute_allocation()
    {'register':register,'worker':worker,'collect':collect}[a.command](a)


if __name__=='__main__':
    main()
