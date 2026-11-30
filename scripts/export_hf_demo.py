"""Export a standalone static Space from frozen S0 and meshb coefficients; no new FEM or training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.direct_surrogate3d import verify_saved_comparison, read, features, verify_hash
from scripts.transfer_model3d import load_cases, ConditionalMeshModel, predict
from scripts.portable_student3d import bank_info
from meshb3d.geometry import Problem3D

PORTABLE_SHA256='9fc23eeaad693ebc14d6fe9ed71f5432ac433f016a3514ceebe9fe72b6cb9c83'


def verify_meshb_identity(root,bank,portable):
    verify_hash(root/'runs/holdout_f1/portable_students.json',PORTABLE_SHA256)
    verify_hash(root/'scripts/transfer_model3d.py',portable['model_source'])
    verify_hash(root/'runs/holdout_f1/queries.json',portable['queries'])
    if bank_info(bank)!=portable['bank']:
        raise ValueError('Training templates or geometry differ from frozen meshb model')
    freeze=read(root/'runs/holdout_f1/freeze.json')
    if portable['models']['improved_0']['original']!=freeze['models']['improved_0']:
        raise ValueError('Live metric and recorded FEM model do not match')


def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def export(out):
    generated=('models.json','meshb.json','examples.json','templates.bin','manifest.json')
    if any((out/name).exists() for name in generated):
        raise ValueError('Generated assets already exist; export into a fresh directory')
    source=ROOT/'runs/surrogate_s0_verified'
    report=verify_saved_comparison(source)
    trained=read(source/'models.json')
    keep=set([trained['best_ridge'],*trained['best_mlp']])
    models=dict(x_scale=trained['x_scale'],y_scale=trained['y_scale'],selected=trained['selected'],
        best_ridge=trained['best_ridge'],best_mlp=trained['best_mlp'],
        candidates=[{k:r[k] for k in ('name','family','seed','parameter_count','model')} for r in trained['candidates'] if r['name'] in keep])
    train_x=np.array([features(r['problem']) for k,r in trained['data'].items() if k in trained['train_keys']])
    models['training_range']=dict(min=train_x.min(0).tolist(),max=train_x.max(0).tolist())
    ids=sorted({int(k.split('_')[0]) for k in trained['train_keys']})
    bank=load_cases(ROOT/'runs/nonlinear_transfer',ids,True,ROOT/'runs/transfer_updates')
    portable=read(ROOT/'runs/holdout_f1/portable_students.json')
    verify_meshb_identity(ROOT,bank,portable)
    metric=portable['models']['improved_0']['metric']
    data=np.stack([r['labels']['improved'] for r in bank.values()]).astype('<f4')
    spec=dict(dims=list(data.shape[1:]),metric=metric,model_seed=0,
        dtype='float32 little endian',templates=[dict(key=k,problem=json.loads(r['prob'].to_json())) for k,r in bank.items()],
        output='Relative log edge length, zero domain mean; not a tetrahedral mesh or stress field')
    examples={k:dict(problem=r['problem'],truth=r['truth'],group=r['group'],methods={m:dict(prediction=v['prediction'],errors=v['errors'])
        for m,v in r['methods'].items() if m!='strong_amr'}) for k,r in report['cases'].items()}
    physics=report['cost']['physics_task_elapsed_seconds']
    costs=dict(training_reference_task_seconds=physics['training_reference'],validation_reference_task_seconds=physics['validation_reference'],
        meshb_preparation_task_seconds=report['cost']['recorded_campaign_task_seconds'],
        final_candidate_fitting_seconds=report['timing']['all_candidate_fit_seconds'],
        all_recorded_fitting_seconds=report['timing']['all_recorded_fit_attempt_seconds'],new_fem_seconds=0,
        deployment=report['deployment'],timing_caveat='Direct predictions measured on CPU; FEM deployment is archived same-machine task elapsed time, not a matched serial benchmark.')
    payload=dict(examples=examples,summary=report['summary'],cost=costs,
        fixed_physics=dict(width=2.,height=1.,thickness=.4,young_modulus=1.,poisson=.3,traction_magnitude=.012,
                           material='compressible neo-Hookean',clamp='left face',load='right face nominal traction',units='nondimensional'))
    out.mkdir(parents=True,exist_ok=True)
    save(out/'models.json',models);save(out/'meshb.json',spec);save(out/'examples.json',payload)
    (out/'templates.bin').write_bytes(data.tobytes())
    model=ConditionalMeshModel().cpu()
    model.load_state_dict({'metric':torch.tensor(metric,dtype=torch.float32)})
    checks=[]
    torch.set_num_threads(1)
    for key,r in report['cases'].items():
        prob=Problem3D.from_dict(r['problem'])
        field=predict(model,bank,dict(seed=prob.seed,prob=prob),'improved',torch.device('cpu'))
        checks.append(dict(key=key,values=field.astype(float).ravel().tolist()))
    manifest=dict(schema_version=1,license='MIT',source_commit='baf2892dedbd74afafce52cdb642b6abc91e6b71',
        source_models_sha256=hashlib.sha256((source/'models.json').read_bytes()).hexdigest(),
        files={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in generated if name!='manifest.json'},
        query_count=48,training_shapes=10,training_cases=20,validation_shapes=2,
        meshb_browser_max_abs_tolerance=2e-5,direct_browser_max_rel_tolerance=2e-5,
        evaluation='Previously inspected cohort; developmental comparison. No new FEM runs in browser.')
    save(out/'manifest.json',manifest)
    return checks


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'spaces/meshb')
    p.add_argument('--verification-out',type=Path,default=ROOT/'runs/hf_demo_checks')
    args=p.parse_args()
    checks=export(args.out)
    args.verification_out.mkdir(parents=True,exist_ok=True)
    save(args.verification_out/'meshb_cpu.json',checks)
    print(f'Exported {len(checks)} cases and live model assets to {args.out}')
