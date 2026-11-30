"""S0: a small direct-response pilot using archived nonlinear references, with no FEM runs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTPUTS = ('peak', 'energy', 'tip_x', 'tip_y', 'tip_z')
ERRORS = ('peak', 'energy', 'tip')
VALID = ('100100_0', '100100_1', '100101_0', '100101_1')
EPOCHS = 1000


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_hash(path, expected):
    data = Path(path).read_bytes().replace(b'\r\n', b'\n')
    if expected not in {hashlib.sha256(v).hexdigest() for v in (data, data.replace(b'\n', b'\r\n'))}:
        raise ValueError('Fingerprint mismatch: '+str(path))


def features(prob):
    layout = prob['layout']
    if len(layout['holes']) != 2 or layout['notches']:
        raise ValueError('S0 supports the registered two-hole geometry only')
    arr = np.array([v for c in layout['holes'] for v in (c['cx'], c['cy'], c['r'])]
                   + [layout['load_angle'], abs(prob['tilt'])], dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('Nonfinite query features')
    return arr


def encode_targets(values, tilts):
    result = np.asarray(values, dtype=float).copy()
    if not np.isfinite(result).all() or np.any(result[:, :2] <= 0):
        raise ValueError('Invalid positive response targets')
    result[:, :2] = np.log(result[:, :2])
    result[:, 4] *= np.where(np.asarray(tilts) < 0, -1., 1.)
    return result


def decode_targets(values, tilts):
    result = np.asarray(values, dtype=float).copy()
    result[:, :2] = np.exp(result[:, :2])
    result[:, 4] *= np.where(np.asarray(tilts) < 0, -1., 1.)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite direct prediction')
    return result


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train):
        return cls(np.mean(train, axis=0), np.maximum(np.std(train, axis=0), 1e-12))

    def transform(self, values):
        return (np.asarray(values)-self.mean)/self.scale

    def inverse(self, values):
        return np.asarray(values)*self.scale+self.mean

    def record(self):
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist())


def assert_disjoint(*collections):
    sets = [{key.split('_')[0] for key in c} for c in collections]
    if any(a & b for i, a in enumerate(sets) for b in sets[i+1:]):
        raise ValueError('Overlapping physical shape between data splits')


def response_errors(pred, ref):
    p, r = np.asarray(pred), np.asarray(ref)
    if np.any(r[:, :2] <= 0) or np.any(np.linalg.norm(r[:, 2:], axis=1) <= 0):
        raise ValueError('Zero or invalid reference denominator')
    return np.column_stack((abs(p[:, 0]/r[:, 0]-1), abs(p[:, 1]/r[:, 1]-1),
        np.linalg.norm(p[:, 2:]-r[:, 2:], axis=1)/np.linalg.norm(r[:, 2:], axis=1)))


def row_values(row):
    return np.array([row['peak'], row['energy'], *row['tip']], dtype=float)


def fit_ridge(x, y, alpha):
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.diag([0.] + [alpha]*x.shape[1])
    return np.linalg.solve(design.T@design+penalty, design.T@y)


def ridge_predict(model, x):
    return np.column_stack((np.ones(len(x)), x))@np.asarray(model)


def fit_mlp(x, y, seed, decay):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 5))
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=decay)
    tx, ty = (torch.tensor(a, dtype=torch.float32) for a in (x, y))
    history = []
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = (model(tx)-ty).square().mean()
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0 or epoch == EPOCHS-1:
            history.append(dict(epoch=epoch+1, loss=float(loss.detach())))
    return model.eval(), history


def model_predict(spec, x):
    if spec['kind'] == 'ridge':
        return ridge_predict(spec['weights'], x)
    values = np.asarray(x, dtype=np.float32)
    for layer in spec['layers']:
        values = values@np.asarray(layer['weight'], dtype=np.float32).T+np.asarray(layer['bias'], dtype=np.float32)
        if layer['activation'] == 'tanh':
            values = np.tanh(values)
    return values


def predict_problem(bundle, problem):
    xs = Standardizer(**{k: np.array(v) for k, v in bundle['x_scale'].items()})
    ys = Standardizer(**{k: np.array(v) for k, v in bundle['y_scale'].items()})
    x = xs.transform(features(problem)[None, :])
    return decode_targets(ys.inverse(model_predict(bundle['model'], x)), [problem['tilt']])[0]


def archive_reference(folder, problem):
    manifest_path = folder/'data.json'
    manifest, ref = read(manifest_path), read(folder/'reference.json')
    if not manifest.get('complete') or not manifest.get('valid') or not ref['decision']['passed']:
        raise ValueError('Uncertified reference: '+str(folder))
    if manifest['config']['problem'] != problem or ref['problem'] != problem:
        raise ValueError('Mismatched reference geometry: '+str(folder))
    verify_hash(folder/'reference.json', manifest['reference_hash'])
    level = str(ref['ref_levels'][-1])
    return row_values(ref['solves'][level]), dict(path=str(folder/'reference.json'), sha256=sha(folder/'reference.json'),
        level=int(level), seconds=sum(v['mesh_and_solve_seconds'] for v in ref['solves'].values()))


def extract_training(study):
    manifest_path = study/'runs/holdout_f1/models/improved_0/training.json'
    frozen = read(manifest_path)
    keys = list(frozen['config']['training'])
    if len(keys) != 20:
        raise ValueError('S0 requires the frozen S2 twenty-case bank')
    out = {}
    for key in keys+list(VALID):
        folder = study/'runs/nonlinear_transfer'/key
        prob = read(folder/'data.json')['config']['problem']
        if key in keys and json.loads(frozen['config']['training_problems'][key]) != prob:
            raise ValueError('Changed frozen training problem')
        truth, receipt = archive_reference(folder, prob)
        out[key] = dict(problem=prob, truth=truth.tolist(), receipt=receipt)
    assert_disjoint(keys, VALID)
    return keys, out, dict(path=str(manifest_path), sha256=sha(manifest_path))


def training_candidates(keys, data):
    train, valid = [data[k] for k in keys], [data[k] for k in VALID]
    x = np.array([features(r['problem']) for r in train])
    y = encode_targets([r['truth'] for r in train], [r['problem']['tilt'] for r in train])
    xs, ys = Standardizer.fit(x), Standardizer.fit(y)
    x, y = xs.transform(x), ys.transform(y)
    vx = xs.transform([features(r['problem']) for r in valid])
    vy = np.array([r['truth'] for r in valid])
    tilts = [r['problem']['tilt'] for r in valid]
    candidates = []
    for alpha in (.1, 1., 10.):
        started = time.perf_counter()
        weights = fit_ridge(x, y, alpha)
        elapsed = time.perf_counter()-started
        spec = dict(kind='ridge', weights=weights.tolist())
        pred = decode_targets(ys.inverse(model_predict(spec, vx)), tilts)
        err = response_errors(pred, vy)
        candidates.append(dict(name=f'ridge_{alpha:g}', family='ridge', seed=None, alpha=alpha,
            model=spec, training_seconds=elapsed, parameter_count=int(weights.size),
            validation_mean_errors=err.mean(0).tolist(), selection_score=float(err.sum(1).mean())))
    for decay in (.001, .01):
        for seed in range(3):
            started = time.perf_counter()
            model, history = fit_mlp(x, y, seed, decay)
            elapsed = time.perf_counter()-started
            layers = [dict(weight=m.weight.detach().numpy().tolist(), bias=m.bias.detach().numpy().tolist(),
                           activation='linear' if i == 4 else 'tanh')
                      for i, m in enumerate(model) if isinstance(m, nn.Linear)]
            spec = dict(kind='mlp', layers=layers)
            pred = decode_targets(ys.inverse(model_predict(spec, vx)), tilts)
            err = response_errors(pred, vy)
            candidates.append(dict(name=f'mlp_{decay:g}_{seed}', family='mlp', seed=seed, decay=decay,
                model=spec, training_seconds=elapsed, parameter_count=sum(p.numel() for p in model.parameters()),
                validation_mean_errors=err.mean(0).tolist(), selection_score=float(err.sum(1).mean()), history=history))
    best_ridge = min((v for v in candidates if v['family'] == 'ridge'), key=lambda v: v['selection_score'])['name']
    decay = min((.001, .01), key=lambda d: np.mean([v['selection_score'] for v in candidates if v.get('decay') == d]))
    chosen_mlp = [v['name'] for v in candidates if v.get('decay') == decay]
    ridge_score = next(v['selection_score'] for v in candidates if v['name'] == best_ridge)
    mlp_score = np.mean([v['selection_score'] for v in candidates if v['name'] in chosen_mlp])
    chosen = [best_ridge] if ridge_score <= mlp_score else chosen_mlp
    return dict(x_scale=xs.record(), y_scale=ys.record(), candidates=candidates,
                best_ridge=best_ridge, best_mlp=chosen_mlp, selected=chosen,
                selection_rule='minimum validation mean of peak+energy+vector-tip relative errors; MLP averaged over seeds')


def timing(bundle, problems, repeats=200):
    for _ in range(10):
        predict_problem(bundle, problems[0])
    observations = []
    for i in range(repeats):
        begin = time.perf_counter()
        predict_problem(bundle, problems[i % len(problems)])
        observations.append(time.perf_counter()-begin)
    return dict(mean=float(np.mean(observations)), median=float(np.median(observations)),
        p95=float(np.percentile(observations, 95)), n=repeats,
        includes='feature extraction, scaling, CPU prediction, inverse transform; no process startup or file IO')


def prep_cost(study, train_keys, records):
    train = [read(study/'runs/nonlinear_transfer'/k/'data.json') for k in train_keys]
    valid = [read(study/'runs/nonlinear_transfer'/k/'data.json') for k in VALID]
    physics = dict(training_reference=sum(v['source_reference_seconds'] for v in train),
        training_amr=sum(v['source_amr_seconds'] for v in train),
        training_candidate_search=sum(v['candidate_seconds'] for v in train),
        validation_reference=sum(v['source_reference_seconds'] for v in valid),
        validation_amr=sum(v['source_amr_seconds'] for v in valid))
    for key in train_keys:
        row = read(study/'runs/nonlinear_transfer'/key/'data.json')
        if abs(row['source_reference_seconds']-records[key]['receipt']['seconds']) > 1e-6:
            raise ValueError('Reference cost mismatch')
    primary_keys = [k for k in train_keys if int(k.split('_')[0]) not in (3000, 3001)]
    physics['self_improvement_solves'] = sum(v['mesh_and_solve_seconds'] for k in primary_keys
        for v in read(study/'runs/transfer_updates'/k/'update.json')['steps'])
    physics['validation_additional_fem'] = sum(v['mesh_and_solve_seconds']
        for round_name in ('transfer_s1', 'transfer_s2') for k in VALID
        for name, v in read(study/'runs'/round_name/'fem'/k/'result.json')['solves'].items()
        if name not in ('amr0', 'amr3', 'amr10'))
    learning = {}
    for path in sorted((study/'runs/transfer_updates/folds').glob('*/training.json')):
        row = read(path)
        learning[str(path.relative_to(study))] = row['training_seconds']+sum(p['seconds'] for p in row['predictions'].values())
    for round_name in ('transfer_s1', 'transfer_s2'):
        for path in sorted((study/'runs'/round_name).glob('*/training.json')):
            row = read(path)
            learning[str(path.relative_to(study))] = row['training_seconds']+sum(p['seconds'] for p in row['predictions'].values())
    return dict(physics_task_elapsed_seconds=physics, archived_learning_and_prediction_elapsed_seconds=learning,
        recorded_campaign_task_seconds=sum(physics.values())+sum(learning.values()),
        warning='Summed task elapsed receipts, not CPU utilization or end-to-end wall time; learning used CUDA.',
        direct_minimum_reference_task_seconds=physics['training_reference']+physics['validation_reference'])


def score_archive(study, queries, predicted):
    cases = {}
    for key, prob in queries.items():
        truth, receipt = archive_reference(study/'runs/holdout_f1/data'/key, prob)
        folder = study/'runs/holdout_f1/models/fem'/key
        result = read(folder/'result.json')
        if result['config']['problem'] != prob or not result['valid'] or result.get('failures'):
            raise ValueError('Invalid matched meshb result: '+key)
        verify_hash(study/'runs/holdout_f1/data'/key/'data.json', result['config']['data'])
        records = {}
        for name in ('geometry', 'amr3', 'amr10', 'improved_0', 'improved_1', 'improved_2'):
            row = result['solves'][name]
            if abs(row['elements']-5000) > 250:
                raise ValueError('Archived element budget differs')
            records[name] = dict(prediction=row_values(row).tolist(),
                errors=response_errors(row_values(row)[None, :], truth[None, :])[0].tolist(),
                seconds=row.get('total_amr_seconds', row['mesh_and_solve_seconds'])+row.get('inference_seconds', 0.))
        for name, values in predicted[key].items():
            p = np.array(values)
            records[name] = dict(prediction=values, errors=response_errors(p[None, :], truth[None, :])[0].tolist())
        cases[key] = dict(problem=prob, truth=truth.tolist(), reference=receipt,
            baseline_receipt=dict(path=str(folder/'result.json'), sha256=sha(folder/'result.json')),
            group=('in' if prob['seed'] < 900000 else 'out')+'_angle_'+('in' if key.endswith('_0') else 'out'),
            methods=records)
    return cases


def aggregate(cases, methods):
    report = {}
    for group in ['all']+sorted({r['group'] for r in cases.values()}):
        subset = [r for r in cases.values() if group == 'all' or r['group'] == group]
        entries = {}
        for label, members in methods.items():
            err = np.array([[r['methods'][m]['errors'] for m in members] for r in subset])
            signed_peak = np.array([[r['methods'][m]['prediction'][0]/r['truth'][0]-1 for m in members] for r in subset])
            entries[label] = dict(n_cases=len(subset), n_models=len(members),
                mean=err.mean(axis=(0, 1)).tolist(), median=np.median(err.mean(axis=1), axis=0).tolist(),
                worst=err.max(axis=(0, 1)).tolist(), per_seed_mean=err.mean(axis=0).tolist(),
                peak_underestimate_gt_10pct=float(np.mean(signed_peak < -.1)),
                joint_pass_count={str(t):float(np.all(err <= t, axis=2).sum(axis=0).mean()) for t in (.05,.1,.2)},
                joint_pass_count_per_seed={str(t):np.all(err <= t, axis=2).sum(axis=0).tolist() for t in (.05,.1,.2)})
        report[group] = entries
    return report


def verify_saved_comparison(out):
    frozen, predictions, results = (read(out/name) for name in ('models.json','predictions.json','results.json'))
    if sha(out/'models.json') != predictions['models_sha256'] or sha(out/'models.json') != results['models_sha256']:
        raise ValueError('Saved model fingerprint mismatch')
    if set(predictions['values']) != set(results['cases']):
        raise ValueError('Prediction case coverage changed')
    specs = {v['name']:dict(model=v['model'],x_scale=frozen['x_scale'],y_scale=frozen['y_scale']) for v in frozen['candidates']}
    for key,row in results['cases'].items():
        if predictions['queries'][key] != row['problem']:
            raise ValueError('Saved query mismatch')
        for name,values in predictions['values'][key].items():
            replay=predict_problem(specs[name],row['problem'])
            if not np.allclose(replay,values,rtol=1e-12,atol=1e-14):
                raise ValueError('Saved direct prediction changed')
            if row['methods'][name]['prediction'] != values:
                raise ValueError('Scored prediction differs from saved output')
        for method in row['methods'].values():
            expected=response_errors(np.array(method['prediction'])[None,:],np.array(row['truth'])[None,:])[0]
            if not np.allclose(expected,method['errors'],rtol=1e-12,atol=1e-14):
                raise ValueError('Saved error differs from prediction')
    if aggregate(results['cases'],results['method_members']) != results['summary']:
        raise ValueError('Saved summary differs from individual cases')
    return results


def write_report(out):
    result = verify_saved_comparison(out)
    summary = result['summary']
    lines = ['# S0 direct-response comparison (development pilot)', '',
        'Errors are relative response errors, not energy-norm errors. Values average individual model errors, not ensemble outputs.',
        'direct_selected is chosen on validation only. strong_amr is a reference-selected accuracy oracle, excluded from deployment timing; amr10 is a fixed deployable setting.', '',
        '| Group | Method | Peak error % | Energy error % | Tip-vector error % | Joint <=10% / cases |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for group, methods in summary.items():
        for name, stats in methods.items():
            p,e,t = np.array(stats['mean'])*100
            lines.append(f"| {group} | {name} | {p:.2f} | {e:.2f} | {t:.2f} | {stats['joint_pass_count']['0.1']:g}/{stats['n_cases']} |")
    cost = result['cost']
    lines += ['', '## Preparation and deployment', '',
        f"Recreating training references: {cost['physics_task_elapsed_seconds']['training_reference']:.2f} task-seconds.",
        f"Validation references: {cost['physics_task_elapsed_seconds']['validation_reference']:.2f} task-seconds.",
        f"Archived meshb full preparation campaign: {cost['recorded_campaign_task_seconds']:.2f} summed task-seconds (mixed physics and CUDA learning).",
        f"New direct-model candidate fitting: {result['timing']['all_candidate_fit_seconds']:.4f} CPU elapsed seconds; pipeline before evaluation: {result['timing']['pre_evaluation_seconds']} seconds (null means unrecorded in the initial receipt).",
        f"Including recorded earlier implementation attempts: {result['timing']['all_recorded_fit_attempt_seconds']:.4f} CPU fit seconds; this includes every saved candidate, not just the selected model.",
        'Existing-reference reuse generated zero new FEM data; it does not erase the historical reference cost.', '',
        '| Method | Warm deployment per load case (ms) |', '| --- | ---: |']
    for name, row in result['deployment'].items():
        lines.append(f"| {name} | {row['mean']*1000:.4f} |")
    lines += ['', 'The direct timings are measured in this run. FEM timings are archived concurrent-study task elapsed receipts, not a new controlled serial benchmark.',
        'The cohort was already inspected in earlier studies. This is a small scalar-response baseline, not a comparison against all neural operators.',
        'Preparation break-even is not claimed: compute resource types differ and common per-case accuracy is not guaranteed.', '']
    (out/'table.md').write_text('\n'.join(lines), encoding='utf-8')
    plot_report(out, result)


def plot_report(out, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'sans-serif', 'font.size':10})
    fig, axes = plt.subplots(1, 3, figsize=(13,4.5))
    labels = ['direct_selected', 'direct_mlp', 'direct_ridge', 'meshb', 'geometry', 'strong_amr']
    names = ['Direct selected','Direct MLP','Direct ridge','meshb + FEM','Geometry + FEM','Stress AMR']
    markers = ['o','s','^','D','v','x']
    for col, metric in enumerate(('Peak stress', 'Strain energy', 'Tip displacement')):
        ax = axes[col]
        for j,(label,name,marker) in enumerate(zip(labels,names,markers)):
            means = np.array(result['summary']['all'][label]['per_seed_mean'])[:,col]*100
            ax.scatter(means, np.full(len(means),j), marker=marker, color='black', s=35)
            ax.plot([means.min(),means.max()],[j,j], color='black', lw=1)
        ax.set_yticks(range(len(names)), names if col == 0 else ['']*len(names))
        ax.invert_yaxis()
        ax.set_xlabel('Mean relative error (%) — lower is better')
        ax.set_title(metric)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x', alpha=.2)
    fig.suptitle('S0: 20 training cases, 48 previously scored queries; dots = model seeds', fontsize=12)
    fig.tight_layout()
    fig.savefig(out/'comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    groups = ['in_angle_in', 'in_angle_out', 'out_angle_in', 'out_angle_out']
    group_names = ['Near shape\nNear load', 'Near shape\nNew load', 'New shape\nNear load', 'New shape\nNew load']
    for col, title in enumerate(('Peak stress', 'Strain energy', 'Tip displacement')):
        ax=axes[col]
        for name, label, marker, line in [('direct_selected','Direct (validation selected)','o','--'),
                                         ('direct_mlp','Direct MLP','s',':'),('meshb','meshb + FEM','D','-')]:
            y=[100*result['summary'][g][name]['mean'][col] for g in groups]
            ax.plot(range(4),y,marker=marker,linestyle=line,color='black',label=label)
        ax.set_xticks(range(4),group_names,fontsize=8)
        ax.set_ylabel('Mean relative error (%)')
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Previously scored cohort: 12 load cases per group; lower is better',fontsize=12)
    fig.tight_layout()
    fig.savefig(out/'conditions.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

    cost=result['cost']
    fig, axes=plt.subplots(1,2,figsize=(10,4.2))
    shared=cost['direct_minimum_reference_task_seconds']/3600
    campaign=cost['recorded_campaign_task_seconds']/3600
    axes[0].barh([0,1],[shared,shared],color='0.7',label='Training + validation reference solves')
    axes[0].barh([1],[campaign-shared],left=[shared],color='0.25',label='Other meshb recorded preparation')
    axes[0].set_yticks([0,1],['Direct: reference component','meshb: recorded campaign'])
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Summed task-hours (not parallel wall time)')
    axes[0].set_title('Preparing data from scratch')
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,-.45),fontsize=8,frameon=False)
    labels=['direct_selected','direct_mlp','meshb','geometry','amr10']
    times=[result['deployment'][n]['mean']*1000 for n in labels]
    axes[1].scatter(times,range(5),color='black')
    axes[1].set_xscale('log')
    axes[1].set_yticks(range(5),['Direct selected','Direct MLP','meshb + FEM','Geometry + FEM','AMR weight 10'])
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Warm ms per load case (log scale)')
    axes[1].set_title('Deployment: current direct / archived FEM')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Direct fits take seconds; reference generation dominates both preparations',fontsize=11)
    fig.tight_layout()
    fig.savefig(out/'cost.png',dpi=180,bbox_inches='tight')
    plt.close(fig)


def run(study, out, score_frozen=False, prior_models=()):
    started = time.perf_counter()
    torch.set_num_threads(1)
    if score_frozen:
        frozen = read(out/'models.json')
        keys, records, manifest = extract_training(study)
        if (frozen['train_keys'] != keys or frozen['data'] != records or frozen['training_manifest'] != manifest
                or frozen['protocol_sha256'] != sha(ROOT/'docs/surrogate_pilot_protocol.md')):
            raise ValueError('Frozen training evidence changed')
        if (out/'results.json').exists():
            raise ValueError('Completed output exists; use --report-only')
        trained = frozen
        prep_seconds = frozen.get('pre_evaluation_seconds')
    else:
        if out.exists():
            raise ValueError('Use a fresh output directory; --score-frozen resumes scoring after a failed attempt')
        out.mkdir(parents=True)
        keys, records, manifest = extract_training(study)
        trained = training_candidates(keys, records)
        prep_seconds = time.perf_counter()-started
        frozen = dict(protocol_sha256=sha(ROOT/'docs/surrogate_pilot_protocol.md'), source_sha256=sha(__file__),
            train_keys=keys, validation_keys=list(VALID), data=records, training_manifest=manifest,
            python=sys.version, torch=torch.__version__, numpy=np.__version__, platform=platform.platform(),
            pre_evaluation_seconds=prep_seconds, **trained)
        write(out/'models.json', frozen)
        (out/'experiment_source.py').write_bytes(Path(__file__).read_bytes())
    # Query references and FEM answers are opened only after selection has been saved.
    queries = read(study/'runs/holdout_f1/queries.json')
    if len(queries) != 48:
        raise ValueError('Expected 48 archived evaluation queries')
    assert_disjoint(keys, VALID, queries)
    chosen = set([trained['best_ridge'], *trained['best_mlp'], *trained['selected']])
    bundles = {r['name']:dict(model=r['model'], x_scale=trained['x_scale'], y_scale=trained['y_scale'])
               for r in trained['candidates'] if r['name'] in chosen}
    predictions = {k:{n:predict_problem(b,prob).tolist() for n,b in bundles.items()} for k,prob in queries.items()}
    write(out/'predictions.json', dict(models_sha256=sha(out/'models.json'), values=predictions, queries=queries))
    deploy = {n:timing(b,list(queries.values())) for n,b in bundles.items()}
    cases = score_archive(study,queries,predictions)
    for row in cases.values():
        best = min(('amr3','amr10'),key=lambda n:row['methods'][n]['errors'][0])
        row['methods']['strong_amr'] = row['methods'][best]
        row['strong_amr'] = best
    methods = dict(direct_selected=trained['selected'], direct_ridge=[trained['best_ridge']],
        direct_mlp=trained['best_mlp'],meshb=[f'improved_{s}' for s in range(3)],
        geometry=['geometry'],amr10=['amr10'],strong_amr=['strong_amr'])
    summary = aggregate(cases,methods)
    deployment = {name:dict(mean=float(np.mean([deploy[m]['mean'] for m in members])))
                  for name,members in methods.items() if name.startswith('direct')}
    for name in ('meshb','geometry','amr10'):
        deployment[name] = dict(mean=float(np.mean([r['methods'][m]['seconds'] for r in cases.values() for m in methods[name]])))
    costs = prep_cost(study, keys, records)
    prior_receipts=[]
    for path in prior_models:
        row=read(path)
        prior_receipts.append(dict(path=str(path),sha256=sha(path),
            candidate_fit_seconds=sum(v['training_seconds'] for v in row['candidates'])))
    result = dict(stage='development pilot on previously inspected cohort', protocol_sha256=frozen['protocol_sha256'],
        source_sha256=frozen['source_sha256'], scoring_source_sha256=sha(__file__), models_sha256=sha(out/'models.json'),
        train_keys=keys, validation_keys=list(VALID), selected=trained['selected'], output_order=OUTPUTS,
        error_order=ERRORS, cases=cases, method_members=methods, summary=summary, deployment=deployment, inference_measurements=deploy,
        cost=costs, timing=dict(all_candidate_fit_seconds=sum(v['training_seconds'] for v in trained['candidates']),
            all_recorded_fit_attempt_seconds=sum(v['training_seconds'] for v in trained['candidates'])+sum(v['candidate_fit_seconds'] for v in prior_receipts),
            prior_fit_receipts=prior_receipts, pre_evaluation_seconds=prep_seconds,
            new_reference_fem_seconds=0., total_elapsed_seconds=time.perf_counter()-started))
    write(out/'results.json',result)
    write_report(out)
    print((out/'table.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=Path('runs/surrogate_s0'))
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--score-frozen', action='store_true')
    parser.add_argument('--prior-models',type=Path,nargs='*',default=[])
    args=parser.parse_args()
    if args.report_only:
        write_report(args.out)
    else:
        run(args.study.resolve(),args.out,args.score_frozen,args.prior_models)
