"""Frozen-method ten-view evaluation. No change to the completion model."""
import argparse
from copy import deepcopy
from html import escape
import json
from pathlib import Path

from ..common import ROOT, read, rows, write, sha, new_output, validate_graph
from . import referenced_world_state as model
from . import local_observation as observer

DEFAULT_PLAN = ROOT / 'qwen_edit_pano/data/referenced_validation10_20261108_001'
RATINGS = ('observation_quality', 'semantic_plausibility', 'size_height_plausibility', 'spatial_layout_plausibility', 'overall')


def check_plan(plan):
    plan = Path(plan).resolve(); meta = read(plan / 'plan.json')
    if meta.get('scheduled_views') != 10: raise ValueError('Expected the prespecified ten-view plan')
    for file, digest in meta['file_sha256'].items():
        if sha(Path(file)) != digest: raise ValueError('Frozen plan/input/model source changed: ' + file)
    model.check(Path(meta['development_run']))
    selected = rows(plan / 'inputs.jsonl')
    if len(selected) != 10 or set(r['id'] for r in selected) & set(meta['excluded_development_ids']):
        raise ValueError('Ten unique new views are required')
    if any(r['split'] != 'val' or sha(Path(r['local_rgb'])) != r['local_sha256'] for r in selected):
        raise ValueError('Validation RGB/split binding changed')
    return meta, selected


def check_root(root):
    config = read(root / 'evaluation.json'); meta, selected = check_plan(Path(config['plan']))
    if config['plan_sha256'] != sha(Path(config['plan']) / 'plan.json'): raise ValueError('Evaluation plan changed')
    suite = observer.check_run(root / 'observations')
    if [s['id'] for s in suite['scenes']] != [s['id'] for s in selected]: raise ValueError('Scheduled observations differ')
    if suite['local_model'] != meta['local_model']: raise ValueError('Observation/completion model differs from frozen run')
    return config, selected


def prepare(root, plan):
    meta, selected = check_plan(plan); root = new_output(root)
    write(root / 'evaluation.json', dict(plan=str(Path(plan).resolve()), plan_sha256=sha(Path(plan) / 'plan.json'),
        scheduled_views=len(selected), same_buildings_as_development=True, worlds_per_view=1,
        method_frozen=True, hidden_GT_used_for_generation=False, API_used=False, training_performed=False))
    # The existing observation-only entry runs only its two observation phases.
    observer.prepare(root / 'observations', Path(plan) / 'inputs.jsonl')
    write(root / 'manual_review.json', [dict(scene=s['id'], **{k: None for k in RATINGS}, notes='') for s in selected])
    check_root(root); report(root)
    return dict(status='prepared_no_model_calls', scheduled_views=len(selected), root=str(root))


def baseline(root):
    _, selected = check_root(root); source = root / 'observations'; dest = root / 'observed_baseline'
    if dest.exists():
        model.base.check(dest)
        for scene in selected:
            actual = read(dest / 'scenes' / scene['id'] / 'completion/world_01/G_diagnostic.json')
            observed = read(source / 'scenes' / scene['id'] / 'observation/qwen/observer3d/G_obs.json')
            if actual['objects'] != observed['objects']: raise ValueError('Observed-only baseline changed')
        return dict(status='existing_observed_baseline_verified')
    # Validates every scheduled observation before creating the baseline. A
    # failed observer is recorded, never replaced with a successful new image.
    model.base.prepare(dest, source)
    for scene in selected:
        folder = dest / 'scenes' / scene['id'] / 'completion'; (folder / 'world_01').mkdir(parents=True)
        observed = validate_graph(read(dest / 'scenes' / scene['id'] / 'observation/qwen/observer3d/G_obs.json'))
        state = deepcopy(observed); state.update(scope='full', world_state_ready=False, completion_scope='observed_only')
        write(folder / 'world_01/G_diagnostic.json', state)
        write(folder / 'summary.json', dict(status='observed_only', world_exported=False, new=0,
            observed=len(observed['objects']), method='immutable_observation_visualization_only', observed_preserved=True))
    return dict(status='observed_only_baseline_prepared_no_model_calls', scenes=len(selected))


def report(root):
    config, selected = check_root(root)
    manual = read(root / 'manual_review.json'); by_id = {r['scene']: r for r in manual}
    if len(by_id) != len(selected) or len(manual) != len(selected) or set(by_id) != {s['id'] for s in selected}:
        raise ValueError('Manual review must retain all ten scheduled scenes')
    for row in manual:
        if any(row.get(k) not in (None, 'pass', 'fail', 'uncertain') for k in RATINGS):
            raise ValueError('Manual ratings are null/pass/fail/uncertain')
    records = []; cards = []
    for sample in selected:
        sid = sample['id']; obs = root / 'observations/scenes' / sid / 'observation'
        phases = {}
        for phase in ('observer2d', 'observer3d'):
            p = obs / 'qwen' / phase / 'summary.json'
            phases[phase] = read(p).get('status') if p.exists() else 'not_run'
        c = root / 'worlds/scenes' / sid / 'completion'; p = c / 'summary.json'
        summary = read(p) if p.exists() else dict(status='not_run', world_exported=False, new=0)
        record = dict(scene=sid, observation_phases=phases, completion=summary, manual=by_id[sid])
        if summary.get('world_exported'):
            observed = read(obs / 'qwen/observer3d/G_obs.json')
            full = read(c / 'world_01/G_full.json'); new = full['objects'][len(observed['objects']):]
            record['observed_preserved'] = full['objects'][:len(observed['objects'])] == observed['objects']
            record['new_category_ids_eligible'] = all(str(o['category_id']['value']) in model.base.vocabulary()['categories'] for o in new)
        records.append(record)
        title = '<article><h2>' + escape(sid) + '</h2><p>' + escape(json.dumps(record, ensure_ascii=False)) + '</p>'
        image = root / 'worlds/report' / sid / 'views/overview.png'
        if image.exists():
            link = f'worlds/report/{sid}/views/'
            title += '<a href="' + link + 'index.html"><img loading="lazy" src="' + link + 'overview.png"></a>'
        else:
            title += '<img loading="lazy" src="observations/scenes/' + sid + '/observation/input.png">'
        cards.append(title + '</article>')
    result = dict(scheduled_views=10, exported_worlds=sum(bool(r['completion'].get('world_exported')) for r in records),
        manual_overall={str(k): sum(r['manual']['overall'] == k for r in records) for k in (None, 'pass', 'fail', 'uncertain')},
        same_buildings_as_development=True, method_frozen=True, records=records,
        note='Export success is not semantic/physical validity; null manual ratings are not passes.')
    write(root / 'evaluation_results.json', result)
    world_link = '<a href="worlds/index.html">观测/补全对比总页</a> · ' if (root / 'worlds/index.html').exists() else ''
    (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>固定方法：十个新验证视角</title>'
        '<style>body{font:15px/1.6 system-ui;margin:24px}img{max-width:100%}p{overflow-wrap:anywhere}article{border-top:1px solid #ccc}</style>'
        '<h1>固定方法：十个新验证视角</h1><p>同四栋房屋的新视角，不是跨房屋泛化实验。每图一个世界，不替换失败样本。'
        'before 为局部观测可视化，after 为当前固定方法补全。导出状态与人工合理性分开统计，未评分不计为通过。</p>'
        '<p>' + world_link + '<a href="manual_review.json">人工评价表</a> · '
        '<a href="evaluation_results.json">阶段与评价结果</a></p><p>' +
        escape(json.dumps({k: v for k, v in result.items() if k != 'records'}, ensure_ascii=False)) + '</p>' + ''.join(cards))
    return dict(status='report_written', scheduled_views=10, exported_worlds=result['exported_worlds'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('check-plan', 'prepare', 'check', 'baseline', 'report'))
    p.add_argument('--plan', type=Path, default=DEFAULT_PLAN); p.add_argument('--root', type=Path)
    a = p.parse_args()
    if a.action == 'check-plan': check_plan(a.plan); result = dict(status='plan_verified_no_model_calls')
    else:
        if a.root is None: p.error('--root is required')
        root = a.root.resolve()
        if a.action == 'prepare': result = prepare(root, a.plan)
        elif a.action == 'check': check_root(root); result = dict(status='prepared_evaluation_verified')
        elif a.action == 'baseline': result = baseline(root)
        else: result = report(root)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
