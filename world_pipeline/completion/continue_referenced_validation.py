"""Continue eligible observations without changing the frozen ten-view model.

The original scheduled denominator is retained. Eligibility is an input/schema
check, never a claim of observation accuracy or selection by world quality.
"""
import argparse
from copy import deepcopy
from html import escape
import json
import os
from pathlib import Path
import shutil

from ..common import ROOT, read, write, sha, new_output, validate_graph
from . import evaluate_referenced_world as original
from . import referenced_world_state as model

DEFAULT_SOURCE = ROOT / 'qwen_edit_pano/outputs/referenced_validation10_20261108_001'
META = 'continuation.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/continue_referenced_validation10.sh'


def entry_hashes():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), SCRIPT)}


def classify(source):
    """No count threshold, caption-to-box conversion, or sample replacement."""
    original.check_root(source)
    suite = read(source / 'observations/suite.json')
    records = []
    for scene in suite['scenes']:
        folder = source / 'observations/scenes' / scene['id'] / 'observation'
        phases = {}
        for phase in ('observer2d', 'observer3d'):
            p = folder / 'qwen' / phase / 'summary.json'
            phases[phase] = read(p).get('status') if p.exists() else 'not_run'
        record = dict(scene=scene['id'], observation_phases=phases)
        try:
            _, state = model.base.observations.observed_source(source / 'observations', scene)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            record.update(eligible=False, observed=None, empty_observation=None,
                          input_error=type(exc).__name__ + ': ' + str(exc))
        else:
            count = len(state['objects'])
            record.update(eligible=True, observed=count, empty_observation=count == 0,
                          input_error=None)
        records.append(record)
    return suite, records


def frozen_inputs(source):
    paths = [source / 'evaluation.json', source / 'observations/suite.json',
             source / 'observations/observation_only_run.json']
    paths.extend(p for p in (source / 'observations/scenes').rglob('*') if p.is_file())
    return {str(p): sha(p) for p in paths}


def prepare(root, source):
    source = Path(source).resolve()
    suite, records = classify(source)
    eligible = {r['scene'] for r in records if r['eligible']}
    if not eligible:
        raise ValueError('No usable observations; keep original report and diagnose the observer first')
    root = new_output(root)
    obs = root / 'eligible_observations'; obs.mkdir()
    selected = deepcopy(suite)
    selected['scenes'] = [s for s in suite['scenes'] if s['id'] in eligible]
    selected['eligibility_note'] = 'Computational input subset only; parent evaluation retains every scheduled view.'
    write(obs / 'suite.json', selected)
    for scene in selected['scenes']:
        sid = scene['id']
        shutil.copytree(source / 'observations/scenes' / sid / 'observation',
                        obs / 'scenes' / sid / 'observation')
    baseline = root / 'observed_baseline'
    model.base.prepare(baseline, obs)
    for scene in selected['scenes']:
        folder = baseline / 'scenes' / scene['id'] / 'completion'
        (folder / 'world_01').mkdir(parents=True)
        observed = validate_graph(read(baseline / 'scenes' / scene['id'] /
                                       'observation/qwen/observer3d/G_obs.json'))
        state = deepcopy(observed)
        state.update(scope='full', world_state_ready=False, completion_scope='observed_only')
        write(folder / 'world_01/G_diagnostic.json', state)
        write(folder / 'summary.json', dict(status='observed_only', world_exported=False, new=0,
            observed=len(observed['objects']), method='immutable_observation_visualization_only', observed_preserved=True))
    model.prepare(root / 'worlds', obs, baseline)
    # Copy ratings, never rewrite the source evaluation or replace failed views.
    shutil.copyfile(source / 'manual_review.json', root / 'manual_review.json')
    write(root / META, dict(source=str(source), entry_sha256=entry_hashes(),
        original_input_sha256=frozen_inputs(source), records=records,
        eligible_suite_sha256=sha(obs / 'suite.json'), scheduled_views=len(records),
        method_frozen=True, model=model.KIND, worlds_per_view=1, observer_rerun=False,
        new_observations_fabricated=False, API_used=False, training_performed=False))
    check(root)
    return report(root)


def check(root):
    meta = read(root / META)
    if meta['entry_sha256'] != entry_hashes():
        raise ValueError('Continuation entry changed; use a new output directory')
    for p, digest in meta['original_input_sha256'].items():
        if sha(p) != digest:
            raise ValueError('Original observation changed: ' + p)
    source = Path(meta['source'])
    suite, records = classify(source)
    if meta['records'] != records or meta['scheduled_views'] != len(suite['scenes']):
        raise ValueError('Original scheduled/eligible scene accounting changed')
    staged = root / 'eligible_observations'
    if sha(staged / 'suite.json') != meta['eligible_suite_sha256']:
        raise ValueError('Staged observation suite changed')
    expected = [r['scene'] for r in records if r['eligible']]
    for target in (root / 'observed_baseline', root / 'worlds'):
        actual = model.check(target) if target.name == 'worlds' else model.base.check(target)
        if [s['id'] for s in actual['scenes']] != expected or actual['local_model'] != suite['local_model']:
            raise ValueError('Completion inputs/model differ from eligible frozen observations')
    for sid in expected:
        for p in (source / 'observations/scenes' / sid / 'observation').rglob('*'):
            if p.is_file():
                rel = p.relative_to(source / 'observations')
                if sha(staged / rel) != sha(p):
                    raise ValueError('Staged observation is not an exact copy: ' + sid)
        state = read(staged / 'scenes' / sid / 'observation/qwen/observer3d/G_obs.json')
        before = read(root / 'observed_baseline/scenes' / sid / 'completion/world_01/G_diagnostic.json')
        if before['objects'] != state['objects']:
            raise ValueError('Observed-only visualization changed measured objects')
    return meta


def completion_record(root, record):
    sid = record['scene']; folder = root / 'worlds/scenes' / sid / 'completion'
    if not record['eligible']:
        if folder.exists():
            raise ValueError('Upstream-blocked scene must not have a fabricated completion: ' + sid)
        return dict(status='blocked_upstream', world_exported=False, attempted=False)
    p = folder / 'summary.json'
    if not p.exists():
        return dict(status='not_run', world_exported=False, attempted=folder.exists())
    result = dict(read(p), attempted=True)
    if result.get('world_exported'):
        observed = read(root / 'eligible_observations/scenes' / sid / 'observation/qwen/observer3d/G_obs.json')
        try:
            full = validate_graph(read(folder / 'world_01/G_full.json'))
            objects = observed['objects']; new = full['objects'][len(objects):]
            if full['objects'][:len(objects)] != objects:
                raise ValueError('Observed objects not preserved')
            if any(str(o['category_id']['value']) not in model.base.vocabulary()['categories'] for o in new):
                raise ValueError('New category outside project table')
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            result.update(status='invalid_export', world_exported=False, verification_error=str(exc))
        else:
            result.update(observed_preserved_verified=True, new_category_ids_verified=True)
    return result


def report(root):
    meta = check(root); manual = read(root / 'manual_review.json')
    by_id = {r['scene']: r for r in manual}
    if len(manual) != meta['scheduled_views'] or set(by_id) != {r['scene'] for r in meta['records']}:
        raise ValueError('Manual review must retain the original ten views')
    for row in manual:
        if any(row.get(k) not in (None, 'pass', 'fail', 'uncertain') for k in original.RATINGS):
            raise ValueError('Manual ratings are null/pass/fail/uncertain')
    records = []; cards = []; source = Path(meta['source'])
    for frozen in meta['records']:
        row = deepcopy(frozen); sid = row['scene']
        row.update(completion=completion_record(root, row), manual=by_id[sid])
        records.append(row)
        photo = source / 'observations/scenes' / sid / 'observation/input.png'
        link = escape(os.path.relpath(photo, root), quote=True)
        badge = '上游失败，未调用补全' if not row['eligible'] else (
            '空观测：格式合格，漏检待核查' if row['empty_observation'] else '非空观测：准确性待核查')
        card = '<article><h2>' + escape(sid) + '</h2><p>' + badge + '</p>'
        card += '<img loading="lazy" src="' + link + '" alt="原始局部RGB">'
        overview = root / 'worlds/report' / sid / 'views/overview.png'
        if overview.exists():
            prefix = 'worlds/report/' + sid + '/views/'
            card += '<p><a href="' + prefix + 'index.html">观测/补全：平面、相机投影、ERP、交互3D</a></p>'
            card += '<a href="' + prefix + 'index.html"><img loading="lazy" src="' + prefix + 'overview.png"></a>'
        else:
            card += '<p>尚无补全可视化；上图只展示输入RGB。</p>'
        card += '<details><summary>阶段记录与人工评价</summary><pre>' + escape(json.dumps(row, ensure_ascii=False, indent=2)) + '</pre></details></article>'
        cards.append(card)
    eligible = sum(r['eligible'] for r in records)
    exported = sum(bool(r['completion'].get('world_exported')) for r in records)
    result = dict(scheduled_views=len(records), eligible_observations=eligible,
        upstream_blocked=len(records) - eligible, empty_observations=sum(r['empty_observation'] is True for r in records),
        nonempty_observations=sum(r['eligible'] and not r['empty_observation'] for r in records),
        attempted_worlds=sum(bool(r['completion'].get('attempted')) for r in records), exported_worlds=exported,
        end_to_end_export_rate=exported / len(records), conditional_export_rate=exported / eligible if eligible else None,
        manual_overall={str(k): sum(r['manual']['overall'] == k for r in records) for k in (None, 'pass', 'fail', 'uncertain')},
        same_buildings_as_development=True, method_frozen=True, records=records,
        note='Eligibility/export is not observation accuracy or world plausibility. Empty input is not evidence of an empty scene. No sample replacement.')
    result['status'] = ('completion_pending_or_failed' if exported < eligible else
                        'eligible_completed_with_upstream_failure' if eligible < len(records) else 'all_exported_unreviewed')
    write(root / 'evaluation_results.json', result)
    brief = {k: v for k, v in result.items() if k != 'records'}
    (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>十图评估：保留失败的续跑</title>'
        '<style>body{font:15px/1.6 system-ui;margin:24px}img{max-width:100%;max-height:800px}pre{white-space:pre-wrap}article{border-top:1px solid #bbb}</style>'
        '<h1>十图评估：固定补全方法，按有效观测继续</h1>'
        '<p>十个预定视角全部保留；有效输入子集用于计算，失败图不替换。空观测保留并单独标记，不能据此声称没有可见物体。'
        '这批为原四栋房屋的新视角，并非跨房屋泛化。导出率与人工合理性评价分别统计；未评分不计通过。'
        'ERP 为三维状态框投影，不是生成的全景照片。</p>'
        '<p><a href="worlds/index.html">补全对比页</a> · <a href="manual_review.json">人工评价</a> · '
        '<a href="evaluation_results.json">完整阶段统计</a></p><pre>' + escape(json.dumps(brief, ensure_ascii=False, indent=2)) + '</pre>' + ''.join(cards))
    return brief


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'check', 'report'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    a = p.parse_args(); root = a.root.resolve()
    if a.action == 'prepare': result = prepare(root, a.source)
    elif a.action == 'check':
        meta = check(root)
        result = dict(status='verified_no_model_calls', scheduled_views=meta['scheduled_views'])
    else: result = report(root)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
