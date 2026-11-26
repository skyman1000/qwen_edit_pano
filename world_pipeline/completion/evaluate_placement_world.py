"""Prespecified new-view evaluation; the completion/observer code stays frozen."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

from PIL import Image

from ..common import ROOT, read, rows, write, write_rows, sha, new_output, validate_graph, finite_vector
from . import placement_program_world as model
from . import local_observation as observer

DEVELOPMENT = ROOT/'qwen_edit_pano/outputs/placement_program_world_completion_20261109_125813_Nz7xE2'
INPUTS = ROOT/'qwen_edit_pano/data/gt_world_supplement_v1/observer_inputs.jsonl'
PLAN = ROOT/'qwen_edit_pano/data/placement_validation25_20261109_001'
SCRIPT = ROOT/'qwen_edit_pano/scripts/validate_placement_world25.sh'
RATINGS = ('observation_quality', 'semantic_plausibility', 'size_height_plausibility',
           'spatial_layout_plausibility', 'overall')


def entry_sources():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), SCRIPT)}


def bound_sources(development):
    model.check(development)
    result = dict(model.base.sources(), **observer.entry_hashes(), **entry_sources())
    for path in development.glob('*run.json'):
        meta = read(path)
        for field in ('source_sha256', 'entry_sha256'):
            if isinstance(meta.get(field), dict):
                result.update(meta[field])
    for path, digest in result.items():
        if sha(path) != digest:
            raise ValueError('Frozen source differs: ' + path)
    return result


def pixel_digest(path):
    with Image.open(path) as im:
        im = im.convert('RGB')
        return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def registered_inputs(outputs):
    """Only input metadata; never consult hidden states or generated scores."""
    ids, pixels, suites = set(), set(), {}
    for path in sorted(Path(outputs).rglob('suite.json')):
        try:
            value = read(path)
        except (OSError, ValueError):
            continue
        for scene in value.get('scenes', []):
            if not isinstance(scene, dict) or not isinstance(scene.get('id'), str):
                continue
            ids.add(scene['id'])
            candidate = path.parent/'scenes'/scene['id']/'observation/input.png'
            if candidate.exists():
                pixels.add(pixel_digest(candidate))
        suites[str(path)] = sha(path)
    return ids, pixels, suites


def select_inputs(candidates, excluded_ids, excluded_pixels, count, seed):
    if type(count) is not int or count <= 0:
        raise ValueError('count must be a positive integer')
    ids = [r['id'] for r in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate IDs in candidate manifest')
    groups = defaultdict(list)
    seen_pixels = set(excluded_pixels)
    for row in sorted(candidates, key=lambda r: r['id']):
        if row.get('split') != 'val' or row['id'] in excluded_ids:
            continue
        if not re.fullmatch(r'[A-Za-z0-9_-]+', row['id']):
            raise ValueError('Unsafe scene ID')
        path = Path(row['local_rgb']).resolve()
        if not path.is_file() or sha(path) != row.get('local_sha256'):
            raise ValueError('Candidate RGB missing or changed: ' + row['id'])
        hfov = row.get('hfov_degrees')
        if type(hfov) not in (int, float) or not math.isfinite(hfov) or not 0 < hfov < 180:
            raise ValueError('Invalid HFOV: ' + row['id'])
        digest = pixel_digest(path)
        if digest in seen_pixels:
            continue
        seen_pixels.add(digest)
        with Image.open(path) as im:
            width, height = im.size
        clean = dict(id=row['id'], split='val', local_rgb=str(path), local_sha256=sha(path),
                     width=width, height=height, hfov_degrees=hfov,
                     building=row.get('building') or row['id'].split('_')[0], pixel_sha256=digest)
        groups[clean['building']].append(clean)
    for values in groups.values():
        values.sort(key=lambda r: hashlib.sha256(f'{seed}:{r["id"]}'.encode()).hexdigest())
    available = sum(map(len, groups.values()))
    if available < count:
        raise ValueError(f'Only {available} unused validation RGBs, requested {count}; no silent reuse')
    selected = []
    while len(selected) < count:
        for building in sorted(groups):
            if groups[building] and len(selected) < count:
                selected.append(groups[building].pop(0))
    return selected, available


def create_plan(plan, candidates=INPUTS, development=DEVELOPMENT, count=25, seed=3407, outputs=None):
    development = Path(development).resolve()
    sources = bound_sources(development)
    excluded, pixels, suites = registered_inputs(outputs or ROOT/'qwen_edit_pano/outputs')
    # A nonstandard development location must also be excluded explicitly.
    for scene in read(development/'suite.json')['scenes']:
        excluded.add(scene['id'])
        pixels.add(pixel_digest(development/'scenes'/scene['id']/'observation/input.png'))
    selected, available = select_inputs(rows(candidates), excluded, pixels, count, seed)
    plan = new_output(plan)
    write_rows(plan/'inputs.jsonl', selected)
    write(plan/'plan.json', dict(kind='frozen_placement_new_views_v1', scheduled_views=count,
        development_run=str(development), local_model=read(development/'suite.json')['local_model'],
        seed=seed, selection='house_balanced_round_robin_hash_order_no_world_quality_or_GT_selection',
        candidate_manifest=str(Path(candidates).resolve()), candidate_manifest_sha256=sha(candidates),
        available_unused_views=available, excluded_registered_ids=sorted(excluded),
        excluded_pixel_sha256=sorted(pixels), selection_registry_snapshot=suites,
        house_counts=dict(Counter(r['building'] for r in selected)),
        same_buildings_as_development=set(r['building'] for r in selected).issubset(
            {s['id'].split('_')[0] for s in read(development/'suite.json')['scenes']}),
        hidden_GT_read=False, inputs_sha256=sha(plan/'inputs.jsonl'), source_sha256=sources,
        world_sampling_used=False, worlds_per_view=1, training_performed=False, API_used=False))
    check_plan(plan)
    return dict(status='plan_created_no_model_calls', plan=str(plan), scheduled_views=count,
                house_counts=read(plan/'plan.json')['house_counts'])


def check_plan(plan):
    plan = Path(plan).resolve(); meta = read(plan/'plan.json')
    if meta.get('kind') != 'frozen_placement_new_views_v1' or meta['inputs_sha256'] != sha(plan/'inputs.jsonl'):
        raise ValueError('Frozen plan changed')
    for path, digest in meta['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Frozen evaluation/method source changed: ' + path)
    model.check(Path(meta['development_run']))
    selected = rows(plan/'inputs.jsonl')
    if len(selected) != meta['scheduled_views'] or len(selected) != len({r['pixel_sha256'] for r in selected}):
        raise ValueError('Scheduled count or unique pixel count changed')
    excluded, pixels = set(meta['excluded_registered_ids']), set(meta['excluded_pixel_sha256'])
    for row in selected:
        if row['id'] in excluded or row['pixel_sha256'] in pixels or row['split'] != 'val':
            raise ValueError('Selection overlaps registered development input')
        path = Path(row['local_rgb'])
        if sha(path) != row['local_sha256'] or pixel_digest(path) != row['pixel_sha256']:
            raise ValueError('Selected RGB changed: ' + row['id'])
    return meta, selected


def prepare(root, plan=PLAN):
    meta, selected = check_plan(plan)
    root = new_output(root)
    observer.prepare(root/'observations', Path(plan)/'inputs.jsonl')
    suite = observer.check_run(root/'observations')
    if suite['local_model'] != meta['local_model'] or suite['seed'] != meta['seed']:
        raise ValueError('Observer model/seed differs from fixed completion configuration')
    write(root/'evaluation.json', dict(plan=str(Path(plan).resolve()), plan_sha256=sha(Path(plan)/'plan.json'),
        entry_sha256=entry_sources(), scheduled_views=len(selected), method=model.KIND,
        method_frozen=True, worlds_per_view=1, world_sampling_used=False,
        training_performed=False, API_used=False))
    write(root/'manual_review.json', [dict(scene=r['id'], **{k: None for k in RATINGS}, notes='') for r in selected])
    report(root, render=False)
    return dict(status='prepared_no_model_calls', scheduled_views=len(selected), root=str(root))


def check(root):
    root = Path(root).resolve(); config = read(root/'evaluation.json')
    if config['entry_sha256'] != entry_sources() or config['plan_sha256'] != sha(Path(config['plan'])/'plan.json'):
        raise ValueError('Evaluation entry/plan changed; use a new run')
    meta, selected = check_plan(config['plan'])
    suite = observer.check_run(root/'observations')
    if [s['id'] for s in suite['scenes']] != [r['id'] for r in selected]:
        raise ValueError('Observation schedule differs from fixed selection')
    for scene, row in zip(suite['scenes'], selected):
        if scene['hfov'] != row['hfov_degrees'] or scene['image_sha256'] != row['local_sha256'] or scene['split'] != row['split']:
            raise ValueError('Observation image/HFOV/split differs from fixed selection')
    if suite['local_model'] != meta['local_model'] or suite['seed'] != meta['seed']:
        raise ValueError('Observation checkpoint/seed changed')
    if (root/'staging.json').exists():
        staged = read(root/'staging.json')
        for path, digest in staged['source_observation_sha256'].items():
            if sha(path) != digest:
                raise ValueError('Frozen observation changed after completion staging: ' + path)
        if staged['records'] != classify(root, suite):
            raise ValueError('Observation eligibility changed after staging')
        eligible_ids = [r['scene'] for r in staged['records'] if r['eligible']]
        if eligible_ids:
            if sha(root/'eligible_observations/suite.json') != staged['eligible_suite_sha256']:
                raise ValueError('Eligible observation suite changed')
            for target in (root/'observed_baseline', root/'worlds'):
                current = model.check(target) if target.name == 'worlds' else model.base.check(target)
                if [s['id'] for s in current['scenes']] != eligible_ids or current['local_model'] != meta['local_model']:
                    raise ValueError('Completion subset/checkpoint differs')
            for sid in eligible_ids:
                source = root/'observations/scenes'/sid/'observation'
                for path in source.rglob('*'):
                    if path.is_file() and sha(root/'eligible_observations/scenes'/sid/'observation'/path.relative_to(source)) != sha(path):
                        raise ValueError('Eligible observation is not an exact original copy: ' + sid)
                before = read(root/'observed_baseline/scenes'/sid/'completion/world_01/G_diagnostic.json')
                if before['objects'] != read(source/'qwen/observer3d/G_obs.json')['objects']:
                    raise ValueError('Observed-only comparison changed objects: ' + sid)
    return config, meta, selected, suite


def classify(root, suite):
    result = []
    for scene in suite['scenes']:
        sid = scene['id']; folder = root/'observations/scenes'/sid/'observation/qwen'
        phases = {p: read(folder/p/'summary.json').get('status') if (folder/p/'summary.json').exists() else 'not_run'
                  for p in ('observer2d', 'observer3d')}
        executions = {}
        for phase in ('observer2d', 'observer3d'):
            p = root/'observations/phase_records'/f'{sid}_{phase}_qwen.json'
            executions[phase] = read(p).get('status') if p.exists() else 'not_run'
        row = dict(scene=sid, observation_phases=phases, phase_execution=executions,
                   observation_pending=any(s == 'not_run' for s in executions.values()))
        try:
            _, observed = model.base.observations.observed_source(root/'observations', scene)
            if observed['id'] != sid:
                raise ValueError('Observed scene identity differs from scheduled input')
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            row.update(eligible=False, observed=None, empty_observation=None, input_error=type(exc).__name__+': '+str(exc))
        else:
            row.update(eligible=True, observed=len(observed['objects']),
                       empty_observation=not observed['objects'], input_error=None)
        result.append(row)
    return result


def stage_worlds(root):
    _, _, _, suite = check(root)
    if (root/'staging.json').exists():
        return dict(status='existing_frozen_staging_verified')
    for s in suite['scenes']:
        for phase in ('observer2d', 'observer3d'):
            marker = root/'observations/phase_records'/f'{s["id"]}_{phase}_qwen.json'
            if not marker.exists() or read(marker).get('status') not in ('complete', 'partial', 'failed', 'blocked_dependency'):
                raise ValueError('Observation phases unfinished; resume before freezing eligible inputs')
    targets = [root/n for n in ('eligible_observations', 'observed_baseline', 'worlds')]
    if any(p.exists() for p in targets):
        # A prepare interrupted before staging.json may leave partial folders.
        # Preserve them as evidence; never archive generated world summaries.
        if any((root/'worlds').glob('scenes/*/completion/summary.json')):
            raise ValueError('Unbound staging has completion results; inspect before any restaging')
        if any(p.is_symlink() for p in targets):
            raise ValueError('Staging targets must be regular directories')
        archive = root/'incomplete_staging'; archive.mkdir(exist_ok=True)
        index = 1
        while (archive/f'attempt_{index:03d}').exists():
            index += 1
        archive = archive/f'attempt_{index:03d}'; archive.mkdir()
        for path in targets:
            if path.exists():
                path.rename(archive/path.name)
        write(archive/'reason.json', dict(reason='Interrupted staging without a committed staging.json; originals retained'))
    records = classify(root, suite)
    eligible = {r['scene'] for r in records if r['eligible']}
    staged = dict(records=records, scheduled_views=len(records), eligible_suite_sha256=None,
                  source_observation_sha256={str(p): sha(p) for p in (root/'observations/scenes').rglob('*') if p.is_file()})
    if eligible:
        obs = root/'eligible_observations'; obs.mkdir()
        selected = deepcopy(suite); selected['scenes'] = [s for s in suite['scenes'] if s['id'] in eligible]
        selected['eligibility_note'] = 'Computational subset only; parent report retains every scheduled input.'
        write(obs/'suite.json', selected)
        for s in selected['scenes']:
            shutil.copytree(root/'observations/scenes'/s['id']/'observation', obs/'scenes'/s['id']/'observation')
        baseline = root/'observed_baseline'; model.base.prepare(baseline, obs)
        for s in selected['scenes']:
            dest = baseline/'scenes'/s['id']/'completion'; (dest/'world_01').mkdir(parents=True)
            observed = read(baseline/'scenes'/s['id']/'observation/qwen/observer3d/G_obs.json')
            state = deepcopy(observed); state.update(scope='full', world_state_ready=False, completion_scope='observed_only')
            write(dest/'world_01/G_diagnostic.json', state)
            write(dest/'summary.json', dict(status='observed_only', world_exported=False, new=0,
                observed=len(observed['objects']), method='immutable_observation_visualization_only', observed_preserved=True))
        model.prepare(root/'worlds', obs, baseline)
        staged['eligible_suite_sha256'] = sha(obs/'suite.json')
    write(root/'staging.json', staged); check(root)
    return dict(status='staged_no_completion_calls', scheduled_views=len(records), eligible_observations=len(eligible),
                upstream_blocked=len(records)-len(eligible))


def completion_record(root, row, sample):
    folder = root/'worlds/scenes'/row['scene']/'completion'
    if not row['eligible']:
        if folder.exists():
            raise ValueError('Blocked input unexpectedly has completion output')
        return dict(status='observation_pending' if row['observation_pending'] else 'blocked_upstream', world_exported=False)
    if not (folder/'summary.json').exists():
        return dict(status='not_run', world_exported=False)
    result = read(folder/'summary.json')
    if result.get('world_exported'):
        try:
            obs = read(root/'observations/scenes'/row['scene']/'observation/qwen/observer3d/G_obs.json')
            full = validate_graph(read(folder/'world_01/G_full.json')); objects = obs['objects']; new = full['objects'][len(objects):]
            if full['id'] != row['scene'] or full['scope'] != 'full' or full.get('world_state_ready') is not True:
                raise ValueError('Export scene/scope/readiness contract differs')
            if full['objects'][:len(objects)] != objects:
                raise ValueError('Frozen observed prefix changed')
            if len(new) != result['new'] or any(str(o['category_id']['value']) not in model.base.vocabulary()['categories'] for o in new):
                raise ValueError('New inventory count/category differs from declared contract')
            if any(o.get('local_evidence') != 'unobserved' or
                   not finite_vector(o['center_local_m']['value'], 3) or
                   not finite_vector(o['size_aabb_local_m']['value'], 3) or
                   min(o['size_aabb_local_m']['value']) <= 0 for o in new):
                raise ValueError('New object origin/finite metric dimensions invalid')
            with Image.open(root/'observations/scenes'/row['scene']/'observation/input.png') as im:
                review = model.flat.geometry.review(obs, new, sample['hfov_degrees'], im.size)
            if not review['object_geometry_passed']:
                raise ValueError('Outside-view numeric check failed')
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            result.update(status='invalid_export', world_exported=False, verification_error=str(exc))
        else:
            result.update(observed_preserved_verified=True, new_category_ids_verified=True,
                          outside_view_numeric_check_verified=True)
    return result


def report(root, render=True):
    _, meta, selected, suite = check(root)
    manual = read(root/'manual_review.json'); ratings = {r['scene']: r for r in manual}
    if len(manual) != len(selected) or set(ratings) != {r['id'] for r in selected}:
        raise ValueError('Manual review must retain every scheduled view exactly once')
    if any(r.get(k) not in (None, 'pass', 'fail', 'uncertain') for r in manual for k in RATINGS):
        raise ValueError('Manual ratings require null/pass/fail/uncertain')
    visual_error = None
    if render and (root/'worlds'/model.META).exists():
        try:
            model.report(root/'worlds')
            # Presentation wording belongs to this new evaluation, not the
            # frozen nine-view method's default-development-run description.
            for page in (root/'worlds/report/index.html', root/'worlds/report/comparison.html'):
                if page.exists():
                    text = page.read_text().replace('默认九图是开发回归子集，另一图上游失败仍保留在原报告中。',
                        '本页为本轮有效输入子集；全部预定视角及失败见上一级验证总页。')
                    text = text.replace('左侧为绑定的上一版，右侧为本版。', '左侧为冻结局部观测，右侧为单世界补全。')
                    page.write_text(text)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            visual_error = type(exc).__name__ + ': ' + str(exc)
    records = []; cards = []
    for sample, row in zip(selected, classify(root, suite)):
        sid = row['scene']; row['manual'] = ratings[sid]
        row['completion'] = completion_record(root, row, sample)
        records.append(row)
        card = '<article><h2>' + escape(sid) + '</h2><img loading="lazy" src="observations/scenes/' + sid + '/observation/input.png">'
        view = root/'worlds/report'/sid/'views/index.html'
        if view.exists():
            prefix = 'worlds/report/' + sid + '/views/'
            card += '<p><a href="' + prefix + 'index.html">平面、局部与六向投影、交互3D、2:1 ERP状态框</a></p>'
            card += '<a href="' + prefix + 'index.html"><img loading="lazy" src="' + prefix + 'overview.png"></a>'
        card += '<details><summary>阶段、数量、坐标接口与人工评价</summary><pre>' + escape(json.dumps(row, ensure_ascii=False, indent=2)) + '</pre></details></article>'
        cards.append(card)
    eligible = sum(r['eligible'] for r in records)
    exported = sum(bool(r['completion'].get('world_exported')) for r in records)
    statuses = Counter(r['completion']['status'] for r in records)
    modes = Counter()
    for r in records:
        modes.update(r['completion'].get('coordinate_program_modes', {}))
    result = dict(scheduled_views=len(selected), eligible_observations=eligible,
        observation_inputs_not_eligible=len(selected)-eligible, observation_staging_finished=(root/'staging.json').exists(),
        observation_pending=sum(r['observation_pending'] for r in records),
        upstream_blocked=sum(not r['eligible'] and not r['observation_pending'] for r in records),
        exported_worlds=exported, end_to_end_export_rate=exported/len(selected),
        conditional_export_rate=exported/eligible if eligible else None,
        empty_observations=sum(r['empty_observation'] is True for r in records),
        new_objects=sum(r['completion'].get('new', 0) for r in records if r['completion'].get('world_exported')),
        completion_status_counts=dict(statuses), coordinate_program_modes=dict(modes),
        manual_overall={str(k): sum(r['manual']['overall']==k for r in records) for k in (None,'pass','fail','uncertain')},
        same_buildings_as_development=meta['same_buildings_as_development'], method=model.KIND,
        method_frozen=True, world_sampling_used=False, API_used=False, training_performed=False,
        visual_error=visual_error, records=records,
        note='Export/empty-input/program-completed are not semantic or physical quality passes; null ratings remain unreviewed.')
    result['status'] = ('observation_pending' if not result['observation_staging_finished'] else
                        'completion_pending_or_failed' if exported < eligible else
                        'eligible_completed_with_upstream_failure' if eligible < len(selected) else 'all_exported_needs_manual_review')
    write(root/'evaluation_results.json', result)
    links = '<a href="manual_review.json">人工评价表</a> · <a href="evaluation_results.json">完整统计</a>'
    if (root/'worlds/report/comparison.html').exists():
        links += ' · <a href="worlds/report/comparison.html">局部观测/补全同尺度对比</a>'
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>固定方法新视角验证</title>'
        '<style>body{font:15px/1.6 system-ui;margin:24px}img{max-width:100%;max-height:850px}pre{white-space:pre-wrap}article{border-top:1px solid #bbb}</style>'
        '<h1>固定方法：' + str(len(selected)) + '张预定新输入</h1><p>每图一份世界；失败不换图。'
        '空观测合法，观测准确性另行复核。导出不等于合理性通过，未评分不计通过。'
        'before为观测原状态，after为补全；蓝色观测、橙色表内新增，标签为编号＋类别。'
        'ERP为状态框投影，不是生成的全景RGB。房屋是否与开发集重合见统计。</p><p>' + links + '</p><pre>' +
        escape(json.dumps({k:v for k,v in result.items() if k!='records'}, ensure_ascii=False, indent=2)) + '</pre>' + ''.join(cards))
    return {k:v for k,v in result.items() if k!='records'}


def final_exit(result):
    if result['visual_error'] or not result['observation_staging_finished'] or result['exported_worlds'] < result['eligible_observations']:
        return 1
    return 3 if result['eligible_observations'] < result['scheduled_views'] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'prepare', 'check', 'stage-worlds', 'report'))
    parser.add_argument('--root', type=Path); parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--inputs', type=Path, default=INPUTS); parser.add_argument('--count', type=int, default=25)
    parser.add_argument('--development', type=Path, default=DEVELOPMENT); parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    try:
        if args.action == 'plan':
            result = create_plan(args.plan, args.inputs, args.development, args.count)
        else:
            if args.root is None:
                parser.error('--root is required')
            root = args.root.resolve()
            if args.action == 'prepare': result = prepare(root, args.plan)
            elif args.action == 'check': check(root); result = dict(status='verified_no_model_calls')
            elif args.action == 'stage-worlds': result = stage_worlds(root)
            else: result = report(root)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if args.action == 'report' and args.final:
            code = final_exit(result)
            if code == 3:
                print('Exit 3: eligible worlds finished; original upstream failures retained. This is not a GPU crash.', flush=True)
            return code
        return 0
    except (ValueError, KeyError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, type(exc).__name__ + ': ' + str(exc) + '\n')


if __name__ == '__main__':
    sys.exit(main())
