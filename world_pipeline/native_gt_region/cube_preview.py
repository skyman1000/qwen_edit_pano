"""Matched 4500-step preview of the main run and its Cube-loss branch."""
import argparse
import fcntl
import html
from pathlib import Path
import subprocess
import sys

from . import benchmark923 as benchmark
from . import daily_review as daily
from . import data as d
from . import diagnose as diag
from . import evaluate as e
from .quick_compare import make_sheet

SOURCE = benchmark.OUTPUTS / 'native_val10_step004400_vs_006000_v1'
OUTPUT = benchmark.OUTPUTS / 'native_val4_step004500_cube_compare_v1'
MAIN = d.OUTPUT / 'train'
CUBE = benchmark.OUTPUTS / 'native_gt_region_cube05_4000_4500_v1/train'
GROUPS = {'main': MAIN / 'checkpoint-step004500', 'cube': CUBE / 'checkpoint-step004500'}
LABELS = ('modern_living', 'kitchen', 'wooden_study', 'modern_bath')
ARM = 'predicted_state'


def prepare(output):
    source = d.read(SOURCE / 'PROTOCOL.json')
    lookup = {case['label']: case for case in source['cases']}
    cases = [lookup[label] for label in LABELS]
    expected = dict(version=d.VERSION, smoke=False, plan=source['plan'], rank=source['control_rank'],
        alpha=source['control_alpha'], pano_scale=source['pano_lora_scale'], control_scale=source['control_scale'])
    if e.native.stat(Path(source['base_checkpoint']) / 'adapter_resume.safetensors') != source['pano_file']:
        raise ValueError('Frozen Panorama LoRA no longer matches the source protocol')
    protocols = {}
    for group, checkpoint in GROUPS.items():
        marker = d.read(checkpoint / 'COMPLETE.json')
        config = d.read(checkpoint / 'config.json')
        if marker['step'] != 4500 or any(config[key] != value for key, value in expected.items()):
            raise ValueError('Unexpected inference configuration: ' + group)
        if group == 'cube':
            if (config['cube_weight'] != .5 or Path(config['cube_branch_from']) != MAIN/'checkpoint-step004000'
                    or d.read(CUBE/'COMPLETE.json')['steps'] != 4500):
                raise ValueError('Expected the finished 4000 to 4500 Cube branch')
        elif config.get('cube_weight', 0) != 0:
            raise ValueError('The main checkpoint must use the original loss')
        target = output / group
        target.mkdir(parents=True, exist_ok=True)
        protocol = {k: v for k, v in source.items() if k != 'comparison_step'}
        protocol.update(version='native_4500_cube_preview_v1', comparison_group=group,
            checkpoint=str(checkpoint), checkpoint_step=4500,
            control_file=e.native.stat(checkpoint / 'control.safetensors'), cases=cases,
            requested_ids=[case['id'] for case in cases], training_loss=config['loss'],
            training_world_size=config['world_size'], training_effective_batch=config['effective_batch'])
        daily.fixed_json(target / 'PROTOCOL.json', protocol)
        for case in cases:
            cache = Path('inputs') / case['id'] / (ARM + '_entities.safetensors')
            diag.copy_file(SOURCE / cache, target / cache)
        protocols[group] = protocol
    return protocols


def summarize(output, protocols):
    body = ['<!doctype html><meta charset="utf-8">',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%;height:auto}</style>',
        '<h1>4500 步对照 · 原损失与额外 Cube 损失</h1>',
        '<p>逐图固定 Local、v6.17 预测状态、种子、28 步和 CFG 4。'
        '第三排是同一相机的 90° 底面，GT 底面在左列。'
        '两条训练路线的有效 batch 都是 8，训练卡数分别为两张和一张。</p>']
    rows = []
    for case in protocols['main']['cases']:
        label, sid = case['label'], case['id']
        paths = {group: output / group / 'generation' / sid / (ARM + '.png') for group in GROUPS}
        receipts = {group: d.read(path.with_suffix('.json')) for group, path in paths.items()}
        for group, receipt in receipts.items():
            diag.verify_record(protocols[group], case, ARM, receipt)
        if any(r['timesteps'] != case['prior_timesteps'] for r in receipts.values()):
            raise ValueError('Denoising timesteps changed: ' + sid)
        gpus = {group: receipt['gpu'] for group, receipt in receipts.items()}
        layout = SOURCE / 'inputs' / sid / 'layout.png'
        sheet = output / (label + '.jpg')
        references = [('Local RGB', case['local']), ('Shared predicted layout', layout),
            ('Panorama LoRA only / historical', case['pano_reference'])]
        results = [('GT panorama', case['GT']), ('4500 original loss', paths['main']),
            ('4500 with Cube loss', paths['cube'])]
        make_sheet(sheet, references, results)
        body.append(f'<h2>{html.escape(label)}</h2><p>Main: {html.escape(gpus["main"])} · '
            f'Cube: {html.escape(gpus["cube"])}</p><img loading="lazy" src="{sheet.name}">'
            f'<p><a href="{daily.relative(paths["main"], output)}">主线原图</a> · '
            f'<a href="{daily.relative(paths["cube"], output)}">Cube 分支原图</a></p>')
        rows.append(dict(id=sid, label=label, gpu=gpus))
    html_path = output / 'index.html'
    temp = html_path.with_suffix('.tmp.html')
    temp.write_text(''.join(body), encoding='utf-8')
    temp.replace(html_path)
    d.atomic_json(output / 'COMPLETE.json', dict(pairs=len(rows), renders=2*len(rows), checkpoint_step=4500,
        cases=rows, visualization=str(html_path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocols = prepare(OUTPUT)
        print(dict(output=str(OUTPUT), pairs=len(LABELS), pending={
            group: len(e.pending(OUTPUT / group, protocol)) for group, protocol in protocols.items()}), flush=True)
        if args.prepare_only:
            return
        for group, protocol in protocols.items():
            target = OUTPUT / group
            if e.pending(target, protocol):
                subprocess.run([sys.executable, '-u', '-m', e.__name__, '--stage', 'render',
                    '--output', str(target)], check=True)
        summarize(OUTPUT, protocols)
        print(OUTPUT / 'index.html', flush=True)


if __name__ == '__main__':
    main()
