"""Compare two state-control checkpoints on ten matched validation viewpoints."""
import argparse
import fcntl
import html
from pathlib import Path

from PIL import Image, ImageChops
import torch

from . import benchmark923 as benchmark
from . import daily_review as daily
from . import data as d
from . import diagnose as diag
from . import evaluate as e
from .quick_compare import make_sheet

ARM = 'predicted_state'
SOURCE = benchmark.OUTPUT / 'predicted/shards3'
# Chosen from Local views with finished 4400-step H200 records, before reviewing the new outputs.
CASES = (
    ('modern_living', 2, 'X7HyMhZNoso_d0468b580cd146778bae5e486bf3e50e'),
    ('timber_living', 2, 'EU6Fwq7SyZv_7cf50ebb46be467ea9e0145364b4ea26'),
    ('kitchen', 1, 'EU6Fwq7SyZv_06bd0a2d004b454b9e93ddcf08344732'),
    ('dining', 2, 'TbHJrupSAjP_e685b29863794f00b09c23e1536412d8'),
    ('warm_bedroom', 1, '2azQ1b91cZZ_4ba353cfdcac4050b03986e23b673c73'),
    ('blue_bedroom', 2, 'QUCTc6BB5sX_b013091d53424524a96954295e602acb'),
    ('wooden_study', 2, '2azQ1b91cZZ_252b3d388cde465f8e28dbf66b0f9b15'),
    ('modern_bath', 2, 'x8F5xyUWy9e_3a127fd2c5f34d978cba253145dae7d6'),
    ('ornate_vanity', 2, 'oLBMNvg9in8_6d4f99f40eb84748a14f4b88945efd8a'),
    ('period_sitting_room', 2, 'Z6MFQCViBuw_d825fe05575245e7b0b636832a6d707d'),
)


def prepare(output, checkpoint):
    originals = {i: d.read(SOURCE / f'shard{i}' / 'PROTOCOL.json') for i in (1, 2)}
    original = originals[2]
    stable = {k: v for k, v in original.items() if k not in ('cases', 'requested_ids')}
    if stable != {k: v for k, v in originals[1].items() if k not in ('cases', 'requested_ids')}:
        raise ValueError('4400-step shard protocols differ')
    config = d.read(checkpoint / 'config.json')
    step = d.read(checkpoint / 'COMPLETE.json')['step']
    expected = dict(version=d.VERSION, smoke=False, plan=original['plan'], rank=original['control_rank'],
        alpha=original['control_alpha'], pano_scale=original['pano_lora_scale'], control_scale=original['control_scale'])
    if original['checkpoint_step'] != 4400 or any(config[k] != v for k, v in expected.items()):
        raise ValueError('Use a complete checkpoint with the same model and conditioning configuration')
    pano = Path(original['base_checkpoint']) / 'adapter_resume.safetensors'
    if e.native.stat(pano) != original['pano_file']:
        raise ValueError('Frozen Panorama LoRA changed since the 4400-step run')

    baseline = {r['id']: r for r in d.read_rows(benchmark.BENCHMARK / 'manifests/finetuned.jsonl')}
    cases = []
    for label, shard, sid in CASES:
        source = SOURCE / f'shard{shard}'
        case = next(c for c in originals[shard]['cases'] if c['id'] == sid)
        old = source / 'generation' / sid / (ARM + '.png')
        receipt = d.read(old.with_suffix('.json'))
        diag.verify_record(originals[shard], case, ARM, receipt)
        if receipt['gpu'] != 'NVIDIA H200' or not old.is_file():
            raise ValueError('Selected reference must have a completed H200 render: ' + sid)
        reference = baseline[sid]
        pano_image = Path(reference['image'])
        if reference['seed'] != case['seed'] or reference['prompt'] != original['prompt'] or not pano_image.is_file():
            raise ValueError('Historical Panorama reference does not match this sample: ' + sid)
        with Image.open(case['local']) as local, Image.open(pano_image.with_name('input.png')) as saved:
            if local.size != saved.size or ImageChops.difference(local.convert('RGB'), saved.convert('RGB')).getbbox():
                raise ValueError('Historical Panorama Local differs: ' + sid)
        cache = source / 'inputs' / sid / (ARM + '_entities.safetensors')
        diag.copy_file(cache, output / 'inputs' / sid / cache.name)
        cases.append(dict(case, label=label, old_image=str(old), pano_reference=str(pano_image),
            prior_timesteps=receipt['timesteps']))
    protocol = dict(stable, version='native_val10_checkpoint_preview_v1', checkpoint=str(checkpoint),
        checkpoint_step=step, control_file=e.native.stat(checkpoint / 'control.safetensors'),
        comparison_step=4400, cases=cases, requested_ids=[c['id'] for c in cases])
    daily.fixed_json(output / 'PROTOCOL.json', protocol)
    return protocol


def summarize(output, protocol):
    step, old_step = protocol['checkpoint_step'], protocol['comparison_step']
    body = ['<!doctype html><meta charset="utf-8">',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%;height:auto}</style>',
        f'<h1>{old_step} 步与 {step} 步的十图对照</h1>',
        '<p>两组状态生成共用 Local、v6.17 预测状态、初始噪声、固定指令、28 步和 CFG 4。'
        '仅全景微调图为历史参考。第三排为同方向的 90° 底面。</p>']
    rows = []
    for case in protocol['cases']:
        sid, label = case['id'], case['label']
        current = output / 'generation' / sid / (ARM + '.png')
        receipt = d.read(current.with_suffix('.json'))
        diag.verify_record(protocol, case, ARM, receipt)
        if receipt['timesteps'] != case['prior_timesteps']:
            raise ValueError('Denoising timesteps changed: ' + sid)
        layout = output / 'inputs' / sid / 'layout.png'
        daily.layout(case['objects'][ARM], layout)
        sheet = output / (label + '.jpg')
        references = [('Local RGB', case['local']), ('GT panorama', case['GT']), ('Shared predicted layout', layout)]
        renders = [('Panorama LoRA only / historical', case['pano_reference']),
            (f'{old_step} / predicted state', case['old_image']), (f'{step} / predicted state', current)]
        make_sheet(sheet, references, renders)
        body.append(f'<h2>{html.escape(label)}</h2><p>{html.escape(sid)} · {old_step}: NVIDIA H200 · '
            f'{step}: {html.escape(receipt["gpu"])}</p><img loading="lazy" src="{sheet.name}">'
            f'<p><a href="{daily.relative(case["old_image"], output)}">{old_step} 原图</a> · '
            f'<a href="{daily.relative(current, output)}">{step} 原图</a></p>')
        rows.append(dict(id=sid, scene=label, comparison_gpu=receipt['gpu']))
    temporary = output / 'index.tmp.html'
    temporary.write_text(''.join(body), encoding='utf-8')
    temporary.replace(output / 'index.html')
    d.atomic_json(output / 'COMPLETE.json', dict(images=len(rows), steps=[old_step, step], cases=rows,
        visualization=str(output / 'index.html')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', type=int, default=6000)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = d.OUTPUT / 'train' / f'checkpoint-step{args.step:06d}'
    output = benchmark.OUTPUTS / f'native_val10_step004400_vs_{args.step:06d}_v1'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, checkpoint)
        print(dict(step=protocol['checkpoint_step'], images=len(protocol['cases']), pending=len(e.pending(output, protocol)),
            output=str(output)), flush=True)
        if not args.prepare_only:
            e.render(output, protocol)
            summarize(output, protocol)
            print(output / 'index.html', flush=True)


if __name__ == '__main__':
    main()
