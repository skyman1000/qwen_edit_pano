"""Compare checkpoints on the same frozen daily-review predictions."""

import argparse
import fcntl
import html
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from qwen_pano.caupano.world_view import local_rays, sample_erp
from . import daily_review as daily
from . import data as d
from . import diagnose as diag
from . import evaluate as e

CASES = ('bedroom', 'kitchen')


def prepare(source, checkpoint, output):
    original = d.read(source / 'PROTOCOL.json')
    config = d.read(checkpoint / 'config.json')
    step = d.read(checkpoint / 'COMPLETE.json')['step']
    expected = dict(plan=original['plan'], rank=original['control_rank'], alpha=original['control_alpha'],
        pano_scale=original['pano_lora_scale'], control_scale=original['control_scale'])
    if config['version'] != d.VERSION or any(config[key] != value for key, value in expected.items()):
        raise ValueError('The new checkpoint must match the source inference configuration')
    pano_file = Path(original['base_checkpoint']) / 'adapter_resume.safetensors'
    if e.native.stat(pano_file) != original['pano_file']:
        raise ValueError('The Panorama checkpoint changed after the source run')

    cases = []
    for label in CASES:
        case = next(c for c in original['cases'] if c['label'] == label)
        for arm in ('no_state', 'predicted_state'):
            stem = source / 'generation' / case['id'] / arm
            diag.verify_record(original, case, arm, d.read(stem.with_suffix('.json')))
            if not stem.with_suffix('.png').is_file():
                raise FileNotFoundError(stem.with_suffix('.png'))
        cases.append({**case, 'arms': ['predicted_state']})
    protocol = dict(original, version='native_daily_checkpoint_compare_v1', cases=cases,
        checkpoint=str(checkpoint), checkpoint_step=step,
        control_file=e.native.stat(checkpoint / 'control.safetensors'),
        arms=['predicted_state'], images=len(cases), comparison_source=e.native.stat(source / 'PROTOCOL.json'),
        comparison_step=original['checkpoint_step'])
    daily.fixed_json(output / 'PROTOCOL.json', protocol)
    for case in cases:
        directory = Path('inputs') / case['id']
        for name in ('predicted_state_entities.safetensors', 'predicted_state_support.npy'):
            diag.copy_file(source / directory / name, output / directory / name)
    return protocol


def historical_predictions(source, protocol):
    """Reuse the 2000-step Oracle evaluation's predicted-state arm."""
    history = e.OUTPUT.resolve()
    earlier = d.read(history / 'PROTOCOL.json')
    keys = ('base_snapshot', 'pano_file', 'control_rank', 'control_alpha', 'steps', 'text_cfg',
        'pano_lora_scale', 'control_scale', 'prompt', 'negative_prompt', 'height', 'width',
        'padding_columns', 'latent_channels', 'chunk_size')
    if earlier['checkpoint_step'] != 2000 or any(earlier[k] != protocol[k] for k in keys):
        raise ValueError('2000-step generation settings differ')
    predictions = {}
    for case in protocol['cases']:
        sid = case['id']
        baseline = next(c for c in earlier['cases'] if c['id'] == sid)
        if (baseline['seed'], baseline['source'], baseline['objects']['predicted_state']) != (
                case['seed'], case['source'], case['objects']['predicted_state']):
            raise ValueError('2000-step prediction, source, or seed differs: ' + sid)
        with Image.open(baseline['local']) as previous, Image.open(case['local']) as current:
            if not np.array_equal(np.asarray(previous.convert('RGB')), np.asarray(current.convert('RGB'))):
                raise ValueError('2000-step Local pixels differ: ' + sid)
        support = Path('inputs') / sid / 'predicted_state_support.npy'
        if not np.array_equal(np.load(history / support), np.load(source / support)):
            raise ValueError('2000-step projected region differs: ' + sid)
        run = history / 'generation' / sid / 'predicted_state'
        current_record = d.read(source / 'generation' / sid / 'predicted_state.json')
        previous_record = d.read(run.with_suffix('.json'))
        diag.verify_record(earlier, baseline, 'predicted_state', previous_record)
        if previous_record['timesteps'] != current_record['timesteps']:
            raise ValueError('2000-step denoising timesteps differ: ' + sid)
        if not run.with_suffix('.png').is_file():
            raise FileNotFoundError(run.with_suffix('.png'))
        predictions[sid] = run.with_suffix('.png')
    return predictions


def make_sheet(destination, references, checkpoints):
    """One meeting slide per scene, with ERP and matched 90-degree nadir."""
    width, height, face_size = 488, 244, 300
    columns = len(checkpoints)
    sheet = Image.new('RGB', (columns * width, 2 * (height + 34) + face_size + 36), '#ededed')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('DejaVuSans.ttf', 18)
    forward_rays = local_rays(face_size)
    down_rays = np.stack((forward_rays[..., 0], -forward_rays[..., 2], forward_rays[..., 1]), axis=-1)
    for row, panels in enumerate((references, checkpoints)):
        for column, (label, path) in enumerate(panels):
            x, y = column * width, row * (height + 34)
            with Image.open(path) as im:
                rgb = im.convert('RGB')
            draw.text((x + 7, y + 6), label, font=font, fill='#202020')
            preview = ImageOps.contain(rgb, (width, height), Image.Resampling.LANCZOS)
            sheet.paste(preview, (x + (width - preview.width) // 2, y + 34 + (height - preview.height) // 2))
            if row == 1:
                crop = Image.fromarray(sample_erp(np.asarray(rgb), down_rays))
                bottom = 2 * (height + 34)
                draw.text((x + 7, bottom + 6), '90-degree floor view / ' + label.split(' / ')[0], font=font, fill='#202020')
                sheet.paste(crop, (x + (width - face_size) // 2, bottom + 36))
    sheet.save(destination, quality=95)


def summarize(source, output, protocol, historical):
    old_step, step = protocol['comparison_step'], protocol['checkpoint_step']
    body = ['<!doctype html><meta charset="utf-8">',
        '<style>body{font:17px system-ui;margin:24px}img{max-width:100%}</style>',
        f'<h1>状态 LoRA 2000、{old_step} 与 {step} 步</h1>',
        '<p>相同 Local、预测对象和投影、初始噪声、28步采样、CFG 4、全景 LoRA 0.5、状态 LoRA 1.0。</p>']
    for case in protocol['cases']:
        sid = case['id']
        previous = source / 'generation' / sid
        current = output / 'generation' / sid
        old = d.read(previous / 'predicted_state.json')
        new = d.read(current / 'predicted_state.json')
        diag.verify_record(protocol, case, 'predicted_state', new)
        if new['timesteps'] != old['timesteps']:
            raise ValueError('Checkpoint comparison used different denoising timesteps')
        image_path = output / (case['label'] + '_comparison.jpg')
        layout = source / 'inputs' / sid / 'predicted_state_layout.png'
        references = [('GT panorama', case['GT']), ('Panorama LoRA only', previous / 'no_state.png'),
            ('Shared predicted layout', layout)]
        checkpoints = [('2000 / predicted state', historical[sid]),
            (f'{old_step} / predicted state', previous / 'predicted_state.png'),
            (f'{step} / predicted state', current / 'predicted_state.png')]
        make_sheet(image_path, references, checkpoints)
        body.append(f'<h2>{html.escape(case["label"])}</h2><img src="{image_path.name}">'
            f'<p><a href="{daily.relative(current / "predicted_state.png", output)}">新生成原图</a> · '
            f'<a href="{daily.relative(case["local"], output)}">Local 输入</a> · '
            f'<a href="{daily.relative(layout, output)}">三组共用的预测布局</a></p>')
    temporary = output / 'index.tmp.html'
    temporary.write_text(''.join(body), encoding='utf-8')
    temporary.replace(output / 'index.html')
    d.atomic_json(output / 'COMPLETE.json', dict(checkpoint=protocol['checkpoint'], images=len(protocol['cases']),
        source_step=old_step, comparison_steps=[2000, old_step, step], visualization=str(output / 'index.html')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', type=int, default=4000)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true', help='Rebuild slides on CPU after generation')
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = daily.OUTPUT.resolve()
    checkpoint = (d.OUTPUT / 'train' / f'checkpoint-step{args.step:06d}').resolve()
    output = (args.output or (d.ROOT / 'qwen_edit_pano/outputs' /
        f'native_daily_ckpt003800_vs_{args.step:06d}_quick_v1')).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(source, checkpoint, output)
        historical = historical_predictions(source, protocol)
        pending = e.pending(output, protocol)
        print(dict(step=protocol['checkpoint_step'], pending=len(pending),
            cases=list(CASES), output=str(output)), flush=True)
        if args.prepare_only:
            return
        if pending:
            if args.summarize_only:
                raise ValueError('Finish both generation images before rebuilding the comparison')
            e.render(output, protocol)
        summarize(source, output, protocol, historical)
        print(output / 'index.html', flush=True)


if __name__ == '__main__':
    main()
