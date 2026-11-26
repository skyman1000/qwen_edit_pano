"""Six-step, two-GPU memory/speed probe; never writes formal checkpoints."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time

from safetensors import safe_open

from . import data as d
from .train import latest
from ..native_layout.run import stat
from ..scaled_world.runtime import EpochSampler

ROOT = d.OUTPUT / 'l40_probes'


def source_files(checkpoint):
    return {name: stat(checkpoint / name) for name in ('control.safetensors', 'optimizer.pt', 'config.json', 'COMPLETE.json')}


def schedule(rows, start, batch, normal_steps=4):
    if normal_steps < 2: raise ValueError('Need warmup plus at least one ordinary timing step')
    largest_objects = max(rows, key=lambda r: len(r['control_objects']))
    largest_text = None; largest_tokens = -1; sizes = {}
    for i, row in enumerate(rows, 1):
        # Header shapes only: no image decoding, tensor loading or hashes.
        with safe_open(str(row['native_cache']), framework='pt', device='cpu') as f:
            tokens = f.get_slice('entities').get_shape()[0] + f.get_slice('global_embeddings').get_shape()[0]
        sizes[row['id']] = tokens
        if tokens > largest_tokens: largest_text = row; largest_tokens = tokens
        if i % 2000 == 0: print(dict(stage='L40_probe_cache_headers', completed=i, total=len(rows)), flush=True)
    sampler = EpochSampler(len(rows), 0); steps = []
    for i in range(normal_steps):
        ids = [rows[sampler.index((start + i) * batch + j)]['id'] for j in range(batch)]
        steps.append(dict(phase='warmup' if i == 0 else 'normal', ids=ids))
    stresses = [('stress_max_objects', largest_objects), ('stress_max_text', largest_text)]
    for phase, row in stresses: steps.append(dict(phase=phase, ids=[row['id']] * batch))
    return dict(version='native_region_L40_probe_schedule_v1', resume_step=start, effective_batch=batch, steps=steps,
        stress_samples={phase: dict(id=row['id'], objects=len(row['control_objects']), text_tokens=sizes[row['id']])
            for phase, row in stresses}, selection='all train-cache text shapes and object counts; no hashes')


def command(output, checkpoint, config, count, chunk):
    return [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
        '-m', __package__ + '.train', '--pack', config['pack'], '--output', str(output / 'run'),
        '--resume', str(checkpoint), '--steps', str(d.read(checkpoint / 'COMPLETE.json')['step'] + count),
        '--rank', str(config['rank']), '--effective-batch', str(config['effective_batch']),
        '--activation-storage', 'cpu', '--attention-chunk', str(chunk), '--gradient-bucket-mib', '16',
        '--benchmark-steps', str(count), '--benchmark-schedule', str(output / 'SCHEDULE.json')]


def prepare(root, output, normal_steps, chunk):
    checkpoint = latest(root)
    if checkpoint is None: raise ValueError('No complete native regional-LoRA checkpoint')
    config = d.read(checkpoint / 'config.json'); start = d.read(checkpoint / 'COMPLETE.json')['step']
    if config['version'] != d.VERSION or config['smoke'] or config['world_size'] != 2 or config['effective_batch'] != 8:
        raise ValueError('Use the complete two-GPU, global-batch8 production checkpoint')
    plan, rows = d.inputs(Path(config['pack'])); rows = d.selected(rows)
    if plan != config['plan'] or [r['id'] for r in rows] != config['train_ids']:
        raise ValueError('Production dataset differs from checkpoint')
    if chunk < 1: raise ValueError('Attention chunk must be positive')
    output.mkdir(parents=True, exist_ok=True)
    sched = schedule(rows, start, config['effective_batch'], normal_steps)
    protocol = dict(checkpoint=str(checkpoint), source_files=source_files(checkpoint),
        resume_step=start, optimizer_steps=len(sched['steps']), normal_timed_steps=normal_steps - 1,
        activation_storage='cpu', attention_chunk=chunk, gradient_bucket_mib=16, effective_batch=8,
        schedule=sched, training_updates_discarded=True, formal_training_performed=False,
        full_run_certified=False, hashes_computed=False)
    if (output / 'PROTOCOL.json').exists() and d.read(output / 'PROTOCOL.json') != protocol:
        raise ValueError('Probe protocol changed; use a new --output')
    d.atomic_json(output / 'PROTOCOL.json', protocol); d.atomic_json(output / 'SCHEDULE.json', sched)
    return protocol, config


def summarize(output, protocol, returncode):
    checkpoint = Path(protocol['checkpoint'])
    unchanged = source_files(checkpoint) == protocol['source_files']
    if not unchanged: raise ValueError('Source checkpoint metadata changed')
    if latest(output / 'run') is not None: raise AssertionError('Discarded probe unexpectedly saved weights')
    result = dict(status='passed' if returncode == 0 else 'cuda_oom',
        checkpoint=str(checkpoint), source_checkpoint_unchanged=unchanged, output=str(output),
        optimizer_updates_discarded=True, formal_training_performed=False, full_run_certified=False)
    if returncode == 0:
        bench = d.read(output / 'run/BENCHMARK.json')
        logs = d.read_rows(output / 'run/train_log.jsonl')
        if len(logs) != protocol['optimizer_steps']: raise ValueError('Probe did not finish all normal/stress steps')
        for row, step in zip(logs, protocol['schedule']['steps']):
            if row['benchmark_phase'] != step['phase'] or [s['id'] for s in row['samples']] != step['ids']:
                raise ValueError('Actual benchmark samples differ from schedule')
        seconds = bench['mean_seconds_per_step']
        result.update(benchmark=bench, stress_samples=protocol['schedule']['stress_samples'],
            mean_seconds_per_step=seconds, seconds_per_1000_steps=1000 * seconds,
            estimated_remaining_to10000_days=max(10000 - protocol['resume_step'], 0) * seconds / 86400,
            actual_GPU=bench['gpu'], actual_GPU_total_gib=bench['gpu_total_gib'],
            peak_allocated_gib=bench['peak_allocated_gib'], peak_reserved_gib=bench['peak_reserved_gib'],
            minimum_post_step_free_gib=bench['minimum_post_step_free_gib'],
            tight_memory_margin=bench['minimum_post_step_free_gib'] < 1.,
            image_and_text_gradients_seen=all(r['image_control_gradient'] and r['text_control_gradient'] for r in logs))
    d.atomic_json(output / 'RESULT.json', result)
    ROOT.mkdir(parents=True, exist_ok=True)
    d.atomic_json(ROOT / 'LATEST.json', dict(output=str(output), result=str(output / 'RESULT.json'), status=result['status']))
    print({k: v for k, v in result.items() if k not in ('benchmark',)}, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=d.OUTPUT / 'train')
    p.add_argument('--output', type=Path)
    p.add_argument('--normal-steps', type=int, default=4, help='Includes one warmup; two stress steps are appended')
    p.add_argument('--attention-chunk', type=int, default=256)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args(); root = args.root.resolve()
    output = (args.output or ROOT / ('probe_job' + os.environ.get('SLURM_JOB_ID', 'manual') + '_' + str(time.time_ns()))).resolve()
    protocol, config = prepare(root, output, args.normal_steps, args.attention_chunk)
    print(dict(stage='L40_probe_prepared', output=str(output), resume=protocol['checkpoint'],
        steps=protocol['optimizer_steps'], stress_samples=protocol['schedule']['stress_samples']), flush=True)
    if args.prepare_only: return
    logfile = output / 'probe.log'
    print(dict(stage='L40_probe_start', log=str(logfile), updates_will_be_discarded=True), flush=True)
    with logfile.open('w') as log:
        process = subprocess.run(command(output, Path(protocol['checkpoint']), config,
            protocol['optimizer_steps'], args.attention_chunk), stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        message = logfile.read_text(); print(message[-8000:], flush=True)
        if 'CUDA out of memory' not in message and 'torch.OutOfMemoryError' not in message:
            process.check_returncode()
    result = summarize(output, protocol, process.returncode)
    if result['status'] != 'passed': raise SystemExit(2)


if __name__ == '__main__': main()
