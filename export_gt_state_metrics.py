"""Verify/export the completed 923-image full-GT-state arm; no model execution."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'qwen_edit_pano/outputs/native_pano_gt_A10000_val923_v1'
GLOBAL = ('fid', 'fidclip', 'fidpole', 'fidequ', 'faed', 'is', 'cs',
          'qaquality', 'qaaesthetic', 'brisque', 'niqe')
FACES = ('front', 'right', 'back', 'left', 'up', 'down')
ORDER = ('Local-LPIPS', 'Local-SSIM', 'Local-DISTS', 'Cube-LPIPS', 'Cube-SSIM',
         'Cube-DISTS', 'FID', 'FIDclip', 'FIDpole', 'FIDequ', 'FAED',
         'QAaesthetic', 'NIQE', 'QAquality', 'BRISQUE', 'Places365-IS', 'CLIPScore',
         'Nonfront-LPIPS', 'Nonfront-SSIM', 'Nonfront-DISTS')
LABELS = {'fid':'FID', 'fidclip':'FIDclip', 'fidpole':'FIDpole', 'fidequ':'FIDequ',
          'faed':'FAED', 'is':'Places365-IS', 'cs':'CLIPScore', 'qaquality':'QAquality',
          'qaaesthetic':'QAaesthetic', 'brisque':'BRISQUE', 'niqe':'NIQE'}
HIGHER = {'Local-SSIM', 'Cube-SSIM', 'Nonfront-SSIM', 'Places365-IS', 'CLIPScore', 'QAquality', 'QAaesthetic'}


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.benchmark.resolve()
    paths = {name:root/path for name,path in {
        'plan':'plan.json', 'generation':'GENERATION_COMPLETE.json',
        'global':'evaluation/gt_state/summary.json',
        'paired':'paired_metrics_512_cube/gt_state/summary.json',
        'paired_records':'paired_metrics_512_cube/gt_state/per_sample.jsonl',
        'standard_ssim':'ssim_wang_rgb_float_512_v1/summary.json',
        'standard_ssim_records':'ssim_wang_rgb_float_512_v1/per_sample.jsonl',
    }.items()}
    for p in paths.values():
        require(p.is_file(), 'Missing required completed result: '+str(p))
    plan, generation = read(paths['plan']), read(paths['generation'])
    ids = plan['ids']
    require(len(ids)==len(set(ids))==923, 'Expected 923 unique fixed IDs')
    require(plan['checkpoint_step']==10000, 'Expected full-GT-state A10000 checkpoint')
    require(generation['state_conditioning']['gt_state'] is True, 'GT state is not enabled')
    require(set(generation['sources']['gt_state'])==set(ids), 'GT-state generation IDs differ')
    global_report, paired, ssim = [read(paths[k]) for k in ('global','paired','standard_ssim')]
    require(global_report['complete'] and global_report['n_generated_images']==global_report['n_reference_images']==923,
            'Global evaluation incomplete')
    require(paired['complete'] and paired['arm']=='gt_state' and paired['samples']==923, 'Paired evaluation incomplete')
    require(ssim['complete'] and ssim['samples_per_arm']==923 and ssim['protocol']['ids']==ids,
            'Corrected SSIM evaluation incomplete')
    protocol = ssim['protocol']
    require(protocol['size']==512 and protocol['quantize'] is False and
            protocol['clip_negative_cs'] is False and protocol['downsample'] is False,
            'Expected unified RGB float SSIM@512')
    rows = lines(paths['paired_records'])
    indexed = {(r['id'],r['region']):r for r in rows}
    expected = {(sid,region) for sid in ids for region in ('local_diagnostic','cubemap')}
    require(len(rows)==len(indexed)==1846 and set(indexed)==expected, 'Paired records missing/duplicated')
    require(all(r['arm']=='gt_state' for r in rows), 'Wrong arm in paired cache')
    sr = [r for r in lines(paths['standard_ssim_records']) if r['arm']=='gt_state']
    require(len(sr)==len({r['id'] for r in sr})==923 and {r['id'] for r in sr}==set(ids),
            'GT-state corrected SSIM records missing/duplicated')
    for r in sr:
        require(set(r['faces'])==set(FACES), 'Incomplete corrected SSIM faces')
        require(abs(r['cube_mean']-statistics.fmean(r['faces'].values()))<1e-12, 'SSIM cube aggregation mismatch')
        require(abs(r['nonfront_mean']-statistics.fmean(r['faces'][face] for face in FACES if face!='front'))<1e-12,
                'SSIM nonfront aggregation mismatch')
    ssim_means = ssim['means']['gt_state']
    for region in ('local_diagnostic','cube_mean','nonfront_mean'):
        require(abs(statistics.fmean(r[region] for r in sr)-ssim_means[region])<1e-12,
                'Corrected SSIM mean mismatch: '+region)
    values = {}
    for metric in GLOBAL:
        result = global_report['results'][metric]
        require(result['status']=='ok' and math.isfinite(result['value']), 'Global metric missing/failed: '+metric)
        values[LABELS[metric]] = result['value']
    for label, region, cache_region in [('Local','local_diagnostic','local_diagnostic'),('Cube','cube_mean','cubemap')]:
        for metric in ('lpips','dists'):
            value = statistics.fmean(indexed[sid,cache_region][metric] for sid in ids)
            require(abs(value-paired['means'][region][metric])<1e-12, 'Perceptual mean mismatch')
            values[label+'-'+metric.upper()] = value
        values[label+'-SSIM'] = ssim_means[region]
    for metric in ('lpips','dists'):
        value = statistics.fmean(indexed[sid,'cubemap']['faces'][face][metric]
                                 for sid in ids for face in FACES if face!='front')
        require(abs(value-paired['means']['nonfront_mean'][metric])<1e-12, 'Nonfront perceptual mean mismatch')
        values['Nonfront-'+metric.upper()] = value
    values['Nonfront-SSIM'] = ssim_means['nonfront_mean']
    output = root/'gt_state_metrics_standard.csv'
    temp = output.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['metric','direction','gt_state'])
        writer.writeheader()
        writer.writerows(dict(metric=k,direction='higher' if k in HIGHER else 'lower',gt_state=values[k]) for k in ORDER)
    temp.replace(output)
    detail = dict(complete=True, samples=923, arm='gt_state', conditioning='Local RGB + full GT scene state',
                  checkpoint=plan['checkpoint'], generation_size=[plan['width'],plan['height']],
                  steps=plan['steps'],cfg=plan['cfg'], metric_count=dict(primary=17,supplementary=3),
                  metrics={k:values[k] for k in ORDER},
                  nonfront=dict(lpips=values['Nonfront-LPIPS'],ssim=values['Nonfront-SSIM'],dists=values['Nonfront-DISTS']),
                  sources={k:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k,p in paths.items()},
                  method='Verified/reaggregated existing completed metric records; no diffusion or metric-network inference')
    output.with_suffix('.json').write_text(json.dumps(detail,indent=2)+'\n')
    for k in ORDER:
        print(f'{k:18s} {values[k]:.6f}')
    print('Verified: 923 GT-state samples; 17 primary + 3 Nonfront metrics complete; unified SSIM.\nCSV:',output)


if __name__=='__main__':
    main()
