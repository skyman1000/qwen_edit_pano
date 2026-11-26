"""Same-process generation and atomic snapshot galleries for the v11.1 evidence patch."""
import argparse
from html import escape
import io
import json
from pathlib import Path
import sys
import tempfile

from PIL import Image

from ..common import read, sha, validate_new_output, write
from . import functional_pano_world_v11_1 as model
from . import functional_pano_io_v11_1 as run_io
from .functional_pano_io_v11 import load_snapshot
from .assembly_presentation_visual import render_world
from .functional_pano_visual_v11 import write_explanation

MANIFEST = 'report_binding.json'


def report_saved(root, output, expected_records=None):
    root = Path(root).resolve(); output = Path(output).resolve(); suite = run_io.check(root)
    if output == root or output.is_relative_to(root): raise ValueError('Use a separate report directory')
    if output.exists():
        manifest = read(output/MANIFEST)
        if manifest['source_root'] != str(root): raise ValueError('Report belongs to another source run')
        for path, expected in manifest['source_bindings'].items():
            if sha(path) != expected: raise ValueError('Source changed since report: '+path)
        for path, expected in manifest['report_files'].items():
            if sha(output/path) != expected: raise ValueError('Report snapshot changed: '+path)
        return read(output/'results.json')
    validate_new_output(output)
    receipts = {r['scene']:r for r in expected_records} if expected_records is not None else None
    if receipts is not None and set(receipts) != {s['id'] for s in suite['scenes']}:
        raise ValueError('Generation receipts and scheduled scenes differ')
    blocked = {r['scene']:r for r in suite['blocked']}; snapshots = []; bindings = {}
    for item in suite['scenes']:
        sid = item['id']
        if sid in blocked:
            snapshot = dict(record=dict(status='blocked_observation',world_exported=False,error=blocked[sid]['error']),files={},bindings={})
        else: snapshot = load_snapshot(root/'scenes'/sid,receipts[sid] if receipts is not None else None)
        snapshots.append((item,snapshot)); bindings.update(snapshot['bindings'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix=output.name+'.building_') as temporary:
        build = Path(temporary)/'report'; build.mkdir(); cards = []; records = []
        for item,snapshot in snapshots:
            sid = item['id']; record = dict(snapshot['record'],scene=sid); records.append(record); link = ''
            if record['world_exported']:
                saved = build/'states'/sid; saved.mkdir(parents=True)
                for name,data in snapshot['files'].items():
                    p = saved/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(data)
                state = json.loads(snapshot['files']['world_01/G_full.json']); gallery = build/'gallery'/sid
                gallery.parent.mkdir(parents=True,exist_ok=True)
                with Image.open(io.BytesIO(snapshot['files']['input.png'])) as image: render_world(state,image,item['hfov'],gallery)
                write_explanation(saved/'world_01',gallery)
                link = '<p><a href="gallery/'+escape(sid)+'/index.html">世界状态可视化</a> · <a href="gallery/'+escape(sid)+'/scm_explanation.html">功能组合与关系残差</a> · <a href="states/'+escape(sid)+'/world_01/G_full.json">G_full.json</a></p>'
            display = {k:v for k,v in record.items() if k!='output_files'}
            cards.append('<article><h2>'+escape(sid)+'</h2><pre>'+escape(json.dumps(display,ensure_ascii=False,indent=2))+'</pre>'+link+'</article>')
        result = dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',
                      scheduled=len(records),exported=sum(r['world_exported'] for r in records),records=records)
        write(build/'results.json',result)
        (build/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v11.1</title><style>body{font:16px system-ui;margin:24px}pre{white-space:pre-wrap}article{border-top:1px solid #ccc}</style><h1>CauPano：局部观测 → 一个周围 360° 对象世界</h1><p>单一相机方位/距离与物体关系布局，功能组合不再叠加坐标。蓝色为固定观测，橙色为新增假设。ERP 是状态投影；语义与物理有效性仍需检查。</p>'+''.join(cards))
        run_io.check(root)
        for path, expected in bindings.items():
            if sha(path) != expected: raise ValueError('Source changed while rendering: '+path)
        report_files = {str(p.relative_to(build)):sha(p) for p in build.rglob('*') if p.is_file()}
        write(build/MANIFEST,dict(source_root=str(root),source_bindings=bindings,report_files=report_files,
            generation_receipts_provided=receipts is not None,source_state_modified=False))
        build.rename(output)
    return result


def generate_and_report(root, output, backend=None):
    output = Path(output).resolve()
    if output.exists():
        saved = report_saved(root,output)
        if saved['status']=='complete_needs_review': return saved
        raise FileExistsError('Choose a new report directory for a previously saved partial snapshot')
    validate_new_output(output)
    generation = model.generate(root,backend)
    if generation['status']=='partial_or_failed': return generation
    return report_saved(root,output,expected_records=generation['records'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('report','generate-report'))
    parser.add_argument('--root',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    try:
        result = report_saved(args.root,args.output) if args.action=='report' else generate_and_report(args.root,args.output)
        print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True)
        if (args.output/'index.html').exists(): print('World-state gallery: '+str(args.output.resolve()/'index.html'),flush=True)
        else: print('Report not committed; accepted stage checkpoints are preserved for resume.',flush=True)
        return int(result['status']=='partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc: parser.exit(2,str(exc)+'\n')


if __name__=='__main__': sys.exit(main())
