"""Read-only galleries of existing exports, independent of inference permission.

Verify saved-state hashes and frozen local observations. Report code-binding
changes explicitly; never waive them for generation or change a run manifest.
"""
import argparse
from html import escape
import io
import json
from pathlib import Path
import tempfile

from PIL import Image

from ..common import read, sha, validate_new_output, write
from .functional_pano_reporting_v1 import load_snapshot
from .assembly_presentation_visual import render_world
from .functional_pano_visual_v10 import write_explanation


def report(root, output):
    root=Path(root).resolve();output=Path(output).resolve()
    if output==root or output.is_relative_to(root):raise ValueError('Use a separate snapshot directory')
    manifests=list(root.glob('functional_pano*_run.json'))
    if len(manifests)!=1:raise ValueError('Expected exactly one functional-world run manifest')
    meta=read(manifests[0]);suite=read(root/'suite.json')
    if sha(root/'suite.json')!=meta['suite_sha256']:raise ValueError('Saved input schedule changed')
    if output.exists():
        saved=read(output/'snapshot_binding.json')
        if saved['source_root']!=str(root):raise ValueError('Snapshot belongs to another run')
        for p,h in saved['files'].items():
            if sha(output/p)!=h:raise ValueError('Saved snapshot changed: '+p)
        return read(output/'results.json')
    validate_new_output(output)
    mismatches=[];bindings={str(manifests[0]):sha(manifests[0]),str(root/'suite.json'):sha(root/'suite.json')}
    for p,h in meta['source_sha256'].items():
        actual=sha(p) if Path(p).is_file() else None
        if actual!=h:mismatches.append(dict(path=p,expected=h,actual=actual))
    for observation in meta['observation_bindings']:
        folder=root/'scenes'/observation['scene']/'observation'
        for relative,h in observation['files'].items():
            p=folder/relative
            if sha(p)!=h:raise ValueError('Frozen local observation changed: '+str(p))
            bindings[str(p)]=h
    snapshots=[]
    for item in suite['scenes']:
        scene=root/'scenes'/item['id']
        if (scene/'completion/summary.json').exists() or (scene/'completion/last_failure.json').exists():
            snapshot=load_snapshot(scene)
        else:snapshot=dict(record=dict(status='pending',world_exported=False),files={},bindings={})
        snapshots.append((item,snapshot));bindings.update(snapshot['bindings'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix=output.name+'.building_') as t:
        build=Path(t)/'snapshot';build.mkdir();records=[];cards=[]
        for item,snapshot in snapshots:
            sid=item['id'];record=dict(snapshot['record'],scene=sid);records.append(record);link=''
            if record['world_exported']:
                saved=build/'states'/sid;saved.mkdir(parents=True)
                for name,data in snapshot['files'].items():
                    p=saved/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
                gallery=build/'gallery'/sid;gallery.parent.mkdir(parents=True,exist_ok=True)
                state=json.loads(snapshot['files']['world_01/G_full.json'])
                with Image.open(io.BytesIO(snapshot['files']['input.png'])) as image:render_world(state,image,item['hfov'],gallery)
                write_explanation(saved/'world_01',gallery)
                link='<p><a href="gallery/'+escape(sid)+'/index.html">已保存世界可视化</a> · <a href="gallery/'+escape(sid)+'/scm_explanation.html">功能组合与关系残差</a></p>'
            cards.append('<article><h2>'+escape(sid)+'</h2><pre>'+escape(json.dumps({k:v for k,v in record.items() if k!='output_files'},ensure_ascii=False,indent=2))+'</pre>'+link+'</article>')
        result=dict(status='saved_world_snapshot',scheduled=len(records),exported=sum(r['world_exported'] for r in records),
            snapshot_only=True,model_calls=0,source_root=str(root),implementation_mismatches=mismatches,records=records)
        write(build/'results.json',result)
        intro='<h1>已保存对象世界：'+str(result['exported'])+'/'+str(result['scheduled'])+'</h1><p>这是只读快照。仅显示已导出的状态；失败样本如实列出。未启动推理、未接入 RGB 全景生成。ERP 是对象状态投影。</p>'
        if mismatches:intro+='<p>原运行的代码绑定有变化，原推理入口的检查仍会阻止续跑；此画廊没有修改或绕过推理许可。</p><pre>'+escape(json.dumps([x['path'] for x in mismatches],ensure_ascii=False,indent=2))+'</pre>'
        (build/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Saved world-state snapshot</title><style>body{font:16px system-ui;margin:24px}pre{white-space:pre-wrap}article{border-top:1px solid #ddd}</style>'+intro+''.join(cards))
        for p,h in bindings.items():
            if sha(p)!=h:raise ValueError('Saved source changed during snapshot: '+p)
        files={str(p.relative_to(build)):sha(p) for p in build.rglob('*') if p.is_file()}
        write(build/'snapshot_binding.json',dict(source_root=str(root),source_bindings=bindings,files=files,model_calls=0))
        build.rename(output)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=report(args.root,args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','implementation_mismatches')},ensure_ascii=False))
    print('Snapshot gallery: '+str(args.output.resolve()/'index.html'))


if __name__=='__main__':main()
