"""Resume the frozen cross-building plan with isolated subprocess stdin.

The old launcher/module are hash-pinned by existing plans. Leave them intact;
this entry changes orchestration only, validates and reuses existing exports.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ..common import ROOT,read,write,sha
from . import cross_building_world as original

SCRIPT=ROOT/'qwen_edit_pano/scripts/continue_cross_building_world.sh'
ENTRY='continuation_entry_20261110.json'
MODULE='qwen_edit_pano.world_pipeline.completion.continue_cross_building_world'


def bind_entry(root):
    value=dict(kind='cross_building_stdin_isolated_continuation_v1',
        original_plan_sha256=sha(root/'plan.json'),
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),SCRIPT)},
        original_plan_modified=False,generation_method_modified=False,
        original_outputs_reused_after_validation=True,subprocess_stdin='DEVNULL',srun_input='none')
    path=root/ENTRY
    if path.exists():
        if read(path)!=value:raise ValueError('Continuation entry or original plan changed; inspect '+str(path))
    else:write(path,value)


def building_complete(root,building,selected):
    items=[s for s in selected if s['building']==building]
    if not items:raise ValueError('Building not scheduled: '+building)
    for s in items:
        work=original.view_root(root,s);scene=work/'current/scenes'/s['id']
        if not (scene/'completion/summary.json').exists():return False
        original.model.check(work/'current');sm=original.model.verify(scene)
        if not sm.get('world_exported') or sm.get('backend_failed'):return False
        obsroot=root/'buildings'/building/'observations'
        suite=original.observer.check_run(obsroot)
        src=next(x for x in suite['scenes'] if x['id']==s['id'])
        _,obs=original.model.base.observations.observed_source(obsroot,src)
        final=read(scene/'completion/world_01/G_full.json')
        if final['objects'][:len(obs['objects'])]!=obs['objects']:
            raise ValueError('Completed state no longer preserves original observation: '+s['id'])
    return True


def status(root):
    config,selected=original.check(root)
    buildings=[dict(building=b,scheduled=sum(s['building']==b for s in selected),
                    complete=building_complete(root,b,selected)) for b in config['buildings']]
    return dict(scheduled=len(selected),buildings=buildings,
        completed_buildings=sum(b['complete'] for b in buildings),
        pending_buildings=sum(not b['complete'] for b in buildings),no_model_calls=True)


def run_process(argv,logfile):
    """Never inherit terminal/list stdin, including on the local-allocation path."""
    logfile.parent.mkdir(parents=True,exist_ok=True)
    print(json.dumps(dict(command=argv,stdin='DEVNULL'),ensure_ascii=False),flush=True)
    try:
        with logfile.open('a') as log, subprocess.Popen(argv,stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code=proc.wait()
        return 128-code if code<0 else code
    except FileNotFoundError as exc:
        print(str(exc),file=sys.stderr,flush=True);return 127


def run_stage(root,building,phase):
    qwen=os.environ.get('CAUPANO_QWEN_PYTHON','/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python')
    wild=os.environ.get('CAUPANO_WILDDET_PYTHON','/data-nfs/gpu1-2/u13529658780/.conda/envs/wilddet3d/bin/python')
    if phase=='worlds':
        argv=[qwen,'-u','-m','qwen_edit_pano.world_pipeline.completion.cross_building_world',
              'generate','--root',str(root),'--building',building]
    else:
        argv=[wild if phase=='observer3d' else qwen,'-u','-m',
              'qwen_edit_pano.world_pipeline.completion.assembly_multiscene',phase,
              '--root',str(root/'buildings'/building/'observations'),'--backend','qwen']
    if os.environ.get('SLURM_JOB_ID'):
        if os.environ.get('CUDA_VISIBLE_DEVICES') in ('','-1'):
            print('Existing allocation explicitly hides GPUs; no generation started.',file=sys.stderr);return 2
    else:
        srun=shutil.which('srun')
        if not srun:print('srun unavailable; no generation started.',file=sys.stderr);return 127
        argv=[srun,'--input=none','-p',os.environ.get('CAUPANO_SRUN_PARTITION','debug'),
              '--nodelist='+os.environ.get('CAUPANO_SRUN_NODE','GPU3'),'--nodes=1','--ntasks=1',
              '--gres=gpu:1','--cpus-per-task=4','--mem=48G','--qos=normal',
              '--time='+os.environ.get('CAUPANO_CROSS_TIME_LIMIT','04:00:00')]+argv
    return run_process(argv,root/'buildings'/building/(phase+'.log'))


def resume(root):
    config,selected=original.check(root);bind_entry(root)
    first_failure=0
    # A Python list is independent of stdin. Children cannot consume the schedule.
    for index,building in enumerate(config['buildings'],1):
        print(f'Building {index}/{len(config["buildings"])}: {building}',flush=True)
        if building_complete(root,building,selected):
            print('Validated complete building: reuse all saved worlds; no GPU stage submitted.',flush=True)
            continue
        for phase in ('observer2d','observer3d','worlds'):
            code=run_stage(root,building,phase)
            original.record_exit(root,building,phase,code)
            if code and not first_failure:first_failure=code
            if code not in (0,1):break
        original.report(root)
    result=original.report(root)
    complete=result['complete']==result['scheduled']
    return first_failure or int(not complete)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('resume','status','report'))
    p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='resume':return resume(root)
        if a.action=='status':result=status(root)
        else:result=original.report(root)
        print(json.dumps(result,ensure_ascii=False),flush=True);return 0
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
