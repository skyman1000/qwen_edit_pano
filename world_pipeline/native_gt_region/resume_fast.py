"""User-run two-GPU runtime probe, then resume with the fastest measured choice.

Never changes the loss, learning rate, effective batch or checkpoint weights.
Probe optimizer updates live only in subprocess memory and are discarded.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from . import data as d
from .train import latest

PROFILES = (
    dict(name='cpu256',activation_storage='cpu',attention_chunk=256,gradient_bucket_mib=0),
    dict(name='gpu256',activation_storage='gpu',attention_chunk=256,gradient_bucket_mib=16),
    dict(name='gpu1024',activation_storage='gpu',attention_chunk=1024,gradient_bucket_mib=16),
)


def choose(results):
    # Keep measured headroom; the probe is short and does not cover every scene.
    eligible=[r for r in results if r['gpu_total_gib']-r['peak_reserved_gib']>=10]
    if not eligible:raise ValueError('No measured profile has 10GiB memory headroom')
    return min(eligible,key=lambda r:r['mean_seconds_per_step'])


def command(profile,output,resume,steps,benchmark_steps=0):
    return [sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2',
        '-m',__package__+'.train','--output',str(output),'--resume',str(resume),'--steps',str(steps),
        '--activation-storage',profile['activation_storage'],'--attention-chunk',str(profile['attention_chunk']),
        '--gradient-bucket-mib',str(profile['gradient_bucket_mib']),'--save-every','100',
        '--benchmark-steps',str(benchmark_steps)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=d.OUTPUT/'train');p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--probe-only',action='store_true');a=p.parse_args()
    root=a.root.resolve();checkpoint=latest(root)
    if checkpoint is None:raise ValueError('Wait for the existing training to save a complete checkpoint')
    step=d.read(checkpoint/'COMPLETE.json')['step']
    if step<500:raise ValueError('This transition is intended after at least step500')
    if step>=a.steps:print(dict(already_reached=step,requested=a.steps),flush=True);return
    # Invoke only after the old process exits (recommended Slurm afterany dependency).
    stop=root/'STOP'
    if stop.exists():
        stop.rename(root/('STOP_consumed_step'+str(step)+'_'+os.environ.get('SLURM_JOB_ID','manual')))
    probe_root=d.OUTPUT/'speed_probes'/('step'+str(step)+'_job'+os.environ.get('SLURM_JOB_ID',str(os.getpid())))
    probe_root.mkdir(parents=True,exist_ok=True);results=[];failed=[]
    for profile in PROFILES:
        output=probe_root/profile['name']
        logfile=probe_root/(profile['name']+'.log')
        print(dict(stage='start_speed_probe',profile=profile['name'],log=str(logfile)),flush=True)
        with logfile.open('w') as log:
            process=subprocess.run(command(profile,output,checkpoint,a.steps,benchmark_steps=4),stdout=log,stderr=subprocess.STDOUT)
        if process.returncode:
            diagnostic=logfile.read_text()
            print(diagnostic[-12000:],flush=True)
            if 'CUDA out of memory' in diagnostic or 'torch.OutOfMemoryError' in diagnostic:
                failed.append(dict(profile=profile,reason='CUDA OOM in isolated discarded probe',log=str(logfile)))
                continue
            process.check_returncode()
        result=dict(**d.read(output/'BENCHMARK.json'),profile=profile)
        results.append(result)
        print(dict(stage='speed_probe',profile=profile['name'],seconds_per_step=result['mean_seconds_per_step'],
            peak_reserved_gib=result['peak_reserved_gib']),flush=True)
    selected=choose(results)
    baseline=next((r for r in results if r['profile']['name']=='cpu256'),None)
    selection=dict(resume=str(checkpoint),profiles=results,failed_profiles=failed,selected=selected['profile'],
        measured_speedup=baseline['mean_seconds_per_step']/selected['mean_seconds_per_step'] if baseline else None,
        target_step=a.steps,effective_batch=8,loss_unchanged=True,optimizer_state_restored=True,
        probe_updates_discarded=True,full_dataset_memory_certified=False)
    d.atomic_json(probe_root/'SELECTION.json',selection)
    print(dict(stage='selected_runtime',**selection['selected'],speedup=selection['measured_speedup']),flush=True)
    if not a.probe_only:
        subprocess.run(command(selected['profile'],root,checkpoint,a.steps),check=True)


if __name__=='__main__':main()
