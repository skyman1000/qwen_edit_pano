"""CPU runtime equivalence, resume and actual tiny-model training-loop checks."""
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors.torch import save_file,load_file

from . import train as t
from .model import FullGTContext,TrainingProcessor,freeze_base,IMAGE,TEXT
from .parallel import average_control_gradients
from .resume_fast import choose,command
from ..id_binding_world.parallel import average_gradients


def bucket_worker(rank,path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
    parameters=torch.nn.ParameterList([torch.nn.Parameter(torch.arange(6.).reshape(2,3)),
        torch.nn.Parameter(torch.tensor([2.,3.])),torch.nn.Parameter(torch.tensor([5.]))])
    for p in parameters[:2]:p.grad=torch.ones_like(p)*(rank+1)
    average_gradients(parameters);expected=[p.grad.clone() if p.grad is not None else None for p in parameters]
    for bucket in (16,0.000001):
        for p in parameters[:2]:p.grad=torch.ones_like(p)*(rank+1)
        average_control_gradients(parameters,bucket)
        for p,want in zip(parameters,expected):
            if want is None:assert p.grad is None
            else:torch.testing.assert_close(p.grad,want,rtol=0,atol=0)
    dist.destroy_process_group()


class SpeedTests(unittest.TestCase):
    def test_resume_allows_storage_but_not_training_changes(self):
        saved=dict(loss='flow+.25region',lr=5e-5,effective_batch=8,activation_storage='CPU')
        t.check_resume_contract(saved,{**saved,'activation_storage':'GPU'})
        for key,value in [('loss','flow'),('lr',1e-4),('effective_batch',16)]:
            with self.assertRaises(ValueError):t.check_resume_contract(saved,{**saved,key:value})

    def test_chunk_changes_preserve_outputs_and_gradients(self):
        torch.manual_seed(19);features=[torch.randn(2,4),torch.randn(1,4)]
        support=torch.tensor([[1,0],[1,1],[0,1],[0,0]],dtype=torch.bool)
        inputs=[torch.randn(1,12,2,4) for _ in range(3)];results=[]
        for chunk in (3,8):
            ctx=FullGTContext(features,support,[0,0],chunk);ctx.append(torch.randn(1,3,4),None)
            q,k,v=[x.clone().requires_grad_() for x in inputs]
            out=ctx.attention(q,k,v);out.square().mean().backward()
            results.append((out.detach(),q.grad,k.grad,v.grad))
        for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)

    def test_bucket_reduction_matches_legacy_two_process(self):
        with tempfile.TemporaryDirectory() as td:
            torch.multiprocessing.start_processes(bucket_worker,args=(str(Path(td)/'gloo'),),
                nprocs=2,join=True,start_method='spawn')

    def test_probe_selection_and_commands_keep_batch_and_optimizer(self):
        profiles=[dict(mean_seconds_per_step=100,gpu_total_gib=140,peak_reserved_gib=44),
            dict(mean_seconds_per_step=60,gpu_total_gib=140,peak_reserved_gib=70),
            dict(mean_seconds_per_step=50,gpu_total_gib=140,peak_reserved_gib=135)]
        self.assertIs(choose(profiles),profiles[1])
        cmd=command(dict(activation_storage='gpu',attention_chunk=1024,gradient_bucket_mib=16),
            Path('/tmp/probe'),Path('/tmp/checkpoint-step000500'),6000,4)
        self.assertIn('--resume',cmd);self.assertIn('--benchmark-steps',cmd)
        self.assertEqual(cmd[cmd.index('--save-every')+1],'100')
        self.assertNotIn('--effective-batch',cmd);self.assertNotIn('--rank',cmd)

    def test_probe_driver_reports_OOM_and_resumes_unchanged_source(self):
        import subprocess
        from . import resume_fast as driver
        with tempfile.TemporaryDirectory() as td,ExitStack() as stack:
            root=Path(td);out=root/'train';ckpt=out/'checkpoint-step000500';ckpt.mkdir(parents=True)
            (ckpt/'COMPLETE.json').write_text('{"step":500}')
            (ckpt/'control.safetensors').write_bytes(b'untouched test marker')
            (out/'STOP').touch();calls=[]
            def fake_run(cmd,**kwargs):
                calls.append(cmd)
                if cmd[cmd.index('--benchmark-steps')+1]!='0':
                    output=Path(cmd[cmd.index('--output')+1]);output.mkdir(parents=True)
                    storage=cmd[cmd.index('--activation-storage')+1];chunk=cmd[cmd.index('--attention-chunk')+1]
                    if storage=='gpu' and chunk=='256':
                        kwargs['stdout'].write('torch.OutOfMemoryError: CUDA out of memory\n')
                        return subprocess.CompletedProcess(cmd,1)
                    (output/'BENCHMARK.json').write_text(json.dumps(dict(gpu_total_gib=140,peak_reserved_gib=70,
                        mean_seconds_per_step=100 if storage=='cpu' else 60)))
                return subprocess.CompletedProcess(cmd,0)
            stack.enter_context(patch.object(driver.d,'OUTPUT',root))
            stack.enter_context(patch.object(driver.subprocess,'run',side_effect=fake_run))
            stack.enter_context(patch.dict('os.environ',{'SLURM_JOB_ID':'CPUtest'}))
            with patch('sys.argv',['probe','--root',str(out),'--steps','6000']):driver.main()
            selection=json.loads(next(root.glob('speed_probes/*/SELECTION.json')).read_text())
            self.assertEqual(selection['selected']['name'],'gpu1024')
            self.assertEqual(len(selection['failed_profiles']),1)
            self.assertEqual(len(calls),4);self.assertEqual(calls[-1][calls[-1].index('--resume')+1],str(ckpt))
            self.assertFalse((out/'STOP').exists())
            self.assertEqual((ckpt/'control.safetensors').read_bytes(),b'untouched test marker')

    def test_CPU_watcher_waits_for_complete_checkpoint_before_stop(self):
        from . import stop_after as watcher
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);marker=root/'checkpoint-step000500'/'COMPLETE.json'
            def sleep(unused):
                self.assertFalse((root/'STOP').exists());marker.parent.mkdir();marker.write_text('{"step":500}')
            with patch.object(watcher.time,'sleep',side_effect=sleep) as wait,patch('sys.argv',['watch','--root',str(root)]):
                watcher.main()
            self.assertEqual(wait.call_count,1);self.assertTrue((root/'STOP').is_file())

    def test_actual_train_main_resume_and_discarded_benchmark_on_CPU(self):
        from diffusers import QwenImageTransformer2DModel,FlowMatchEulerDiscreteScheduler,AutoencoderKLQwenImage
        from peft import LoraConfig
        from qwen_edit_pano.paired_circular import install_circular_padding
        class CPUParallel:
            size=1;rank=0;local_rank=0;device=torch.device('cpu');main=True
            def barrier(self):pass
            def mean(self,v):return float(v)
            def any(self,v):return bool(v)
            def gather(self,v):return [v]
            def close(self):pass
        def model_factory(*unused):
            torch.manual_seed(12)
            m=QwenImageTransformer2DModel(patch_size=2,in_channels=64,out_channels=16,num_layers=2,
                attention_head_dim=16,num_attention_heads=2,joint_attention_dim=32,axes_dims_rope=(4,6,6),zero_cond_t=True)
            for name,targets in [('pano',IMAGE),('control',IMAGE+TEXT)]:
                m.add_adapter(LoraConfig(r=2,lora_alpha=2,target_modules=targets,lora_dropout=0),adapter_name=name)
            m.set_adapters(['pano','control'],weights=[.5,1.]);freeze_base(m)
            m.set_attn_processor({name:TrainingProcessor(p) for name,p in m.attn_processors.items()})
            install_circular_padding(m,1);m.enable_gradient_checkpointing();return m
        with tempfile.TemporaryDirectory() as td,ExitStack() as stack:
            root=Path(td);rows=[];plan=dict(height=32,padding_columns=1,base_snapshot='CPU_mock',prompt_policy='fixed')
            for i in range(2):
                native=root/f'native{i}.safetensors';posterior=root/f'posterior{i}.safetensors';cache=root/f'cache{i}.safetensors'
                save_file(dict(reference=torch.randn(4,64),ref_shape=torch.tensor([1,2,2])),str(native))
                save_file(dict(mean=torch.randn(1,16,1,4,8),std=torch.ones(1,16,1,4,8)*.1),str(posterior))
                save_file(dict(global_embeddings=torch.randn(5,32),entities=torch.randn(4,32),
                    entity_lengths=torch.tensor([2,2]),entity_offsets=torch.tensor([1,1]),
                    support=torch.ones(12,2,dtype=torch.bool),region_weights=torch.ones(4,8)),str(cache))
                rows.append(dict(id=str(i),split='train',native_cache=str(cache),condition_cache=str(native),posterior_cache=str(posterior)))
            stack.enter_context(patch.object(t.d,'inputs',return_value=(plan,rows)))
            stack.enter_context(patch.object(t,'check',return_value=True))
            stack.enter_context(patch.object(t,'Parallel',CPUParallel))
            stack.enter_context(patch.object(t,'load_model',side_effect=model_factory))
            stack.enter_context(patch.object(t,'training_autocast',side_effect=lambda unused:torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False)))
            for name,value in [('is_available',True),('is_bf16_supported',True),('is_current_stream_capturing',False),('max_memory_allocated',100),
                ('max_memory_reserved',200),('get_device_name','CPU_MOCK'),('get_rng_state',torch.zeros(1,dtype=torch.uint8)),
                ('mem_get_info',(100*2**30,140*2**30)),
                ('get_device_properties',SimpleNamespace(total_memory=140*2**30))]:
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(patch.object(torch.cuda,'synchronize',return_value=None))
            stack.enter_context(patch.object(AutoencoderKLQwenImage,'load_config',return_value=dict(latents_mean=[0]*16,latents_std=[1]*16)))
            stack.enter_context(patch.object(FlowMatchEulerDiscreteScheduler,'from_pretrained',side_effect=lambda *a,**k:FlowMatchEulerDiscreteScheduler()))
            def run(output,extra):
                argv=['train','--rank','2','--effective-batch','2','--output',str(output),*extra]
                with patch('sys.argv',argv):t.main()
            out=root/'train';run(out,['--steps','1','--save-every','1'])
            ckpt=t.latest(out);original=load_file(str(ckpt/'control.safetensors'))
            probe=root/'probe';run(probe,['--resume',str(ckpt),'--benchmark-steps','2',
                '--activation-storage','gpu','--attention-chunk','8','--gradient-bucket-mib','16'])
            self.assertIsNone(t.latest(probe));self.assertTrue((probe/'BENCHMARK.json').is_file())
            for name,tensor in load_file(str(ckpt/'control.safetensors')).items():torch.testing.assert_close(tensor,original[name],rtol=0,atol=0)
            schedule=root/'schedule.json'
            schedule.write_text(json.dumps(dict(resume_step=1,effective_batch=2,steps=[
                dict(phase='warmup',ids=['0','1']),dict(phase='normal',ids=['1','0']),
                dict(phase='stress_max_objects',ids=['1','1'])])))
            stress=root/'stress_probe'
            run(stress,['--resume',str(ckpt),'--benchmark-steps','3','--benchmark-schedule',str(schedule),
                '--activation-storage','cpu','--attention-chunk','4'])
            self.assertIsNone(t.latest(stress))
            bench=json.loads((stress/'BENCHMARK.json').read_text())
            self.assertEqual(bench['benchmark_phases'],['warmup','normal','stress_max_objects'])
            self.assertEqual(len(bench['measured_seconds_per_step']),1)
            logs=[json.loads(line) for line in (stress/'train_log.jsonl').read_text().splitlines()]
            self.assertEqual([[s['id'] for s in r['samples']] for r in logs],[['0','1'],['1','0'],['1','1']])
            self.assertEqual([s['global_microbatch'] for s in logs[-1]['samples']],[6,7])
            for name,tensor in load_file(str(ckpt/'control.safetensors')).items():torch.testing.assert_close(tensor,original[name],rtol=0,atol=0)
            state=torch.load(ckpt/'optimizer.pt',weights_only=True)
            self.assertTrue(all(float(v['step'])==1 for v in state['state'].values()))

            # The serialized weights and optimizer are unsharded, so only the
            # source contract needs replica metadata to exercise this fork.
            from shutil import copytree
            replicated_source = root / 'replicated' / ckpt.name
            copytree(ckpt, replicated_source)
            source_config = t.d.read(replicated_source / 'config.json')
            t.d.atomic_json(replicated_source / 'config.json', {**source_config, 'world_size': 2})
            cube_out = root / 'cube'
            cube_args = ['--cube-branch-from', str(replicated_source), '--cube-weight', '0.5']
            for step in (2, 3):
                run(cube_out, [*cube_args, '--steps', str(step)])
                cube_checkpoint = t.latest(cube_out)
                self.assertEqual(t.d.read(cube_checkpoint / 'config.json')['world_size'], 1)
                state = torch.load(cube_checkpoint / 'optimizer.pt', weights_only=True)
                self.assertTrue(all(float(v['step']) == step for v in state['state'].values()))
                cube_log = json.loads((cube_out / 'train_log.jsonl').read_text().splitlines()[-1])
                self.assertGreater(cube_log['cube'], 0.)
                expected_loss = cube_log['flow'] + .25 * cube_log['region'] + .5 * cube_log['cube']
                self.assertAlmostEqual(cube_log['loss'], expected_loss, places=6)
                self.assertEqual([s['global_microbatch'] for s in cube_log['samples']],
                    [2 * (step - 1), 2 * (step - 1) + 1])
            self.assertEqual(t.latest(out), ckpt)
            for name, tensor in load_file(str(ckpt / 'control.safetensors')).items():
                torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)

            staged = root / 'staged_cube'
            staged_args = ['--cube-weight', '0.5', '--cube-start-step', '2']
            with patch.object(t, 'cube_velocity_loss', wraps=t.cube_velocity_loss) as cube_loss:
                run(staged, [*staged_args, '--steps', '1'])
                cube_loss.assert_not_called()
                staged_ckpt = t.latest(staged)
                self.assertEqual(t.d.read(staged_ckpt / 'config.json')['cube_start_step'], 2)
                for name, tensor in load_file(str(staged_ckpt / 'control.safetensors')).items():
                    torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)
                run(staged, [*staged_args, '--steps', '2'])
                self.assertEqual(cube_loss.call_count, 2)
                run(staged, [*staged_args, '--steps', '3'])
                self.assertEqual(cube_loss.call_count, 4)
            logs = [json.loads(line) for line in (staged / 'train_log.jsonl').read_text().splitlines()]
            self.assertEqual([row['cube_weight'] for row in logs], [0., .5, .5])
            self.assertIsNone(logs[0]['cube'])
            for row in logs[1:]:
                self.assertGreater(row['cube'], 0.)
                self.assertAlmostEqual(row['loss'], row['flow'] + .25 * row['region'] + .5 * row['cube'], places=6)
            with self.assertRaisesRegex(ValueError, 'Training contract changed'):
                run(staged, ['--cube-weight', '0.5', '--cube-start-step', '3', '--steps', '4'])

            yaw_args = [*staged_args, '--yaw-weight', '0.5']
            joint = root / 'cube_yaw_fresh'
            with patch.object(t, 'yaw_velocity_loss', wraps=t.yaw_velocity_loss) as yaw_loss:
                run(joint, [*yaw_args, '--steps', '2'])
                self.assertEqual([call.args[-1] for call in yaw_loss.call_args_list],
                    [t.random.Random(index).choice(t.YAW_ANGLES) for index in (2, 3)])
            joint_logs = [json.loads(line) for line in (joint / 'train_log.jsonl').read_text().splitlines()]
            self.assertEqual([r['yaw_weight'] for r in joint_logs], [0., .5])
            self.assertIsNone(joint_logs[0]['yaw'])
            self.assertGreater(joint_logs[1]['yaw'], 0.)
            post = joint_logs[1]
            self.assertAlmostEqual(post['loss'],
                post['flow'] + .25 * post['region'] + .5 * post['cube'] + .5 * post['yaw'], places=6)

            fork = root / 'cube_yaw_fork'
            fork_args = [*yaw_args, '--yaw-branch-from', str(staged_ckpt)]
            run(fork, [*fork_args, '--steps', '2'])
            initial_fork = t.latest(fork)
            fresh_weights = load_file(str(t.latest(joint) / 'control.safetensors'))
            for name, tensor in load_file(str(initial_fork / 'control.safetensors')).items():
                torch.testing.assert_close(tensor, fresh_weights[name], rtol=0, atol=0)
            run(fork, [*fork_args, '--steps', '3'])
            fork_state = torch.load(t.latest(fork) / 'optimizer.pt', weights_only=True)
            self.assertTrue(all(float(v['step']) == 3 for v in fork_state['state'].values()))
            with self.assertRaisesRegex(ValueError, 'before the geometry start step'):
                run(root / 'late_fork', [*yaw_args, '--yaw-branch-from', str(t.latest(staged)), '--steps', '4'])

            run(out,['--steps','2','--activation-storage','gpu','--attention-chunk','8','--save-every','100'])
            self.assertEqual(t.latest(out).name,'checkpoint-step000002')
            self.assertEqual(json.loads((out/'config.json').read_text())['activation_storage'],'GPU')
            self.assertEqual(json.loads((out/'config_before_runtime_step000001.json').read_text())['activation_storage'],'CPU')
            self.assertEqual(json.loads((out/'RUNTIME_LATEST.json').read_text())['activation_storage'],'gpu')
            last=json.loads((out/'train_log.jsonl').read_text().splitlines()[-1])
            self.assertEqual([s['global_microbatch'] for s in last['samples']],[2,3])
            state=torch.load(t.latest(out)/'optimizer.pt',weights_only=True)
            self.assertTrue(all(float(v['step'])==2 for v in state['state'].values()))


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
