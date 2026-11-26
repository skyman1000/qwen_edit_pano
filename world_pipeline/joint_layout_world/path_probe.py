"""Read-only inference hooks for the image skip versus joint-message scale.

No masks/labels or replacement outputs. Native-image RMS is sampled to limit
temporary memory; equality and side-input differences use the full side tensor.
"""
import torch

VERSION='joint_image_skip_scale_observer_v1'


def rms(value):
    flat=value.detach().reshape(-1)
    stride=max(1,(flat.numel()+65535)//65536)
    return float(flat[::stride].float().square().mean().sqrt())


class JointPathProbe:
    def __init__(self,world,transformer=None):
        self.handles=[]
        self.keys=list(world.branches)
        self.reset()
        for key,branch in world.branches.items():
            self.handles.extend((branch.register_forward_pre_hook(self._before(key)),
                branch.image_in.register_forward_hook(self._image(key)),
                branch.image_ff.register_forward_pre_hook(self._before_ff(key)),
                branch.image_ff.register_forward_hook(self._ff(key)),
                branch.object_kv.register_forward_hook(self._kv(key)),
                branch.output.register_forward_pre_hook(self._before_output(key)),
                branch.register_forward_hook(self._finish(key))))
            if transformer is not None:
                self.handles.append(transformer.transformer_blocks[int(key)].register_forward_hook(
                    self._base_output(key,world),with_kwargs=True))

    def reset(self):
        self.calls=dict.fromkeys(getattr(self,'keys',()),0)
        self.records={k:[] for k in getattr(self,'keys',())}
        self.active={}
        self.base_cache={}

    def _base_output(self,key,world):
        def hook(module,args,kwargs,output):
            if world.current is None or self.calls[key] not in (0,1,16,17,54,55):return
            boundary=int((kwargs['modulate_index'][0]==0).sum())
            value=output[1][:,:boundary].detach().reshape(-1)
            stride=max(1,(value.numel()+65535)//65536)
            self.base_cache[key]=(value[::stride].clone(),stride)
        return hook

    def _before(self,key):
        def hook(module,args):
            index=self.calls[key];self.calls[key]+=1
            if index in (0,1,16,17,54,55):
                self.active[key]=dict(call_index=index,native_image_input_rms=rms(args[0]),
                    object_input_rms=rms(args[1]),side_dtype=str(args[0].dtype))
                if key in self.base_cache:self.active[key]['base_sample']=self.base_cache.pop(key)
        return hook

    def _image(self,key):
        def hook(module,args,output):
            if key in self.active:
                self.active[key]['raw']=output.detach()
                self.active[key]['image_skip_rms']=rms(output)
        return hook

    def _before_ff(self,key):
        def hook(module,args):
            if key in self.active:
                record=self.active[key];raw=record['raw'];value=args[0].detach()
                record['post_attention_change_rms']=rms(value.float()-raw.float())
                record['post_attention_identical_fraction']=float((value==raw).float().mean())
        return hook

    def _ff(self,key):
        def hook(module,args,output):
            if key in self.active:self.active[key]['image_ff_message_rms']=rms(output)
        return hook

    def _kv(self,key):
        def hook(module,args,output):
            if key in self.active:self.active[key]['object_kv_rms']=rms(output)
        return hook

    def _before_output(self,key):
        def hook(module,args):
            if key in self.active:
                record=self.active[key];raw=record['raw'];value=args[0].detach()
                record['final_input_change_rms']=rms(value.float()-raw.float())
                record['final_input_identical_fraction']=float((value==raw).float().mean())
                record['final_input_change_relative_to_skip']=record['final_input_change_rms']/max(record['image_skip_rms'],1e-30)
        return hook

    def _finish(self,key):
        def hook(module,args,output):
            if key in self.active:
                record=self.active.pop(key);record.pop('raw',None)
                if 'base_sample' in record:
                    base,stride=record.pop('base_sample');delta=output[0].detach().reshape(-1)[::stride]
                    if base.shape!=delta.shape:raise ValueError('Probe target/reference boundary differs')
                    written=(base.float()+delta.float()).to(base.dtype)
                    record['base_block_output_rms']=rms(base)
                    record['writeback_identical_fraction_sampled']=float((written==base).float().mean())
                    record['delta_to_base_RMS_ratio_sampled']=rms(delta)/max(rms(base),1e-30)
                record['delta_rms']=rms(output[0]);self.records[key].append(record)
        return hook

    def close(self):
        for handle in self.handles:handle.remove()
        self.active={}
        self.base_cache={}
