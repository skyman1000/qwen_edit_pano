"""Bucketed control gradients: same local-mean -> global-mean semantics."""
import torch
import torch.distributed as dist


def average_control_gradients(module,bucket_mib=16):
    if not dist.is_initialized() or dist.get_world_size()==1:return
    params=list(module.parameters());replicas=dist.get_world_size()
    present=torch.tensor([p.grad is not None for p in params],device=params[0].device,dtype=torch.int32)
    dist.all_reduce(present)
    if ((present!=0)&(present!=replicas)).any():raise RuntimeError('Ranks disagree on control gradient presence')
    limit=int(bucket_mib*1024**2);groups={}
    for p in params:
        if p.grad is not None:groups.setdefault((p.grad.device,p.grad.dtype),[]).append(p.grad)
    for grads in groups.values():
        pending=[];size=0
        def flush():
            flat=torch.cat([g.reshape(-1) for g in pending])
            dist.all_reduce(flat);flat.div_(replicas)
            offset=0
            for g in pending:
                g.copy_(flat[offset:offset+g.numel()].view_as(g));offset+=g.numel()
        for grad in grads:
            count=grad.numel()*grad.element_size()
            if pending and size+count>limit:flush();pending=[];size=0
            pending.append(grad);size+=count
        if pending:flush()


def maximum(value,device):
    result=torch.tensor(float(value),device=device,dtype=torch.float64)
    if dist.is_initialized():dist.all_reduce(result,op=dist.ReduceOp.MAX)
    return float(result)
