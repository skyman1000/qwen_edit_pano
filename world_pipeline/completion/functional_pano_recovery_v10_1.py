"""Read-only provenance checks and stage recovery from a frozen v10 batch."""
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image

from ..common import read, sha, validate_new_output
from . import functional_pano_world_v10 as old
from . import functional_pano_contracts_v10_1 as contract
from .assembly_taxonomy import vocabulary
from .assembly_presentation_visual import label_rows


def _prompt(stage,instruction,inputs):
    return instruction+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(old.c.SCHEMAS[stage],ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(inputs,ensure_ascii=False,allow_nan=False)


def _check_generation(path,request,suite,image_bytes,budget):
    generation=read(path.with_suffix('.generation.json'))
    if generation.get('finish_reason')!='eos' or not generation.get('ended_with_eos'):
        raise ValueError('Recovery needs a complete EOS response: '+str(path))
    expected=dict(seed=suite['seed'],max_tokens=budget,model=suite['local_model'],generation=old.GREEDY,
                  canonical_image_sha256=hashlib.sha256(image_bytes).hexdigest(),text_only=False)
    if any(request.get(k)!=v for k,v in expected.items()):
        raise ValueError('Recovered model/image/decoding settings differ: '+str(path))


def _accepted(scene,stage,instruction,inputs,suite,image_bytes,budget,bindings):
    path=scene/'completion/calls'/(stage+'.accepted.json');saved=read(path)
    normal=_prompt(stage,instruction,inputs)
    expected=old.c.digest(dict(prompt=normal,seed=suite['seed'],budget=budget,image_sha256=image_bytes.hex()))
    if saved['input_sha256']!=expected or saved['value_sha256']!=old.c.digest(saved['value']):
        raise ValueError('Accepted checkpoint provenance differs: '+str(path))
    # Match the accepted value to its real raw response and completed generation.
    candidates=sorted((scene/'completion/calls'/stage).glob('attempt_*/*.json'))
    for raw_path in candidates:
        if raw_path.name.endswith(('.request.json','.generation.json','.validation.json')):continue
        if old.c.digest(read(raw_path))!=saved['value_sha256']:continue
        request=read(raw_path.with_suffix('.request.json'))
        prompt=request['prompt'];prefix=normal.split('\nINPUTS_JSON:\n',1)[0]+'\nINPUTS_JSON:\n'
        if not prompt.startswith(prefix):raise ValueError('Recovered request instruction/schema changed')
        payload=json.loads(prompt[len(prefix):]);payload.pop('REPAIR_CONTEXT',None)
        if payload!=inputs:raise ValueError('Recovered request input differs')
        _check_generation(raw_path,request,suite,image_bytes,budget)
        for p in (path,raw_path,raw_path.with_suffix('.request.json'),raw_path.with_suffix('.generation.json')):bindings[str(p)]=sha(p)
        return saved['value']
    raise ValueError('Accepted checkpoint has no matching complete raw generation: '+str(path))


def prepare_repair(root,source,selected=None):
    from . import functional_pano_world_v10_1 as model
    root=validate_new_output(root);source=Path(source).resolve();suite=old.check(source)
    ids=list(selected or [x['id'] for x in suite['scenes']])
    if not ids or set(ids)-{x['id'] for x in suite['scenes']}:raise ValueError('Invalid repair scene selection')
    bindings={str(source/old.META):sha(source/old.META)};recovered={};completed=[]
    for sid in ids:
        scene=source/'scenes'/old.safe_scene(sid);summary=old.saved_summary(scene)
        if summary is not None:
            observed,_=old.make_context(scene)
            old.c.frozen_observation(observed,read(scene/'completion/world_01/G_full.json'))
            for p in [scene/'completion/summary.json',*[scene/'completion/world_01'/n for n in summary['output_files']]]:
                bindings[str(p)]=sha(p)
            completed.append(sid);continue
        observed,context=old.make_context(scene)
        with Image.open(scene/'observation/input.png') as im:image=im.convert('RGB').copy()
        image_bytes=old.provider.image_bytes(image)
        functional=_accepted(scene,'functional_organization',old.FUNCTIONAL_PROMPT,dict(B=context),suite,image_bytes,3072,bindings)
        functional=old.c.functional_answer(functional,observed)
        record=dict(F=functional,source=str(scene))
        classes={k:v for k,v in vocabulary()['categories'].items() if int(k) in old.c.ELIGIBLE}
        inputs=dict(F=functional,B=context,DATASET_OBJECT_CLASSES=classes)
        checkpoint=scene/'completion/calls/joint_world_configuration.accepted.json'
        if checkpoint.exists():
            raw=_accepted(scene,'joint_world_configuration',old.CONFIGURATION_PROMPT,inputs,suite,image_bytes,12288,bindings)
            initial=contract.proposal_answer(raw,observed,functional);record['proposal']=raw
            state,audit=old.c.compile_world(observed,initial,context['hfov'],context['image_size'])
            candidates=sorted((scene/'completion/calls/compiled_world_review').glob('attempt_*/compiled_world_review.json'))
            if candidates:
                path=candidates[0]  # First draft, never select by world quality.
                marker_path=scene/'completion/initial_world/preview_binding.json';marker=read(marker_path)
                preview=scene/'completion/initial_world/review_image.png'
                expected=dict(state_sha256=old.c.digest(state),original_rgb_sha256=old.c.digest(image.tobytes().hex()),hfov=context['hfov'])
                if marker['inputs']!=expected or marker['image_sha256']!=sha(preview):raise ValueError('Recovered compiled preview differs')
                packet=old.c.preview_packet(state,initial,audit)
                for row,label in zip(packet['actual_objects'],label_rows(state)):row['display_code']=label['code']
                request=read(path.with_suffix('.request.json'))
                if request['prompt']!=_prompt('compiled_world_review',old.REVIEW_PROMPT,dict(inputs,WORLD=packet)):
                    raise ValueError('Recovered review was generated for another compiled world')
                with Image.open(preview) as im:preview_bytes=old.provider.image_bytes(im)
                _check_generation(path,request,suite,preview_bytes,8192)
                draft=read(path)
                for p in (path,path.with_suffix('.request.json'),path.with_suffix('.generation.json'),marker_path,preview):bindings[str(p)]=sha(p)
                try:
                    updated=contract.apply_review(draft,initial,observed,functional)
                    contract.compile_world(observed,updated,context['hfov'],context['image_size'])
                except (ValueError,KeyError,TypeError) as exc:
                    record['rejected_review']=dict(previous_response=draft,error=type(exc).__name__+': '+str(exc))
                else:record['review']=draft
        recovered[sid]=record
    result=model.prepare(root,source,ids,suite['local_model'],suite['seed'])
    root=Path(root).resolve();folder=root/'recovered_stages';folder.mkdir();scene_files={}
    for sid in completed:
        src=source/'scenes'/sid/'completion';dest=root/'scenes'/sid/'completion'
        shutil.copytree(src,dest)
        # Bind copied completed files as well; generation must not change them.
        for name in ['summary.json',*['world_01/'+n for n in old.saved_summary(source/'scenes'/sid)['output_files']]]:
            if sha(src/name)!=sha(dest/name):raise ValueError('Completed world copy differs')
            bindings[str(dest/name)]=sha(dest/name)
    for sid,record in recovered.items():
        p=folder/(sid+'.json');model.atomic_write(p,record);scene_files[sid]=str(p);bindings[str(p)]=sha(p)
    counts=dict(completed_worlds_preserved=len(completed),recovered_F=len(recovered),
        recovered_C=sum('proposal' in r for r in recovered.values()),
        revalidated_review=sum('review' in r for r in recovered.values()),
        pending_protocol_review=sum('rejected_review' in r for r in recovered.values()),
        pending_configuration=sum('proposal' not in r for r in recovered.values()))
    meta=read(root/model.META);meta['recovery']=dict(source_root=str(source),bindings=bindings,scene_files=scene_files,**counts)
    model.atomic_write(root/model.META,meta);model.check(root)
    return dict(result,**counts)
