"""Repair the v2 new-instance attribute interface, preserving its world model.

Never erase an old observed identity claim. Make fresh, separate attribute
requests for new program keys; use the bound taxonomy wherever it resolves.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

from ..common import ROOT,read,write,sha
from . import functional_single_world_v2 as engine
from .semantic_categories import resolve_noun
from .assembly_taxonomy import vocabulary

KIND='v2_new_instance_attribute_interface_fix_v1'
META='new_instance_interface.json'


def sources():
    return {str(p):sha(p) for p in (Path(__file__).resolve(),ROOT/'qwen_edit_pano/scripts/functional_binding_fix.sh')}


def prepare(root,source):
    result=engine.prepare(root,source)
    write(root/META,dict(kind=KIND,source_sha256=sources(),causal_model_changed=False,
        numeric_solver_changed=False,old_failed_bindings_reused=False,worlds_per_scene=1,
        identity_policy='new_program_keys_are_distinct_hypotheses_not_observation_matches'))
    check(root);return dict(result,attribute_interface=KIND)


def check(root):
    suite=engine.check(root);meta=read(root/META)
    if meta.get('kind')!=KIND or meta['source_sha256']!=sources():raise ValueError('Attribute interface source changed; use a new output directory')
    return suite


def packet(prompt,marker):
    prefix='\n'+marker+': '
    if prefix not in prompt:raise ValueError('Missing structured request packet '+marker)
    return json.loads(prompt.split(prefix,1)[1].split('\n',1)[0])


def class_contracts(assembly):
    cats=vocabulary()['categories'];result={}
    for o in assembly['new_instances']:
        resolved=resolve_noun(o['concrete_type']);category=resolved['category']
        if resolved['status']=='known_outside_object_vocabulary':raise ValueError(o['key']+': type maps outside the project object vocabulary')
        cid=next((int(k) for k,v in cats.items() if v==category),None)
        result[o['key']]=dict(concrete_type=o['concrete_type'],fixed_category_id=cid,
            fixed_category_label=cats[str(cid)] if cid is not None else None,
            category_source='bound_lexicon' if cid is not None else 'model_classification_required',
            lexical_status=resolved['status'])
    return result


def attribute_prompt(original,assembly,contracts):
    required=[]
    for key,c in contracts.items():
        fields=['key','placement','attachment','affordances']
        if c['fixed_category_id'] is None:fields.append('category_id')
        required.append(dict(key=key,required_fields=fields))
    errors=original.rsplit('\nCorrect the SAME stage,',1)[1] if '\nCorrect the SAME stage,' in original else ''
    return ('Realize attributes of the independent NEW instance IDs in this ONE surrounding-world program. '
        'This is NOT instance matching or detection. An observed armchair and an additional hypothesized armchair '
        'are distinct instances even when their categories are equal. Existing obs_* IDs may be physical hosts, '
        'never replacements for new IDs. Do not output observed_match, origin or identity-matching fields. '
        'Keep every committed key exactly once; no added/deleted instances, alternate worlds or metric geometry. '
        'Return exactly {"objects":[one record per key]}, with REQUIRED_FIELDS. '
        'placement is a meaningful short placement intention, not the words qualitative intent. '
        'attachment is {"kind": one exact string, "host": null or an exact host ID}. '
        'Kinds: floor, wall, ceiling, free, top, seat, shelf, hang. Ordinary floor-standing furniture uses floor; '
        'being near a wall is not wall mounting. floor/wall/ceiling/free require host=null. '
        'top/seat/shelf/hang require an exact observed host or declared local new key in this SAME assembly, never null. '
        'Free is an explicit independent pose, not missing support. '
        'affordances lists surfaces OFFERED to other objects: top/seat/shelf/hanging, often []. '
        'Known category IDs are ALREADY FIXED by the project dictionary and need not be generated. '
        'Only keys with fixed_category_id=null require category_id, an INTEGER from DATASET_CATEGORIES. '
        'Retain the fixed concrete type; this classification is unverified. '
        '\nREQUIRED_FIELDS: '+json.dumps(required)+
        '\nCLASS_CONTRACTS: '+json.dumps(contracts,ensure_ascii=False)+
        '\nCURRENT_ASSEMBLY: '+json.dumps(assembly,ensure_ascii=False)+
        '\nONE_WORLD_PROGRAM: '+json.dumps(packet(original,'ONE_WORLD_PROGRAM'),ensure_ascii=False)+
        '\nCOMMITTED_BINDINGS: '+json.dumps(packet(original,'COMMITTED_BINDINGS'),ensure_ascii=False)+
        '\nFIXED_OBSERVATIONS_READ_ONLY: '+json.dumps(packet(original,'FIXED_OBSERVATIONS'),ensure_ascii=False)+
        '\nOBSERVED_SUPPORT_DOMAINS: '+json.dumps(packet(original,'OBSERVED_SUPPORT_DOMAINS'))+
        '\nDATASET_CATEGORIES: '+json.dumps(vocabulary()['categories'])+
        '\nPREVIOUS_INTERFACE_ERROR: '+errors[:1400])


def attribute_answer(value,assembly,contracts):
    if not isinstance(value,dict) or set(value)!={'objects'} or not isinstance(value['objects'],list):raise ValueError('Return one objects list')
    rows=value['objects'];ids=[o.get('key') for o in rows if isinstance(o,dict)]
    if len(ids)!=len(rows) or any(not isinstance(i,str) for i in ids) or len(set(ids))!=len(ids) or set(ids)!=set(contracts):
        raise ValueError('Return every committed NEW key once: '+json.dumps(list(contracts)))
    cats=vocabulary()['categories'];compiled=[];audit=[]
    for row in rows:
        key=row['key'];contract=contracts[key]
        if 'observed_match' in row:raise ValueError(key+': do not return observed_match; class equality does not establish instance identity')
        required={'key','placement','attachment','affordances'}
        if not required<=set(row) or not set(row)<=required|{'category_id'}:raise ValueError(key+': use only required attribute fields')
        fixed=contract['fixed_category_id'];cid=row.get('category_id',fixed)
        if type(cid) is not int or str(cid) not in cats:raise ValueError(key+': category_id must be a dataset integer')
        if fixed is not None and cid!=fixed:raise ValueError(key+': type has fixed dictionary category '+str(fixed))
        # The reserved legacy null belongs to the NEW namespace. Conflicting
        # model identity claims were rejected above, never overwritten here.
        compiled.append(dict(deepcopy(row),category_id=cid,observed_match=None))
        audit.append(dict(key=key,concrete_type=contract['concrete_type'],category_id=cid,
            category_source=contract['category_source'],lexical_status=contract['lexical_status'],semantics_verified=False,
            identity='distinct_new_hypothesis_from_program_not_verified_detection'))
    return dict(objects=compiled),audit


def recover_outer_object(path):
    """Only a missing FINAL root brace after a closed value and normal EOS.

    No field/value changes, comma fixes, length-truncation repair or eval.
    """
    path=Path(path);meta=path.with_suffix('.generation.json')
    if not path.is_file() or not meta.is_file() or read(meta).get('finish_reason')!='eos':raise ValueError('Not an EOS-terminated recoverable JSON envelope')
    raw=path.read_text().rstrip()
    if not raw.startswith('{') or not raw.endswith(']'):raise ValueError('Not the single missing outer brace pattern')
    result=json.loads(raw+'}')
    if not isinstance(result,dict):raise ValueError('Recovered JSON must be one object')
    write(path.with_suffix('.syntax_recovery.json'),dict(action='append_one_root_object_closing_brace',raw_sha256=sha(path),
        finish_reason='eos',fields_or_values_invented=False,changed_values=False))
    write(path.with_suffix('.syntax_recovered.json'),result)
    return result


class NewInstanceProvider:
    def __init__(self,model,backend=None):self.model=model;self.backend=backend

    def raw(self,image,prompt,path,**kwargs):
        if self.backend is None:self.backend=engine.base.GreedyLocalJSON(self.model)
        try:return self.backend.ask(image,prompt,path,**kwargs)
        except json.JSONDecodeError:
            try:return recover_outer_object(path)
            except (ValueError,KeyError,OSError):raise ValueError('Malformed JSON requires same-stage correction; raw output retained')

    def ask(self,image,prompt,path,**kwargs):
        path=Path(path)
        if path.stem.startswith('binding_'):
            assembly=packet(prompt,'CURRENT_ASSEMBLY');contracts=class_contracts(assembly)
            actual=path.with_name(path.stem+'_attributes.txt')
            result=self.raw(image,attribute_prompt(prompt,assembly,contracts),actual,**kwargs)
            compiled,audit=attribute_answer(result,assembly,contracts)
            # v2 still validates exact membership, class, installation and hosts.
            write(path.with_suffix('.attribute_compile.json'),dict(interface=KIND,raw_response=str(actual),
                raw_sha256=sha(actual),compiled=compiled,classification_review=audit,identity_claims_overwritten=False))
            return compiled
        if path.stem.startswith('functional_program'):
            prompt+=('\nINSTANCE_SCOPE: G_obs already preserves observed instances. new_instances are distinct '
                'hypothesized additions, not aliases or descriptions of existing beds, pillows, art or lamps. '
                'An observed activity may support further unseen contents without repeating photographed objects. '
                'Existing observed_refs are evidence of function, not identity assignments for new instances.')
        return self.raw(image,prompt,path,**kwargs)


def generate(root,client=None):
    suite=check(root);provider=NewInstanceProvider(suite['local_model'],client)
    result=engine.generate(root,provider);check(root);return result


def report(root):
    check(root);result=engine.report(root);result['attribute_interface']=KIND
    write(root/'report/results.json',result)
    path=root/'report/index.html'
    path.write_text(path.read_text()+'<p>属性接口修复：新增与观测使用不同身份；词典类别由程序映射。'
        '字段合法和数值通过不证明语义身份正确；仍需核验是否重复可见对象。因果程序结构及几何检查保留。</p>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',required=True,type=Path);p.add_argument('--observations-from',type=Path)
    a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':
            if a.observations_from is None:p.error('prepare requires --observations-from')
            result=prepare(root,a.observations_from)
        elif a.action=='check':check(root);result=dict(status='verified_no_model_calls')
        elif a.action=='generate':result=generate(root)
        else:result=report(root)
        print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True)
        return 1 if result['status'] in ('failed','partial_or_failed') else 0
    except (ValueError,FileExistsError,FileNotFoundError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
