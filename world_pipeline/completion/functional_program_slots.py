"""Repair the single-world program interface, keeping its functional model/solver.

The server owns object identities. The LM declares a semantic inventory, then
answers one object's category/installation at a time. No batch patch protocol.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

from ..common import ROOT,read,write,sha
from . import functional_grounded_repair as grounded

core=grounded.core
base=grounded.base
INTERFACE='server_owned_object_slots_v1'
META='functional_program_slots.json'


def sources():
    return {str(p):sha(p) for p in (Path(__file__).resolve(),ROOT/'qwen_edit_pano/scripts/functional_program_slots.sh')}


def prepare(root,source):
    root=Path(root).resolve();source=Path(source).resolve()
    if (source/grounded.META).exists():grounded.check(source)
    result=grounded.prepare(root,source);suite=read(root/'suite.json');contexts={}
    for row in suite['scenes']:
        sid=row['id'];old=source/'scenes'/sid;new=root/'scenes'/sid;p=old/'completion/functional_outline.json'
        if not p.exists():continue
        # Reuse only the visual functional hypothesis, never the failed program.
        for rel in ('observation/input.png','observation/qwen/observer3d/G_obs.json'):
            if sha(old/rel)!=sha(new/rel):raise ValueError('Cannot reuse a functional context with different observations')
        v=read(p);clean=grounded.outline_answer(dict(scene_use=v['scene_use'],activities=v['activities'],
            unseen_assumptions=[v['surroundings_assumption']] if v['surroundings_assumption'] else []))
        dest=new/'functional_context_reused.json';write(dest,clean)
        contexts[str(dest.relative_to(root))]=dict(sha256=sha(dest),source=str(p),source_sha256=sha(p))
    write(root/META,dict(interface=INTERFACE,source_sha256=sources(),reused_contexts=contexts,
        causal_model_changed=False,numeric_solver_changed=False,failed_program_reused=False,worlds_per_scene=1))
    check(root);return dict(result,program_interface=INTERFACE,reused_functional_contexts=len(contexts))


def check(root):
    suite=grounded.check(root);meta=read(root/META)
    if meta.get('interface')!=INTERFACE or meta['source_sha256']!=sources():raise ValueError('Object slot interface source changed; use a new output directory')
    for name,binding in meta['reused_contexts'].items():
        if sha(root/name)!=binding['sha256']:raise ValueError('Reused functional context changed')
    return suite


def inventory_prompt(outline,case):
    return ('Propose ONE coherent unseen extension of this already observed indoor world. '
        'All additions coexist outside the original camera view. Use the actual room activities and the existing inventory. '
        'Include plausible furniture and ordinary belongings when warranted. Do not describe observed instances again. '
        'Another object of the same category is allowed as a distinct hidden instance. No count quota or alternatives. '
        'Return a JSON object with ONLY assemblies (a list). Each assembly has ONLY activity_index and objects. '
        'activity_index is an integer index in ACTIVITIES. objects is a list of individual object records. '
        'Each object has exactly three nonempty text fields: type (a concrete object noun), purpose (its distinct unseen use), '
        'form (physical/use state appropriate to this type). List containers/hosts before their contents. '
        'Do not output identifiers, category numbers, mount, host, positions, repairs or explanations. '
        'Use concrete names, not objects/furniture/misc. The project excludes structural floor/rug/mat types. '
        'Empty assemblies is legal if no hidden hypothesis is justified. '
        '\nACTIVITIES: '+json.dumps(dict(enumerate(outline['activities'])),ensure_ascii=False)+
        '\nFUNCTIONAL_HYPOTHESIS: '+json.dumps(outline,ensure_ascii=False)+
        '\nALREADY_OBSERVED_READ_ONLY: '+json.dumps(case['context'],ensure_ascii=False)+
        '\nPROJECT_CATEGORY_LABELS: '+json.dumps(list(base.vocabulary()['categories'].values())))


def inventory_answer(value,outline):
    if not isinstance(value,dict) or set(value)!={'assemblies'} or not isinstance(value['assemblies'],list):raise ValueError('Return only assemblies, a list')
    if len(value['assemblies'])>8:raise ValueError('Assembly response capacity exceeded; it is not a target')
    rows=[];count=0
    for i,a in enumerate(value['assemblies']):
        if not isinstance(a,dict) or set(a)!={'activity_index','objects'}:raise ValueError('Each assembly needs activity_index and objects only')
        ix=a['activity_index']
        if type(ix) is not int or not 0<=ix<len(outline['activities']):raise ValueError('activity_index must refer to ACTIVITIES')
        if not isinstance(a['objects'],list) or len(a['objects'])>24:raise ValueError('objects must be a list within response capacity')
        group=dict(id='a'+str(i),activity_index=ix,objects=[])
        for j,o in enumerate(a['objects']):
            if not isinstance(o,dict) or set(o)!={'type','purpose','form'}:raise ValueError('Each object requires type, purpose and form only')
            for k in o:base.text(o[k],k)
            group['objects'].append(dict(key='n'+str(j),concrete_type=o['type'],purpose=o['purpose'],form=o['form']))
        rows.append(group);count+=len(group['objects'])
    if count>64:raise ValueError('Object response capacity exceeded; never truncate an inventory')
    return rows


def content_contract(obj):
    noun=base.text(obj['concrete_type'],'concrete_type')
    if noun.casefold() in set(base.GENERIC)|{'object','appliances','seating','lighting','fixture','decoration'}:
        raise ValueError('Name a concrete object type rather than a catch-all label')
    # The old exact-phrase dictionary misses e.g. "textured area rug". Check
    # the structural head too; never relabel such a noun as objects/misc.
    words=re.findall(r'[a-z]+',noun.casefold())
    if words and words[-1] in ('rug','mat','carpet'):
        core.previous.class_contracts(dict(new_instances=[dict(key=obj['key'],concrete_type=words[-1])]))
    return core.previous.class_contracts(dict(new_instances=[obj]))[obj['key']]


def host_options(case,bound):
    """Necessary contact domains, not certified support sites. Past hosts give a DAG."""
    options=[];names={o['id']:o.get('category',o.get('label','observed object')) for o in case['context']}
    for oid,domain in case['observed_support_domains'].items():
        for kind in ('top','seat','shelf','hang'):
            regions=domain['contact_region_candidates']['seat' if kind=='hang' else kind]
            horizontal=[r for r in regions if r in ('left','right','rear')]
            if horizontal:options.append(dict(kind=kind,host=oid,host_type=names.get(oid,'observed object'),
                possible_regions=horizontal,physical_affordance_verified=False))
    for obj in bound:
        for offered in obj['affordances']:
            kind='hang' if offered=='hanging' else offered
            options.append(dict(kind=kind,host=obj['key'],host_type=obj['concrete_type'],physical_affordance_verified=False))
    return options


def installation_prompt(obj,outline,group,case,bound):
    return ('Choose installation of ONLY CURRENT_OBJECT in the one hidden world. Its key and concrete type are fixed by the program. '
        'Return JSON with exactly kind, host, placement, affordances; optional use_target. '
        'kind is floor/wall/ceiling/unknown/top/seat/shelf/hang. host must be null for floor/wall/ceiling/unknown; '
        'otherwise choose an exact kind+host pair in HOST_OPTIONS. Missing installation is not floor. '
        'placement is a short qualitative intention OUTSIDE the original camera, not metric coordinates. '
        'affordances is a list of surfaces this object OFFERS to later objects: top/seat/shelf/hanging, or []. '
        'Use actual plausible surfaces, not surfaces merely requested by another item. '
        'Near a wall does not mean wall mounted: ordinary chairs, tables and sofas stand on the floor. '
        'Wall/ceiling objects mount on the room structure with host=null. '
        'Use an unseen new host already bound in this assembly if needed; a future item cannot yet be a host. '
        'Observed host options are necessary geometric possibilities, not proof of a real support surface. '
        'An incompatible photographed host must not be moved. If physical installation is unknown, use unknown explicitly. '
        'use_target, if provided, is an optional semantic association to another local key or observed ID, never physical support. '
        'Return this object only; do not output key, category_id, roots, hosted, groups or repairs. '
        '\nCURRENT_OBJECT: '+json.dumps(obj,ensure_ascii=False)+
        '\nASSEMBLY_INVENTORY: '+json.dumps(group,ensure_ascii=False)+
        '\nFUNCTIONAL_HYPOTHESIS: '+json.dumps(outline,ensure_ascii=False)+
        '\nHOST_OPTIONS: '+json.dumps(host_options(case,bound),ensure_ascii=False))


def installation_answer(value,obj,case,bound,group):
    required={'kind','host','placement','affordances'}
    if not isinstance(value,dict) or not required<=set(value) or not set(value)<=required|{'use_target'}:
        missing=sorted(required-set(value)) if isinstance(value,dict) else sorted(required)
        raise ValueError('Return one installation record; missing required fields: '+','.join(missing))
    kind=value['kind'];host=value['host'];root={'floor','wall','ceiling','unknown'};hosted={'top','seat','shelf','hang'}
    if not isinstance(kind,str) or kind not in root|hosted:raise ValueError('Use an exact installation kind')
    if kind in root and host is not None:raise ValueError(kind+' requires explicit host=null')
    if kind in hosted and not any(o['kind']==kind and o['host']==host for o in host_options(case,bound)):
        raise ValueError('This kind+host is not in HOST_OPTIONS; do not use an incompatible observed host')
    noun=obj['concrete_type'].lower().replace('-',' ').replace('_',' ')
    for phrase,expected in [('wall mounted','wall'),('ceiling mounted','ceiling'),('floor standing','floor')]:
        if phrase in noun and kind!=expected:raise ValueError('Concrete mounting type requires '+expected)
    base.text(value['placement'],'placement')
    if not isinstance(value['affordances'],list) or any(v not in base.typed.AFFORDANCES for v in value['affordances']):raise ValueError('Use offered affordances top/seat/shelf/hanging only')
    target=value.get('use_target');known={o['id'] for o in case['context']}|{o['key'] for o in group['objects']}
    if target is not None and (not isinstance(target,str) or target not in known or target==obj['key']):raise ValueError('use_target must reference another local or observed object')
    result=dict(**deepcopy(obj),placement=value['placement'],attachment=dict(kind=kind,host=host),
        affordances=list(dict.fromkeys(value['affordances'])),use_target=target)
    base.check_observed_attachments([result],case['observed_support_domains'])
    return result


class Provider(grounded.Provider):
    def request(self,out,name,prompt,validator,budget):
        print(json.dumps(dict(scene=out.parent.name,stage=name)),flush=True)
        try:return base.compact_ask(self,None,prompt,out/'calls'/(name+'.txt'),validator,budget)
        except (ValueError,KeyError,TypeError) as exc:
            # Let the outer scene retain a diagnostic, rather than invoking the
            # obsolete whole-program correction after local attempts are spent.
            raise RuntimeError(name+' failed after bounded same-object correction: '+str(exc)) from exc

    def build(self,out,case,outline):
        groups=self.request(out,'slot_inventory',inventory_prompt(outline,case),lambda v:inventory_answer(v,outline),8192)
        write(out/'slot_inventory.json',groups);canonical=dict(scene_use=outline['scene_use'],assemblies=[],visible_coverage_notes=[])
        categories={};bindings=[];total=sum(len(g['objects']) for g in groups)
        for group in groups:
            gid=group['id'];activity=outline['activities'][group['activity_index']]
            a=dict(id=gid,function=activity,intent=outline['surroundings_assumption'] or activity,observed_refs=[],new_instances=[])
            canonical['assemblies'].append(a);categories[gid]={}
            for original in group['objects']:
                obj=deepcopy(original);key=obj['key'];stage=gid+'_'+key
                try:contract=content_contract(obj)
                except ValueError as exc:
                    prompt=('Reconsider ONLY this still-uncommitted unsupported/vague object hypothesis in the SAME world. '
                        'Return exactly type, purpose, form as nonempty text. Choose a concrete eligible object type; '
                        'do not map an excluded type to misc or invent an ID. No other objects or installation fields. '
                        '\nINVALID_PROPOSAL: '+json.dumps(obj,ensure_ascii=False)+'\nERROR: '+str(exc)+
                        '\nFUNCTIONAL_HYPOTHESIS: '+json.dumps(outline,ensure_ascii=False)+
                        '\nPROJECT_CATEGORIES: '+json.dumps(base.vocabulary()['categories']))
                    def repaired(v):
                        if not isinstance(v,dict) or set(v)!={'type','purpose','form'}:raise ValueError('Return type/purpose/form only')
                        for k in v:base.text(v[k],k)
                        r=dict(key=key,concrete_type=v['type'],purpose=v['purpose'],form=v['form']);content_contract(r);return r
                    obj=self.request(out,'slot_content_'+stage,prompt,repaired,512);contract=content_contract(obj)
                cid=contract['fixed_category_id']
                if cid is None:
                    prompt=('Classify ONLY this fixed concrete object into one dataset category. Return JSON with exactly category_id (integer). '
                        'Do not change the object or add fields.\nFIXED_OBJECT: '+json.dumps(obj,ensure_ascii=False)+
                        '\nDATASET_CATEGORIES: '+json.dumps(base.vocabulary()['categories']))
                    def classify(v):
                        if not isinstance(v,dict) or set(v)!={'category_id'}:raise ValueError('Return category_id only')
                        return core.classification_answer(dict(key=key,category_id=v['category_id']),key)
                    cid=self.request(out,'slot_category_'+stage,prompt,classify,256)
                record=self.request(out,'slot_installation_'+stage,installation_prompt(obj,outline,group,case,a['new_instances']),
                    lambda v:installation_answer(v,obj,case,a['new_instances'],group),768)
                a['new_instances'].append(record);categories[gid][key]=cid
                bindings.append(dict(group=gid,key=key,original=original,accepted=record,category_id=cid,source=contract['category_source']))
                write(out/'slot_bindings.json',bindings)
        if total!=sum(len(a['new_instances']) for a in canonical['assemblies']):raise AssertionError('Object slot was added or deleted')
        core.program_answer(canonical,case)
        write(out/'typed_program_manifest.json',dict(interface=INTERFACE,canonical=canonical,categories=categories,
            server_owned_keys=True,proposed=total,accepted=total,full_inventory_repair_used=False))
        return canonical

    def ask(self,image,prompt,path,**kwargs):
        path=Path(path);out=path.parent.parent
        if path.stem.startswith('functional_outline'):
            cached=out.parent/'functional_context_reused.json'
            if cached.exists():
                result=core.outline_answer(read(cached));write(path.with_suffix('.reused.json'),dict(source=str(cached),sha256=sha(cached),value=result));return result
        if path.stem.startswith('realization_program'):
            try:return self.build(out,read(out/'case.json'),read(out/'functional_outline.json'))
            except (ValueError,KeyError,TypeError) as exc:raise RuntimeError('Program slot validation failed: '+str(exc)) from exc
        return super().ask(image,prompt,path,**kwargs)


def generate(root,backend=None):
    suite=check(root);provider=Provider(suite['local_model'],backend);rows=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id']
        if not (scene/'completion/summary.json').exists():core.run_scene(scene,provider)
        result=grounded.finish_scene(scene,provider);result['program_interface']=INTERFACE
        inventory_file=scene/'completion/slot_inventory.json';bindings_file=scene/'completion/slot_bindings.json'
        result['inventory_proposed']=sum(len(g['objects']) for g in read(inventory_file)) if inventory_file.exists() else 0
        result['accepted_object_slots']=len(read(bindings_file)) if bindings_file.exists() else 0
        write(scene/'completion/summary.json',result);rows.append(dict(scene=s['id'],**result));print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    check(root);return dict(status='complete_needs_review' if all(r['world_exported'] for r in rows) else 'partial_or_failed',records=rows)


def report(root):
    check(root);result=grounded.report(root);result['program_interface']=INTERFACE;write(root/'report/results.json',result)
    p=root/'report/index.html';p.write_text(p.read_text()+'<p>本入口：简洁语义清单→程序分配身份→逐对象类别与安装；不使用批量补丁协议。功能假设与数值求解器沿用上一版。</p>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--observations-from',type=Path)
    a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':
            if a.observations_from is None:p.error('prepare requires --observations-from')
            result=prepare(root,a.observations_from)
        elif a.action=='check':check(root);result=dict(status='verified_no_model_calls')
        elif a.action=='generate':result=generate(root)
        else:result=report(root)
        print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True)
        return int(result['status']=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
