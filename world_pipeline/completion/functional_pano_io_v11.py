"""Frozen observation I/O and import-dependency bindings, no model initialization."""
import ast
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image

from ..common import ROOT, read, rows, sha, validate_graph, validate_new_output, write
from .assembly_taxonomy import VOCABULARY
from .category_bridge import MAPPING
from . import functional_pano_contracts_v11 as c

META='functional_pano_v11_run.json'
SCRIPT=ROOT/'qwen_edit_pano/scripts/complete_functional_pano_world_v11.sh'


def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
def atomic_write(p,v):
    p=Path(p);temp=p.with_name(p.name+'.tmp');write(temp,v);temp.replace(p)


def source_closure(entries):
    """Bind statically imported local modules, including function-local imports.

    Do not bind unrelated sibling projects merely because they share a folder.
    Model snapshots and external library versions remain environment inputs.
    """
    pending=[Path(p).resolve() for p in entries];seen=set()
    def module(parts):
        p=ROOT.joinpath(*parts)
        for q in (p.with_suffix('.py'),p/'__init__.py'):
            if q.is_file():pending.append(q.resolve());break
        for i in range(1,len(parts)):
            q=ROOT.joinpath(*parts[:i])/'__init__.py'
            if q.is_file():pending.append(q.resolve())
    while pending:
        p=pending.pop()
        if p in seen:continue
        seen.add(p)
        if p.suffix!='.py':continue
        package=list(p.relative_to(ROOT).parts[:-1])
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node,ast.Import):
                for alias in node.names:module(alias.name.split('.'))
            elif isinstance(node,ast.ImportFrom):
                base=package[:len(package)-node.level+1] if node.level else []
                base+=node.module.split('.') if node.module else []
                module(base)
                for alias in node.names:
                    if alias.name!='*':module(base+alias.name.split('.'))
    return {str(p):sha(p) for p in sorted(seen)}


def sources():
    folder=Path(__file__).parent
    return source_closure([folder/'functional_pano_world_v11.py',folder/'functional_pano_reporting_v11.py',SCRIPT,VOCABULARY,MAPPING])


def observed_source(source,item):
    folder=source/'scenes'/item['id']/'observation';config=read(folder/'experiment.json')
    if config['id']!=item['id'] or config['hfov']!=item['hfov'] or sha(folder/'input.png')!=item['image_sha256']:
        raise ValueError('Observed image/ID/HFOV differs from schedule')
    graphs=[]
    for stage,name in [('observer2d','G_2d.json'),('observer3d','G_obs.json')]:
        if read(folder/'qwen'/stage/'summary.json').get('status')!='completed':raise ValueError('Observation stage incomplete: '+stage)
        g=validate_graph(read(folder/'qwen'/stage/name))
        if g['scope']!='observed' or g.get('stage')!='prediction' or g.get('scene_gt_used') is not False:
            raise ValueError('Require predicted observed state, not GT/full state')
        if any(o['local_evidence']!='visible' for o in g['objects']):raise ValueError('O contains non-visible entities')
        graphs.append(g)
    two,three=graphs
    if two['id']!=three['id'] or [o['track_id'] for o in two['objects']]!=[o['track_id'] for o in three['objects']]:
        raise ValueError('2D/3D observation identity mismatch')
    for a,b in zip(two['objects'],three['objects']):
        if any(a.get(k)!=b.get(k) for k in ('category_id','raw_category','description','bbox2d_visible_xyxy_norm')):
            raise ValueError('3D observer changed original instance identity')
        if not b['center_local_m']['valid'] or not b['size_aabb_local_m']['valid']:raise ValueError('Incomplete observed geometry')
    wild=read(folder/'qwen/observer3d/config.json')
    if wild['source_sha256']!=sha(folder/'qwen/observer2d/G_2d.json') or wild['image_sha256']!=sha(folder/'input.png') or wild['hfov']!=item['hfov']:
        raise ValueError('WildDet input binding mismatch')
    return folder,three


def prepare(root,source,selected=None,model=None,seed=3407,scene_plan=None,functional_override=None):
    root=validate_new_output(root);source=Path(source).resolve();inputs=[]
    if (source/'plan.json').exists() and (source/'buildings').is_dir():
        original=read(source/'plan.json');inputs=[source/'plan.json',source/'inputs.jsonl']
        schedule=[dict(id=s['id'],building=s['building'],hfov=s['hfov_degrees'],image_sha256=s['local_sha256'],
            source_suite=str(source/'buildings'/s['building']/'observations')) for s in rows(source/'inputs.jsonl')]
    else:
        original=read(source/'suite.json');inputs=[source/'suite.json']
        schedule=[dict(s,source_suite=str(source)) for s in original['scenes']]
    if selected is not None:
        if set(selected)-{s['id'] for s in schedule}:raise ValueError('Unknown selected scene IDs')
        schedule=[s for s in schedule if s['id'] in selected]
    if not schedule or len({s['id'] for s in schedule})!=len(schedule):raise ValueError('Empty or duplicate schedule')
    overrides=read(functional_override) if functional_override else {}
    if not isinstance(overrides,dict) or set(overrides)-{s['id'] for s in schedule}:raise ValueError('F override must map selected scene IDs to F')
    bindings=[];blocked=[]
    for item in schedule:
        if Path(item['id']).name!=item['id']:raise ValueError('Unsafe scene ID')
        src=Path(item['source_suite']);inputs.append(src/'suite.json')
        try:
            folder,observed=observed_source(src,item)
            config=read(folder/'experiment.json')
            with Image.open(folder/'input.png') as im:
                if list(im.size)!=config['image_size']:raise ValueError('Observed image dimensions mismatch')
            required=['input.png','experiment.json','qwen/observer2d/G_2d.json','qwen/observer2d/summary.json',
                'qwen/observer2d/grounding.json','qwen/observer3d/G_obs.json','qwen/observer3d/summary.json','qwen/observer3d/config.json']
            bindings.append(dict(scene=item['id'],source=str(folder),files={r:sha(folder/r) for r in required}))
        except (ValueError,KeyError,FileNotFoundError) as exc:
            blocked.append(dict(scene=item['id'],error=type(exc).__name__+': '+str(exc)));continue
        if item['id'] in overrides:c.functional_answer(overrides[item['id']],observed)
    if scene_plan:inputs.append(Path(scene_plan).resolve())
    if functional_override:inputs.append(Path(functional_override).resolve())
    root.mkdir(parents=True)
    for b in bindings:
        dest=root/'scenes'/b['scene']/'observation'
        for r in b['files']:
            p=dest/r;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(b['source'])/r,p)
    write(root/'suite.json',dict(kind=c.KIND,local_model=str(model or original['local_model']),seed=seed,
        scenes=schedule,ready=[b['scene'] for b in bindings],blocked=blocked,worlds_per_scene=1))
    write(root/META,dict(kind=c.KIND,source_sha256=sources(),suite_sha256=sha(root/'suite.json'),
        input_sha256={str(p):sha(p) for p in set(inputs)},observation_bindings=bindings,
        observations_from=str(source),functional_override_file=str(Path(functional_override).resolve()) if functional_override else None,
        adapter_connected=False,training_performed=False,probabilities_estimated=False,
        coordinate_program='single camera polar roots and explicit physical-parent relations',
        hidden_configuration_image_used=False,causal_structure_identified=False))
    write(root/'model_structure.json',dict(parents=c.PARENTS,
        equations={'F':'Abduce(original_RGB, frozen_O); one chosen functional interpretation',
                   'C':'Qwen(F,O) text-only complete-world configuration; one compiled-state review inside the mechanism',
                   'X':'deterministic polar/physical-relation geometry; frozen O'},
        image_is_not_a_physical_cause_of_function=True,real_world_causal_structure_identified=False))
    check(root)
    return dict(status='prepared_no_model_calls',scheduled=len(schedule),ready=len(bindings),blocked=len(blocked),root=str(root))


def check(root):
    root=Path(root).resolve();m=read(root/META)
    if m['kind']!=c.KIND:raise ValueError('Wrong run kind')
    for p,h in m['source_sha256'].items():
        if sha(p)!=h:raise ValueError('Bound dependency changed: '+p)
    if sha(root/'suite.json')!=m['suite_sha256']:raise ValueError('Schedule changed')
    for p,h in m['input_sha256'].items():
        if sha(p)!=h:raise ValueError('Bound input changed: '+p)
    for b in m['observation_bindings']:
        for base in (Path(b['source']),root/'scenes'/b['scene']/'observation'):
            for r,h in b['files'].items():
                if sha(base/r)!=h:raise ValueError('Frozen observation changed: '+str(base/r))
    return read(root/'suite.json')


def context(scene):
    folder=scene/'observation';observed=validate_graph(read(folder/'qwen/observer3d/G_obs.json'));cam=read(folder/'experiment.json')
    packet=[]
    for o in observed['objects']:
        center=o['center_local_m']['value'];size=o['size_aabb_local_m']['value']
        packet.append(dict(id=o['track_id'],description=o.get('description') or o.get('raw_category'),category_id=o['category_id']['value'],
            center_m=[round(x,3) for x in center],size_aabb_m=[round(x,3) for x in size],
            estimated_box_bottom_y_m=round(center[1]-size[1]/2,3)))
    return observed,dict(observed=packet,hfov=cam['hfov'],image_size=cam['image_size'],frame=observed['frame'],
        rgb_sha256=sha(folder/'input.png'),observation_is_estimated_not_GT=True,room_boundary_known=False,
        gravity_verified=False,floor_verified=False,metric_input_is_rounded_summary=True)


def saved_summary(scene):
    p=scene/'completion/summary.json'
    if not p.exists():return None
    v=read(p)
    for name,h in v['output_files'].items():
        if sha(scene/'completion/world_01'/name)!=h:raise ValueError('Saved export changed: '+name)
    c.frozen(read(scene/'observation/qwen/observer3d/G_obs.json'),read(scene/'completion/world_01/G_full.json'))
    return v


def load_snapshot(scene,expected=None):
    summary=saved_summary(scene)
    if summary is None:
        p=scene/'completion/last_failure.json'
        return dict(record=read(p) if p.exists() else dict(status='pending',world_exported=False),
                    files={},bindings={str(p):sha(p)} if p.exists() else {})
    if expected is not None and any(summary[k]!=expected[k] for k in ('world_exported','observed','new','output_files')):
        raise ValueError('Generation receipt differs from saved export')
    paths={'summary.json':scene/'completion/summary.json','G_obs.json':scene/'observation/qwen/observer3d/G_obs.json',
           'input.png':scene/'observation/input.png'}
    for name in summary['output_files']:paths['world_01/'+name]=scene/'completion/world_01'/name
    return dict(record=summary,files={name:p.read_bytes() for name,p in paths.items()},bindings={str(p):sha(p) for p in paths.values()})


@contextmanager
def run_lock(root):
    import fcntl
    with (root/'.generate.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)
