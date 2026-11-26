"""Fresh observation-only runs; preserve old source/results and model-stage caches."""
from pathlib import Path
import shutil

from PIL import Image

from ..common import ROOT, read, sha, validate_new_output, write
from . import functional_pano_contracts_v6_3_1 as c
from .functional_pano_io_v11 import source_closure, observed_source, digest
from .functional_pano_world_v6 import make_context as context, atomic_write, run_lock
from .assembly_taxonomy import VOCABULARY
from .category_bridge import MAPPING

META='functional_pano_v6_3_1_run.json'
SCRIPT=ROOT/'qwen_edit_pano/scripts/validate_functional_pano_v6_3_1.sh'


def prepare(root,source,seed=None,functional_override=None):
    root=validate_new_output(root);source=Path(source).resolve();suite=read(source/'suite.json')
    bindings=[]
    overrides=read(functional_override) if functional_override else {}
    if set(overrides)-{s['id'] for s in suite['scenes']}:raise ValueError('F override contains an unscheduled scene')
    for item in suite['scenes']:
        folder,observed=observed_source(source,item)
        with Image.open(folder/'input.png') as im:
            if list(im.size)!=read(folder/'experiment.json')['image_size']:raise ValueError('Observation image dimensions differ')
        if item['id'] in overrides:c.functional(overrides[item['id']],observed)
        names=['input.png','experiment.json','qwen/observer2d/G_2d.json','qwen/observer2d/summary.json',
               'qwen/observer2d/grounding.json','qwen/observer3d/G_obs.json','qwen/observer3d/summary.json','qwen/observer3d/config.json']
        bindings.append(dict(scene=item['id'],source=str(folder),files={n:sha(folder/n) for n in names}))
    root.mkdir(parents=True)
    for b in bindings:
        dest=root/'scenes'/b['scene']/'observation'
        for name in b['files']:
            p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(b['source'])/name,p)
    write(root/'suite.json',dict(kind=c.KIND,local_model=suite['local_model'],seed=suite['seed'] if seed is None else seed,
        scenes=suite['scenes'],ready=[b['scene'] for b in bindings],blocked=[],worlds_per_scene=1))
    directory=Path(__file__).parent
    files=source_closure([directory/'functional_pano_world_v6_3_1.py',directory/'functional_pano_reporting_v6_3_1.py',
                         SCRIPT,VOCABULARY,MAPPING])
    inputs={str(source/'suite.json'):sha(source/'suite.json')}
    if functional_override:inputs[str(Path(functional_override).resolve())]=sha(functional_override)
    write(root/META,dict(kind=c.KIND,source_sha256=files,suite_sha256=sha(root/'suite.json'),input_sha256=inputs,
        observation_bindings=bindings,functional_override_file=str(Path(functional_override).resolve()) if functional_override else None,
        observations_from=str(source),completion_outputs_reused=False,adapter_connected=False,
        error_feedback_protocol=c.PROTOCOL,
        predicted_fields=['category_id','center_local_m','size_aabb_local_m'],orientation_predicted=False,
        sizes_are_camera_axis_AABB=True,training_performed=False,probabilities_estimated=False))
    meta=read(root/META);meta.update(allowed_new_category_ids=c.ALLOWED,excluded_new_categories=c.EXCLUDED,
        review_semantics='complete revised snapshot by stable instance identity',display_labels='code + dataset category')
    write(root/META,meta)
    write(root/'model_structure.json',dict(parents={'F':[],'C':['F'],'X':['C']},
        fixed_context=['original_RGB','estimated_frozen_O','camera'],
        equations={'F':'visual abduction of one compatible use/organization hypothesis',
                   'C':'typed functional compositions, unique instances; one full compiled-state snapshot revision',
                   'X':'direct camera center or physical-parent offset/support; no group transform or rotation'},
        execution_order=['F','C0','compile_X0','review_C1','compile_X1'],
        image_is_not_a_physical_cause_of_function=True,causal_structure_identified=False,
        real_world_counterfactual_claimed=False))
    check(root)
    return dict(status='prepared_no_model_calls',root=str(root),scheduled=len(bindings),ready=len(bindings),blocked=0)


def check(root):
    root=Path(root).resolve();m=read(root/META)
    if m['kind']!=c.KIND:raise ValueError('Use a v6.3.1 run directory')
    if sha(root/'suite.json')!=m['suite_sha256']:raise ValueError('Schedule changed')
    for p,h in {**m['source_sha256'],**m['input_sha256']}.items():
        if sha(p)!=h:raise ValueError('Bound source/input changed: '+p)
    for b in m['observation_bindings']:
        for folder in (Path(b['source']),root/'scenes'/b['scene']/'observation'):
            for n,h in b['files'].items():
                if sha(folder/n)!=h:raise ValueError('Frozen observation changed: '+str(folder/n))
    return read(root/'suite.json')


def saved_summary(scene):
    p=scene/'completion/summary.json'
    if not p.exists():return None
    result=read(p)
    for name,h in result['output_files'].items():
        if sha(scene/'completion/world_01'/name)!=h:raise ValueError('Saved export changed: '+name)
    c.frozen_observation(read(scene/'observation/qwen/observer3d/G_obs.json'),read(scene/'completion/world_01/G_full.json'))
    return result
