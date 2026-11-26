"""Recover immutable worlds and compatible visual evidence; change correction only."""
from pathlib import Path
import shutil

from PIL import Image

from ..common import ROOT, read, sha
from . import functional_pano_io_v11 as base
from .functional_pano_io_v11 import (
    META, atomic_write, context, digest, load_snapshot, run_lock, saved_summary,
)
from .functional_pano_abduction_v11_1 import PROTOCOL

CORRECTION_PROTOCOL = 'full_scene_correction_v11_2'


def check(root):
    root = Path(root).resolve()
    suite = base.check(root)
    meta = read(root / META)
    if meta.get('correction_protocol') != CORRECTION_PROTOCOL:
        raise ValueError('Use a new v11.2 run or repair from an existing v11/v11.1 run')
    for record in meta.get('inherited_exports', []):
        for name, expected in record['files'].items():
            for folder in (Path(record['source']), root / 'scenes' / record['scene'] / 'completion'):
                if sha(folder / name) != expected:
                    raise ValueError('Inherited completed export changed: ' + str(folder / name))
    return suite


def prepare(root, source, selected=None, model=None, seed=3407, scene_plan=None, functional_override=None):
    result = base.prepare(root, source, selected, model, seed, scene_plan, functional_override)
    root = Path(root).resolve()
    meta = read(root / META)
    folder = Path(__file__).parent
    meta['source_sha256'].update(base.source_closure([
        folder / 'functional_pano_world_v11_2.py',
        folder / 'functional_pano_reporting_v11_2.py',
        ROOT / 'qwen_edit_pano/scripts/complete_functional_pano_world_v11_2.sh',
    ]))
    meta.update(abduction_protocol=PROTOCOL, correction_protocol=CORRECTION_PROTOCOL,
                geometry_compiler_unchanged_from='v11')
    atomic_write(root / META, meta)
    check(root)
    return result


def compatible_visual_checkpoint(scene, seed):
    """Reuse F only when its actual image/prompt/schema/seed signature is identical."""
    from . import functional_pano_world_v11_2 as model
    from . import functional_pano_abduction_v11_1 as evidence
    path = scene / 'completion/calls/functional_organization.accepted.json'
    if not path.exists():
        return None
    observed, packet = context(scene)
    saved = read(path)
    if saved['value_sha256'] != digest(saved['value']):
        raise ValueError('Original accepted visual checkpoint changed')
    with Image.open(scene / 'observation/input.png') as image:
        _, signature = model.build_request('functional_organization', evidence.PROMPT,
            dict(evidence_context=packet, observed_instance_ids=[o['track_id'] for o in observed['objects']]),
            seed, 3072, image.convert('RGB'), evidence.schema_for(observed))
    if saved['input_sha256'] != signature:
        return None
    evidence.decode(saved['value'], observed)
    return path


def repair_prepare(root, source):
    root, source = Path(root).resolve(), Path(source).resolve()
    suite = base.check(source)
    source_meta = read(source / META)
    completed, visual = [], {}
    for item in suite['scenes']:
        scene = source / 'scenes' / item['id']
        summary = base.saved_summary(scene)
        if summary is not None:
            folder = scene / 'completion'
            files = {'summary.json': sha(folder / 'summary.json')}
            files.update({'world_01/' + n: h for n, h in summary['output_files'].items()})
            completed.append(dict(scene=item['id'], source=str(folder), files=files))
        elif item['id'] in suite['ready']:
            accepted = compatible_visual_checkpoint(scene, suite['seed'])
            if accepted:
                visual[item['id']] = accepted
    result = prepare(root, source, model=Path(suite['local_model']), seed=suite['seed'],
                     functional_override=source_meta['functional_override_file'])
    complete_ids = {r['scene'] for r in completed}
    for item in suite['scenes']:
        old = source / 'scenes' / item['id'] / 'completion'
        destination = root / 'scenes' / item['id']
        if old.exists():
            shutil.copytree(old, destination / ('completion' if item['id'] in complete_ids else 'prior_completion'))
        if item['id'] in visual:
            calls = destination / 'completion/calls'
            calls.mkdir(parents=True)
            shutil.copyfile(visual[item['id']], calls / visual[item['id']].name)
            shutil.copytree(old / 'calls/functional_organization', calls / 'functional_organization')
    meta = read(root / META)
    meta['input_sha256'].update({str(p):sha(p) for p in visual.values()})
    meta.update(repair_from=str(source), inherited_exports=completed,
                reused_visual_checkpoints={sid:dict(source=str(p), sha256=sha(p)) for sid,p in visual.items()},
                pending_stage_policy='reuse identical accepted F; regenerate C and R under corrected protocol')
    atomic_write(root / META, meta)
    check(root)
    return dict(result, inherited_completed=len(completed),
                reused_visual_checkpoints=len(visual), pending=len(suite['ready']) - len(completed))
