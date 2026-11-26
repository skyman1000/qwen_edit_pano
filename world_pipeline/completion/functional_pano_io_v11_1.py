"""Versioned evidence-contract patch; retain v11 geometry and immutable exports."""
from pathlib import Path
import shutil

from ..common import ROOT, read, sha
from . import functional_pano_io_v11 as base
from .functional_pano_io_v11 import (
    META, atomic_write, context, digest, load_snapshot, run_lock, saved_summary,
)
from .functional_pano_abduction_v11_1 import PROTOCOL


def check(root):
    root = Path(root).resolve()
    suite = base.check(root)
    meta = read(root / META)
    if meta.get('abduction_protocol') != PROTOCOL:
        raise ValueError('Use a new v11.1 run or repair from the existing v11 run')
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
        folder / 'functional_pano_world_v11_1.py',
        folder / 'functional_pano_reporting_v11_1.py',
        ROOT / 'qwen_edit_pano/scripts/complete_functional_pano_world_v11_1.sh',
    ]))
    meta.update(abduction_protocol=PROTOCOL, geometry_compiler_unchanged_from='v11')
    atomic_write(root / META, meta)
    check(root)
    return result


def repair_prepare(root, source):
    """New directory; carry completed worlds verbatim, rerun pending mechanisms.

    Failed drafts remain archived and are never normalized into accepted evidence.
    Old incomplete mechanisms use a different F input contract, so their accepted
    stage files are archived too rather than treated as new-contract checkpoints.
    """
    root, source = Path(root).resolve(), Path(source).resolve()
    suite = base.check(source)
    source_meta = read(source / META)
    completed = []
    for item in suite['scenes']:
        scene = source / 'scenes' / item['id']
        summary = base.saved_summary(scene)
        if summary is not None:
            folder = scene / 'completion'
            files = {'summary.json': sha(folder / 'summary.json')}
            files.update({'world_01/' + n: h for n, h in summary['output_files'].items()})
            completed.append(dict(scene=item['id'], source=str(folder), files=files))
    result = prepare(root, source, model=Path(suite['local_model']), seed=suite['seed'],
                     functional_override=source_meta['functional_override_file'])
    complete_ids = {r['scene'] for r in completed}
    for item in suite['scenes']:
        old = source / 'scenes' / item['id'] / 'completion'
        if old.exists():
            destination = 'completion' if item['id'] in complete_ids else 'prior_completion'
            shutil.copytree(old, root / 'scenes' / item['id'] / destination)
    meta = read(root / META)
    meta.update(repair_from=str(source), inherited_exports=completed,
                pending_stage_policy='fresh visual abduction under corrected evidence contract')
    atomic_write(root / META, meta)
    check(root)
    return dict(result, inherited_completed=len(completed),
                pending=len(suite['ready']) - len(completed),
                pending_previous_calls_archived=True)
