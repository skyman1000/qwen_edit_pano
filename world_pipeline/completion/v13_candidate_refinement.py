"""Opt-in bounded revision BEFORE the v13 candidate domain is frozen.

Preserve v1/v2 and the pinned H/A/V sampler and geometry. A rejected provisional
program may change inventory; accepted alternatives and sampled worlds may not.
"""
from contextlib import contextmanager
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image

from ..common import ROOT, read, write, sha
from . import v13_contract_fix as previous
from .semantic_categories import resolve_noun, GENERIC

prior = previous.prior
KIND = 'v13_closed_category_candidate_refinement_v3'
META = prior.META
BASE_REPORT = prior.report


def sources():
    return dict(previous.sources(), **{str(p): sha(p) for p in (
        Path(__file__).resolve(), ROOT/'qwen_edit_pano/scripts/v13_candidate_refinement.sh')})


def close_containers(raw):
    """Append closing containers only; never invent a value/string/record."""
    stack = []
    quoted = escaped = False
    for char in raw:
        if quoted:
            if escaped: escaped = False
            elif char == '\\': escaped = True
            elif char == '"': quoted = False
        elif char == '"': quoted = True
        elif char in '[{': stack.append(char)
        elif char in ']}':
            if not stack or stack.pop() != {']': '[', '}': '{'}[char]:
                raise ValueError('Internal container mismatch')
    if quoted or not stack:
        raise ValueError('Not a closing-container-only omission')
    suffix = ''.join('}' if c == '{' else ']' for c in reversed(stack))
    value = json.loads(raw + suffix)  # Reject trailing commas and missing values.
    if not isinstance(value, dict): raise ValueError('Expected a JSON object')
    return value, suffix


class ClosingJSONProvider:
    """Local EOS transport fix; preserve raw reply and ordinary validation."""
    def __init__(self, client): self.client = client

    def __getattr__(self, name): return getattr(self.client, name)

    def ask(self, image, prompt, path, **kwargs):
        try: return self.client.ask(image, prompt, path, **kwargs)
        except json.JSONDecodeError:
            path = Path(path)
            meta_path = path.with_suffix('.generation.json')
            if not meta_path.exists(): raise
            meta = read(meta_path)
            if meta.get('finish_reason') != 'eos' or meta.get('ended_with_eos') is not True: raise
            try: value, suffix = close_containers(path.read_text())
            except ValueError: raise
            write(path.with_suffix('.container_closure.json'), dict(
                raw_sha256=sha(path), appended_suffix=suffix,
                content_fields_modified=False, generation=meta))
            write(path.with_suffix('.json'), value)
            return value


def draft_validator(value):
    """Check the draft envelope, not the semantics of all alternatives at once."""
    if not isinstance(value, dict) or not isinstance(value.get('alternatives'), list):
        raise ValueError('Return an alternatives array')
    if not 1 <= len(value['alternatives']) <= 2: raise ValueError('Use 1..2 alternatives')
    for alt in value['alternatives']:
        if not isinstance(alt, dict) or not isinstance(alt.get('groups'), list):
            raise ValueError('Each alternative requires groups')
        if len(alt['groups']) > 4: raise ValueError('At most four groups')
        rows = []
        for group in alt['groups']:
            if not isinstance(group, dict) or not isinstance(group.get('new_objects'), list):
                raise ValueError('Each group requires new_objects')
            rows.extend(group['new_objects'])
        if len(rows) > 24: raise ValueError('At most 24 instances; capacity is not a target')
        if any(not isinstance(o, dict) or not isinstance(o.get('key'), str)
               or not o['key'].strip() or not isinstance(o.get('variant'), str) for o in rows):
            raise ValueError('Every instance requires a string key and variant')
        if len({o['key'] for o in rows}) != len(rows): raise ValueError('Duplicate instance keys')
    return deepcopy(value)


def parse(value, case, hypothesis):
    draft_validator(value)
    for _, obj in previous.objects(value):
        label = prior.categories().get(str(obj.get('category_id')))
        noun = resolve_noun(obj['variant'])
        if noun['category'] and noun['category'] not in GENERIC and label != noun['category']:
            raise ValueError(obj['key'] + ': concrete variant maps to ' + noun['category'] +
                             ', inconsistent with declared category_id')
    try: return previous.parse(value, case, hypothesis)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Malformed candidate fields: '+str(exc)) from exc


def revision_prompt(raw, case, hypothesis, error):
    return (previous.furniture_prompt(case, hypothesis, 'revise_rejected_candidate') +
        '\nRevise ONLY the single rejected provisional alternative below. Return exactly ONE alternative. '
        'This draft has NOT entered the candidate domain or been sampled. You may correct its category, '
        'installation and inventory, including a genuinely needed hidden host, to make ONE coherent hypothesis. '
        'Keep useful compatible parts; do not add unrelated objects merely to increase count. '
        'Do not replace an unavailable observed support with physically implausible free/floor placement of a small item. '
        'Do not repeat visible instances, invent evidence, or fabricate eligible observed support regions. '
        'Against a wall describes proximity, not physical wall mounting. '
        'A sparse world or an empty alternative is allowed if justified; no count or direction quota. '
        'All final instances require meaningful explicit installation and dataset category IDs. '
        'Repair the hypothesis rather than just writing a longer explanation. '
        '\nREJECTED_DRAFT: ' + json.dumps(raw, ensure_ascii=False) +
        '\nVALIDATION_ERROR: ' + str(error))


def finalize(raw, case, hypothesis, client, run, board, name, out):
    accepted = []; failures = []; records = []
    for ai, alt in enumerate(raw['alternatives']):
        draft = dict(alternatives=[deepcopy(alt)])
        record = dict(alternative=ai, draft=draft, revision_used=False)
        try:
            try: values, normalized, audit = parse(draft, case, hypothesis)
            except ValueError as exc:
                record.update(revision_used=True, initial_error=str(exc))
                def validate_revision(value):
                    draft_validator(value)
                    if len(value['alternatives']) != 1: raise ValueError('Revise exactly one alternative')
                    parse(value, case, hypothesis)
                    return deepcopy(value)
                revised = prior.requests._ask(client, run, name+'_alternative_'+str(ai)+'_revision',
                    board, revision_prompt(draft, case, hypothesis, exc),
                    out/'calls'/(name+'_alternative_'+str(ai)+'_revision.txt'),
                    validate_revision, run['stage_token_budgets']['proposal'])
                values, normalized, audit = parse(revised, case, hypothesis)
            record.update(status='accepted', normalized_reply=normalized, advisory=audit)
            accepted.extend(values)
        except Exception as exc:
            record.update(status='rejected', error=type(exc).__name__+': '+str(exc))
            failures.append(dict(stage=name, alternative=ai, error=record['error']))
        records.append(record)
    write(out/'calls'/(name+'.contract.json'), dict(kind=KIND, alternatives=records,
        category_table_sha256=sha(prior.VOCABULARY),
        provisional_inventory_revision_allowed=True, validated_alternatives_rewritten=False,
        sampled_inventory_revision_allowed=False, default_free_used=False,
        support_is_predicted_not_verified=True, relations_are_hard_constraints=False))
    return accepted, failures


def propose_scene(root, client):
    client = ClosingJSONProvider(client)
    run=read(root/'run.json'); case=read(root/'shared/case.json')
    grounding=read(root/'context/qwen/observer2d/grounding.json')
    out=root/'proposals/qwen'; out.mkdir(parents=True, exist_ok=False); (out/'calls').mkdir()
    programs={}; failures=[]; hypotheses=[]
    with Image.open(root/'shared/observation_board.png') as image: board=image.convert('RGB')
    try:
        hypotheses=prior.requests._ask(client,run,'hypotheses',board,prior.original.hypotheses_prompt(case,grounding),
            out/'calls/hypotheses.txt',prior.original.hypotheses_answer,run['stage_token_budgets']['proposal'])
        write(out/'hypotheses.json',hypotheses)
        for h in hypotheses:
            for channel in ('surrounding','belongings'):
                name='furniture_'+h['id']+'_'+channel
                try:
                    raw=prior.requests._ask(client,run,name,board,previous.furniture_prompt(case,h,channel),
                        out/'calls'/(name+'.txt'),draft_validator,run['stage_token_budgets']['proposal'])
                    values, rejected=finalize(raw,case,h,client,run,board,name,out)
                    failures.extend(rejected)
                    for value in values:
                        if not any(g['objects'] for g in value['groups']): continue
                        value['proposal_source']=dict(backend='qwen',channel=channel,interface=KIND)
                        with previous.closed_labels():
                            programs['f'+str(len(programs))]=prior.original.revalidate_program(value,case)
                except Exception as exc:
                    failures.append(dict(stage=name,error=type(exc).__name__+': '+str(exc)))
                write(out/'programs.json',programs)
    except Exception as exc:
        failures.append(dict(stage='hypotheses',error=type(exc).__name__+': '+str(exc)))
    write(out/'hypotheses.json',hypotheses); write(out/'programs.json',programs)
    result=dict(status='partial' if failures and programs else 'failed' if failures else 'complete',
        backend='qwen',model_id=run['local_model'],programs=len(programs),
        candidate_instances=sum(len(g['objects']) for p in programs.values() for g in p['groups']),
        failed_queries=failures,scope=KIND,category_ids_from_dataset=True,
        hard_auxiliary_relations=False,default_free_used=False,old_candidates_reused=False,
        candidate_revision_queries=len(list((out/'calls').glob('*_revision.request.json'))),
        eos_container_closures=len(list((out/'calls').glob('*.container_closure.json'))))
    write(out/'summary.json',result); return result


def prepare(root, observations, worlds=1, draws=4):
    prior.verify(); prior.categories(); result=prior.local.prepare(root,observations,worlds,draws)
    write(root/META,dict(kind=KIND,source_sha256=sources(),original_model_unchanged=True,
        category_source=str(prior.VOCABULARY),relations_policy='advisory_only',
        candidate_policy='one_revision_per_invalid_alternative_before_domain_freeze',
        sampled_inventory_revision_allowed=False,absent_attachment='unknown_never_default_free',
        original_candidates_reused=False,API_used=False))
    check(root); return result


def check(root):
    prior.verify(); meta=read(root/META)
    if meta.get('kind')!=KIND or meta.get('source_sha256')!=sources():
        raise ValueError('v3 candidate source changed; preserve this run and use a new directory')
    return prior.local.check_run(root)


def report(root):
    result=BASE_REPORT(root)
    result['world_exports_complete']=all(r['exported'] for r in result['records'])
    result['proposal_queries_complete']=all(r['phase_statuses'].get('propose')=='complete' for r in result['records'])
    result['pipeline_phases_complete']=all(all(r['phase_statuses'].get(p)=='complete'
        for p in prior.local.PHASES) for r in result['records'])
    if not result['pipeline_phases_complete']: result['status']='partial_or_failed'
    write(root/'report/results.json',result)
    path=root/'report/index.html'; page=path.read_text()
    note='<p><strong>'+escape('世界导出完整：'+str(result['world_exports_complete'])+
        '；候选查询完整：'+str(result['proposal_queries_complete'])+'；流程状态：'+result['status'])+'</strong></p>'
    page=page.replace('</h1>','</h1>'+note,1); path.write_text(page)
    return result


@contextmanager
def runtime():
    with previous.closed_labels(), patch.multiple(prior,KIND=KIND,prepare=prepare,check=check,
            propose_scene=propose_scene,report=report):
        yield


def main():
    with runtime(): return prior.main()


if __name__=='__main__': sys.exit(main())
