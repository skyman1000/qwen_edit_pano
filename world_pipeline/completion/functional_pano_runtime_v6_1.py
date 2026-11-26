"""v6 output protocol and Qwen3-VL documented single-response decoding.

No layout changes, object quotas, repeated-row deletion or truncated-JSON salvage.
"""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from PIL import Image

from ..common import read, write
from . import functional_pano_contracts_v6 as c
from . import world_generation as provider
from .functional_pano_world_v6 import atomic_write

PROFILE = 'v6_1_Qwen3VL_VL_single_response_presence'
SAMPLING = dict(do_sample=True, temperature=.7, top_p=.8, top_k=20,
                repetition_penalty=1., num_beams=1, num_return_sequences=1)
PRESENCE_PENALTY = 1.5
DECODING = dict(SAMPLING, presence_penalty=PRESENCE_PENALTY)


class LocalJSON(provider.MatchedLocalJSON):
    generation_profile = PROFILE

    def ask(self, image, prompt, path, seed=3407, max_tokens=8192, **kwargs):
        # Same image encoding and model input as v6; only decoding changes.
        from transformers import LogitsProcessorList
        from .qwen_upstream import GeneratedPresencePenalty
        path = Path(path)
        data = provider.image_bytes(image) if image is not None else None
        settings = dict(prompt=prompt, system_prompt=provider.SYSTEM_PROMPT, seed=seed,
            max_tokens=max_tokens, model=self.model_path, generation=DECODING,
            generation_profile=PROFILE, text_only=image is None,
            canonical_image_sha256=hashlib.sha256(data).hexdigest() if data else None)
        request, parsed = path.with_suffix('.request.json'), path.with_suffix('.json')
        if request.exists() and parsed.exists() and read(request) == settings:
            return read(parsed)
        parsed.unlink(missing_ok=True)
        write(request, settings)
        content = ([dict(type='image')] if data is not None else []) + [dict(type='text', text=prompt)]
        messages = [dict(role='system', content=provider.SYSTEM_PROMPT), dict(role='user', content=content)]
        engine = self.engine
        text = engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = dict(text=[text], return_tensors='pt')
        if data is not None:
            with Image.open(io.BytesIO(data)) as decoded:
                inputs['images'] = [decoded.convert('RGB').copy()]
        encoded = engine.processor(**inputs).to(engine.model.device)
        encoded.pop('token_type_ids', None)
        prompt_length = encoded.input_ids.shape[1]
        processors = LogitsProcessorList([GeneratedPresencePenalty(prompt_length, PRESENCE_PENALTY)])
        engine.torch.manual_seed(seed)
        with engine.torch.inference_mode():
            tokens = engine.model.generate(**encoded, max_new_tokens=max_tokens,
                logits_processor=processors, **SAMPLING)
        tokens = tokens[:, prompt_length:]
        raw = engine.processor.batch_decode(tokens, skip_special_tokens=True)[0]
        path.write_text(raw)
        eos = engine.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
        ended = bool(tokens.shape[1] and int(tokens[0, -1]) in eos)
        finish = 'eos' if ended else 'length' if tokens.shape[1] >= max_tokens else 'stop'
        write(path.with_suffix('.generation.json'), dict(generated_tokens=tokens.shape[1],
            max_tokens=max_tokens, finish_reason=finish, ended_with_eos=ended, generation_profile=PROFILE))
        if finish == 'length':
            raise ValueError('Unfinished local response reached token limit; original text preserved')
        value = provider.parse_json(raw)
        if not isinstance(value, dict):
            raise ValueError('Return one JSON object with the requested root fields')
        write(parsed, value)
        return value


class DeferredLocalJSON:
    def __init__(self, model):
        self.model, self.client = model, None

    def ask(self, *args, **kwargs):
        if self.client is None:
            self.client = LocalJSON(self.model)
        return self.client.ask(*args, **kwargs)


def obj(fields, required=None):
    return dict(type='object', properties=fields,
                required=list(fields if required is None else required), additionalProperties=False)


def arr(item):
    return dict(type='array', items=item)


S = dict(type='string', minLength=1)
N = dict(type='number')
REF = dict(type=['string', 'null'])
ENTITY = obj(dict(key=S, category_id=dict(type='integer', enum=sorted(c.ELIGIBLE)),
    description=S, functional_group=S, reason=S,
    size_m=dict(type='array', items=dict(type='number', exclusiveMinimum=0), minItems=3, maxItems=3),
    view_side=dict(enum=['left', 'right', 'rear']), along_m=N,
    clearance_m=dict(type='number', minimum=0), center_y_m=N, yaw_deg=N,
    support_ref=REF, facing_ref=REF,
    support_offset_xz=dict(type='array', items=N, minItems=2, maxItems=2)),
    required=['key','category_id','description','functional_group','reason',*c.chart.FIELDS])
C_SCHEMA = obj(dict(world_reason=S, objects=arr(ENTITY)))
R_SCHEMA = obj(dict(coverage_notes=S, additional_objects=arr(ENTITY),
    aliases=arr(obj(dict(duplicate_id=S, canonical_id=S, reason=S)))))


def schema_for(stage, observed):
    if stage == 'joint_world_configuration':
        return deepcopy(C_SCHEMA)
    if stage == 'surrounding_content_review':
        return deepcopy(R_SCHEMA)
    ids = [o['track_id'] for o in observed['objects']]
    references = arr(dict(type='string', enum=ids) if ids else False)
    return obj(dict(scene_use=S, visual_basis=arr(obj(dict(observed_ids=references, cue=S))),
        unseen_organization=S, activity_groups=arr(obj(dict(activity=S, organization=S,
            observed_anchor_ids=references))), assumptions=arr(S), visible_omissions=S))


def validate_wire(value, schema):
    errors = sorted(Draft202012Validator(schema).iter_errors(value), key=lambda e:str(list(e.absolute_path)))
    if errors:
        details = []
        for error in errors:
            path = '$' + ''.join('['+str(k)+']' if isinstance(k,int) else '.'+k for k in error.absolute_path)
            details.append(path+': '+error.message)
        raise ValueError('\n'.join(details))
    return value


class Questions:
    """One response per mechanism, with at most one same-response correction."""
    def __init__(self, client, out, seed, observed):
        self.client, self.out, self.seed, self.observed = client, out, seed, observed
        (out/'calls').mkdir(parents=True, exist_ok=True)

    def __call__(self, stage, instruction, inputs, validator, budget=2048, image=None):
        schema = schema_for(stage, self.observed)
        instruction += '''\nThe schema describes v6's existing contract, not extra physical constraints.
category_id must be an integer from the supplied table. If there is no specific class, select its
appropriate existing broad class (objects/misc), keeping the concrete description; never use null.
view_side is the ORIGINAL camera's coordinate chart left/right/rear, not an object's facing direction.
Empty observed lists are valid; original RGB remains evidence. For F with no observed IDs use [].
Complete one coherent world, then close the JSON. No object-count targets or repeated-list padding.
'''
        prompt = instruction+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(schema, ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(inputs, ensure_ascii=False, allow_nan=False)
        signature = c.digest(dict(prompt=prompt, seed=self.seed, budget=budget, decoding=DECODING,
            image_sha256=provider.image_bytes(image).hex() if image is not None else None))
        cache = self.out/'calls'/(stage+'.accepted.json')
        def validate(raw):
            validate_wire(raw, schema)
            return validator(raw)
        if cache.exists():
            saved = read(cache)
            if saved['input_sha256'] != signature or saved['value_sha256'] != c.digest(saved['value']):
                raise ValueError('Checkpoint input or value changed: '+stage)
            return validate(saved['value'])
        folder = self.out/'calls'/stage
        folder.mkdir(exist_ok=True)
        number = 1
        while (folder/f'attempt_{number:03d}').exists():
            number += 1
        folder = folder/f'attempt_{number:03d}'
        folder.mkdir()
        raw, current = None, prompt
        for attempt in range(2):
            path = folder/(stage+('_corrected' if attempt else '')+'.txt')
            print(json.dumps(dict(stage=stage, attempt=attempt+1, decoding=PROFILE)), flush=True)
            try:
                raw = self.client.ask(image, current, path, seed=self.seed, max_tokens=budget)
                gen = path.with_suffix('.generation.json')
                if gen.exists() and read(gen).get('finish_reason') == 'length':
                    raise ValueError('Unfinished response reached token limit')
                result = validate(raw)
                atomic_write(cache, dict(input_sha256=signature, value=raw, value_sha256=c.digest(raw)))
                return result
            except (ValueError, KeyError, TypeError) as exc:
                error = type(exc).__name__+': '+str(exc)
                write(path.with_suffix('.validation.json'), dict(error=error))
                if attempt or raw is None or 'token limit' in str(exc).lower():
                    raise
                current = prompt+'''\nCORRECT THE SAME RESPONSE. Return one COMPLETE corrected JSON object,
not edits or paths. The invalid response and exact field errors follow. Preserve compatible instances
and layout values; do not delete objects, replace the world with an empty response, invent classes,
or flip front to rear mechanically. Choose valid chart parameters for the intended hidden continuation.
Keep O frozen. Correct the reported fields under the same schema and dataset table.\n'''+json.dumps(
                    dict(errors=error, invalid_response=raw), ensure_ascii=False, allow_nan=False)
