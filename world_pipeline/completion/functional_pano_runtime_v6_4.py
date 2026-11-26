"""Qwen request recording, schema validation, and functional layout prompts."""
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from ..common import read
from . import functional_pano_contracts_v6_4 as c
from .functional_pano_io_v11 import digest
from .functional_pano_runtime_v6_1 import DECODING, SAMPLING, PRESENCE_PENALTY
from .functional_pano_world_v6 import atomic_write
from .world_generation import SYSTEM_PROMPT, image_bytes


F_PROMPT = '''Infer ONE plausible functional organization for the physical space around this partial indoor RGB.
Distinguish original cues from assumptions. O is an estimated, frozen local inventory and can be empty.
Use original image cues missing from O with an empty observed_ids list. Only original O IDs can be evidence.
Infer how visible and plausible additional activities share the space. Treat the camera's sides and rear as
unobserved. Give possible functional continuations, while leaving unsupported room extensions uncertain.
Do not list invented features as observations. Return the specified JSON.
'''

PLACEMENT_GUIDE = '''Coordinates in metres: X right, Y image up, Z forward; [width,height,depth] full camera AABB.
Use polar for an independent hypothesis around the camera: azimuth 0 front, +90 right, -90 left, ±180 rear;
horizontal_range_m is XZ radial range and center_y_m is absolute camera height coordinate.
center gives absolute XYZ. offset adds a camera-axis XYZ displacement to one concrete physical object.
on_top uses a real object's approximate AABB top and an XZ offset. No mutual placement dependencies.
A group never has a coordinate frame. Use real instance references or fresh local keys for new instances.
Visibility modes: outside_fov means the whole new box clears the original perspective frustum;
occluded_candidate names a real obs_ occluder; visible_omission specifies an original image region and cue;
in_view_unverified explains a genuine ambiguity. For independent unseen furniture start from the unknown
space on the camera map. Blank sectors are unknown, including inside the original image, not measured free space.
Relations are independent checks on intent: a left_of/right_of/behind/in_front_of/above b measures the
signed separation of the corresponding box faces along the camera axis. near measures minimum
3D box-to-box distance. For every relation give gap_m as [min,max] in metres. A side table next
 to a chair needs separate centers and usable clearance. Zero offset does not implement symmetry.
'''

C_PROMPT = '''Propose ONE compatible, furnished 360-degree object world from RGB, O, and F. Return only additions
under new_objects. Reuse the exact obs_ ID for any activity role already served by a visible instance.
Choose independent additions that extend useful activity groups into plausible unknown space, including ordinary
compatible furnishings beyond the photographed activity where justified. Choose no quota and keep open space.
Use exact ALLOWED_NEW_CATEGORIES labels. Unsupported objects stay out of the instance table and may have
an unrepresented_roles entry. Do not force an unsupported concept into another physical class.
F is a hypothesis about function; use it to organize groups. Members reference objects, which occur once.
The image's left panel is original RGB. The right panel is an estimated camera map, with no room boundaries.
Check that the proposed placement expresses the intended relation and location before returning JSON.
''' + PLACEMENT_GUIDE

R_PROMPT = '''Inspect THIS ONE tentative world using original RGB, frozen O, F and the compiled numerical diagnostics.
On the right, orange objects are hypotheses. Repair concrete layout problems and genuinely missing compatible
parts of the functional world. Return only {reason, edits}, with changes keyed to stable hidden_ IDs.
Unlisted instances stay in the world. An empty edits list retains the current configuration, when justified.
update can change role, placement, size and visibility. Do not write obs_ nodes. An exact repeated observation
should reference O or merge with the same instance only if the evidence supports physical identity. discard
explicitly retracts a hypothesis. Rewire dependent placements or relations when removing their target.
To add one object use a unique fresh local key, then reference this key in associated group or relation edits.
Mark honest remaining uncertainty. If all additions cluster in the original view, check whether this space has a plausible
continuation outside it. Leave a region empty if its use or space does not call for a furnishing. Correct all listed
blocking proxy issues without inventing visibility evidence.
''' + PLACEMENT_GUIDE


class InvalidAnswer(ValueError):
    """The response could not be used, but the request and raw answer are retained."""


def parse_answer(raw):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise InvalidAnswer('JSON contains duplicate keys')
        return result

    def reject_non_finite(value):
        raise InvalidAnswer(f'{value} is not a finite JSON number')

    text = raw.strip()
    if text.startswith('```json\n') and text.endswith('\n```'):
        text = text.removeprefix('```json\n').removesuffix('\n```')
    try:
        result = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_non_finite)
    except json.JSONDecodeError as exc:
        raise InvalidAnswer(f'Expected a complete JSON object: {exc.msg}') from exc
    if not isinstance(result, dict):
        raise InvalidAnswer('Expected exactly one JSON object')
    return result


class LocalJSON:
    def __init__(self, model, decoder):
        self.model_path = str(model)
        self.decoder = decoder
        self.engine = None
        self.compiler = None
        self.grammars = {}

    def make_grammar_processor(self, schema):
        import xgrammar as xgr
        from xgrammar.contrib.hf import LogitsProcessor

        if self.compiler is None:
            tokenizer = self.engine.processor.tokenizer
            vocab_size = self.engine.model.get_output_embeddings().weight.shape[0]
            eos = self.engine.model.generation_config.eos_token_id
            tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size, stop_token_ids=eos)
            self.compiler = xgr.GrammarCompiler(tokenizer_info)
        key = digest(schema)
        if key not in self.grammars:
            self.grammars[key] = self.compiler.compile_json_schema(json.dumps(schema, ensure_ascii=False))
        return LogitsProcessor(self.grammars[key])

    def ask(self, image, prompt, path, *, seed, max_tokens, schema):
        from transformers import LogitsProcessorList
        from .qwen_upstream import GeneratedPresencePenalty, Qwen

        data = image_bytes(image)
        constrain = self.decoder == 'xgrammar' and schema in (c.PROPOSAL_SCHEMA, c.REVIEW_SCHEMA)
        atomic_write(path.with_suffix('.request.json'), dict(prompt=prompt, system_prompt=SYSTEM_PROMPT,
            seed=seed, max_tokens=max_tokens, model=self.model_path, decoder=self.decoder, decoding=DECODING,
            grammar_applied=constrain,
            schema_sha256=digest(schema), canonical_image_sha256=hashlib.sha256(data).hexdigest()))
        if self.engine is None:
            self.engine = Qwen(self.model_path)
        engine = self.engine
        messages = [dict(role='system', content=SYSTEM_PROMPT),
                    dict(role='user', content=[dict(type='image'), dict(type='text', text=prompt)])]
        text = engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with Image.open(io.BytesIO(data)) as decoded:
            encoded = engine.processor(text=[text], images=[decoded.convert('RGB')], return_tensors='pt')
        encoded = encoded.to(engine.model.device)
        encoded.pop('token_type_ids', None)
        prompt_length = encoded.input_ids.shape[1]
        processors = LogitsProcessorList([GeneratedPresencePenalty(prompt_length, PRESENCE_PENALTY)])
        if constrain:
            processors.append(self.make_grammar_processor(schema))
        engine.torch.manual_seed(seed)
        with engine.torch.inference_mode():
            tokens = engine.model.generate(**encoded, max_new_tokens=max_tokens, logits_processor=processors, **SAMPLING)
        generated = tokens[:, prompt_length:]
        raw = engine.processor.batch_decode(generated, skip_special_tokens=True)[0]
        path.write_text(raw)
        eos = engine.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
        ended = bool(generated.shape[1] and int(generated[0, -1]) in eos)
        finish = 'eos' if ended else 'length' if generated.shape[1] >= max_tokens else 'stop'
        atomic_write(path.with_suffix('.generation.json'), dict(generated_tokens=generated.shape[1], finish_reason=finish))
        if finish == 'length':
            raise InvalidAnswer('The model reached its output budget before ending the answer')
        value = parse_answer(raw)
        atomic_write(path.with_suffix('.json'), value)
        return value


class Questions:
    def __init__(self, client, calls, observed, seed, decoder):
        self.client = client
        self.calls = calls
        self.observed = observed
        self.seed = seed
        self.decoder = decoder

    def ask(self, stage, instruction, packet, image, budget, validate):
        schema = c.schema_for(stage, self.observed)
        image_hash = hashlib.sha256(image_bytes(image)).hexdigest()
        prompt = instruction + '\nOUTPUT_JSON_SCHEMA:\n' + json.dumps(schema, ensure_ascii=False)
        prompt += '\nINPUTS_JSON:\n' + json.dumps(packet, ensure_ascii=False, allow_nan=False)
        signature = digest(dict(kind=c.KIND, prompt=prompt, image=image_hash, budget=budget,
                                seed=self.seed, decoder=self.decoder, decoding=DECODING))
        path = self.calls / f'{stage}.accepted.json'
        if path.exists():
            saved = read(path)
            if saved['input_sha256'] != signature or saved['value_sha256'] != digest(saved['value']):
                raise ValueError(f'Accepted {stage} checkpoint does not match its request or value')
            return validate(saved['value']), saved['value']

        directory = self.calls / stage
        next_attempt = 1
        while (directory / f'{next_attempt:03d}').exists():
            next_attempt += 1
        error = None
        for attempt in range(2):
            folder = directory / f'{next_attempt + attempt:03d}'
            folder.mkdir(parents=True)
            request = prompt if error is None else (
                'REPAIR THIS STAGE. Address the listed contract or geometry issues first.\n'
                + error + '\nReturn one valid answer for the same scene and evidence.\n' + prompt)
            seed = (self.seed + next_attempt + attempt - 1) % (2 ** 32)
            print(json.dumps(dict(stage=stage, attempt=next_attempt + attempt, seed=seed)), flush=True)
            try:
                value = self.client.ask(image, request, Path(folder / 'response.txt'), seed=seed,
                                        max_tokens=budget, schema=schema)
                result = validate(value)
            except (ValueError, KeyError, TypeError) as exc:
                error = str(exc)
                atomic_write(folder / 'validation.json', dict(error=error))
                if attempt:
                    raise InvalidAnswer(f'{stage}: {error}') from exc
            else:
                atomic_write(path, dict(input_sha256=signature, value_sha256=digest(value),
                                       value=value, actual_seed=seed, attempt=next_attempt + attempt))
                return result, value
