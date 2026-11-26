"""Recover failed observations by separating open-vocabulary recognition from grounding."""
import json
import math

from PIL import Image, ImageDraw

from ...common import atomic_json
from ..common import read
from .assembly_observer_recovery import unique_inventory
from .fresh_observer import state_from_answer
from .scm_typed_queries import finite_choice
from .scene_program import text


RECOGNITION = (
    'List the most clearly visible object types in the attached photo, including furniture and '
    'belongings. Put the distinctive, well-grounded types first. Omit room surfaces, hidden objects, '
    'aliases and object parts. Use each concrete noun once, up to 16 types, then close the array. '
    'Return only compact JSON, e.g. {"categories":["chair","lamp"],'
    '"evidence_description":"A chair is next to a lamp."}. Give one short evidence sentence.'
)


def recognition_answer(value):
    categories = value.get('categories') if isinstance(value, dict) else None
    if not isinstance(categories, list) or not 1 <= len(categories) <= 64:
        raise ValueError('Return a nonempty list of up to 64 visible category names')
    names = list(dict.fromkeys(' '.join(text(name, 'category').lower().split()) for name in categories))
    return names, text(value.get('evidence_description'), 'evidence_description')


def box_answer(value):
    boxes = value.get('boxes') if isinstance(value, dict) else value
    if not isinstance(boxes, list):
        raise ValueError('Return a boxes array')
    rows = []
    for row in boxes:
        if isinstance(row, list) and len(row) in (4, 5):
            coords, floor = row[:4], row[4] if len(row) == 5 else None
        elif isinstance(row, dict):
            keys = set(row) & {'bbox_1000', 'bbox_100', 'bbox_1d'}
            if len(keys) != 1 or set(row) - keys - {'on_floor'}:
                raise ValueError('Each row requires one coordinate field and an optional on_floor flag')
            coords, floor = row[keys.pop()], row.get('on_floor')
        else:
            raise ValueError('Each row requires four coordinates and, when available, a floor flag')
        if (not isinstance(coords, list) or len(coords) != 4 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in coords) or
                not 0 <= coords[0] < coords[2] <= 1000 or not 0 <= coords[1] < coords[3] <= 1000):
            raise ValueError('Box must be ordered xyxy in [0,1000] as requested')
        if floor is not None and type(floor) is not bool:
            raise ValueError('The floor flag must be boolean when supplied')
        rows.append((coords, floor))
    return rows


def archived_answer(previous, key, validate):
    for path in sorted(previous.glob(f'{key}_*.json')):
        if not path.stem.removeprefix(key + '_').isdigit():
            continue
        generation = path.with_suffix('.generation.json')
        if not generation.is_file() or read(generation).get('finish_reason') != 'eos':
            continue
        if key.startswith('ground_'):
            request = path.with_suffix('.request.json')
            if not request.is_file() or 'normalized to 0..1000' not in read(request).get('prompt', ''):
                continue
        try:
            value = validate(read(path))
        except ValueError:
            continue
        if value:
            return value, path.name
    return None, None


def query(client, image, output, key, prompt, validate, seed, budgets):
    error = None
    for attempt, budget in enumerate(budgets, start=1):
        path = output / f'{key}_{attempt}.txt'
        request = prompt if error is None else prompt + '\nPrevious response failed. Follow the example exactly.'
        try:
            value = client.ask(image, request, path, seed=seed + attempt - 1, sample=attempt > 1,
                               profile='official' if attempt > 1 else 'completion',
                               max_tokens=budget, guard_repetition=True)
            return validate(value)
        except ValueError as exc:
            error = exc
            atomic_json(path.with_suffix('.validation.json'), dict(error=str(exc)))
    raise ValueError(f'{key}: {error}')


def recover(client, output, archive, seed):
    observation = output.parent.parent
    config = read(observation / 'experiment.json')
    previous = archive / 'output'
    output.mkdir()
    with Image.open(observation / 'input.png') as source:
        image = source.convert('RGB')
    recognition, recognition_source = archived_answer(previous, 'recognition', recognition_answer)
    if recognition is None:
        recognition = query(client, image, output, 'recognition', RECOGNITION,
                            recognition_answer, seed, (320, 512))
    categories, description = recognition
    atomic_json(output / 'recognition_result.json', dict(categories=categories, evidence_description=description,
                archived_response=recognition_source))
    objects, audit = [], []
    for index, category in enumerate(categories):
        key = f'ground_{index:02d}'
        prompt = (
            f'Locate only clearly visible instances of the category {json.dumps(category)} '
            'in this original whole image. Use one tight visible box per distinguishable physical '
            'instance. Do not repeat or tile boxes over a group, texture, or parts of one object. '
            'Use integer xyxy coordinates normalized to 0..1000, x right, y down, with strictly '
            'positive width and height. Set on_floor true only for direct floor support. '
            'Return compact JSON with one key "boxes", e.g. {"boxes":[[120,200,480,750,true]]}. '
            'The first four entries are xyxy, followed by on_floor. Return {"boxes":[]} '
            'if this category cannot be confirmed. '
            'Stop as soon as the visible instances are exhausted. Omit prose and category labels.'
        )
        rows, archived = (archived_answer(previous, key, box_answer) if recognition_source else (None, None))
        start = len(objects)
        try:
            if rows is None:
                rows = query(client, image, output, key, prompt, box_answer, seed + 2 * (index + 1), (384, 512))
            by_box = {}
            for coords, floor in rows:
                by_box.setdefault(tuple(coords), set())
                if floor is not None:
                    by_box[tuple(coords)].add(floor)
            for j, (coords, flags) in enumerate(by_box.items()):
                if len(flags) == 1:
                    floor = next(iter(flags))
                else:
                    floor = finite_choice(client, image,
                        f'In this photo, does the {category} in the xyxy box {list(coords)} '
                        'normalized to 0..1000 rest directly on the floor?',
                        [False, True], output / f'{key}_floor_{j:02d}.txt')
                objects.append(dict(bbox_1000=list(coords), on_floor=floor, name=category, category=category))
            audit.append(dict(category=category, boxes=len(by_box), exact_duplicates=len(rows)-len(by_box),
                              archived_response=archived))
        except ValueError as error:
            audit.append(dict(category=category, boxes=len(objects)-start, unresolved=str(error), archived_response=archived))
    atomic_json(output / 'grounding_audit.json', audit)
    if not objects:
        raise ValueError('No visible instances confirmed by grounding')
    inventory, _ = unique_inventory(dict(objects=objects, evidence_description=description))
    state, labels = state_from_answer(inventory, config, 'qwen')
    instances = [dict(id=obj['track_id'], variant=row['name'], on_floor=row['on_floor'])
                 for obj, row in zip(state['objects'], inventory['objects'], strict=True)]
    atomic_json(output / 'G_2d.json', state)
    atomic_json(output / 'labels.json', labels)
    atomic_json(output / 'grounding.json', dict(instances=instances, evidence_description=description))
    draw = ImageDraw.Draw(image)
    for obj in state['objects']:
        x0, y0, x1, y1 = obj['bbox2d_visible_xyxy_norm']['value']
        draw.rectangle((x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height),
                       outline='#287db5', width=2)
        draw.text((x0 * image.width, y0 * image.height), obj['track_id'] + ' ' + obj['raw_category'], fill='#287db5')
    image.save(output / 'boxes2d.png')
    result = dict(status='completed', backend='qwen', recovery='category_then_grounding',
                  objects=len(instances), categories=len(categories), original_attempt=str(archive),
                  unresolved_categories=[row['category'] for row in audit if 'unresolved' in row],
                  scene_gt_used=False)
    atomic_json(output / 'summary.json', result)
    return result
