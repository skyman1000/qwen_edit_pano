"""Build 16:9 qualitative slides from the recorded val923 inference and rendering inputs."""
import argparse
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import median

from PIL import Image, ImageChops, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'qwen_edit_pano/outputs'
STATES = OUT / 'functional_pano_v6_17_observed_val923_20261120_001'
GENERATION = OUT / 'native_gt_region_step004400_val923_v1/predicted/shards3'
BENCHMARK = OUT / 'native_pano_gt_A10000_val923_v1'
FONT = Path('/usr/share/fonts/opentype/noto')
INK, MUTED, SOFT = '#142842', '#4d6075', '#dae3ed'
OBS, PRED, ACCENT = '#0869a7', '#b85a0a', '#106854'
CORNERS = tuple(product((-1, 1), repeat=3))
EDGES = tuple((i, j) for i, j in combinations(range(8), 2)
              if sum(a != b for a, b in zip(CORNERS[i], CORNERS[j])) == 1)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        return {row['id']: row for row in map(json.loads, stream)}


def font(size, bold=False):
    weight = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(str(FONT / f'NotoSansCJK-{weight}.ttc'), size, index=2)


def same_pixels(first, second):
    with Image.open(first) as a, Image.open(second) as b:
        return a.size == b.size and ImageChops.difference(a.convert('RGB'), b.convert('RGB')).getbbox() is None


def choose(results, available):
    results = [row for row in results if row['scene'] in available]
    repaired = {row['scene'] for i in range(2) for row in read(STATES / f'results.shard{i}.json')['records']
                if not row.get('world_exported')}
    houses = set()
    selection = []
    requirements = [
        ('有局部观测', lambda r: r['observed'] > 0 and len(r['actual_offscreen_centers_by_region']) == 3, .50),
        ('多方向补全', lambda r: r['observed'] > 0 and len(r['actual_offscreen_centers_by_region']) == 3, .87),
        ('局部检测为空', lambda r: r['observed'] == 0 and r['cue_quality'] == 'informative'
         and len(r['actual_offscreen_centers_by_region']) == 3, .50),
    ]
    for title, test, quantile in requirements:
        pool = [r for r in results if r['status'] == 'complete_needs_review' and r['scene'] not in repaired
                and r['scene'].split('_')[0] not in houses and test(r)]
        pool.sort(key=lambda r: (r['new'], r['scene']))
        target = pool[round(quantile * (len(pool)-1))]['new']
        obs = median(r['observed'] for r in pool)
        row = min(pool, key=lambda r: (abs(r['new']-target), abs(r['observed']-obs), r['scene']))
        houses.add(row['scene'].split('_')[0])
        selection.append((title, row))
    pool = [r for r in results if r['scene'] in repaired and r['scene'].split('_')[0] not in houses]
    if not pool:
        pool = [r for r in results if r['scene'] in repaired]
    obs = median(r['observed'] for r in pool)
    selection.append(('补跑恢复的样例', min(pool, key=lambda r: (abs(r['observed']-obs), r['scene']))))
    return selection


def checked_case(record, generated, reference, baseline, cases, baseline_run):
    sid = record['scene']
    stage = STATES / 'suite/scenes' / sid
    state_path = stage / 'completion/world_01/G_full.json'
    state = read(state_path)
    image = Path(generated['image'])
    meta = read(image.with_suffix('.json'))
    config, case = cases[sid]
    stat = state_path.stat()
    snapshot = dict(path=str(state_path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if (state['id'] != sid or state['scene_gt_used'] is not False or
            sha256(state_path.read_bytes()).hexdigest() != record['output_files']['G_full.json'] or
            case['predicted_source'] != snapshot or meta['predicted_source'] != snapshot):
        raise ValueError(f'Predicted state binding differs for {sid}')
    if (meta['id'] != sid or config['source_arm'] != 'predicted' or config['checkpoint_step'] != 4400 or
            meta['checkpoint'] != config['checkpoint'] or meta['arm'] != 'predicted_state' or
            meta['objects'] != case['objects']['predicted_state']):
        raise ValueError(f'Image metadata does not match the generation protocol for {sid}')
    if (meta['pano_scale'] != baseline_run['lora_scale'] or config['base_checkpoint'] != baseline_run['checkpoint'] or
            meta['steps'] != baseline_run['steps'] or meta['text_cfg'] != baseline_run['cfg'] or
            meta['prompt'] != baseline_run['prompt'] or
            meta['seed'] != read(Path(baseline['image']).with_name('sample.json'))['seed']):
        raise ValueError(f'Baseline is not matched for {sid}')
    local = stage / 'observation/input.png'
    if not all(same_pixels(local, view) for view in {generated['local'], case['local'], baseline['local']}):
        raise ValueError(f'Local images differ for {sid}')
    if not (reference == generated['reference'] == case['GT'] == baseline['gt']):
        raise ValueError(f'GT image differs for {sid}')
    objects_by_id = {obj['track_id']: obj for obj in state['objects']}
    objects = []
    for obj in meta['objects']:
        original = objects_by_id[obj['id']]
        for field in ('center_local_m', 'size_aabb_local_m'):
            if obj[field] != original[field]['value']:
                raise ValueError(f'Coordinates of {sid}/{obj["id"]} differ')
        objects.append(dict(obj, observed=original['local_evidence'] == 'visible'))
    source_ids = [obj['id'] for obj in objects] + [obj['id'] for obj in case['excluded_objects']]
    if len(source_ids) != len(set(source_ids)) or set(source_ids) != set(objects_by_id):
        raise ValueError(f'Conditioning inventory differs for {sid}')
    return dict(local=str(local), state=str(state_path), predicted=str(image), predicted_metadata=str(image.with_suffix('.json')),
                baseline=baseline['image'], reference=reference, objects=objects, excluded=case['excluded_objects'])


def fit(canvas, image, frame):
    x, y, w, h = frame
    image.thumbnail((w, h), getattr(Image, 'Resampling', Image).LANCZOS)
    canvas.paste(image, (x+(w-image.width)//2, y+(h-image.height)//2))


def vertices(obj):
    return [tuple(c+s*k/2 for c, s, k in zip(obj['center_local_m'], obj['size_aabb_local_m'], corner))
            for corner in CORNERS]


def color(obj):
    return OBS if obj['observed'] else PRED


def draw_state_erp(objects):
    w, h = 1720, 860
    canvas = Image.new('RGB', (w, h), '#f3f6fa')
    draw = ImageDraw.Draw(canvas)
    front = [(w*(.5+yaw/(2*math.pi)), h*math.atan(math.cos(yaw))/math.pi)
             for yaw in (math.pi*(j/200-.25) for j in range(101))]
    draw.polygon([(x,h/2-y) for x,y in front]+[(x,h/2+y) for x,y in reversed(front)], fill='#e0edf9')
    for k in range(9):
        x = min(w-1, k*w/8)
        draw.line((x, 0, x, h), fill=SOFT, width=2)
    for y in (h/4, h/2, 3*h/4):
        draw.line((0, y, w, y), fill=SOFT, width=2)

    def uv(p):
        x, y, z = p
        return (w * (.5 + math.atan2(x, z)/(2*math.pi)),
                h * (.5 - math.atan2(y, math.hypot(x, z))/math.pi))

    for obj in objects:
        points = vertices(obj)
        for i, j in EDGES:
            line = [uv(tuple(x + t*(y-x)/32 for x, y in zip(points[i], points[j]))) for t in range(33)]
            for a, b in zip(line, line[1:]):
                if abs(a[0]-b[0]) < w/2:
                    draw.line((a, b), fill=color(obj), width=4)
    named, occupied = set(), []
    hidden = sorted((row for row in objects if not row['observed']),
                    key=lambda row: math.prod(row['size_aabb_local_m']), reverse=True)
    f = font(37, True)
    for obj in hidden:
        name = obj['name'].replace('_', ' ')
        if name in named:
            continue
        x, y = uv(obj['center_local_m'])
        width = draw.textlength(name, font=f) + 20
        label_x = max(14, min(w-width-14,x-width/2))
        for dy in (-95, 64, -156, 125):
            label_y = max(20,min(h-120,y+dy))
            box = (label_x,label_y,label_x+width,label_y+55)
            if any(box[0] < q[2]+9 and box[2] > q[0]-9 and box[1] < q[3]+9 and box[3] > q[1]-9 for q in occupied):
                continue
            draw.line((x,y,label_x+width/2,label_y+55 if dy < 0 else label_y), fill=PRED, width=2)
            draw.rounded_rectangle(box, radius=6, fill='white', outline='#dfc6ad', width=2)
            draw.text((label_x+10,label_y+4),name,font=f,fill=PRED)
            occupied.append(box)
            named.add(name)
            break
        if len(named) == 3:
            break
    for pos, direction in ((.04,'后'),(.25,'左'),(.5,'前'),(.75,'右'),(.96,'后')):
        draw.text((w*pos, h-19), direction, fill=MUTED, font=font(39, True), anchor='ms')
    return canvas


def draw_state_plan(objects):
    n, margin = 880, 77
    canvas = Image.new('RGB', (n, n), '#f3f6fa')
    draw = ImageDraw.Draw(canvas)
    coords = [(x, z) for obj in objects for x, _, z in vertices(obj)]
    radius = max(3, math.ceil(max(abs(value) for point in coords for value in point)))
    scale = (n/2-margin)/radius

    def xy(x, z):
        return n/2+x*scale, n/2-z*scale

    draw.polygon([xy(0,0), xy(-radius,radius), xy(radius,radius)], fill='#e0edf9')
    for j in range(-radius, radius+1, 1 if radius <= 7 else 2):
        draw.line((xy(j,-radius),xy(j,radius)), fill=SOFT, width=2)
        draw.line((xy(-radius,j),xy(radius,j)), fill=SOFT, width=2)
    for obj in objects:
        x, _, z = obj['center_local_m']
        dx, _, dz = [v/2 for v in obj['size_aabb_local_m']]
        draw.rectangle([xy(x-dx,z+dz),xy(x+dx,z-dz)], outline=color(obj), width=5)
    x, y = xy(0,0)
    draw.ellipse((x-8,y-8,x+8,y+8),fill=INK)
    draw.text((x+15,y+13), '相机',font=font(31,True),fill=INK)
    for pos, label in (((n/2,29),'前'),((n/2,n-28),'后'),((35,n/2),'左'),((n-35,n/2),'右')):
        draw.text(pos,label,font=font(33,True),fill=MUTED,anchor='mm')
    x1, y1 = n-77-scale, n-47
    draw.line((x1,y1,x1+scale,y1), fill=MUTED, width=4)
    draw.text((x1+scale/2,y1+6),'1 m',font=font(26),fill=MUTED,anchor='mt')
    return canvas


def draw_slide(title, row, case):
    canvas = Image.new('RGB', (2560, 1440), '#f2f5f9')
    draw = ImageDraw.Draw(canvas)
    draw.text((78,57),'CauPano  /  MATTERPORT3D  VALIDATION',font=font(27,True),fill=ACCENT)
    draw.text((78,100),title,font=font(69,True),fill=INK)
    observed = sum(obj['observed'] for obj in case['objects'])
    predicted = len(case['objects'])-observed
    draw.text((2480,100),f'生成条件  ·  观测 {observed}  /  补全 {predicted}',font=font(32,True),fill=INK,anchor='ra')
    draw.text((2480,153),row['scene'],font=font(24),fill=MUTED,anchor='ra')
    directions = row['actual_offscreen_centers_by_region']
    detail = f"状态中视野外物体  ·  左 {directions.get('left',0)}  /  后 {directions.get('rear',0)}  /  右 {directions.get('right',0)}"
    draw.text((80,199),detail,font=font(28),fill=MUTED)

    def open_image(key, erp=False):
        with Image.open(case[key]) as im:
            if erp and im.size != (2048,1024):
                raise ValueError(f'Unexpected ERP size for {key}: {im.size}')
            return im.convert('RGB')

    positions = [
        ('Local 局部输入',open_image('local'),78,255,515),
        ('因果状态 · 360° 投影',draw_state_erp(case['objects']),618,255,922),
        ('预测状态驱动 · 全景生成',open_image('predicted',True),1560,255,922),
        ('因果状态 · 俯视图',draw_state_plan(case['objects']),78,791,515),
        ('基线 · Qwen 全景微调',open_image('baseline',True),618,791,922),
        ('GT · 同视角全景',open_image('reference',True),1560,791,922),
    ]
    for j,(label, image, x, y, w) in enumerate(positions):
        border = '#84bba9' if j==2 else '#d5e0eb'
        bg = '#eff8f4' if j==2 else '#ffffff'
        draw.rounded_rectangle((x,y,x+w,y+510),radius=17,fill=bg,outline=border,width=3)
        draw.text((x+22,y+12),label,font=font(34,True),fill=ACCENT if j==2 else INK)
        fit(canvas,image,(x+23,y+65,w-46,436))
    footer = 1340
    draw.line((80,footer-16,2480,footer-16),fill=SOFT,width=2)
    draw.ellipse((81,footer+7,100,footer+26),fill=OBS)
    draw.text((113,footer),'蓝：观测',font=font(23),fill=INK)
    draw.ellipse((250,footer+7,269,footer+26),fill=PRED)
    draw.text((281,footer),'橙：推断',font=font(23),fill=INK)
    draw.text((438,footer),'状态图仅绘制生成器实际收到的框。基线使用相同 Local，未输入状态。',font=font(23),fill=MUTED)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT/'meeting_val923_state_20261122')
    args = parser.parse_args()
    result = read(STATES/'results.json')
    generated = rows(GENERATION/'manifest_sharded.jsonl')
    reference = rows(BENCHMARK/'manifests/reference.jsonl')
    benchmark = read(BENCHMARK/'plan.json')
    baselines = read(BENCHMARK/'GENERATION_COMPLETE.json')['sources']['finetuned']
    baseline_run = read(Path(benchmark['baseline_run'])/'plan.json')
    cases = {}
    for shard in range(3):
        config = read(GENERATION/f'shard{shard}/PROTOCOL.json')
        cases.update((case['id'],(config,case)) for case in config['cases'])
    available = set(generated) & set(reference) & set(baselines) & set(cases)
    if available != set(benchmark['ids']) or result['exported'] != len(available):
        raise ValueError('Expected the exact 923-image common set')
    selected = [(title, record, checked_case(record, generated[record['scene']], reference[record['scene']]['image'],
                 baselines[record['scene']], cases, baseline_run))
                for title, record in choose(result['records'], available)]
    args.output.mkdir(parents=True, exist_ok=False)
    sources, slides = [], []
    for i,(title,record,case) in enumerate(selected,1):
        sid = record['scene']
        slide = draw_slide(title,record,case)
        path = args.output/f'case_{i:02d}.png'
        slide.save(path)
        slides.append(slide)
        sources.append(dict(id=sid,title=title,slide=path.name,observed=record['observed'],new=record['new'],**case))
        print(title,sid,flush=True)
    slides[0].save(args.output/'CauPano_val923_组会对比.pdf',save_all=True,append_images=slides[1:],resolution=192)
    (args.output/'sources.json').write_text(json.dumps(dict(paired_cases=len(available), examples=sources,
        selection='State counts and observation availability only; no generated image score used.'),
        ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
