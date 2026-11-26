"""Extend the verified val923 state gallery with the five evaluated baselines."""
import argparse
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from urllib.parse import quote, unquote

from research.world_evaluation import adapter4400_val923 as benchmark


ROOT = benchmark.ROOT
OUTPUTS = ROOT / 'qwen_edit_pano/outputs'
STATE_GALLERY = OUTPUTS / 'meeting_val923_gallery_20261122'
STATE_REPORT = OUTPUTS / 'functional_pano_v6_17_observed_val923_20261120_001_report'
EXAMPLES = OUTPUTS / 'meeting_val923_state_20261122/sources.json'
OUTPUT = OUTPUTS / 'meeting_val923_comparison_20261122'
ASSETS = Path(__file__).resolve().parent


def embedded_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')


def relative(path, output):
    return quote(os.path.relpath(path, output), safe='/')


def resolve(path):
    return (STATE_GALLERY / unquote(path)).resolve(strict=True)


def report_assets(sid, state, boxes, output, source_bindings):
    snapshot = STATE_REPORT / 'states' / sid / 'world_01/G_full.json'
    digest = benchmark.data.sha(state)
    if digest != source_bindings.get(str(state)) or benchmark.data.sha(snapshot) != digest:
        raise ValueError(f'Report state and panorama generation source differ: {sid}')
    panel = STATE_REPORT / 'gallery' / sid
    files = {'erp': 'erp_state_map.png', 'plan': 'layout_xz.png', 'report': 'index.html',
             'labels': 'labels.json', 'scene3d': 'scene_3d.html'}
    links = {key: relative((panel / name).resolve(strict=True), output) for key, name in files.items()}
    labels = benchmark.data.read(panel / files['labels'])
    label_ids = {label['id'] for label in labels}
    state_ids = {obj['track_id'] for obj in benchmark.data.read(snapshot)['objects']}
    if len(labels) != len(label_ids) or label_ids != state_ids or not {box['id'] for box in boxes} <= label_ids:
        raise ValueError(f'Report labels do not match the complete state: {sid}')
    return links, len(labels)


def load_cases(output, plan):
    prefix = 'const CASES = '
    source = (STATE_GALLERY / 'cases.js').read_text().strip()
    if not source.startswith(prefix) or not source.endswith(';'):
        raise ValueError('Unexpected state gallery format')
    cases = json.loads(source[len(prefix):-1])
    if [case['id'] for case in cases] != plan['ids']:
        raise ValueError('State gallery and evaluation IDs differ')
    expected_images = {'local': None, 'predicted': 'predicted_state',
                       'baseline': 'finetuned', 'reference': 'reference'}
    source_bindings = benchmark.data.read(STATE_REPORT / 'report_binding.json')['source_bindings']
    for case in cases:
        sid = case['id']
        paths = {}
        for key, arm in expected_images.items():
            expected = plan['images'][arm][sid] if arm else plan['sources']['predicted_state'][sid]['local']
            source_path = resolve(case['images'][key])
            # The verified gallery uses the pixel-identical observer copy of Local.
            if arm and source_path != Path(expected).resolve():
                raise ValueError(f'Image mismatch: {sid}/{key}')
            paths[key] = relative(source_path, output)
        for arm in benchmark.OTHERS:
            path = Path(plan['images'][arm][sid])
            if not path.is_file():
                raise FileNotFoundError(path)
            paths[arm] = relative(path, output)
        case['images'] = paths
        state = resolve(case['state'])
        generation = resolve(case['generation'])
        meta = benchmark.data.read(generation)
        source_record = meta['predicted_source']
        stat = state.stat()
        if (Path(source_record['path']).resolve() != state or
                (stat.st_size, stat.st_mtime_ns) != (source_record['size'], source_record['mtime_ns'])):
            raise ValueError(f'State source changed: {sid}')
        if generation != Path(plan['images']['predicted_state'][sid]).with_suffix('.json').resolve():
            raise ValueError(f'Generation metadata mismatch: {sid}')
        boxes = meta['objects']
        expected_boxes = [[obj['name'], *obj['center_local_m'], *obj['size_aabb_local_m']] for obj in boxes]
        if [[box[0], *box[2:]] for box in case['boxes']] != expected_boxes:
            raise ValueError(f'Gallery geometry differs from generation metadata: {sid}')
        links, label_count = report_assets(sid, state, boxes, output, source_bindings)
        case['images'].update(erp=links['erp'], plan=links['plan'])
        case['state_report'] = links['report']
        case['state_labels'] = links['labels']
        case['state_3d'] = links['scene3d']
        case['state_label_count'] = label_count
        case['conditioned_count'] = len(boxes)
        del case['boxes']
        case['state'] = relative(state, output)
        case['generation'] = relative(generation, output)
        for key in ['thumbnail', 'generated_thumbnail']:
            case[key] = relative(resolve(case[key]), output)
    return cases


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected a single gallery anchor: {old!r}')
    return text.replace(old, new, 1)


def replace_section(text, first, last, replacement):
    start = text.index(first)
    end = text.index(last, start)
    return text[:start] + replacement + text[end:]


def build(output):
    parent, plan = benchmark.load(SimpleNamespace(output=None))
    status = benchmark.data.read(parent / 'parallel2/EVALUATION_COMPLETE.json')
    if not status['complete'] or status['methods'] != benchmark.METHODS:
        raise ValueError('Expected completed seven-method benchmark')
    cases = load_cases(output, plan)
    examples = [{'id': row['id'], 'title': row['title']}
                for row in benchmark.data.read(EXAMPLES)['examples']]
    if any(row['id'] not in set(plan['ids']) for row in examples):
        raise ValueError('Unknown meeting example ID')
    html = (STATE_GALLERY / 'index.html').read_text()
    html = replace_once(html, '<script src="gallery.js" defer></script>',
                        '<link rel="stylesheet" href="comparison.css">\n  <script src="gallery.js" defer></script>')
    html = replace_once(html, '<h1>全景生成对比</h1>', '<h1>因果状态驱动的全景生成</h1>')
    html = replace_once(html, '<div class="case-header">',
                        '<nav id="meeting-examples" class="meeting-examples" aria-label="组会样例"></nav>\n      <div class="case-header">')
    html = replace_once(html, '<figcaption>预测状态驱动 · 全景生成</figcaption>',
                        '<figcaption>新方法 · 全景生成 <small>Adapter 4400</small></figcaption>')
    for key, caption, alt in [('erp', '因果状态 · 360° 投影', '完整世界状态的 ERP 框投影'),
                              ('plan', '因果状态 · XZ 俯视图', '完整世界状态的 XZ 框俯视图')]:
        line = next(line for line in html.splitlines() if f'<canvas id="{key}"' in line)
        css_class = 'panel square' if key == 'plan' else 'panel'
        html = replace_once(html, line, f'        <figure class="{css_class}"><figcaption>{caption}'
                            f' <small>点击查看原图</small></figcaption>'
                            f'<a data-image="{key}"><img alt="{alt}"></a></figure>')
    html = replace_once(html, '<label class="check"><input id="labels" type="checkbox" checked> 标注主要补全类别</label>',
                        '<span><span class="swatch unmapped"></span>未映射新增框</span>')
    html = replace_once(html, '<span id="case-note"></span>', '''<span id="case-note"></span>
        <a id="state-report" target="_blank" rel="noopener">该样本的完整状态报告</a>
        <a id="state-3d" target="_blank" rel="noopener">交互 3D</a>
        <a id="state-labels" target="_blank" rel="noopener">全部标签</a>''')
    html = replace_section(html, '<dialog id="zoom">', '</body>', '')
    start = html.index('      <details id="other-methods">')
    end = html.index('</details>', start) + len('</details>')
    html = html[:start] + '''      <section class="methods" aria-labelledby="method-title">
        <div class="methods-heading">
          <h2 id="method-title">同场景方法对比</h2>
          <label>样本列数 <select id="method-columns">
            <option value="1">1 列</option><option value="2" selected>2 列</option><option value="3">3 列</option>
          </select></label>
        </div>
        <div class="method-scroll"><table id="method-table"></table></div>
        <p class="small">PanoDiffusion 使用完整 ERP 编码后施加潜空间掩码。MVDiffusion 保留 original8 结果的极区。</p>
      </section>''' + html[end:]
    script = (STATE_GALLERY / 'gallery.js').read_text()
    script = replace_section(script, 'const corners = ', 'function updatePhoto(key)', '')
    script = replace_section(script, '  const notes = [];', "  get('favorite').textContent", '''  const notes = [`报告标注 ${active.state_label_count} 个框，生成使用 ${active.conditioned_count} 个框`];
  if (active.gap) notes.push('带布局缺口标记');
  get('case-note').textContent = notes.join(' · ');
  get('state-file').href = active.state;
  get('generation-file').href = active.generation;
  get('state-report').href = active.state_report;
  get('state-3d').href = active.state_3d;
  get('state-labels').href = active.state_labels;
  for (const key of ['local', 'erp', 'plan', 'predicted', 'baseline', 'reference']) updatePhoto(key);
  renderMethodTable();
''')
    script = replace_section(script, "get('other-methods').addEventListener(", "get('previous').addEventListener(", '')
    script = replace_section(script, "for (const button of document.querySelectorAll('[data-zoom]'))",
                             'page = Math.floor(visible.indexOf(active)/pageSize);\nrender();', '')
    script = replace_once(script, "  byId.get('2azQ1b91cZZ_499d247ee57b40c793ed54b50c8fb408') || CASES[0];",
                          '  byId.get(MEETING_EXAMPLES[0]?.id) || CASES[0];')
    script = replace_once(script, 'page = Math.floor(visible.indexOf(active)/pageSize);\nrender();',
                          (ASSETS / 'val923_comparison.js').read_text() + '\npage = Math.floor(visible.indexOf(active)/pageSize);\nrender();')
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ASSETS / 'val923_comparison.css', output / 'comparison.css')
    (output / 'cases.js').write_text('const CASES = ' + embedded_json(cases) +
                                    ';\nconst MEETING_EXAMPLES = ' + embedded_json(examples) + ';\n', encoding='utf-8')
    (output / 'gallery.js').write_text(script, encoding='utf-8')
    (output / 'index.html').write_text(html, encoding='utf-8')
    print(f'{len(cases)} samples, seven methods, {len(examples)} meeting examples: {output / "index.html"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    build(parser.parse_args().output.resolve())
