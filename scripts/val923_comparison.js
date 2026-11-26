const comparisonRows = [
  ['reference', 'GT', '同视角真实全景'],
  ['predicted', '新方法', 'Adapter 4400 + 因果预测状态'],
  ['baseline', '仅全景微调', '消融对照'],
  ['gimbal360', 'Gimbal360', ''],
  ['dit360', 'DiT360', ''],
  ['spnd', 'SpND', ''],
  ['mvd', 'MVDiffusion', 'original8'],
  ['panodiffusion_fullerp', 'PanoDiffusion', '完整 ERP + 潜空间掩码']
];

function comparisonSamples() {
  const limit = Number(get('method-columns').value);
  const start = visible.indexOf(active);
  const nearby = [...visible.slice(start+1), ...visible.slice(0, start)];
  return [...new Set([active, ...nearby.filter(row => favorites.has(row.id)), ...nearby])].slice(0, limit);
}

function renderMethodTable() {
  const samples = comparisonSamples();
  const table = get('method-table');
  table.dataset.columns = samples.length;
  const head = document.createElement('thead');
  const header = head.insertRow();
  const methodHeading = document.createElement('th');
  methodHeading.scope = 'col';
  methodHeading.textContent = '方法';
  header.append(methodHeading);
  for (const sample of samples) {
    const cell = document.createElement('th');
    cell.scope = 'col';
    cell.title = sample.id;
    const title = document.createElement('button');
    title.type = 'button';
    title.textContent = `样本 ${String(sample.number).padStart(3,'0')} · ${sample.building}`;
    title.setAttribute('aria-current', String(sample === active));
    title.addEventListener('click', () => select(sample));
    cell.append(title);
    header.append(cell);
  }
  const body = document.createElement('tbody');
  for (const [key, name, note] of comparisonRows) {
    const row = body.insertRow();
    row.dataset.method = key;
    const label = document.createElement('th');
    label.scope = 'row';
    label.textContent = name;
    if (note) {
      const detail = document.createElement('small');
      detail.textContent = note;
      label.append(detail);
    }
    row.append(label);
    for (const sample of samples) {
      const link = document.createElement('a');
      link.href = sample.images[key];
      link.target = '_blank';
      link.rel = 'noopener';
      link.append(previewImage(sample.images[key], `样本 ${sample.number} · ${name}`));
      row.insertCell().append(link);
    }
  }
  table.replaceChildren(head, body);
}

get('method-columns').addEventListener('change', renderMethodTable);
for (const example of MEETING_EXAMPLES) {
  const item = document.createElement('button');
  item.type = 'button';
  item.textContent = example.title;
  item.addEventListener('click', () => {
    get('search').value = '';
    get('building').value = '';
    get('favorites-only').checked = false;
    visible = CASES;
    select(byId.get(example.id));
  });
  get('meeting-examples').append(item);
}
