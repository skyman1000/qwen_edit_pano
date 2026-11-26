'use strict';

const get = id => document.getElementById(id);
const pageSize = 24;
const favoriteKey = 'caupano.val923.20261122.selected';
const byId = new Map(CASES.map(row => [row.id, row]));
let favorites;
try {
  favorites = new Set(JSON.parse(localStorage.getItem(favoriteKey) || '[]').filter(id => byId.has(id)));
} catch {
  favorites = new Set();
}

const buildings = [...new Set(CASES.map(row => row.building))].sort();
for (const building of buildings) {
  const count = CASES.filter(row => row.building === building).length;
  get('building').add(new Option(`${building} · ${count}`, building));
}

let view = 'comparison';
let page = 0;
let visible = CASES;
let active = byId.get(location.hash.slice(1)) ||
  byId.get('2azQ1b91cZZ_499d247ee57b40c793ed54b50c8fb408') || CASES[0];
const imageLinks = new Map([...document.querySelectorAll('[data-image]')].map(link => [link.dataset.image, link]));
const corners = [-1, 1].flatMap(x => [-1, 1].flatMap(y => [-1, 1].map(z => [x, y, z])));
const edges = corners.flatMap((a, i) => corners.flatMap((b, j) =>
  i < j && a.filter((sign, k) => sign !== b[k]).length === 1 ? [[i, j]] : []));
const ink = '#17263b', grid = '#d5e1ed', field = '#eef3f8', fieldOfView = '#dceafa';
const observedColor = '#076ca7', inferredColor = '#ad560d';

function stroke(ctx, points, color, width = 1) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function surface(canvas) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = field;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  return ctx;
}

function caption(ctx, text, x, y, fontSize) {
  ctx.font = `600 ${fontSize}px system-ui`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = ink;
  ctx.fillText(text, x, y);
}

function azimuthProjection([x, y, z], w, h) {
  return [w * (.5 + Math.atan2(x, z) / (2 * Math.PI)),
    h * (.5 - Math.atan2(y, Math.hypot(x, z)) / Math.PI)];
}

function renderLabels(ctx, boxes, w, h) {
  const area = b => b[5] * b[6] * b[7];
  const proposals = boxes.filter(b => !b[1]).sort((a, b) => area(b) - area(a));
  const names = new Set(), occupied = [];
  ctx.font = '600 32px system-ui';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  for (const b of proposals) {
    const name = b[0].replaceAll('_', ' ');
    if (names.has(name)) continue;
    const [x, y] = azimuthProjection(b.slice(2, 5), w, h);
    const width = ctx.measureText(name).width + 18;
    const l = Math.max(10, Math.min(w-width-10, x-width/2));
    for (const offset of [-77, 47, -129, 97]) {
      const t = Math.max(16, Math.min(h-98, y+offset));
      if (occupied.some(([a, s, aw]) => l < a+aw+6 && l+width > a-6 && t < s+47 && t+43 > s-4)) continue;
      stroke(ctx, [[x, y], [l+width/2, t+(offset < 0 ? 43 : 0)]], inferredColor, 2);
      ctx.fillStyle = 'white';
      ctx.fillRect(l, t, width, 43);
      ctx.fillStyle = inferredColor;
      ctx.fillText(name, l+9, t+22);
      names.add(name);
      occupied.push([l, t, width]);
      break;
    }
    if (names.size >= 4) break;
  }
}

function renderErp(canvas, boxes) {
  const ctx = surface(canvas), w = canvas.width, h = canvas.height;
  const fov = [];
  for (let i = 0; i <= 64; i++) {
    const yaw = (i/128 - .25) * Math.PI;
    fov.push([w * (.5 + yaw/(2*Math.PI)), h * Math.atan(Math.cos(yaw))/Math.PI]);
  }
  ctx.beginPath();
  fov.forEach(([x, offset], i) => i ? ctx.lineTo(x, h/2-offset) : ctx.moveTo(x, h/2-offset));
  [...fov].reverse().forEach(([x, offset]) => ctx.lineTo(x, h/2+offset));
  ctx.closePath();
  ctx.fillStyle = fieldOfView;
  ctx.fill();
  for (let i = 0; i <= 8; i++) stroke(ctx, [[w*i/8, 0], [w*i/8, h]], grid, 1.5);
  for (let i = 1; i <= 3; i++) stroke(ctx, [[0, h*i/4], [w, h*i/4]], grid, 1.5);
  for (const box of boxes) {
    const vertices = corners.map(sign => sign.map((s, k) => box[2+k] + s*box[5+k]/2));
    const color = box[1] ? observedColor : inferredColor;
    for (const [i, j] of edges) {
      const a = vertices[i], b = vertices[j];
      let prev = azimuthProjection(a, w, h);
      for (let part = 1; part <= 32; part++) {
        const p = azimuthProjection(a.map((n, k) => n + (b[k]-n)*part/32), w, h);
        if (Math.abs(p[0]-prev[0]) < w/2) stroke(ctx, [prev, p], color, 3);
        prev = p;
      }
    }
  }
  for (const [v, label] of [[.035,'后'], [.25,'左'], [.5,'前'], [.75,'右'], [.965,'后']]) {
    caption(ctx, label, v*w, h-23, 30);
  }
  if (get('labels').checked) renderLabels(ctx, boxes, w, h);
}

function renderPlan(canvas, boxes) {
  const ctx = surface(canvas), n = canvas.width;
  const radius = Math.max(3, Math.ceil(Math.max(...boxes.map(b =>
    Math.max(Math.abs(b[2]) + b[5]/2, Math.abs(b[4]) + b[7]/2)))));
  const scale = (n/2 - 59)/radius;
  const xy = (x, z) => [n/2+x*scale, n/2-z*scale];
  ctx.beginPath();
  ctx.moveTo(...xy(0, 0));
  ctx.lineTo(...xy(-radius, radius));
  ctx.lineTo(...xy(radius, radius));
  ctx.closePath();
  ctx.fillStyle = fieldOfView;
  ctx.fill();
  for (let i = -radius; i <= radius; i += radius > 9 ? 2 : 1) {
    stroke(ctx, [xy(i, -radius), xy(i, radius)], grid, 1.5);
    stroke(ctx, [xy(-radius, i), xy(radius, i)], grid, 1.5);
  }
  for (const b of boxes) {
    const [x, y] = xy(b[2]-b[5]/2, b[4]+b[7]/2);
    ctx.lineWidth = 4;
    ctx.strokeStyle = b[1] ? observedColor : inferredColor;
    ctx.strokeRect(x, y, b[5]*scale, b[7]*scale);
  }
  ctx.beginPath();
  ctx.arc(n/2, n/2, 5, 0, 2*Math.PI);
  ctx.fillStyle = ink;
  ctx.fill();
  caption(ctx, '相机', n/2+39, n/2+22, 24);
  caption(ctx, '前', n/2, 26, 28);
  caption(ctx, '后', n/2, n-24, 28);
  caption(ctx, '左', 25, n/2, 28);
  caption(ctx, '右', n-25, n/2, 28);
  stroke(ctx, [[n-60-scale, n-43], [n-60, n-43]], ink, 3);
  caption(ctx, '1 m', n-60-scale/2, n-26, 21);
}

function updatePhoto(key) {
  const link = imageLinks.get(key), image = link.querySelector('img');
  link.href = active.images[key];
  link.target = '_blank';
  link.rel = 'noopener';
  if (image.getAttribute('src') !== active.images[key]) image.src = active.images[key];
}

function updateDetails() {
  if (!active) return;
  get('case-title').textContent = `样本 ${String(active.number).padStart(3,'0')} · ${active.building}`;
  get('scene-id').textContent = active.id;
  const d = active.directions;
  get('case-counts').textContent = `观测 ${active.observed} · 补全 ${active.inferred} · 左/后/右 ${d.left||0}/${d.rear||0}/${d.right||0}`;
  const notes = [];
  if (active.gap) notes.push('带布局缺口标记');
  if (active.excluded) notes.push(`状态图为生成器输入，另有 ${active.excluded} 个框未送入生成器`);
  if (!active.boxes.length) notes.push('生成器没有收到对象框');
  get('case-note').textContent = notes.join(' · ');
  get('state-file').href = active.state;
  get('generation-file').href = active.generation;
  for (const key of ['local', 'predicted', 'baseline', 'reference']) updatePhoto(key);
  if (get('other-methods').open) for (const key of ['native', 'gt_state']) updatePhoto(key);
  renderErp(get('erp'), active.boxes);
  renderPlan(get('plan'), active.boxes);
  get('favorite').textContent = favorites.has(active.id) ? '取消选择' : '选中此例';
  get('favorite').setAttribute('aria-pressed', favorites.has(active.id));
  const index = visible.indexOf(active);
  get('previous').disabled = index <= 0;
  get('next').disabled = index < 0 || index >= visible.length-1;
}

function previewImage(src, alt) {
  const img = document.createElement('img');
  img.src = src;
  img.alt = alt;
  img.loading = 'lazy';
  img.decoding = 'async';
  return img;
}

function select(row) {
  active = row;
  page = Math.floor(visible.indexOf(row) / pageSize);
  view = 'comparison';
  history.replaceState(null, '', '#' + row.id);
  render();
}

function renderList() {
  const pageRows = visible.slice(page*pageSize, (page+1)*pageSize);
  const overview = view === 'overview';
  const target = get(overview ? 'thumbnails' : 'case-list');
  target.replaceChildren(...pageRows.map(row => {
    const item = document.createElement('button');
    item.type = 'button';
    item.className = overview ? 'tile' : 'case-link';
    item.setAttribute('aria-label', `查看样本 ${row.number}，建筑 ${row.building}`);
    item.setAttribute('aria-current', String(row === active));
    const text = document.createElement('div');
    text.className = overview ? 'tile-title' : '';
    const title = document.createElement('strong'), count = document.createElement('span');
    title.textContent = `${String(row.number).padStart(3,'0')} · ${row.building}`;
    count.textContent = `观测 ${row.observed} / 补全 ${row.inferred}${favorites.has(row.id) ? ' · 已选' : ''}`;
    text.append(title,count);
    item.addEventListener('click', () => select(row));
    if (overview) {
      const media = document.createElement('div');
      media.className = 'tile-media';
      media.append(previewImage(row.thumbnail,'局部输入'), previewImage(row.generated_thumbnail,'状态驱动全景'));
      item.append(media,text);
      const card = document.createElement('article'), option = document.createElement('label');
      const checkbox = document.createElement('input'), label = document.createElement('span');
      card.className = 'overview-card';
      option.className = 'quick-select';
      checkbox.type = 'checkbox';
      checkbox.checked = favorites.has(row.id);
      checkbox.setAttribute('aria-label', `选中样本 ${row.number}`);
      checkbox.addEventListener('change', () => toggleFavorite(row.id));
      label.textContent = '选中此例';
      option.append(checkbox,label);
      card.append(item,option);
      return card;
    }
    item.append(previewImage(row.thumbnail,''),text);
    return item;
  }));
  const total = Math.max(1, Math.ceil(visible.length/pageSize));
  for (const element of document.querySelectorAll('.page-number')) element.textContent = `${page+1} / ${total}`;
  for (const button of document.querySelectorAll('[data-page]')) {
    button.disabled = Number(button.dataset.page) < 0 ? page === 0 : page >= total-1;
  }
}

function render() {
  const overview = view === 'overview';
  get('comparison-mode').setAttribute('aria-pressed', !overview);
  get('overview-mode').setAttribute('aria-pressed', overview);
  get('comparison').hidden = overview || !visible.length;
  get('overview').hidden = !overview || !visible.length;
  get('empty').hidden = Boolean(visible.length);
  get('filter-count').textContent = `${visible.length} 个样本 · 已选 ${favorites.size}`;
  get('export').disabled = !favorites.size;
  renderList();
  if (!overview && visible.length) updateDetails();
}

function applyFilters() {
  const query = get('search').value.trim().toLowerCase();
  const building = get('building').value;
  visible = CASES.filter(row => (!building || row.building === building)
    && (!get('favorites-only').checked || favorites.has(row.id))
    && (!query || row.id.toLowerCase().includes(query) || String(row.number).padStart(3,'0') === query
      || String(row.number) === query));
  if (!visible.includes(active)) active = visible[0] || null;
  page = active ? Math.floor(visible.indexOf(active)/pageSize) : 0;
  render();
}

get('search').addEventListener('input', applyFilters);
get('building').addEventListener('change', applyFilters);
get('favorites-only').addEventListener('change', applyFilters);
get('comparison-mode').addEventListener('click', () => { view = 'comparison'; render(); });
get('overview-mode').addEventListener('click', () => { view = 'overview'; render(); });
get('other-methods').addEventListener('toggle', () => {
  if (active && get('other-methods').open) for (const key of ['native', 'gt_state']) updatePhoto(key);
});
get('labels').addEventListener('change', () => { if (active) renderErp(get('erp'),active.boxes); });
get('previous').addEventListener('click', () => select(visible[visible.indexOf(active)-1]));
get('next').addEventListener('click', () => select(visible[visible.indexOf(active)+1]));
function toggleFavorite(id) {
  if (favorites.has(id)) favorites.delete(id);
  else favorites.add(id);
  try { localStorage.setItem(favoriteKey, JSON.stringify([...favorites])); } catch {}
  if (get('favorites-only').checked) applyFilters();
  else render();
}
get('favorite').addEventListener('click', () => toggleFavorite(active.id));
get('export').addEventListener('click', () => {
  const lines = ['sample_id', ...CASES.filter(row => favorites.has(row.id)).map(row => row.id)];
  const url = URL.createObjectURL(new Blob([lines.join('\n')+'\n'], {type:'text/csv;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'caupano-selected-cases.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
for (const button of document.querySelectorAll('[data-page]')) {
  button.addEventListener('click', () => {
    page += Number(button.dataset.page);
    renderList();
    get('case-list').scrollTop = 0;
  });
}
for (const button of document.querySelectorAll('[data-zoom]')) {
  button.addEventListener('click', () => {
    if (!active) return;
    const original = get(button.dataset.zoom), large = get('zoom-canvas');
    large.width = original.width;
    large.height = original.height;
    large.getContext('2d').drawImage(original, 0, 0);
    large.setAttribute('role', 'img');
    large.setAttribute('aria-label', original.getAttribute('aria-label'));
    get('zoom').showModal();
  });
}
page = Math.floor(visible.indexOf(active)/pageSize);
render();
