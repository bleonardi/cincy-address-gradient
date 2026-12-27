// Address / street search and callouts for major streets that become numbered streets
const metres = p => p.slice(1).reduce((s, q, i) => s + Math.hypot((q[0] - p[i][0]) * 86400, (q[1] - p[i][1]) * 110950), 0);
const short = s => s.replace(/ Road$/, ' Rd').replace(/ Avenue$/, ' Ave').replace(/ Street$/, ' St').replace(/ Drive$/, ' Dr');
const ord = k => k + (k % 100 >= 10 && k % 100 <= 20 ? 'th' : ['th', 'st', 'nd', 'rd'][k % 10] || 'th');
const span = ks => (ks.length > 1 ? `${ord(ks[0])}–${ord(ks[ks.length - 1])}` : ord(ks[0])) + ' St';

// major streets (from 05_rename_roads.py): one highlight per stretch, one label per street per neighbourhood
const callPaths = MAJORS.map(m => ({path: m.path, text: `${m.name} → ${span(m.ks)}`}));
const callLabels = [];
for (const m of [...MAJORS].sort((a, b) => b.n - a.n)) {
  const p = m.path[m.path.length >> 1];
  const near = callLabels.find(l => l.name === m.name && Math.hypot((l.p[0] - p[0]) * 86400, (l.p[1] - p[1]) * 110950) < 1500);
  if (near) near.ks = [...new Set([...near.ks, ...m.ks])].sort((a, b) => a - b);
  else callLabels.push({name: m.name, p, ks: [...m.ks], n: m.n});
}
for (const l of callLabels) l.text = `${short(l.name)} → ${span(l.ks)}`;
const CALLS = [...new Set(MAJORS.map(m => m.name))].map(name => ({name, parts: MAJORS.filter(m => m.name === name),
  text: [...new Set(callLabels.filter(l => l.name === name).sort((a, b) => a.ks[0] - b.ks[0]).map(l => span(l.ks).replace(' St', '')))].join(', ')}));

let found = null;  // {pins: [[lon,lat]], paths: [...], label}
function overlay() {
  const out = [];
  if (document.getElementById('call').checked && view.zoom >= 11)
    out.push(new PathLayer({id: 'call', data: callPaths, pickable: true, getPath: d => d.path, getColor: [255,235,60], widthUnits: 'pixels', getWidth: 5, capRounded: true}),
      new TextLayer({id: 'call-names', data: callLabels, characterSet: 'auto', getPosition: d => d.p, getText: d => d.text, getSize: 13, fontWeight: 700, getColor: [20,20,20],
        background: true, getBackgroundColor: [255,235,60], backgroundPadding: [4,2], extensions: [new deck.CollisionFilterExtension()],
        collisionTestProps: {sizeScale: 2}, getCollisionPriority: d => Math.min(1000, d.n)}));
  if (found) out.push(new PathLayer({id: 'found-path', data: found.paths, getPath: d => d, getColor: [255,255,255], widthUnits: 'pixels', getWidth: 6, capRounded: true}),
    new ScatterplotLayer({id: 'found', data: found.pins, getPosition: d => d, filled: false, stroked: true, getLineColor: [255,255,255], lineWidthUnits: 'pixels', getLineWidth: 3, radiusUnits: 'pixels', getRadius: 13}),
    new TextLayer({id: 'found-label', data: found.pins.slice(0, 1), characterSet: 'auto', getPosition: d => d, getText: () => found.label, getSize: 14, getPixelOffset: [0, 30],
      getColor: [0,0,0], background: true, getBackgroundColor: [255,255,255], backgroundPadding: [5,3]}));
  return out;
}

// contour modes: basemap and numbered-street lines, coloured like elevation; "city" adds lines beyond the river loops
function coreLayers(city, x0, y0, x1, y1) {
  const hue = k => color(.08 + .84 * Math.min(1, (k - 1) / (city ? 50 : 15)));
  const inView = l => l.path.some(([x, y]) => x >= x0 && x <= x1 && y >= y0 && y <= y1);
  const data = city ? CORE.filter(l => !(l.link && l.k > 15)).concat(CITY) : CORE;  // outer faint rings would cover real lines
  const labels = [], seen = new Set(), cell = Math.max(x1 - x0, y1 - y0) / 4;
  for (const l of data.filter(l => !l.link && inView(l)).sort((a, b) => b.path.length - a.path.length)) {
    const p = l.path[l.path.length >> 1], key = `${l.k}|${Math.floor(p[0] / cell)}|${Math.floor(p[1] / cell)}`;
    if (!seen.has(key)) { seen.add(key); labels.push({p, text: l.name, k: l.k, n: l.path.length}); }
  }
  const out = [new PathLayer({id: 'core', data, pickable: true, getPath: l => l.path, getColor: l => [...hue(l.k), l.link ? 140 : 255], widthUnits: 'pixels', getWidth: l => l.link ? 2 : city ? 2 : 3, capRounded: true, jointRounded: true, updateTriggers: {getColor: city, getWidth: city}})];
  // zoomed in: the real streets that would take a number, labelled with today's name
  if (view.zoom >= 14) {
    const real = ROADS.filter(r => r.a === 0 && inView(r)), one = new Map();
    for (const r of real) {
      const p = r.path[r.path.length >> 1], key = `${r.name}|${r.old}`;
      if (p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1 && !(one.get(key)?.n >= r.path.length))
        one.set(key, {p, n: r.path.length, text: changed(r) ? `${r.name} · ${r.old}` : r.old});
    }
    out.push(new PathLayer({id: 'real', data: real, pickable: true, getPath: r => r.path, getColor: [255,255,255,170], widthUnits: 'pixels', getWidth: 2}),
      new TextLayer({id: 'real-names', data: [...one.values()], characterSet: 'auto', getPosition: d => d.p, getText: d => d.text, getSize: 12, getColor: [255,255,255], background: true, getBackgroundColor: [11,13,16,225], backgroundPadding: [3,1],
        extensions: [new deck.CollisionFilterExtension()], collisionTestProps: {sizeScale: 2}, getCollisionPriority: d => Math.min(1000, d.n)}));
  }
  out.push(new TextLayer({id: 'core-names', data: labels, characterSet: 'auto', getPosition: d => d.p, getText: d => d.text, getSize: 13, fontWeight: 700, getColor: d => hue(d.k), background: true, getBackgroundColor: [11,13,16,235], backgroundPadding: [3,1],
    extensions: [new deck.CollisionFilterExtension()], collisionTestProps: {sizeScale: 1.6}, getCollisionPriority: d => Math.min(1000, d.n), updateTriggers: {getColor: city}}));
  return out;
}

const changed = r => !new RegExp(`\\b${parseInt(r.name)}(st|nd|rd|th)\\b`, 'i').test(r.old);

// hover text: the real street under a numbered line, if one runs within 120 m
function realName([x, y]) {
  let best = null, d = 120;
  for (const r of ROADS) if (r.a === 0) for (let i = 1; i < r.path.length; i++) {
    const [ax, ay] = r.path[i - 1], [bx, by] = r.path[i];
    const px = (x - ax) * 86400, py = (y - ay) * 110950, dx = (bx - ax) * 86400, dy = (by - ay) * 110950;
    const t = Math.max(0, Math.min(1, (px * dx + py * dy) / (dx * dx + dy * dy || 1))), e = Math.hypot(px - t * dx, py - t * dy);
    if (e < d) { d = e; best = r; }
  }
  return best;
}

function fit(points) {
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  let v = {longitude: (x0 + x1) / 2, latitude: (y0 + y1) / 2, zoom: 17.5};
  if (x1 - x0 > .001 || y1 - y0 > .001) {
    const f = new deck.WebMercatorViewport({width: innerWidth, height: innerHeight}).fitBounds([[x0, y0], [x1, y1]], {padding: Math.min(innerWidth, innerHeight) / 8});
    v = {longitude: f.longitude, latitude: f.latitude, zoom: Math.min(16, f.zoom)};
  }
  view = v; map.setProps({initialViewState: {...v}}); recolor();
}

// other towns reuse street names: frame only the stretch around the street's middle
function mainPart(rs) {
  const pts = rs.flatMap(r => r.path), mid = k => pts.map(p => p[k]).sort((a, b) => a - b)[pts.length >> 1];
  const x = mid(0), y = mid(1);
  return pts.filter(p => Math.hypot((p[0] - x) * 86400, (p[1] - y) * 110950) < 6000);
}

// nearest renamed piece of one kind within 250 m
function near([x, y], a) {
  let best = null, d = 250;
  for (const r of ROADS) if (r.a === a) for (const [px, py] of r.path) {
    const e = Math.hypot((px - x) * 86400, (py - y) * 110950);
    if (e < d) { d = e; best = r.name; }
  }
  return best;
}

const SUFFIX = {AVENUE: 'AV', AVE: 'AV', ROAD: 'RD', STREET: 'ST', DRIVE: 'DR', PLACE: 'PL', COURT: 'CT', LANE: 'LN', BOULEVARD: 'BLVD', PIKE: 'PK', EAST: 'E', WEST: 'W'};
const words = s => s.toUpperCase().replace(/[^A-Z0-9 ]/g, ' ').split(/\s+/).filter(Boolean).map(w => SUFFIX[w] || w);
const streetWords = DATA.streets.map(words);
const matches = (have, want) => want.every(w => have.some(h => h.startsWith(w)));

function search(q) {
  const t = words(q.split(',')[0]), box = document.getElementById('hits');
  box.textContent = ''; found = null;
  if (!t.length) return recolor();
  const number = /^\d+$/.test(t[0]) ? +t.shift() : null, items = [];
  if (number !== null) {
    const seen = new Set();
    for (let i = 0; i < N && items.length < 8; i++) {
      if (num[i] !== number || seen.has(sid[i]) || !matches(streetWords[sid[i]], t)) continue;
      seen.add(sid[i]);
      const p = [pos[2*i], pos[2*i+1]], text = `${number} ${DATA.streets[sid[i]]}`;
      items.push({text, go: () => {
        const grid = [near(p, 0), near(p, 1)].filter(Boolean).join(' & ');
        found = {pins: [p], paths: [], label: grid ? `${text}\ngrid: ${grid}` : text}; fit([p]); }});
    }
  } else if (t.length) {
    const by = {};
    for (const r of ROADS) if (matches(words(r.old), t)) (by[r.old] ||= []).push(r);
    for (const [old, rs] of Object.entries(by).sort((a, b) => b[1].length - a[1].length).slice(0, 8)) {
      const st = [...new Set(rs.filter(r => r.a === 0 && metres(r.path) > 100).sort((a, b) => a.k - b.k).map(r => r.name))];
      items.push({text: st.length ? `${old} → ${st.slice(0, 4).join(', ')}` : old, go: () => {
        found = {pins: [], paths: rs.map(r => r.path), label: ''}; fit(mainPart(rs)); }});
    }
  }
  if (!items.length) box.textContent = 'No match';
  for (const it of items) {
    const b = document.createElement('button');
    b.textContent = it.text; b.onclick = it.go; box.append(b);
  }
  if (items.length === 1 || (number === null && items.length)) items[0].go(); else recolor();
}

for (const c of CALLS) {
  const b = document.createElement('button');
  b.textContent = `${short(c.name)} → ${c.text}`;
  b.onclick = () => { found = null; fit(c.parts.flatMap(m => m.path)); };
  document.getElementById('major').append(b);
}
document.getElementById('find').onsubmit = e => { e.preventDefault(); document.activeElement.blur(); search(document.getElementById('q').value); };
document.getElementById('call').onchange = recolor;
const frames = {core: [[-84.545, 39.066], [-84.445, 39.125]], city: [[-84.66, 39.03], [-84.36, 39.22]]};
document.getElementById('grid').onchange = e => {
  if (!frames[e.target.value]) return recolor();
  found = null; fit(frames[e.target.value]);
};
const mode = new URLSearchParams(location.search).get('mode');
if (frames[mode]) { document.getElementById('grid').value = mode; fit(frames[mode]); }
const q = new URLSearchParams(location.search).get('q');
if (q) { document.getElementById('q').value = q; search(q); } else recolor();
