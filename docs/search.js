// Address / street search and callouts for major streets that become numbered streets
const MAJOR = ['Madison Road','Erie Avenue','Observatory Avenue','Wasson Road','Dana Avenue','William Howard Taft Road','McMillan Street',
  'Martin Luther King Drive','Ludlow Avenue','Hopple Street','Linwood Avenue','Montgomery Road','Smith Road','Glenway Avenue','Warsaw Avenue'];
const metres = p => p.slice(1).reduce((s, q, i) => s + Math.hypot((q[0] - p[i][0]) * 86400, (q[1] - p[i][1]) * 110950), 0);
const short = s => s.replace(/ Road$/, ' Rd').replace(/ Avenue$/, ' Ave').replace(/ Street$/, ' St').replace(/ Drive$/, ' Dr');
const bare = s => s.replace(/^(East|West|North|South) /, '').replace(/ (East|West)$/, '').replace(' Jr ', ' ').replace(' Junior ', ' ');

// street -> its stretches that run as a numbered street, grouped by number (200 m or more)
const CALLS = MAJOR.map(name => {
  const by = {};
  for (const r of ROADS) if (r.a === 0 && bare(r.old) === name && r.path[0][1] > 39.098) (by[r.k] ||= []).push(r);
  const groups = Object.values(by).map(rs => ({name, k: rs[0].k, st: rs[0].name, rs, m: rs.reduce((s, r) => s + metres(r.path), 0),
    longest: rs.reduce((a, b) => metres(a.path) > metres(b.path) ? a : b)})).filter(g => g.m >= 200).sort((a, b) => a.k - b.k);
  return {name, groups};
}).filter(c => c.groups.length);
const callPaths = CALLS.flatMap(c => c.groups.flatMap(g => g.rs.map(r => ({path: r.path, text: `${g.name} → ${g.st}`}))));
const callLabels = CALLS.flatMap(c => c.groups.map(g => ({p: g.longest.path[g.longest.path.length >> 1], text: `${short(c.name)} → ${g.st}`, m: g.m})));

let found = null;  // {pins: [[lon,lat]], paths: [...], label}
function overlay() {
  const out = [];
  if (document.getElementById('call').checked && view.zoom >= 11)
    out.push(new PathLayer({id: 'call', data: callPaths, pickable: true, getPath: d => d.path, getColor: [255,235,60], widthUnits: 'pixels', getWidth: 5, capRounded: true}),
      new TextLayer({id: 'call-names', data: callLabels, characterSet: 'auto', getPosition: d => d.p, getText: d => d.text, getSize: 13, fontWeight: 700, getColor: [20,20,20],
        background: true, getBackgroundColor: [255,235,60], backgroundPadding: [4,2], extensions: [new deck.CollisionFilterExtension()],
        collisionTestProps: {sizeScale: 2}, getCollisionPriority: d => Math.min(1000, d.m / 5)}));
  if (found) out.push(new PathLayer({id: 'found-path', data: found.paths, getPath: d => d, getColor: [255,255,255], widthUnits: 'pixels', getWidth: 6, capRounded: true}),
    new ScatterplotLayer({id: 'found', data: found.pins, getPosition: d => d, filled: false, stroked: true, getLineColor: [255,255,255], lineWidthUnits: 'pixels', getLineWidth: 3, radiusUnits: 'pixels', getRadius: 13}),
    new TextLayer({id: 'found-label', data: found.pins.slice(0, 1), characterSet: 'auto', getPosition: d => d, getText: () => found.label, getSize: 14, getPixelOffset: [0, 30],
      getColor: [0,0,0], background: true, getBackgroundColor: [255,255,255], backgroundPadding: [5,3]}));
  return out;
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
  b.textContent = `${short(c.name)} → ${c.groups.map(g => g.st.replace(' St', '')).join(', ')}`;
  b.onclick = () => { found = null; fit(c.groups.flatMap(g => g.rs.flatMap(r => r.path))); };
  document.getElementById('major').append(b);
}
document.getElementById('find').onsubmit = e => { e.preventDefault(); document.activeElement.blur(); search(document.getElementById('q').value); };
document.getElementById('call').onchange = recolor;
const q = new URLSearchParams(location.search).get('q');
if (q) { document.getElementById('q').value = q; search(q); } else recolor();
