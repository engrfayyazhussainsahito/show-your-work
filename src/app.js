/* Neural Canvas UI. Depends on NC (core.js) and PAYLOAD. */
(function () {
  const $ = id => document.getElementById(id);
  const P = PAYLOAD, ND = NETDATA;
  const DEFAULTS = { engine: 'mlp', mode: 'single', gap: 30, model: 'accurate', tta: true, minconf: 0, live: true, boxes: true, anim: true, size: 28 };
  let S = Object.assign({}, DEFAULTS);
  const reduceMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const animOn = () => S.anim && !reduceMotion();
  try { const t = localStorage.getItem('nc-theme'); if (t) document.documentElement.setAttribute('data-theme', t); } catch (e) {}

  const models = P.weights.map(NC.decodeModel);
  const activeModels = () => S.model === 'fast' ? [models[0]] : models;

  // ---------------------------------------------------------------- colour map (inferno-like)
  const LUT = (function () {
    const stops = [[0, 0, 0, 4], [.18, 40, 11, 84], [.36, 120, 28, 109], [.55, 202, 62, 78], [.74, 245, 125, 21], [.9, 250, 193, 39], [1, 252, 255, 164]];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255; let k = 0; while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
      const a = stops[k], b = stops[k + 1], u = (t - a[0]) / (b[0] - a[0]);
      for (let c = 0; c < 3; c++) lut[i * 3 + c] = a[c + 1] + (b[c + 1] - a[c + 1]) * u;
    }
    return lut;
  })();
  function mapCanvas(data, w, h, C, ch, mx) {
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const cx = c.getContext('2d'), id = cx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const t = mx > 1e-9 ? Math.min(255, Math.max(0, Math.round(data[i * C + ch] / mx * 255))) : 0;
      id.data[i * 4] = LUT[t * 3]; id.data[i * 4 + 1] = LUT[t * 3 + 1]; id.data[i * 4 + 2] = LUT[t * 3 + 2]; id.data[i * 4 + 3] = 255;
    }
    cx.putImageData(id, 0, 0); return c;
  }
  const chanMax = (data, w, h, C, ch) => { let m = 0; for (let i = 0; i < w * h; i++) { const v = data[i * C + ch]; if (v > m) m = v; } return m; };

  // ---------------------------------------------------------------- drawing
  const view = $('view'), vctx = view.getContext('2d');
  const W = 640, H = 480, VS = 2;
  const ink = document.createElement('canvas'); ink.width = W; ink.height = H;
  const ictx = ink.getContext('2d', { willReadFrequently: true });
  const tmp = document.createElement('canvas'); tmp.width = W * VS; tmp.height = H * VS;
  const tctx = tmp.getContext('2d');
  let strokes = [], current = null, tool = 'pen', bitmapSample = false, sampleIdx = -1, demo = null;

  function strokePath(ctx, s) {
    const p = s.pts;
    if (p.length === 1) { ctx.beginPath(); ctx.arc(p[0][0], p[0][1], s.size / 2, 0, 7); ctx.fill(); return; }
    ctx.beginPath(); ctx.moveTo(p[0][0], p[0][1]);
    for (let i = 1; i < p.length - 1; i++) ctx.quadraticCurveTo(p[i][0], p[i][1], (p[i][0] + p[i + 1][0]) / 2, (p[i][1] + p[i + 1][1]) / 2);
    ctx.lineTo(p[p.length - 1][0], p[p.length - 1][1]); ctx.stroke();
  }
  function replay(ctx, scale) {
    ctx.save(); ctx.scale(scale, scale); ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = ctx.fillStyle = '#000';
    for (const s of strokes) { ctx.globalCompositeOperation = s.erase ? 'destination-out' : 'source-over'; ctx.lineWidth = s.size; strokePath(ctx, s); }
    ctx.restore();
  }
  function redrawInk() { if (!bitmapSample) { ictx.clearRect(0, 0, W, H); replay(ictx, 1); } }
  function paintView() {
    vctx.clearRect(0, 0, view.width, view.height);
    tctx.globalCompositeOperation = 'source-over'; tctx.clearRect(0, 0, tmp.width, tmp.height);
    if (bitmapSample) { tctx.imageSmoothingQuality = 'high'; tctx.drawImage(ink, 0, 0, tmp.width, tmp.height); } else replay(tctx, VS);
    tctx.globalCompositeOperation = 'source-in'; tctx.fillStyle = '#F5F8FC'; tctx.fillRect(0, 0, tmp.width, tmp.height);
    vctx.save(); vctx.shadowColor = 'rgba(255,122,47,.55)'; vctx.shadowBlur = 34; vctx.drawImage(tmp, 0, 0); vctx.restore();
    vctx.drawImage(tmp, 0, 0);
    $('hint').hidden = strokes.length > 0 || bitmapSample || !!demo;
  }
  function pos(e) { const r = view.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height]; }
  view.addEventListener('pointerdown', e => {
    if (e.button > 0) return;
    stopDemo(true);
    view.setPointerCapture(e.pointerId);
    if (bitmapSample) { bitmapSample = false; strokes = []; markSample(-1); ictx.clearRect(0, 0, W, H); }
    current = { erase: tool === 'eraser', size: tool === 'eraser' ? S.size * 1.6 : S.size, pts: [pos(e)] };
    strokes.push(current); redrawInk(); paintView(); cancelLive(); requestLive(); e.preventDefault();
  });
  view.addEventListener('pointermove', e => {
    if (!current) return;
    const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
    for (const ev of (evs.length ? evs : [e])) current.pts.push(pos(ev));
    redrawInk(); paintView(); requestLive();
  });
  const endStroke = () => { if (!current) return; current = null; scheduleLive(); };
  view.addEventListener('pointerup', endStroke); view.addEventListener('pointercancel', endStroke);

  function setTool(t) { tool = t; $('tool-pen').setAttribute('aria-pressed', t === 'pen'); $('tool-eraser').setAttribute('aria-pressed', t === 'eraser'); }
  $('tool-pen').onclick = () => setTool('pen'); $('tool-eraser').onclick = () => setTool('eraser');
  $('size').oninput = e => { S.size = +e.target.value; $('size-v').textContent = S.size; };
  $('undo').onclick = () => { stopDemo(true); if (bitmapSample) return; strokes.pop(); redrawInk(); paintView(); requestLive(); scheduleLive(); };
  $('clear').onclick = () => { stopDemo(true); strokes = []; bitmapSample = false; markSample(-1); ictx.clearRect(0, 0, W, H); paintView(); recognize(); };
  document.addEventListener('keydown', e => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'textarea' || (tag === 'input' && e.target.type !== 'range')) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); $('undo').click(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'Enter' && tag !== 'button' && tag !== 'summary') recognize();
    else if (e.key.toLowerCase() === 'p' && tag !== 'input') setTool('pen');
    else if (e.key.toLowerCase() === 'e' && tag !== 'input') setTool('eraser');
    else if (e.key === '[' || e.key === ']') { S.size = Math.min(64, Math.max(8, S.size + (e.key === ']' ? 4 : -4))); $('size').value = S.size; $('size-v').textContent = S.size; }
  });

  // ---------------------------------------------------------------- opening demo: the page draws a digit itself
  function catmull(pts, n) {
    const out = [];
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[Math.max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1], p3 = pts[Math.min(pts.length - 1, i + 2)];
      for (let k = 0; k < n; k++) {
        const t = k / n, t2 = t * t, t3 = t2 * t;
        out.push([0, 1].map(d => 0.5 * ((2 * p1[d]) + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2 + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3)));
      }
    }
    out.push(pts[pts.length - 1]); return out;
  }
  const DEMO_PATH = catmull([[236, 168], [252, 122], [300, 96], [352, 108], [384, 150], [372, 206], [330, 256], [276, 322], [234, 388], [312, 386], [418, 384]], 14);
  function startDemo() {
    if (reduceMotion()) { strokes = [{ erase: false, size: S.size, pts: DEMO_PATH.slice() }]; redrawInk(); paintView(); recognize(); return; }
    const s = { erase: false, size: S.size, pts: [DEMO_PATH[0]] }; strokes = [s]; demo = { s, t0: performance.now(), dur: 1500, raf: 0 };
    const tick = now => {
      if (!demo) return;
      const u = Math.min(1, (now - demo.t0) / demo.dur), e = u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      const n = Math.max(1, Math.round(e * (DEMO_PATH.length - 1)) + 1);
      s.pts = DEMO_PATH.slice(0, n); redrawInk(); paintView(); requestLive();
      if (u < 1) demo.raf = requestAnimationFrame(tick); else { demo = null; recognize(); }
    };
    demo.raf = requestAnimationFrame(tick);
  }
  function stopDemo(wipe) { if (!demo) return; cancelAnimationFrame(demo.raf); demo = null; if (wipe) { strokes = []; ictx.clearRect(0, 0, W, H); } }

  // ---------------------------------------------------------------- samples
  const sampleBytes = (() => { const s = atob(P.samples_b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u; })();
  function markSample(i) { sampleIdx = i; [...$('strip').children].forEach((b, k) => b.setAttribute('aria-pressed', k === i)); }
  (function buildStrip() {
    for (let i = 0; i < 20; i++) {
      const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-pressed', 'false');
      b.setAttribute('aria-label', 'Load MNIST test digit, true label ' + P.sample_labels[i]); b.title = 'MNIST test digit, true label ' + P.sample_labels[i];
      const c = document.createElement('canvas'); c.width = c.height = 28; const cx = c.getContext('2d'), id = cx.createImageData(28, 28);
      for (let p = 0; p < 784; p++) { const v = sampleBytes[i * 784 + p]; id.data[p * 4] = id.data[p * 4 + 1] = id.data[p * 4 + 2] = v; id.data[p * 4 + 3] = 255; }
      cx.putImageData(id, 0, 0); b.appendChild(c); b.onclick = () => loadSample(i); $('strip').appendChild(b);
    }
  })();
  function loadSample(i) {
    stopDemo(false); strokes = []; ictx.clearRect(0, 0, W, H);
    const c = document.createElement('canvas'); c.width = c.height = 28; const cx = c.getContext('2d'), id = cx.createImageData(28, 28);
    for (let p = 0; p < 784; p++) id.data[p * 4 + 3] = sampleBytes[i * 784 + p];
    cx.putImageData(id, 0, 0); ictx.imageSmoothingEnabled = true; ictx.imageSmoothingQuality = 'high';
    const sz = 360; ictx.drawImage(c, (W - sz) / 2, (H - sz) / 2, sz, sz);
    bitmapSample = true; markSample(i); paintView(); recognize();
  }

  // ---------------------------------------------------------------- recognition
  let live = null, results = [], selected = 0, tally = { n: 0, ok: 0, m: 0, c: 0 }, lastTruth = null, drawLog = [];
  // Every reading comes from two networks. The visible one is the default answer; the CNN is the second opinion (or the answer, if chosen).
  function mkResult(prep, cprobs) {
    const mprobs = typeof Net !== 'undefined' ? Net.predict(prep.img28) : cprobs;
    const cnn = { probs: cprobs, sum: NC.summarize(cprobs) }, mlp = { probs: mprobs, sum: NC.summarize(mprobs) }, prim = S.engine === 'cnn' ? cnn : mlp;
    return Object.assign({ probs: prim.probs, sum: prim.sum, cnn, mlp }, prep);
  }
  function applyEngine(r) { const prim = S.engine === 'cnn' ? r.cnn : r.mlp; r.probs = prim.probs; r.sum = prim.sum; }
  function refreshMlp() {
    if (typeof Net === 'undefined') return;
    results.forEach(r => { const mp = Net.predict(r.img28); r.mlp = { probs: mp, sum: NC.summarize(mp) }; applyEngine(r); });
    if (results.length) render(false);
  }
  function renderSecond(r) {
    const el = $('second'); if (!r) { el.textContent = ''; el.className = 'second'; return; }
    const cnnPrim = S.engine === 'cnn', a = cnnPrim ? r.cnn : r.mlp, b = cnnPrim ? r.mlp : r.cnn, agree = a.sum.digit === b.sum.digit;
    el.className = 'second ' + (agree ? 'agree' : 'differ');
    el.textContent = (cnnPrim ? 'The visible network ' : 'The high-accuracy CNN ') + (agree ? 'agrees: ' : 'says ') + b.sum.digit + ' at ' + fmtPct(b.sum.conf) + (agree ? '.' : '. They disagree, so treat this answer as uncertain.');
  }
  function cancelLive() { if (live) { clearTimeout(live); live = null; } if (results.length && !S.live) $('readout').classList.add('stale'); }
  function scheduleLive() { if (S.live) live = setTimeout(() => { live = null; recognize(); }, 450); else $('readout').classList.remove('stale'); }
  function inkCoverage() { const d = ictx.getImageData(0, 0, W, H).data, a = new Float32Array(W * H); for (let i = 0; i < W * H; i++) a[i] = d[i * 4 + 3] / 255; return a; }
  let coverage = null;
  function recognize() {
    if (live) { clearTimeout(live); live = null; }
    const wasLive = liveActive; liveActive = false; liveDirty = false; Pipe.live(false); $('live-badge').hidden = true;
    const t0 = performance.now();
    lastTruth = bitmapSample && sampleIdx >= 0 ? P.sample_labels[sampleIdx] : null;
    coverage = inkCoverage(); const a = coverage;
    let boxes;
    if (S.mode === 'multi') boxes = NC.segment(a, W, H, S.gap, 0.3, 40);
    else { const b = NC.inkBBox(a, W, H, null, 0.3); boxes = b && b.area >= 40 ? [b] : []; }
    const ms = activeModels();
    results = boxes.map(box => { const prep = NC.prepare(a, W, box); return mkResult(prep, NC.predict(ms, prep.cimg, S.tta)); });
    if (selected >= results.length) selected = 0;
    const dt = performance.now() - t0;
    $('hud-lat').innerHTML = 'Inference <b>' + (results.length ? dt.toFixed(dt < 10 ? 1 : 0) + ' ms' : '–') + '</b>';
    $('readout').classList.remove('stale');
    if (results.length) { const sc = $('scan'); sc.classList.remove('go'); void sc.offsetWidth; if (animOn()) sc.classList.add('go'); }
    render(!wasLive);
  }

  // ---------------------------------------------------------------- live streaming inference
  let liveBusy = false, liveDirty = false, liveLastT = 0, liveActive = false, liveFrames = [], liveSlow = 0;
  function requestLive() {
    if (!S.live) return;
    liveDirty = true;
    if (liveBusy) return; liveBusy = true;
    const step = now => {
      if (!liveDirty) { liveBusy = false; return; }
      if (now - liveLastT < 40) { requestAnimationFrame(step); return; }
      liveDirty = false; liveLastT = now; liveInfer(now); requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  function drawOverlay() {
    const overlay = $('overlay'); overlay.innerHTML = '';
    if (!S.boxes || !results.length) return;
    results.forEach((r, i) => {
      const b = r.box, el = document.createElement('div'), rejected = r.sum.conf < S.minconf / 100;
      el.className = 'dbox' + (rejected ? ' off' : '') + (i === selected ? ' sel' : '');
      el.style.left = (b.x0 / W * 100) + '%'; el.style.top = (b.y0 / H * 100) + '%'; el.style.width = ((b.x1 - b.x0) / W * 100) + '%'; el.style.height = ((b.y1 - b.y0) / H * 100) + '%';
      const btn = document.createElement('button'); btn.type = 'button'; btn.textContent = rejected ? '?' : r.sum.digit; btn.setAttribute('aria-label', 'Inspect detected digit ' + (i + 1));
      if (b.y0 < 28) { btn.style.bottom = 'auto'; btn.style.top = '100%'; btn.style.borderRadius = '0 0 5px 5px'; }
      btn.onclick = () => { selected = i; render(true); }; el.appendChild(btn); overlay.appendChild(el);
    });
  }
  let liveSlowUi = 0;
  function liveInfer(now) {
    const t0 = performance.now(); liveActive = true;
    coverage = inkCoverage(); const a = coverage;
    let boxes;
    if (S.mode === 'multi') boxes = NC.segment(a, W, H, S.gap, 0.3, 40);
    else { const b = NC.inkBBox(a, W, H, null, 0.3); boxes = b && b.area >= 40 ? [b] : []; }
    if (!boxes.length) { results = []; actsFor = null; Pipe.set(null); Pipe.live(false); drawOverlay(); renderResult(false); renderStages(true); $('live-badge').hidden = true; $('readout').classList.remove('stale'); labFeed(); return; }
    if (selected >= boxes.length) selected = 0;
    let fw = null;
    results = boxes.map((box, i) => {
      const prep = NC.prepare(a, W, box), f = NC.forward(models[0], prep.cimg, i === selected);
      if (i === selected) fw = f;
      return mkResult(prep, f.probs);
    });
    acts = fw; actsFor = results[selected];
    const dt = performance.now() - t0;
    liveFrames.push(now); while (liveFrames.length && now - liveFrames[0] > 1000) liveFrames.shift();
    // prediction card, updated in place
    const r = results[selected], s = r.sum, cls = confClass(s.conf), text = results.map(x => x.sum.conf >= S.minconf / 100 ? x.sum.digit : '?').join('');
    const g = $('glyph'); g.textContent = text; g.className = 'glyph' + (text.length > 2 ? ' long' : ''); lastGlyph = text;
    $('conf').textContent = fmtPct(s.conf); lastConf = s.conf; $('conf-label').textContent = 'confidence, live';
    $('meter').style.width = (s.conf * 100) + '%'; $('meter').className = cls;
    const pill = $('verdict-pill'); pill.className = 'pill ' + cls; pill.textContent = 'Live preview';
    $('verdict-text').textContent = S.engine === 'cnn' ? 'Streaming from the first CNN while you draw. Lift the pen for the full three-network reading.' : 'Streaming from the visible network while you draw.';
    let rows = $('bars').querySelectorAll('.brow');
    if (rows.length !== 10) { $('bars').innerHTML = ''; $('bars').appendChild(barRows(r.probs, s.digit)); rows = $('bars').querySelectorAll('.brow'); }
    rows.forEach((row, d) => { row.classList.toggle('lead', d === s.digit); row.querySelector('.fill').style.width = (r.probs[d] * 100) + '%'; row.querySelector('.pc').textContent = fmtPct(r.probs[d]); });
    $('feedback').hidden = true; $('callouts').innerHTML = ''; $('readout').classList.remove('stale'); renderSecond(r);
    drawOverlay(); renderChips();
    // layers
    Pipe.set({ acts: fw.acts, probs: fw.probs, win: fw.probs.indexOf(Math.max(...fw.probs)), times: fw.times, live: true });
    Pipe.live(true); labFeed();
    const fps = liveFrames.length, tot = Object.values(fw.times).reduce((x, y) => x + y, 0);
    const lb = $('live-badge'); lb.hidden = false; $('live-stat').textContent = fps + ' fps · ' + tot.toFixed(1) + ' ms per pass';
    $('hud-lat').innerHTML = 'Inference <b>' + dt.toFixed(1) + ' ms</b>';
    if (now - liveSlowUi > 160) { liveSlowUi = now; if (layerKey !== 'evi') renderInspect(); renderStages(true); }
  }

  // ---------------------------------------------------------------- result rendering
  const fmtPct = p => p >= 0.9995 ? '100%' : p < 0.0005 ? '0%' : (p * 100).toFixed(p >= 0.995 || p < 0.01 ? 1 : 0) + '%';
  const confClass = c => c >= 0.9 ? 'good' : c >= 0.6 ? 'warn' : 'bad';
  function tween(el, from, to, dur, fmt) {
    cancelAnimationFrame(el._r);
    if (!animOn() || from === to) { el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const f = now => { const u = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - u, 3); el.textContent = fmt(from + (to - from) * e); if (u < 1) el._r = requestAnimationFrame(f); };
    el._r = requestAnimationFrame(f);
  }
  let lastGlyph = '', lastConf = 0;
  function render(newReading) {
    drawOverlay(); renderResult(newReading); renderChips(); renderStages(); updateSignal(newReading);
  }
  function renderChips() {
    const chips = $('chips'); chips.innerHTML = ''; chips.hidden = results.length < 2; if (results.length < 2) return;
    results.forEach((r, i) => {
      const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-pressed', i === selected);
      b.innerHTML = '<b>' + (r.sum.conf < S.minconf / 100 ? '?' : r.sum.digit) + '</b><span class="muted">' + fmtPct(r.sum.conf) + '</span>';
      b.onclick = () => { selected = i; render(true); }; chips.appendChild(b);
    });
  }
  function barRows(probs, top) {
    const f = document.createDocumentFragment();
    for (let d = 0; d < 10; d++) {
      const row = document.createElement('div'); row.className = 'brow' + (d === top ? ' lead' : '');
      row.innerHTML = '<b>' + d + '</b><span class="track"><span class="fill" style="width:0"></span></span><span class="pc">' + fmtPct(probs[d]) + '</span>'; f.appendChild(row);
    }
    requestAnimationFrame(() => requestAnimationFrame(() => f.childNodes.length)); return f;
  }
  function renderResult(newReading) {
    const glyph = $('glyph'), pill = $('verdict-pill'), co = $('callouts'), bars = $('bars');
    co.innerHTML = ''; bars.innerHTML = '';
    if (!results.length) {
      glyph.textContent = '–'; glyph.className = 'glyph idle'; lastGlyph = '';
      tween($('conf'), lastConf, 0, 1, () => '–'); $('conf').textContent = '–'; lastConf = 0; $('conf-label').textContent = 'confidence';
      $('meter').style.width = '0'; $('meter').className = ''; $('verdict-text').textContent = "Draw a digit on the plate to see the network's answer.";
      pill.className = 'pill'; pill.textContent = 'Waiting'; $('feedback').hidden = true; renderSecond(null); $('bars-title').textContent = 'Probability of each digit';
      const rows = barRows(new Array(10).fill(0), -1); bars.appendChild(rows); return;
    }
    const accepted = results.map(r => r.sum.conf >= S.minconf / 100);
    const text = results.map((r, i) => accepted[i] ? r.sum.digit : '?').join('');
    const r = results[selected], s = r.sum, cls = confClass(s.conf);
    const changed = text !== lastGlyph; glyph.textContent = text; glyph.className = 'glyph' + (text.length > 2 ? ' long' : '');
    if (changed && animOn()) { void glyph.offsetWidth; glyph.classList.add('pop'); } lastGlyph = text;
    tween($('conf'), lastConf, s.conf, 700, v => fmtPct(v)); lastConf = s.conf;
    $('conf-label').textContent = results.length > 1 ? 'confidence for digit ' + (selected + 1) + ' of ' + results.length : 'confidence';
    $('meter').style.width = (s.conf * 100) + '%'; $('meter').className = cls;
    pill.className = 'pill ' + cls; pill.textContent = cls === 'good' ? 'High confidence' : cls === 'warn' ? 'Moderate' : 'Low confidence';
    let vt;
    if (!accepted[selected]) vt = 'Below your minimum of ' + S.minconf + '%. Best guess is ' + s.digit + ', then ' + s.second + ' at ' + fmtPct(s.secondConf) + '.';
    else if (s.margin < 0.3) vt = 'Close call between ' + s.digit + ' (' + fmtPct(s.conf) + ') and ' + s.second + ' (' + fmtPct(s.secondConf) + ').';
    else vt = 'Reads as ' + s.digit + (s.conf >= 0.99 ? ' with very little doubt.' : '.') + ' Runner-up: ' + s.second + ' at ' + fmtPct(s.secondConf) + '.';
    $('verdict-text').textContent = vt; renderSecond(r);
    $('bars-title').textContent = 'Probability of each digit' + (results.length > 1 ? ' (digit ' + (selected + 1) + ')' : '');
    const rows = barRows(r.probs, s.digit); bars.appendChild(rows);
    requestAnimationFrame(() => requestAnimationFrame(() => { [...bars.querySelectorAll('.fill')].forEach((f, d) => f.style.width = (r.probs[d] * 100) + '%'); }));
    const notes = [];
    if (r.size[1] < 40 && r.size[0] < 40) notes.push(['warn', 'This digit is small on the plate. Draw larger for a more reliable reading.']);
    if (r.density > 0.62) notes.push(['warn', 'Strokes look very thick, which blurs the loops. Try a smaller pen size.']);
    if (r.density < 0.12 && r.size[0] > 20) notes.push(['warn', 'Strokes look very thin. Try a larger pen size.']);
    if (r.size[0] / r.size[1] > 1.7) notes.push(['warn', 'This shape is much wider than tall. If it is two digits, switch to Several digits mode.']);
    if (S.mode === 'single' && coverage) { const m = NC.segment(coverage, W, H, S.gap, 0.3, 40); if (m.length > 1) notes.push(['info', 'The plate holds ' + m.length + ' separate shapes. Switch to Several digits mode to read them one by one.']); }
    for (const [k, t] of notes.slice(0, 2)) { const d = document.createElement('div'); d.className = 'callout' + (k === 'info' ? ' info' : ''); d.textContent = t; co.appendChild(d); }
    $('feedback').hidden = false;
    $('fb-msg').textContent = lastTruth !== null && results.length === 1 ? 'This is an MNIST test digit with the true label ' + lastTruth + '. The network ' + (s.digit === lastTruth ? 'got it right.' : 'got it wrong.') : '';
    $('fb-pick').hidden = true; renderTally();
  }
  (function () { const dg = $('fb-digits'); for (let d = 0; d < 10; d++) { const b = document.createElement('button'); b.type = 'button'; b.textContent = d; b.setAttribute('aria-label', 'I drew ' + d); b.onclick = () => record(false, d); dg.appendChild(b); } })();
  function record(ok, truth) {
    if (!results.length) return; const r = results[selected], t = ok ? r.sum.digit : truth;
    tally.n++; if (ok) tally.ok++; if (r.mlp.sum.digit === t) tally.m++; if (r.cnn.sum.digit === t) tally.c++;
    const q = new Uint8Array(784); for (let i = 0; i < 784; i++) q[i] = Math.round(r.img28[i] * 255); let bin = ''; for (let i = 0; i < 784; i++) bin += String.fromCharCode(q[i]);
    drawLog.push({ label: t, visible_net: r.mlp.sum.digit, cnn: r.cnn.sum.digit, img28_b64: btoa(bin) });
    $('fb-msg').textContent = ok ? 'Recorded as correct.' : 'Recorded as wrong (you drew ' + truth + ').'; $('fb-pick').hidden = true; renderTally();
  }
  function renderTally() {
    $('tally').textContent = tally.n ? 'Your checks this session: ' + tally.n + '. Visible network ' + tally.m + ' correct (' + Math.round(100 * tally.m / tally.n) + '%), high-accuracy CNN ' + tally.c + ' correct (' + Math.round(100 * tally.c / tally.n) + '%).' : 'Your checks this session: none yet. Use the buttons above to measure both networks on your own handwriting.';
    $('copy-log').disabled = !drawLog.length;
  }
  $('fb-yes').onclick = () => record(true); $('fb-no').onclick = () => { $('fb-pick').hidden = false; };
  $('copy-log').onclick = () => {
    const txt = JSON.stringify({ note: 'Neural Canvas labelled drawings. img28_b64 is a 28x28 uint8 image, row-major, 255 = ink.', drawings: drawLog }), msg = $('log-msg');
    const done = ok => { msg.textContent = ok ? drawLog.length + ' drawings copied to your clipboard.' : 'Copy was blocked here. Select the text that appeared below and copy it yourself.'; };
    const fallback = () => { let ta = $('log-ta'); if (!ta) { ta = document.createElement('textarea'); ta.id = 'log-ta'; ta.readOnly = true; ta.rows = 4; ta.style.cssText = 'width:100%;margin-top:8px;font:12px monospace'; msg.parentNode.parentNode.appendChild(ta); } ta.value = txt; ta.select(); done(false); };
    try { navigator.clipboard.writeText(txt).then(() => done(true), fallback); } catch (e) { fallback(); }
  };
  // engine choice
  $('engine').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; S.engine = b.dataset.v; [...$('engine').children].forEach(x => x.setAttribute('aria-checked', x === b)); results.forEach(applyEngine); render(true); });

  // ---------------------------------------------------------------- preprocessing panels
  function drawGray(canvas, img, w, h) {
    canvas.width = w; canvas.height = h; const c = canvas.getContext('2d'), id = c.createImageData(w, h);
    for (let i = 0; i < w * h; i++) { const v = Math.round(img[i] * 255); id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = v; id.data[i * 4 + 3] = 255; }
    c.putImageData(id, 0, 0);
  }
  function fit(canvas, w, h) { canvas.style.width = (w >= h ? 100 : 100 * w / h) + '%'; canvas.style.height = 'auto'; canvas.style.aspectRatio = w + '/' + h; }
  function renderStages(light) {
    const r = results[selected], crop = $('st-crop'), small = $('st-small'), fin = $('st-final'), tta = $('st-tta');
    if (!r) { for (const c of [crop, small, fin]) { c.width = c.height = 1; c.getContext('2d').clearRect(0, 0, 1, 1); } tta.innerHTML = ''; ['crop', 'small', 'final', 'tta'].forEach(k => $('cap-' + k).textContent = 'Draw a digit to fill this panel.'); return; }
    const b = r.box, w = b.x1 - b.x0, h = b.y1 - b.y0, cimg = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) cimg[y * w + x] = coverage[(b.y0 + y) * W + b.x0 + x];
    drawGray(crop, cimg, w, h); fit(crop, w, h); $('cap-crop').textContent = w + ' × ' + h + ' px';
    drawGray(small, r.small.img, r.small.tw, r.small.th); fit(small, r.small.tw, r.small.th); $('cap-small').textContent = r.small.tw + ' × ' + r.small.th + ' px';
    drawGray(fin, r.img28, 28, 28); fin.style.width = '100%'; fin.style.height = '100%'; $('cap-final').textContent = '28 × 28 px, offset ' + r.offset[0] + ', ' + r.offset[1];
    if (light) return;
    tta.innerHTML = '';
    if (S.tta) {
      NC.SHIFTS.forEach(([dy, dx]) => { const d = document.createElement('div'), c = document.createElement('canvas'), sp = document.createElement('span'), im = NC.shiftImg(r.img28, dy, dx); drawGray(c, im, 28, 28); sp.textContent = NC.summarize(NC.forward(models[0], im, false).probs).digit; d.appendChild(c); d.appendChild(sp); tta.appendChild(d); });
      $('cap-tta').textContent = '5 copies, one vote each';
    } else { tta.innerHTML = '<div style="grid-column:1/4;grid-row:1/4;display:grid;place-items:center;background:transparent;color:var(--screen-dim);font-size:.8rem;text-align:center;padding:8px">Turned off in Settings</div>'; $('cap-tta').textContent = 'not used'; }
  }

  // ---------------------------------------------------------------- signal path (animated)
  const SPEC = [
    { key: 'input', name: 'Input', shape: '28×28', w: 28, h: 28, C: 1, gc: 1, gr: 1, t: 100, gap: 0, kind: 'in' },
    { key: 'a1', name: 'Conv 1', shape: '26×26×16', w: 26, h: 26, C: 16, gc: 2, gr: 8, t: 26, gap: 2 },
    { key: 'a2', name: 'Conv 2', shape: '24×24×16', w: 24, h: 24, C: 16, gc: 2, gr: 8, t: 26, gap: 2 },
    { key: 'p1', name: 'Pool 1', shape: '12×12×16', w: 12, h: 12, C: 16, gc: 2, gr: 8, t: 26, gap: 2 },
    { key: 'a3', name: 'Conv 3', shape: '10×10×32', w: 10, h: 10, C: 32, gc: 4, gr: 8, t: 26, gap: 2 },
    { key: 'a4', name: 'Conv 4', shape: '8×8×32', w: 8, h: 8, C: 32, gc: 4, gr: 8, t: 26, gap: 2 },
    { key: 'p2', name: 'Pool 2', shape: '4×4×32', w: 4, h: 4, C: 32, gc: 4, gr: 8, t: 26, gap: 2 },
    { key: 'h', name: 'Dense', shape: '128 units', C: 128, gc: 8, gr: 16, t: 11, gap: 2, kind: 'dots' },
    { key: 'out', name: 'Output', shape: '10 scores', C: 10, kind: 'out' }
  ];
  const Pipe = (function () {
    const cv = $('pipe'), ctx = cv.getContext('2d'), wrap = $('pipe-scroll'), tip = $('tip');
    const HT = 340, TOP = 24, STACK = 226;
    let liveOn = false, liveUntil = 0;
    let cols = [], conns = [], dpr = 1, Wd = 900, data = null, anim = null, raf = 0, selKey = 'a1', hover = null, onSelect = () => {};
    const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const ease = u => 1 - Math.pow(1 - Math.min(1, Math.max(0, u)), 3);
    const clamp01 = v => Math.min(1, Math.max(0, v));

    function layout() {
      const cw = wrap.clientWidth || 900; Wd = Math.max(cw, 980); dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.style.width = Wd + 'px'; cv.style.height = HT + 'px'; cv.width = Math.round(Wd * dpr); cv.height = Math.round(HT * dpr);
      cols = SPEC.map(s => Object.assign({}, s));
      cols.forEach(c => {
        if (c.kind === 'in') { c.cw = c.t; c.ch = c.t; }
        else if (c.kind === 'out') { c.cw = 150; c.ch = STACK; }
        else { c.cw = c.gc * c.t + (c.gc - 1) * c.gap; c.ch = c.gr * c.t + (c.gr - 1) * c.gap; }
      });
      const sum = cols.reduce((a, c) => a + c.cw, 0), pad = 28, gap = (Wd - 2 * pad - sum) / (cols.length - 1);
      let x = pad; cols.forEach(c => { c.x = x; c.y = TOP + (STACK - c.ch) / 2; x += c.cw + gap; });
      const R = rng(7); conns = [];
      for (let i = 0; i < cols.length - 1; i++) {
        const a = cols[i], b = cols[i + 1], list = [], K = i === 0 ? 10 : i === cols.length - 2 ? 0 : 15;
        const na = a.kind === 'in' ? 1 : a.C, nb = b.kind === 'out' ? 10 : b.C;
        for (let k = 0; k < K; k++) list.push([Math.floor(R() * na), Math.floor(R() * nb), R()]);
        conns.push(list);
      }
    }
    function tileRect(c, k) {
      if (c.kind === 'in') return { x: c.x, y: c.y, w: c.t, h: c.t };
      if (c.kind === 'out') return { x: c.x, y: c.y + k * (c.ch / 10), w: c.cw, h: c.ch / 10 };
      return { x: c.x + (k % c.gc) * (c.t + c.gap), y: c.y + Math.floor(k / c.gc) * (c.t + c.gap), w: c.t, h: c.t };
    }
    function set(d) {
      data = d; if (!d) { draw(); return; }
      const A = d.acts;
      cols.forEach(c => {
        c.imgs = null; c.energy = null;
        if (c.kind === 'in') { c.imgs = [grayImg(A.input)]; c.energy = [1]; }
        else if (c.kind === 'dots') { const v = A.h, mx = Math.max(...v) || 1; c.vals = Array.from(v, x => x / mx); c.energy = c.vals; }
        else if (c.kind === 'out') { c.vals = d.probs; c.energy = d.probs.map(() => 1); }
        else { const arr = A[c.key]; c.imgs = []; c.energy = []; let em = 0;
          for (let ch = 0; ch < c.C; ch++) { const mx = chanMax(arr, c.w, c.h, c.C, ch); c.imgs.push(mapCanvas(arr, c.w, c.h, c.C, ch, mx)); let s = 0; for (let i = 0; i < c.w * c.h; i++) s += arr[i * c.C + ch]; s /= c.w * c.h; c.energy.push(s); em = Math.max(em, s); }
          c.energy = c.energy.map(v => em > 0 ? v / em : 0); }
      });
      cols.forEach(c => {
        c.stat = ''; c.ms = d.times && d.times[c.key] !== undefined ? d.times[c.key] : null;
        if (c.kind === 'in') { let n = 0; for (let i = 0; i < 784; i++) if (A.input[i] > .1) n++; c.stat = (n / 7.84).toFixed(0) + '% ink'; }
        else if (c.kind === 'dots') { let n = 0; for (let i = 0; i < 128; i++) if (A.h[i] > 1e-6) n++; c.stat = n + '/128 active'; }
        else if (c.kind === 'out') { c.stat = 'softmax'; }
        else { const arr = A[c.key]; let n = 0; for (let i = 0; i < arr.length; i++) if (arr[i] > 1e-6) n++; c.stat = (100 * n / arr.length).toFixed(0) + '% active'; }
      });
      d.hot = Array.from(A.h).map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 9).map(x => x[1]);
    }
    function grayImg(img) { const c = document.createElement('canvas'); c.width = c.height = 28; const cx = c.getContext('2d'), id = cx.createImageData(28, 28); for (let i = 0; i < 784; i++) { const v = Math.round(img[i] * 255); id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = v; id.data[i * 4 + 3] = 255; } cx.putImageData(id, 0, 0); return c; }
    function play(fast) {
      if (!animOn()) { anim = null; draw(); return; }
      anim = { t0: performance.now(), speed: fast ? 2.2 : 1 }; if (!raf) raf = requestAnimationFrame(loop);
    }
    function live(flag) { if (flag) { liveOn = true; liveUntil = performance.now() + 900; if (!raf) raf = requestAnimationFrame(loop); } else { liveOn = false; } }
    function loop(now) {
      raf = 0;
      const playing = anim && (now - anim.t0) / 1000 * anim.speed < 3.2;
      if (anim && !playing) anim = null;
      const flowing = liveOn && now < liveUntil;
      if (!flowing && liveOn) liveOn = false;
      draw(now);
      if (playing || flowing) raf = requestAnimationFrame(loop); else draw();
    }

    function bez(x0, y0, x1, y1, t) { const mx = (x0 + x1) / 2, u = 1 - t; return [u * u * u * x0 + 3 * u * u * t * mx + 3 * u * t * t * mx + t * t * t * x1, u * u * u * y0 + 3 * u * u * t * y0 + 3 * u * t * t * y1 + t * t * t * y1]; }
    function endPts(i, ka, kb) {
      const a = cols[i], b = cols[i + 1], ra = tileRect(a, ka), rb = tileRect(b, kb);
      return [a.x + a.cw + 3, ra.y + ra.h / 2, b.x - 3, rb.y + rb.h / 2];
    }
    function curve(x0, y0, x1, y1) { const mx = (x0 + x1) / 2; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo(mx, y0, mx, y1, x1, y1); }

    function draw(now) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, Wd, HT);
      const T = anim ? (((now || performance.now()) - anim.t0) / 1000) * anim.speed : Infinity, has = !!data, flowNow = liveOn && !anim;
      const STEP = 0.19, DUR = 0.55;
      const colP = i => has ? ease((T - i * STEP) / DUR) : 0;
      // connections
      for (let i = 0; i < cols.length - 1; i++) {
        const pb = has ? colP(i + 1) : 0;
        conns[i].forEach(([ka, kb, ph]) => {
          const [x0, y0, x1, y1] = endPts(i, ka, kb), en = has && cols[i].energy ? (cols[i].energy[ka] || 0) : 0;
          curve(x0, y0, x1, y1); ctx.strokeStyle = 'rgba(94,168,255,' + (has ? .05 + .1 * pb * (.4 + en) : .07) + ')'; ctx.lineWidth = 1; ctx.stroke();
          if (has && (anim || flowNow)) {
            const u = flowNow ? (((now || 0) / 1000 * .85 + ph) % 1.25) / 1.0 : (T - (i * STEP + .1) - ph * .12) / .5;
            if (u > 0 && u < 1.1) {
              const p = bez(x0, y0, x1, y1, clamp01(u)), q = bez(x0, y0, x1, y1, clamp01(u - .16)), a = (.25 + .75 * en) * (u > 1 ? 1 - (u - 1) * 10 : 1);
              const g = ctx.createLinearGradient(q[0], q[1], p[0], p[1]); g.addColorStop(0, 'rgba(255,122,47,0)'); g.addColorStop(1, 'rgba(255,190,110,' + a + ')');
              ctx.strokeStyle = g; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(q[0], q[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
              ctx.fillStyle = 'rgba(255,214,160,' + a + ')'; ctx.beginPath(); ctx.arc(p[0], p[1], 1.8, 0, 7); ctx.fill();
            }
          }
        });
      }
      // final path from the strongest dense units to the winner
      if (has) {
        const fin = ease((T - (cols.length - 1) * STEP - .25) / .5);
        if (fin > 0) {
          const hcol = cols.length - 2, w = data.win;
          data.hot.forEach((k, n) => { const [x0, y0, x1, y1] = endPts(hcol, k, w); curve(x0, y0, x1, y1);
            ctx.strokeStyle = 'rgba(255,140,60,' + (.55 * fin * (1 - n * .07)) + ')'; ctx.lineWidth = 1.4; ctx.shadowColor = 'rgba(255,122,47,.9)'; ctx.shadowBlur = 8; ctx.stroke(); ctx.shadowBlur = 0; });
        }
      }
      // columns
      cols.forEach((c, i) => {
        const p = colP(i), n = c.kind === 'in' ? 1 : c.kind === 'out' ? 10 : c.C, isSel = c.key === selKey, isHov = hover === c.key;
        if (c.kind === 'out') drawOut(c, p, T, i);
        else for (let k = 0; k < n; k++) {
          const r = tileRect(c, k), a = has ? clamp01(p * 1.9 - (k / n) * .9) : 1;
          if (!has) { ctx.strokeStyle = 'rgba(106,119,140,.28)'; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.strokeRect(r.x + .5, r.y + .5, r.w - 1, r.h - 1); ctx.setLineDash([]); continue; }
          if (a <= 0) continue;
          ctx.globalAlpha = a;
          if (c.kind === 'dots') { const v = c.vals[k], cx = r.x + r.w / 2, cy = r.y + r.h / 2, rad = 1.2 + v * (r.w / 2 - .6) * (.6 + .4 * a);
            const t = Math.round(v * 255); ctx.fillStyle = 'rgb(' + LUT[t * 3] + ',' + LUT[t * 3 + 1] + ',' + LUT[t * 3 + 2] + ')'; if (v > .15) { ctx.shadowColor = 'rgba(255,140,60,.7)'; ctx.shadowBlur = 5 * v; }
            ctx.beginPath(); ctx.arc(cx, cy, rad, 0, 7); ctx.fill(); ctx.shadowBlur = 0; }
          else { const sc = .82 + .18 * a, dx = r.w * (1 - sc) / 2, dy = r.h * (1 - sc) / 2; ctx.imageSmoothingEnabled = false;
            ctx.drawImage(c.imgs[k], r.x + dx, r.y + dy, r.w * sc, r.h * sc);
            ctx.strokeStyle = 'rgba(255,255,255,' + (.07 + .1 * c.energy[k]) + ')'; ctx.lineWidth = 1; ctx.strokeRect(r.x + dx + .5, r.y + dy + .5, r.w * sc - 1, r.h * sc - 1); }
          ctx.globalAlpha = 1;
        }
        // label
        ctx.textAlign = 'center'; const cx = c.x + c.cw / 2, ly = TOP + STACK + 24;
        ctx.font = '600 12px Geist, system-ui, sans-serif'; ctx.fillStyle = isSel ? '#FF8A3D' : isHov ? '#E8EDF5' : '#B9C3D3'; ctx.fillText(c.name, cx, ly);
        ctx.font = '400 10.5px "Geist Mono", ui-monospace, monospace'; ctx.fillStyle = '#6A778C'; ctx.fillText(c.shape, cx, ly + 15);
        if (has && c.stat) { ctx.fillStyle = '#97A3B8'; ctx.fillText(c.stat, cx, ly + 30); }
        if (has && c.ms !== null && c.ms !== undefined) { ctx.fillStyle = flowNow ? '#FFB45E' : '#C9A27A'; ctx.fillText(c.ms.toFixed(2) + ' ms', cx, ly + 45); }
        if (isSel || isHov) { ctx.strokeStyle = isSel ? 'rgba(255,138,61,.95)' : 'rgba(232,237,245,.35)'; ctx.lineWidth = isSel ? 1.5 : 1; rr(c.x - 7, TOP - 9, c.cw + 14, STACK + 18, 8); ctx.stroke(); }
      });
      if (!has) { ctx.textAlign = 'center'; ctx.font = '500 12px "Geist Mono", ui-monospace, monospace'; ctx.fillStyle = '#6A778C'; ctx.fillText('Awaiting input. Draw a digit to send a signal through the network.', Wd / 2, HT - 8); }
    }
    function rr(x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
    function drawOut(c, p, T, i) {
      const has = !!data, rowH = c.ch / 10, tx = c.x + 28, tw = c.cw - 28 - 44;
      for (let d = 0; d < 10; d++) {
        const y = c.y + d * rowH, mid = y + rowH / 2, a = has ? clamp01(p * 1.9 - d / 10 * .9) : 1, pr = has ? c.vals[d] : 0, win = has && d === data.win;
        ctx.globalAlpha = has ? Math.max(a, 0) : 1;
        ctx.textAlign = 'left'; ctx.font = (win ? '600 15px ' : '500 13px ') + '"Geist Mono", ui-monospace, monospace'; ctx.fillStyle = win ? '#FFB45E' : '#97A3B8'; ctx.fillText(String(d), c.x + 4, mid + 5);
        ctx.fillStyle = 'rgba(255,255,255,.06)'; rr(tx, mid - 4, tw, 8, 4); ctx.fill();
        const settle = ease((T - (i * .19 + .35)) / .6), L = Math.max(win ? 3 : 0, tw * pr * (has ? settle : 0));
        if (L > 0) { ctx.save(); if (win) { ctx.shadowColor = 'rgba(255,122,47,.9)'; ctx.shadowBlur = 14 * settle; const g = ctx.createLinearGradient(tx, 0, tx + tw, 0); g.addColorStop(0, '#FF7A2F'); g.addColorStop(1, '#FFD08A'); ctx.fillStyle = g; } else ctx.fillStyle = 'rgba(151,163,184,.55)'; rr(tx, mid - 4, L, 8, 4); ctx.fill(); ctx.restore(); }
        ctx.textAlign = 'right'; ctx.font = '400 10.5px "Geist Mono", ui-monospace, monospace'; ctx.fillStyle = win ? '#F5F8FC' : '#6A778C'; if (has) ctx.fillText(fmtPct(pr * (settle || 0)), c.x + c.cw, mid + 4);
        ctx.globalAlpha = 1;
      }
    }
    function colAt(ev) {
      const r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
      for (const c of cols) if (x >= c.x - 10 && x <= c.x + c.cw + 10 && y >= 0 && y <= HT) return { c, x, y };
      return null;
    }
    cv.addEventListener('pointermove', e => {
      const h = colAt(e); const k = h ? h.c.key : null;
      if (k !== hover) { hover = k; if (!anim) draw(); }
      if (h) { tip.hidden = false; tip.innerHTML = '<b>' + h.c.name + '</b> <span>' + h.c.shape + '</span>'; const wr = wrap.getBoundingClientRect(); tip.style.left = Math.min(wrap.clientWidth - 150, Math.max(4, e.clientX - wr.left + 12 + wrap.scrollLeft)) + 'px'; tip.style.top = Math.max(4, e.clientY - wr.top - 34) + 'px'; } else tip.hidden = true;
    });
    cv.addEventListener('pointerleave', () => { hover = null; tip.hidden = true; if (!anim) draw(); });
    cv.addEventListener('click', e => { const h = colAt(e); if (h) onSelect(h.c.key === 'input' ? 'input' : h.c.key); });
    let rt = 0; new ResizeObserver(() => { clearTimeout(rt); rt = setTimeout(() => { layout(); if (data) set(data); draw(); }, 60); }).observe(wrap);
    layout(); draw();
    return { set, play, draw, live, select: k => { selKey = k; if (!anim) draw(); }, onSelect: f => onSelect = f };
  })();

  // ---------------------------------------------------------------- layer inspector
  const LAYERS = [
    { key: 'input', name: 'Input', dims: [28, 28, 1], params: 0, desc: 'The 28 × 28 picture of the digit. Each of the 784 pixels is a number from 0 (empty) to 1 (full ink).' },
    { key: 'a1', name: 'Conv 1', dims: [26, 26, 16], params: 160, desc: 'Sixteen 3 × 3 filters slide over the picture. Each lights up where it finds a particular short edge or stroke direction.' },
    { key: 'a2', name: 'Conv 2', dims: [24, 24, 16], params: 2320, desc: 'Sixteen filters that combine the edges from Conv 1 into slightly longer lines, corners and curve pieces.' },
    { key: 'p1', name: 'Pool 1', dims: [12, 12, 16], params: 0, desc: 'Keeps the strongest response in each 2 × 2 block. The maps halve in size, so later filters see a wider part of the digit and small shifts matter less.' },
    { key: 'a3', name: 'Conv 3', dims: [10, 10, 32], params: 4640, desc: 'Thirty-two filters that combine the shapes so far into larger parts such as arcs, loops and crossings.' },
    { key: 'a4', name: 'Conv 4', dims: [8, 8, 32], params: 9248, desc: 'Thirty-two filters on the same scale that refine those parts into the pieces that separate one digit from another.' },
    { key: 'p2', name: 'Pool 2', dims: [4, 4, 32], params: 0, desc: 'Another 2 × 2 pooling. The digit is now summarized as 32 maps of 4 × 4 cells, 512 numbers in all.' },
    { key: 'h', name: 'Dense', dims: [128], params: 65664, desc: 'A fully connected layer. Each of its 128 units weighs all 512 features and reports how well the digit matches one learned combination. Shown as a grid of units.' },
    { key: 'out', name: 'Output', dims: [10], params: 1290, desc: 'Ten raw scores, one per digit, before they become probabilities. Higher means more evidence. Bars left of the center line are negative evidence.' },
    { key: 'evi', name: 'Evidence', dims: [28, 28], params: 0, desc: 'Which parts of the digit the answer depends on. Small patches are hidden one at a time, and the change in the answer\'s probability is measured.' }
  ];
  let layerKey = 'a1', acts = null, actsFor = null, evi = { for: null, map: null, running: false, pct: 0 };
  (function buildTabs() {
    LAYERS.forEach(L => {
      const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'tab'); b.textContent = L.name; b.dataset.k = L.key; b.setAttribute('aria-selected', L.key === layerKey);
      b.onclick = () => selectLayer(L.key); $('tabs').appendChild(b);
    });
  })();
  function selectLayer(k) { layerKey = k; [...$('tabs').children].forEach(x => x.setAttribute('aria-selected', x.dataset.k === k)); Pipe.select(k === 'evi' ? '' : k); renderInspect(); }
  Pipe.onSelect(selectLayer);

  function currentActs() { const r = results[selected]; if (!r) return null; if (actsFor !== r) { const f = NC.forward(models[0], r.cimg, true); acts = f; actsFor = r; } return acts; }
  function labFeed() { if (typeof Net !== 'undefined') Net.feed(); }
  function updateSignal(newReading) {
    const r = results[selected], a = currentActs();
    if (!r || !a) { Pipe.set(null); renderInspect(); labFeed(); return; }
    Pipe.set({ acts: a.acts, probs: a.probs, win: a.probs.indexOf(Math.max(...a.probs)), times: a.times });
    if (newReading) Pipe.play(false); else Pipe.draw();
    renderInspect(); labFeed();
  }
  function renderInspect() {
    const body = $('inspect-body'), L = LAYERS.find(l => l.key === layerKey), r = results[selected];
    const dim = L.dims.join(' × '), info = '<div class="layer-info"><h3>' + L.name + '</h3><p>' + L.desc + '</p><dl><dt>Output shape</dt><dd>' + dim + '</dd><dt>Learned values</dt><dd>' + (L.params ? L.params.toLocaleString('en-US') : 'none') + '</dd></dl></div>';
    if (L.key === 'evi') { renderEvidence(body, info, r); return; }
    body.innerHTML = '<div class="inside">' + info + '<div id="layer-view"></div></div>'; const vw = $('layer-view');
    if (!r) { vw.innerHTML = '<p class="muted">Draw a digit to see this layer respond.</p>'; return; }
    const a = currentActs(), A = a.acts;
    if (L.key === 'out') {
      const lg = a.logits, mx = Math.max(...lg.map(Math.abs)) || 1, top = lg.indexOf(Math.max(...lg)), box = document.createElement('div'); box.className = 'logits';
      lg.forEach((v, d) => { const row = document.createElement('div'), half = Math.abs(v) / mx * 50; row.className = 'lrow' + (d === top ? ' lead' : '');
        row.innerHTML = '<b>' + d + '</b><span class="tr"><span class="zero" style="left:50%"></span><span class="bar" style="left:' + (v >= 0 ? 50 : 50 - half) + '%;width:' + half + '%"></span></span><span class="v">' + v.toFixed(1) + '</span>'; box.appendChild(row); });
      vw.appendChild(box); return;
    }
    if (L.key === 'h') {
      const v = A.h, mx = Math.max(...v) || 1, c = document.createElement('canvas'); c.width = 16; c.height = 8; c.style.maxWidth = '640px'; c.style.aspectRatio = '2/1'; c.style.width = '100%'; c.style.imageRendering = 'pixelated'; c.style.borderRadius = '10px'; c.style.border = '1px solid var(--line-2)';
      const cx = c.getContext('2d'), id = cx.createImageData(16, 8);
      for (let i = 0; i < 128; i++) { const t = Math.round(v[i] / mx * 255); id.data[i * 4] = LUT[t * 3]; id.data[i * 4 + 1] = LUT[t * 3 + 1]; id.data[i * 4 + 2] = LUT[t * 3 + 2]; id.data[i * 4 + 3] = 255; }
      cx.putImageData(id, 0, 0); vw.appendChild(c);
      const act = Array.from(v).filter(x => x > 1e-6).length, p = document.createElement('p'); p.className = 'small muted'; p.style.marginTop = '10px'; p.textContent = act + ' of 128 units are active for this digit. The rest are exactly zero.'; vw.appendChild(p); return;
    }
    const [h, w, C] = L.dims, data = L.key === 'input' ? A.input : A[L.key], g = document.createElement('div'); g.className = 'maps'; g.style.setProperty('--cell', (C === 1 ? 240 : w <= 4 ? 68 : 76) + 'px');
    if (C === 1) g.style.gridTemplateColumns = 'minmax(0,280px)';
    let silent = 0;
    for (let ch = 0; ch < C; ch++) { const mx = L.key === 'input' ? 1 : chanMax(data, w, h, C, ch), cv = mapCanvas(data, w, h, C, ch, mx); cv.title = 'Filter ' + (ch + 1) + (mx <= 1e-6 ? ' (silent)' : ''); if (mx <= 1e-6) { cv.classList.add('silent'); silent++; } g.appendChild(cv); }
    vw.appendChild(g);
    if (C > 1) { const p = document.createElement('p'); p.className = 'small muted'; p.style.marginTop = '10px'; p.textContent = (C - silent) + ' of ' + C + ' filters respond to this digit. Each map is scaled to its own brightest cell.'; vw.appendChild(p); }
  }
  // occlusion sensitivity
  function renderEvidence(body, info, r) {
    body.innerHTML = '<div class="inside">' + info + '<div class="evi"><div><canvas id="evi-cv" width="28" height="28"></canvas><div class="progress" id="evi-prog"><i></i></div></div><div><p class="note" id="evi-text"></p><div class="lg"><span><i style="background:#FF8A3D"></i>Supports the answer</span><span><i style="background:#5EA8FF"></i>Argues against it</span><span><i style="background:#F5F8FC;border:1px solid var(--line-2)"></i>Digit strokes</span></div></div></div></div>';
    if (!r) { $('evi-text').textContent = 'Draw a digit to see which parts of it the answer depends on.'; $('evi-prog').hidden = true; return; }
    if (evi.for === r && evi.map) { paintEvidence(r); return; }
    $('evi-text').textContent = 'Measuring…'; evi = { for: r, map: null, running: true, pct: 0 }; const token = r;
    const cls = r.sum.digit, m0 = models[0], base = NC.forward(m0, r.cimg, false).probs[cls], acc = new Float32Array(784), cnt = new Float32Array(784), MS = 6, ST = 4, pos = [];
    for (let y = -2; y <= 24; y += ST) for (let x = -2; x <= 24; x += ST) pos.push([y, x]);
    let i = 0;
    const step = () => {
      if (evi.for !== token) return;
      const end = Math.min(pos.length, i + 6);
      for (; i < end; i++) {
        const [py, px] = pos[i], im = Float32Array.from(r.cimg);
        for (let y = py; y < py + MS; y++) for (let x = px; x < px + MS; x++) if (y >= 0 && y < 28 && x >= 0 && x < 28) im[y * 28 + x] = 0;
        const drop = base - NC.forward(m0, im, false).probs[cls];
        for (let y = py; y < py + MS; y++) for (let x = px; x < px + MS; x++) if (y >= 0 && y < 28 && x >= 0 && x < 28) { acc[y * 28 + x] += drop; cnt[y * 28 + x]++; }
      }
      const pg = document.querySelector('#evi-prog i'); if (pg) pg.style.width = (i / pos.length * 100) + '%';
      if (i < pos.length) setTimeout(step, 0);
      else { const map = new Float32Array(784); for (let k = 0; k < 784; k++) map[k] = cnt[k] ? acc[k] / cnt[k] : 0; evi.map = map; evi.running = false; evi.base = base; if (layerKey === 'evi' && results[selected] === token) paintEvidence(token); }
    };
    setTimeout(step, 20);
  }
  function paintEvidence(r) {
    const c = $('evi-cv'); if (!c) return; const cx = c.getContext('2d'), id = cx.createImageData(28, 28), map = evi.map; let mx = 0; for (const v of map) mx = Math.max(mx, Math.abs(v)); mx = mx || 1;
    for (let k = 0; k < 784; k++) {
      const ink = r.img28[k], t = Math.min(1, Math.abs(map[k]) / mx), col = map[k] >= 0 ? [255, 138, 61] : [94, 168, 255], a = Math.pow(t, .7) * .85;
      for (let j = 0; j < 3; j++) id.data[k * 4 + j] = Math.round(4 + ink * 240 * (1 - a * .5) + col[j] * a * (1 - ink * .35));
      id.data[k * 4 + 3] = 255;
    }
    cx.putImageData(id, 0, 0); const pg = $('evi-prog'); if (pg) pg.hidden = true;
    let top = 0, topK = 0; for (let k = 0; k < 784; k++) if (map[k] > top) { top = map[k]; topK = k; }
    const neg = Array.from(map).filter(v => v < -mx * .25).length;
    $('evi-text').textContent = 'Hiding the brightest orange patch lowers the probability of ' + r.sum.digit + ' by ' + (top * 100).toFixed(0) + ' percentage points, so the network leans on that part of the digit most.' + (neg > 12 ? ' Blue areas are parts that pull toward a different digit.' : ' No area pulls strongly toward another digit.');
  }

  // ---------------------------------------------------------------- static reporting sections
  function buildStatic() {
    const M = P.metrics, pc = x => (x * 100).toFixed(2) + '%', errs = x => Math.round((1 - x) * 10000);
    const rows = [['One network', M.single_mean], ['One network + shifted copies', M.single_tta], ['Three networks', M.ensemble], ['Three networks + shifted copies', M.ensemble_tta]];
    $('acc-table').innerHTML = '<thead><tr><th>Configuration</th><th class="r">Accuracy</th><th class="r">Errors</th></tr></thead><tbody>' + rows.map((r, i) => '<tr' + (i === 3 ? ' class="hl"' : '') + '><td>' + r[0] + '</td><td class="r">' + pc(r[1]) + '</td><td class="r">' + errs(r[1]) + '</td></tr>').join('') + '</tbody>';
    $('cal-table').innerHTML = '<thead><tr><th>Confidence at least</th><th class="r">Coverage</th><th class="r">Accuracy</th></tr></thead><tbody>' + P.calibration.map(c => '<tr><td>' + Math.round(c.threshold * 100) + '%</td><td class="r">' + (c.coverage * 100).toFixed(1) + '%</td><td class="r">' + (c.accuracy * 100).toFixed(2) + '%</td></tr>').join('') + '</tbody>';
    const cm = P.confusion; let html = '<div class="h"></div>'; for (let j = 0; j < 10; j++) html += '<div class="h">' + j + '</div>'; const pairs = [];
    for (let i = 0; i < 10; i++) { html += '<div class="h" style="aspect-ratio:1">' + i + '</div>'; for (let j = 0; j < 10; j++) { const v = cm[i][j], cls = i === j ? 'c d' : v ? 'c x' : 'c', st = i !== j && v ? ' style="opacity:' + Math.min(1, .45 + v / 8) + '"' : ''; html += '<div class="' + cls + '"' + st + ' title="True ' + i + ', read as ' + j + ': ' + v + '">' + (i === j ? '' : (v || '')) + '</div>'; if (i !== j && v) pairs.push([v, i, j]); } }
    $('cm').innerHTML = html; pairs.sort((a, b) => b[0] - a[0]);
    $('top-conf').textContent = 'Most common mix-ups: ' + pairs.slice(0, 3).map(p => 'a ' + p[1] + ' read as ' + p[2] + ' (' + p[0] + ' times)').join(', ') + '. ' + P.test_errors + ' of 10,000 digits are wrong in total.';
    $('pc').innerHTML = P.per_class.map((v, d) => '<div class="pc-row"><b>' + d + '</b><span class="track"><span class="fill" style="width:' + ((v - 0.97) / 0.03 * 100) + '%"></span></span><span class="n">' + (v * 100).toFixed(1) + '%</span></div>').join('') + '<p class="small muted">Bars start at 97% so the differences are visible.</p>';
    const arch = [['Input', '28×28', 1, 'in'], ['Conv 3×3', '26×26', 16], ['Conv 3×3', '24×24', 16], ['Max pool', '12×12', 16, 'pool'], ['Conv 3×3', '10×10', 32], ['Conv 3×3', '8×8', 32], ['Max pool', '4×4', 32, 'pool'], ['Dense', '128', 1, 'fc'], ['Output', '10', 1, 'fc']];
    $('arch').innerHTML = arch.map((a, i) => { const sz = a[1].split('×').map(Number), hh = sz.length === 2 ? Math.max(14, sz[0] * 2.4) : Math.max(14, Math.min(70, sz[0] / 2)), ww = Math.max(8, a[2] * 1.3 + (a[3] === 'fc' ? 6 : 0)); return (i ? '<span class="link"></span>' : '') + '<div class="blk ' + (a[3] || '') + '"><div class="shape" style="width:' + ww + 'px;height:' + hh + 'px"></div><b>' + a[0] + '</b><span class="mono">' + a[1] + (a[2] > 1 ? '×' + a[2] : '') + '</span></div>'; }).join('');
    const S2 = P.shapes, cnt = k => S2[k].reduce((a, b) => a * b, 1);
    $('params').innerHTML = '<thead><tr><th>Layer</th><th class="r">Learned values</th></tr></thead><tbody>' + [['Conv 1', 'c1w', 'c1b'], ['Conv 2', 'c2w', 'c2b'], ['Conv 3', 'c3w', 'c3b'], ['Conv 4', 'c4w', 'c4b'], ['Dense', 'f1w', 'f1b'], ['Output', 'f2w', 'f2b']].map(l => '<tr><td>' + l[0] + '</td><td class="r">' + (cnt(l[1]) + cnt(l[2])).toLocaleString('en-US') + '</td></tr>').join('') + '<tr class="hl"><td>One network</td><td class="r">' + P.nparams.toLocaleString('en-US') + '</td></tr><tr><td>Three networks</td><td class="r">' + (P.nparams * 3).toLocaleString('en-US') + '</td></tr></tbody>';
    const defs = [['Dataset', 'MNIST handwritten digits. 50,000 images for training, 10,000 for choosing the best epoch, 10,000 for the final test.'], ['Networks', 'Three copies with identical design and different random starting weights. Their probabilities are averaged.'], ['Optimizer', 'AdamW with a cosine learning rate schedule from 0.002 down to 0.00002, batches of 128, 20 epochs.'], ['Augmentation', 'Every training image is randomly rotated up to 15 degrees, scaled 85% to 115% in each direction, sheared, shifted by up to 2.5 pixels and sometimes thickened or thinned. This prepares the network for drawing styles beyond the originals.'], ['Regularization', 'Dropout in the convolution blocks and the dense layer, label smoothing of 5%, and weight decay.'], ['Weights in this page', 'Stored as 16-bit numbers. All accuracy figures were measured after this rounding.'], ['Runs where', 'In JavaScript in your browser tab. Nothing is sent to a server.']];
    $('train-defs').innerHTML = defs.map(d => '<dt>' + d[0] + '</dt><dd>' + d[1] + '</dd>').join('');
    $('model-desc').innerHTML = '<b>Fast</b> uses one network. <b>Accurate</b> averages all three, which removes errors that only one network makes. On the test set that is ' + pc(M.ensemble_tta) + ' with shifted copies against ' + pc(M.single_mean) + ' for one network.';
    $('hud-params').textContent = ND.metrics.nparams.toLocaleString('en-US') + ' visible weights';
    buildTested();
  }
  function buildTested() {
    const M = ND.metrics, st = ND.stress, pc1 = x => (x * 100).toFixed(1) + '%', rows = st.rows, clean = rows[0], thick = rows.find(r => r.name === 'Much thicker strokes');
    $('headline-nums').innerHTML = [[pc1(M.mlp_acc), 'Visible network on all 10,000 MNIST test digits, after the same cleanup the page applies'], [pc1(M.cnn_acc), 'High-accuracy CNN (3 networks, shifted copies) on the same digits'], [pc1(thick.mlpB) + ' / ' + pc1(thick.cnnN), 'Visible network / CNN when strokes are made much thicker'], ['Not measured', 'Accuracy on mouse, finger or stylus drawings by real people']].map(c => '<div class="panel"><b>' + c[0] + '</b><span>' + c[1] + '</span></div>').join('');
    const cols = [['mlpA', 'Visible network, plain training'], ['mlpB', 'Visible network, as shipped'], ['cnnE', 'CNN ensemble'], ['cnnN', 'CNN ensemble + stroke thinning']];
    $('stress-table').className = 'stress';
    $('stress-table').innerHTML = '<thead><tr><th>Drawing condition</th>' + cols.map(c => '<th class="r">' + c[1] + '</th>').join('') + '</tr></thead><tbody>' + rows.map(r => '<tr><td>' + r.name + '</td>' + cols.map(c => { const d = r[c[0]] - clean[c[0]], k = r === clean ? '' : d > -.011 ? 'ok' : d < -.1 ? 'bad' : ''; return '<td class="r ' + k + '">' + pc1(r[c[0]]) + '</td>'; }).join('') + '</tr>').join('') + '</tbody>';
    $('stress-note').textContent = 'n = ' + st.n + ' digits per row, so differences under about one point are noise. “As shipped” was trained with rotation, slant and stroke-width variation, which costs about one point on clean digits and gains up to 24 points on thick strokes. The CNN column ends with the thinning step described in the Guide.';
    const imgs = b64bytes(ND.gallery_imgs), g = $('gallery'); g.innerHTML = '';
    ND.gallery.forEach((e, i) => {
      const f = document.createElement('figure'), c = document.createElement('canvas'), cap = document.createElement('figcaption'); c.width = c.height = 28; const cx = c.getContext('2d'), id = cx.createImageData(28, 28);
      for (let k = 0; k < 784; k++) { const v = imgs[i * 784 + k]; id.data[k * 4] = id.data[k * 4 + 1] = id.data[k * 4 + 2] = v; id.data[k * 4 + 3] = 255; } cx.putImageData(id, 0, 0);
      cap.textContent = 'true ' + e.y + ' · CNN ' + e.cnn + (e.kind === 'cnn' ? ' ' + Math.round(e.cc * 100) + '%' : '') + ' · net ' + e.mlp; if (e.kind === 'mlp') f.className = 'mo';
      f.appendChild(c); f.appendChild(cap); g.appendChild(f);
    });
  }
  function b64bytes(str) { const t = atob(str), u = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) u[i] = t.charCodeAt(i); return u; }

  // ---------------------------------------------------------------- settings
  function seg(id, key, after) { const el = $(id); el.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; S[key] = b.dataset.v; [...el.children].forEach(x => x.setAttribute('aria-checked', x === b)); after && after(); recognize(); }); }
  function syncMode() { const m = S.mode === 'multi'; $('gap').disabled = !m; $('opt-gap').classList.toggle('disabled', !m); }
  seg('mode', 'mode', syncMode); seg('model', 'model');
  function sw(id, key, after) { $(id).onclick = () => { S[key] = !S[key]; $(id).setAttribute('aria-checked', S[key]); after && after(); if (key !== 'anim') recognize(); }; }
  sw('tta', 'tta'); sw('live', 'live', () => { if (!S.live && live) { clearTimeout(live); live = null; $('readout').classList.remove('stale'); } }); sw('boxes', 'boxes', render); sw('anim', 'anim');
  $('gap').oninput = e => { S.gap = +e.target.value; $('gap-v').textContent = S.gap + ' px'; recognize(); };
  $('minconf').oninput = e => { S.minconf = +e.target.value; $('minconf-v').textContent = S.minconf ? S.minconf + '%' : 'Off'; render(); };
  $('recognize-btn').onclick = () => { stopDemo(false); recognize(); };
  $('reset-settings').onclick = () => {
    S = Object.assign({}, DEFAULTS, { size: S.size });
    for (const [id, k] of [['mode', 'mode'], ['model', 'model'], ['engine', 'engine']]) [...$(id).children].forEach(b => b.setAttribute('aria-checked', b.dataset.v === S[k]));
    for (const k of ['tta', 'live', 'boxes', 'anim']) $(k).setAttribute('aria-checked', S[k]);
    $('gap').value = S.gap; $('gap-v').textContent = S.gap + ' px'; $('minconf').value = 0; $('minconf-v').textContent = 'Off'; syncMode(); recognize();
  };
  function curTheme() { return document.documentElement.getAttribute('data-theme') || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'); }
  function themeLabel() { $('theme-label').textContent = curTheme() === 'dark' ? 'Light mode' : 'Dark mode'; }
  $('theme').onclick = () => { const n = curTheme() === 'dark' ? 'light' : 'dark'; document.documentElement.setAttribute('data-theme', n); try { localStorage.setItem('nc-theme', n); } catch (e) {} themeLabel(); };
  matchMedia('(prefers-color-scheme: light)').addEventListener && matchMedia('(prefers-color-scheme: light)').addEventListener('change', themeLabel);

  // ---------------------------------------------------------------- start
  buildStatic(); themeLabel(); syncMode(); renderTally();
  const st = $('status'); st.textContent = 'Model ready'; st.className = 'pill good';
  $('hud-status').className = 'chip live'; $('hud-status').innerHTML = '<i></i><b>Model ready</b>';
  redrawInk(); paintView(); render(false);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => Pipe.draw());
  setTimeout(startDemo, 500);
  window.NCApp = { models, LUT, current: () => { const r = results[selected]; return r ? { r, f: currentActs() } : null; }, result: () => results[selected] || null, refreshMlp, getEngine: () => S.engine, animOn };
  window.__nc = { recognize, results: () => results, S: () => S, loadSample, selectLayer };
})();
