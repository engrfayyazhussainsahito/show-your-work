/* The visible network: 196 pixels -> 24 hidden neurons -> 10 outputs, drawn as the thing that answers.
   One set of weights serves every view: reading your handwriting, walking through it step by step, learning from scratch,
   and being taught from your own drawings. Everything drawn is a real number from this network. */
const Net = (function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const D = NETDATA, NI = D.ni, NH = D.nh, NO = D.no, GAIN = D.gain, SIDE = 14, HALF = NH / 2;
  const OR = '255,122,47', BL = '94,168,255', TL = '78,227,178';
  const clamp01 = v => Math.min(1, Math.max(0, v)), ease = u => 1 - Math.pow(1 - clamp01(u), 3);
  const fmt = (v, d = 2) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
  const pct = p => (p * 100).toFixed(p > .995 ? 1 : 0) + '%';
  const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const rnd = (i, j) => { const s = Math.sin(i * 12.9898 + j * 78.233) * 43758.5453; return s - Math.floor(s); };
  const maxAbs = a => { let m = 1e-9; for (let i = 0; i < a.length; i++) { const v = Math.abs(a[i]); if (v > m) m = v; } return m; };
  const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches || (window.NCApp && NCApp.animOn && !NCApp.animOn());
  const b64 = s => { const t = atob(s), u = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) u[i] = t.charCodeAt(i); return u; };
  function unrle(s, n) { const t = atob(s), out = new Uint8Array(n); let o = 0; for (let i = 0; i < t.length;) { const c = t.charCodeAt(i++); if (c === 0) o += t.charCodeAt(i++); else out[o++] = c; } return out; }
  const TR = unrle(D.train, D.ntr * NI), YTR = b64(D.ytr), TE = unrle(D.test, D.nte * NI), YTE = b64(D.yte), NTR = D.ntr, NTE = D.nte;
  const LUT = NCApp.LUT;

  // ---------------------------------------------------------------- the network
  const W = { W1: new Float32Array(NH * NI), b1: new Float32Array(NH), W2: new Float32Array(NO * NH), b2: new Float32Array(NO) };
  const PRE = { W1: Float32Array.from(D.pre.W1), b1: Float32Array.from(D.pre.b1), W2: Float32Array.from(D.pre.W2), b2: Float32Array.from(D.pre.b2) };
  const snap = () => ({ W1: W.W1.slice(), b1: W.b1.slice(), W2: W.W2.slice(), b2: W.b2.slice() });
  const restore = s => { W.W1.set(s.W1); W.b1.set(s.b1); W.W2.set(s.W2); W.b2.set(s.b2); };
  const mkState = () => ({ x: new Float32Array(NI), zh: new Float32Array(NH), h: new Float32Array(NH), z: new Float32Array(NO), p: new Float32Array(NO), dz: new Float32Array(NO), dh: new Float32Array(NH), y: 0, idx: 0, src: 'draw' });
  function forward(x, o) {
    for (let j = 0; j < NH; j++) { let s = W.b1[j]; const b = j * NI; for (let i = 0; i < NI; i++) s += W.W1[b + i] * x[i]; o.zh[j] = s; o.h[j] = Math.tanh(s); }
    let mx = -1e9; for (let k = 0; k < NO; k++) { let s = W.b2[k]; const b = k * NH; for (let j = 0; j < NH; j++) s += W.W2[b + j] * o.h[j]; o.z[k] = s; if (s > mx) mx = s; }
    let sum = 0; for (let k = 0; k < NO; k++) { o.p[k] = Math.exp(o.z[k] - mx); sum += o.p[k]; } for (let k = 0; k < NO; k++) o.p[k] /= sum;
  }
  function grads(o) {
    for (let k = 0; k < NO; k++) o.dz[k] = o.p[k] - (k === o.y ? 1 : 0);
    for (let j = 0; j < NH; j++) { let s = 0; for (let k = 0; k < NO; k++) s += W.W2[k * NH + j] * o.dz[k]; o.dh[j] = s * (1 - o.h[j] * o.h[j]); }
  }
  function sgd(o, lr) {
    for (let k = 0; k < NO; k++) { const b = k * NH; for (let j = 0; j < NH; j++) W.W2[b + j] -= lr * o.dz[k] * o.h[j]; W.b2[k] -= lr * o.dz[k]; }
    for (let j = 0; j < NH; j++) { const b = j * NI, g = lr * o.dh[j]; for (let i = 0; i < NI; i++) W.W1[b + i] -= g * o.x[i]; W.b1[j] -= g; }
  }
  const scratch = mkState();
  function pool14(img28, out) { out = out || new Float32Array(NI); for (let by = 0; by < SIDE; by++) for (let bx = 0; bx < SIDE; bx++) { const y = by * 2, x = bx * 2; out[by * SIDE + bx] = (img28[y * 28 + x] + img28[y * 28 + x + 1] + img28[(y + 1) * 28 + x] + img28[(y + 1) * 28 + x + 1]) / 4 * GAIN; } return out; }
  function predict(img28) { pool14(img28, scratch.x); forward(scratch.x, scratch); return Array.from(scratch.p); }

  // ---------------------------------------------------------------- state
  const O = mkState();                 // exact numbers for what is on screen
  const DV = { x: new Float32Array(NI), h: new Float32Array(NH), p: new Float32Array(NO) };   // eased copies for drawing
  let mode = 'read', visible = true, raf = 0, hasDrawing = false, other = null, flowUntil = 0, sel = null, hover = null, kb = null;
  let story = null, teachAnim = null, teachMsg = '', undo = [], lastInspAt = 0, lastLiveSay = 0, sayT = 0;
  const L = { step: 0, loss: Math.log(10), acc: .1, testAcc: .1, hist: [], lr: .05, order: [], pos: 0, running: false, speed: 'normal', anim: null, oneShot: false, touched: false, lastStat: 0 };
  const hIns = Array.from({ length: NH }, () => { const c = document.createElement('canvas'); c.width = c.height = SIDE; return c; });

  function buildInsets() {
    for (let j = 0; j < NH; j++) {
      const ix = hIns[j].getContext('2d'), id = ix.createImageData(SIDE, SIDE); let m = 1e-9; for (let i = 0; i < NI; i++) m = Math.max(m, Math.abs(W.W1[j * NI + i]));
      for (let i = 0; i < NI; i++) { const w = W.W1[j * NI + i] / m, t = Math.abs(w), col = w > 0 ? [255, 122, 47] : [94, 168, 255]; for (let c = 0; c < 3; c++) id.data[i * 4 + c] = 10 + (col[c] - 10) * Math.pow(t, .8); id.data[i * 4 + 3] = 255; }
      ix.putImageData(id, 0, 0);
    }
  }
  function weightsChanged(refresh) { buildInsets(); forward(O.x, O); if (O.src === 'train') grads(O); if (refresh && window.NCApp && NCApp.refreshMlp) NCApp.refreshMlp(); }
  function loadPre() { restore(PRE); undo = []; L.step = 0; L.loss = Math.log(10); L.hist = []; L.testAcc = evalTest(); teachMsg = ''; weightsChanged(true); stats(); note(); }
  function randomize() {
    const r = rng(1 + (Math.random() * 1e6 | 0)), g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2831853 * r());
    for (let i = 0; i < W.W1.length; i++) W.W1[i] = g() * Math.sqrt(1 / NI); for (let i = 0; i < W.W2.length; i++) W.W2[i] = g() * Math.sqrt(1 / NH); W.b1.fill(0); W.b2.fill(0);
    undo = []; L.step = 0; L.loss = Math.log(10); L.acc = .1; L.hist = []; L.order = shuffle(); L.pos = 0; L.anim = null; L.testAcc = evalTest(); pushHist(); teachMsg = ''; weightsChanged(true); stats(); note();
  }
  function evalTest() { const o = mkState(), x = new Float32Array(NI); let ok = 0; for (let n = 0; n < NTE; n++) { for (let i = 0; i < NI; i++) x[i] = TE[n * NI + i] / 255 * GAIN; forward(x, o); let b = 0; for (let k = 1; k < NO; k++) if (o.p[k] > o.p[b]) b = k; if (b === YTE[n]) ok++; } return ok / NTE; }
  function pushHist() { L.hist.push({ s: L.step, loss: L.loss, acc: L.testAcc }); if (L.hist.length > 600) L.hist = L.hist.filter((_, i) => i % 2 === 0); }
  function shuffle() { const a = Array.from({ length: NTR }, (_, i) => i), r = rng(L.step + 99); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  function nextIdx() { if (L.pos >= L.order.length) { L.order = shuffle(); L.pos = 0; } return L.order[L.pos++]; }
  function loadTrain(idx) { O.idx = idx; O.y = YTR[idx]; O.src = 'train'; for (let i = 0; i < NI; i++) O.x[i] = TR[idx * NI + i] / 255 * GAIN; forward(O.x, O); grads(O); }
  function applyStep() {
    sgd(O, L.lr); const ll = -Math.log(Math.max(1e-9, O.p[O.y])); let b = 0; for (let k = 1; k < NO; k++) if (O.p[k] > O.p[b]) b = k;
    L.loss = L.step ? L.loss * .98 + ll * .02 : ll; L.acc = L.step ? L.acc * .98 + (b === O.y ? 1 : 0) * .02 : (b === O.y ? 1 : 0); L.step++; L.touched = true;
  }

  // ---------------------------------------------------------------- canvases and layout
  const hcv = $('hg'), ctx = hcv.getContext('2d'), hwrap = $('hg-wrap'), gcv = $('hgrid'), gctx = gcv.getContext('2d');
  let hW = 700, hH = 440, dpr = 1, vert = false, lay = {}, field = null;
  function layout() {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = hwrap.clientWidth || 640; vert = cw < 640;
    hW = vert ? cw : Math.max(cw, 600); hH = vert ? 540 : Math.max(hwrap.clientHeight || 440, 340);
    hcv.style.width = hW + 'px'; hcv.style.height = hH + 'px'; hcv.width = Math.round(hW * dpr); hcv.height = Math.round(hH * dpr);
    const pix = [], hid = [], out = []; let cell, gx, gy, ts;
    if (!vert) {
      cell = Math.min(9, Math.floor((hH - 120) / SIDE)); gx = 24; gy = (hH - SIDE * cell) / 2 + 8;
      const sp = (hH - 116) / (HALF - 1); ts = Math.min(26, sp - 4); const x0 = hW * .40;
      for (let j = 0; j < NH; j++) hid.push({ x: x0 + (j < HALF ? 0 : ts + 12), y: 58 + (j % HALF) * sp });
      for (let k = 0; k < NO; k++) out.push({ x: hW * .78, y: 58 + k * (hH - 116) / (NO - 1) });
    } else {
      cell = Math.min(9, Math.floor((hW - 40) / SIDE)); gx = (hW - SIDE * cell) / 2; gy = 50; ts = Math.min(24, (hW - 24) / HALF - 4);
      const rowW = HALF * (ts + 4), rx = (hW - rowW) / 2 + (ts + 4) / 2, y0 = gy + SIDE * cell + 96;
      for (let j = 0; j < NH; j++) hid.push({ x: rx + (j % HALF) * (ts + 4), y: y0 + (j < HALF ? 0 : ts + 6) });
      for (let k = 0; k < NO; k++) out.push({ x: 22 + k * (hW - 44) / (NO - 1), y: hH - 78 });
    }
    for (let i = 0; i < NI; i++) pix.push({ x: gx + (i % SIDE) * cell + cell / 2, y: gy + Math.floor(i / SIDE) * cell + cell / 2 });
    lay = { cell, gx, gy, ts, pix, hid, out };
  }

  // ---------------------------------------------------------------- drawing helpers
  function line(x0, y0, x1, y1, rgb, a, w) { ctx.strokeStyle = 'rgba(' + rgb + ',' + a + ')'; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); }
  function pulse(x0, y0, x1, y1, t, rgb, a, r) {
    if (!(t > 0 && t < 1)) return;
    const x = x0 + (x1 - x0) * t, y = y0 + (y1 - y0) * t, t2 = Math.max(0, t - .14), xs = x0 + (x1 - x0) * t2, ys = y0 + (y1 - y0) * t2;
    const g = ctx.createLinearGradient(xs, ys, x, y); g.addColorStop(0, 'rgba(' + rgb + ',0)'); g.addColorStop(1, 'rgba(' + rgb + ',' + a + ')');
    ctx.strokeStyle = g; ctx.lineWidth = r * 1.3; ctx.beginPath(); ctx.moveTo(xs, ys); ctx.lineTo(x, y); ctx.stroke();
    ctx.fillStyle = 'rgba(255,240,220,' + a + ')'; ctx.shadowColor = 'rgba(' + rgb + ',.9)'; ctx.shadowBlur = 8; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.shadowBlur = 0;
  }
  function label(txt, x, y, o) { o = o || {}; ctx.textAlign = o.align || 'left'; ctx.font = (o.w || 400) + ' ' + (o.s || 11) + 'px ' + (o.mono ? '"Geist Mono", ui-monospace, monospace' : 'Geist, system-ui, sans-serif'); ctx.fillStyle = o.c || '#97A3B8'; ctx.fillText(txt, x, y); }
  function rrect(x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }

  // ---------------------------------------------------------------- the scene
  function scene(now) {
    const clock = now / 1000, still = reduced(), drawMode = O.src === 'draw';
    let r1 = 1, r2 = 1, rO = 1, f1 = null, f2 = null, bw = null, pB2 = 0, pB1 = 0, pL = 0, caption = null, capCol = '#FFB45E';
    const cyc = (clock % 2.4) / 2.4;
    if (mode === 'learn') {
      let u = null; if (L.anim) u = clamp01((now - L.anim.t0) / L.anim.dur); else if (L.running && (L.speed === 'fast' || L.speed === 'turbo')) u = (clock * .75) % 1;
      const ph = (a, b) => u === null ? 1 : clamp01((u - a) / (b - a)), pP1 = ph(.08, .40), pP2 = ph(.40, .62);
      const quick = L.speed === 'fast' || L.speed === 'turbo'; r1 = quick ? 1 : pP1; r2 = quick ? 1 : pP2; rO = r2; pL = quick ? 0 : ph(.62, .72); pB2 = L.anim ? ph(.72, .84) : 0; pB1 = L.anim ? ph(.84, .98) : 0;
      if (u !== null) { f1 = o => (pP1 - o * .3) / .7; f2 = o => (pP2 - o * .3) / .7; }
      if (L.anim) { bw = { dz: O.dz, dh: O.dh }; caption = u < .4 ? 'forward: pixels to hidden neurons' : u < .62 ? 'forward: hidden neurons to outputs' : u < .72 ? 'compare with the true label' : u < .84 ? 'backward: error to hidden neurons' : 'backward: nudge every weight'; capCol = u > .7 ? '#4EE3B2' : '#FFB45E'; }
    } else if (story) {
      const el = (now - story.t0) / 1500, u = still ? 1 : clamp01(el), s = story.step;
      r1 = s === 0 ? 0 : s === 1 ? ease(u) : 1; r2 = s <= 1 ? 0 : s === 2 ? ease(u) : 1; rO = r2; pL = s === 3 ? ease(u) : 0;
      if (!still && s === 1 && el < 1.3) f1 = o => (el - o * .3) / .7; if (!still && s === 2 && el < 1.3) f2 = o => (el - o * .3) / .7;
      caption = story.title; capCol = '#FFB45E';
    } else if (hasDrawing && now < flowUntil && !still) { f1 = o => (cyc - o * .12) / .42; f2 = o => (cyc - .5 - o * .12) / .42; }
    if (teachAnim) { const u = clamp01((now - teachAnim.t0) / 1700); if (u >= 1) teachAnim = null; else { bw = teachAnim; pB2 = clamp01(u / .5); pB1 = clamp01((u - .4) / .55); caption = 'teaching: the error flows backward and nudges the weights'; capCol = '#4EE3B2'; } }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, hW, hH);
    const x = DV.x, h = DV.h, p = DV.p, fl = sel || hover || kb, act = fl && fl.layer === 'h' ? fl.i : -1, actO = fl && fl.layer === 'o' ? fl.i : -1;
    const wm1 = maxAbs(W.W1), wm2 = maxAbs(W.W2), dim = hasDrawing || mode === 'learn' ? 1 : .55, T = lay;

    // funnel from the plate into the 7x7... 14x14 grid
    const gw = SIDE * T.cell; let a0, a1;
    if (!vert) { a0 = Math.max(0, field ? field.y0 / 480 * hH : hH * .2); a1 = Math.min(hH, field ? (field.y0 + field.h) / 480 * hH : hH * .8); }
    else { a0 = Math.max(0, field ? field.x0 / 640 * hW : hW * .2); a1 = Math.min(hW, field ? (field.x0 + field.w) / 640 * hW : hW * .8); }
    const on = (hasDrawing || mode === 'learn') ? 1 : 0, fa = mode === 'learn' ? 0 : on;
    const gr = vert ? ctx.createLinearGradient(0, 0, 0, T.gy) : ctx.createLinearGradient(0, 0, T.gx, 0); gr.addColorStop(0, 'rgba(' + OR + ',0)'); gr.addColorStop(1, 'rgba(' + OR + ',' + (fa ? .16 : .05) + ')');
    ctx.fillStyle = gr; ctx.beginPath();
    if (!vert) { ctx.moveTo(0, a0); ctx.lineTo(T.gx, T.gy); ctx.lineTo(T.gx, T.gy + gw); ctx.lineTo(0, a1); } else { ctx.moveTo(a0, 0); ctx.lineTo(T.gx, T.gy); ctx.lineTo(T.gx + gw, T.gy); ctx.lineTo(a1, 0); }
    ctx.closePath(); ctx.fill();
    if (!vert) { line(0, a0, T.gx, T.gy, OR, fa ? .4 : .15, 1); line(0, a1, T.gx, T.gy + gw, OR, fa ? .4 : .15, 1); } else { line(a0, 0, T.gx, T.gy, OR, fa ? .4 : .15, 1); line(a1, 0, T.gx + gw, T.gy, OR, fa ? .4 : .15, 1); }

    // lit connections, pixels to hidden (only the contributions that matter; the tiles show every weight)
    let cm1 = 1e-9, cm2 = 1e-9; const c1 = [];
    for (let j = 0; j < NH; j++) { const b = j * NI; for (let i = 0; i < NI; i++) { if (x[i] < .04) continue; const c = x[i] * W.W1[b + i], a = Math.abs(c); if (a > cm1) cm1 = a; c1.push([i, j, c]); } }
    for (let k = 0; k < NO; k++) for (let j = 0; j < NH; j++) cm2 = Math.max(cm2, Math.abs(h[j] * W.W2[k * NH + j]));
    let drawn1 = c1.filter(e => Math.abs(e[2]) > cm1 * .16 || e[1] === act); if (drawn1.length > 700) { drawn1.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2])); drawn1 = drawn1.slice(0, 700); }
    const p1 = [], p2 = [];
    for (const [i, j, c] of drawn1) {
      const lit = clamp01(Math.abs(c) / cm1); let f = 1; if (act >= 0) f = j === act ? 2.4 : .25; else if (actO >= 0) f = .5;
      line(T.pix[i].x, T.pix[i].y, T.hid[j].x, T.hid[j].y, c > 0 ? OR : BL, Math.min(.95, (.05 + .55 * lit) * f * r1), .35 + 1.3 * lit);
      if (lit > .3) p1.push([i, j, c, lit]);
    }
    const wmax2 = wm2;
    for (let k = 0; k < NO; k++) for (let j = 0; j < NH; j++) {
      const w = W.W2[k * NH + j], aw = Math.abs(w) / wmax2, c = h[j] * w, lit = clamp01(Math.abs(c) / cm2); let f = 1; if (actO >= 0) f = k === actO ? 2.3 : .25; else if (act >= 0) f = j === act ? 2.3 : .25;
      line(T.hid[j].x, T.hid[j].y, T.out[k].x, T.out[k].y, w > 0 ? OR : BL, Math.min(.95, (.03 + .14 * aw * dim + .6 * lit * r2) * f * Math.max(.35, r2)), .35 + 1.0 * aw + 1.6 * lit * r2);
      if (lit > .3) p2.push([j, k, c, lit]);
    }
    if (bw) {
      let gm1 = 1e-9, gm2 = 1e-9; for (let j = 0; j < NH; j++) { for (let i = 0; i < NI; i++) if (x[i] > .04) gm1 = Math.max(gm1, Math.abs(bw.dh[j] * x[i])); for (let k = 0; k < NO; k++) gm2 = Math.max(gm2, Math.abs(bw.dz[k] * h[j])); }
      const q2 = [], q1 = [];
      for (let k = 0; k < NO; k++) for (let j = 0; j < NH; j++) { const g = Math.abs(bw.dz[k] * h[j]) / gm2; if (g > .3) { q2.push([j, k, g]); if (pB2 > 0 && pB2 < 1) line(T.hid[j].x, T.hid[j].y, T.out[k].x, T.out[k].y, TL, .7 * g * Math.sin(Math.PI * pB2), .8 + 2.2 * g); } }
      for (let j = 0; j < NH; j++) for (let i = 0; i < NI; i++) { if (x[i] < .04) continue; const g = Math.abs(bw.dh[j] * x[i]) / gm1; if (g > .45) { q1.push([i, j, g]); if (pB1 > 0 && pB1 < 1) line(T.pix[i].x, T.pix[i].y, T.hid[j].x, T.hid[j].y, TL, .7 * g * Math.sin(Math.PI * pB1), .8 + 1.8 * g); } }
      if (!still) { for (const [j, k, g] of q2.slice(0, 50)) pulse(T.out[k].x, T.out[k].y, T.hid[j].x, T.hid[j].y, (pB2 - rnd(k, j) * .3) / .7, TL, .9 * g, 1.6 + 1.6 * g); for (const [i, j, g] of q1.slice(0, 110)) pulse(T.hid[j].x, T.hid[j].y, T.pix[i].x, T.pix[i].y, (pB1 - rnd(i, j) * .3) / .7, TL, .9 * g, 1.3 + 1.3 * g); }
    }
    if (f1) {
      for (let r = 0; r < SIDE; r += 2) { let m = 0; for (let c = 0; c < SIDE; c++) m = Math.max(m, x[r * SIDE + c], x[(r + 1) * SIDE + c]); if (m < .05) continue; const fr = (r + 1) / SIDE; if (!vert) pulse(0, a0 + (a1 - a0) * fr, T.gx, T.gy + gw * fr, f1(fr * .4) * 1.0, OR, .8, 2); else pulse(a0 + (a1 - a0) * fr, 0, T.gx + gw * fr, T.gy, f1(fr * .4), OR, .8, 2); }
      for (const [i, j, c, lit] of p1.slice(0, 160)) pulse(T.pix[i].x, T.pix[i].y, T.hid[j].x, T.hid[j].y, f1(rnd(i, j)), c > 0 ? OR : BL, .95 * lit, 1.4 + 1.6 * lit);
    }
    if (f2) for (const [j, k, c, lit] of p2.slice(0, 80)) pulse(T.hid[j].x, T.hid[j].y, T.out[k].x, T.out[k].y, f2(rnd(j, k)), c > 0 ? OR : BL, .95 * lit, 1.6 + 1.8 * lit);

    // input pixels
    const cell = T.cell;
    for (let i = 0; i < NI; i++) { const v = clamp01(x[i] / GAIN), g = Math.round(28 + v * 227); ctx.fillStyle = 'rgb(' + g + ',' + g + ',' + g + ')'; ctx.fillRect(T.pix[i].x - cell / 2 + .5, T.pix[i].y - cell / 2 + .5, cell - 1, cell - 1); }
    ctx.strokeStyle = 'rgba(255,170,100,.55)'; ctx.lineWidth = 1; ctx.strokeRect(T.gx + .5, T.gy + .5, gw - 1, gw - 1);

    // hidden neurons: each tile is the 14x14 weight image that neuron applies; border and glow show its activation
    const ts = T.ts;
    for (let j = 0; j < NH; j++) {
      const n = T.hid[j], a = h[j] * r1, isH = hover && hover.layer === 'h' && hover.i === j, flash = teachAnim && bw ? Math.abs(bw.dh[j]) / maxAbs(bw.dh) * Math.sin(Math.PI * clamp01(pB1)) : 0;
      ctx.save(); ctx.imageSmoothingEnabled = false; if (Math.abs(a) > .25) { ctx.shadowColor = 'rgba(' + (a > 0 ? OR : BL) + ',' + Math.min(.9, Math.abs(a)) + ')'; ctx.shadowBlur = 14 * Math.abs(a); }
      ctx.drawImage(hIns[j], n.x - ts / 2, n.y - ts / 2, ts, ts); ctx.restore();
      ctx.strokeStyle = flash > .1 ? 'rgba(' + TL + ',' + Math.min(1, .4 + flash) + ')' : 'rgba(' + (a >= 0 ? OR : BL) + ',' + (.28 + .72 * Math.abs(a)) + ')'; ctx.lineWidth = 1 + 2.2 * Math.max(Math.abs(a), flash); ctx.strokeRect(n.x - ts / 2 - .5, n.y - ts / 2 - .5, ts + 1, ts + 1);
      if (act === j || isH) { ctx.strokeStyle = '#F5F8FC'; ctx.lineWidth = 1.5; ctx.strokeRect(n.x - ts / 2 - 3, n.y - ts / 2 - 3, ts + 6, ts + 6); }
    }
    // outputs
    const big = hasDrawing || mode === 'learn' ? O.p.indexOf(Math.max(...O.p)) : -1;
    for (let k = 0; k < NO; k++) {
      const n = T.out[k], pk = p[k] * rO, isP = k === big && rO > .9, isT = mode === 'learn' && O.src === 'train' && O.y === k, t = Math.round(clamp01(pk) * 255);
      ctx.fillStyle = 'rgb(' + LUT[t * 3] + ',' + LUT[t * 3 + 1] + ',' + LUT[t * 3 + 2] + ')';
      if (pk > .25) { ctx.shadowColor = 'rgba(' + OR + ',.8)'; ctx.shadowBlur = 16 * pk; } ctx.beginPath(); ctx.arc(n.x, n.y, 11, 0, 7); ctx.fill(); ctx.shadowBlur = 0;
      ctx.strokeStyle = isP ? 'rgba(' + OR + ',1)' : 'rgba(151,163,184,.5)'; ctx.lineWidth = isP ? 2 : 1; ctx.beginPath(); ctx.arc(n.x, n.y, 11, 0, 7); ctx.stroke();
      if (isT && pL > 0) { ctx.setLineDash([3, 3]); ctx.strokeStyle = 'rgba(' + TL + ',' + pL + ')'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(n.x, n.y, 16, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
      if (actO === k || (hover && hover.layer === 'o' && hover.i === k)) { ctx.strokeStyle = '#F5F8FC'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(n.x, n.y, 18, 0, 7); ctx.stroke(); }
      label(String(k), n.x, n.y + 4, { align: 'center', mono: 1, w: 500, s: 12, c: pk > .55 ? '#0b0f16' : '#E8EDF5' });
      if (!vert) {
        ctx.fillStyle = 'rgba(255,255,255,.07)'; rrect(n.x + 20, n.y - 4, 56, 8, 4); ctx.fill();
        if (pk > .002) { ctx.fillStyle = isP ? '#FF8A3D' : 'rgba(151,163,184,.6)'; rrect(n.x + 20, n.y - 4, Math.max(3, 56 * pk), 8, 4); ctx.fill(); }
        label((pk * 100).toFixed(0) + '%', n.x + 82, n.y + 4, { mono: 1, s: 10.5, c: isP ? '#F5F8FC' : '#6A778C' });
      } else label((pk * 100).toFixed(0), n.x, n.y + 26, { align: 'center', mono: 1, s: 10, c: isP ? '#F5F8FC' : '#6A778C' });
    }
    // titles
    const title = (a, b, x0, y0) => { label(a, x0, y0, { w: 600, s: 12, c: '#B9C3D3' }); label(b, x0, y0 + 14, { mono: 1, s: 10.5, c: '#6A778C' }); };
    if (!vert) {
      title('Input  ·  14×14', '196 numbers, 0 to 2', T.gx, 26); title('Hidden  ·  24 neurons', 'tile = weights it applies', T.hid[0].x - 10, 26); title('Output  ·  10 digits', 'softmax probability', T.out[0].x - 11, 26);
    } else {
      label('Input  ·  14×14 numbers', 16, 24, { w: 600, s: 12, c: '#B9C3D3' }); label('Hidden  ·  24 neurons (tile = its weights)', 16, T.hid[0].y - ts / 2 - 14, { w: 600, s: 12, c: '#B9C3D3' }); label('Output  ·  10 digits, % shown below', 16, T.out[0].y - 36, { w: 600, s: 12, c: '#B9C3D3' });
    }
    if (mode === 'learn' && O.src === 'train') { const yy = !vert ? T.gy + gw + 20 : 40; if (!vert) { label('digit #' + (O.idx + 1) + '  ·  label ' + O.y, T.gx, yy, { mono: 1, s: 11, c: '#97A3B8' }); if (pL > 0) label('loss ' + (-Math.log(Math.max(1e-9, O.p[O.y]))).toFixed(2), T.gx, yy + 16, { mono: 1, s: 11, c: 'rgba(' + TL + ',' + pL + ')' }); } }
    // caption
    if (!caption) {
      if (hasDrawing && mode === 'read') { caption = 'this network says ' + big + ' (' + pct(O.p[big]) + ')'; if (other) caption += '   ·   high-accuracy CNN says ' + other.sum.digit + ' (' + pct(other.sum.conf) + ')'; }
      else if (mode === 'learn') caption = L.running || L.anim ? '' : 'press Start learning, or Step one digit';
      else caption = 'draw on the plate: your strokes flow through these neurons live';
      capCol = hasDrawing ? '#FFB45E' : '#6A778C';
    }
    if (caption) { const parts = vert ? caption.split(/\s{3}·\s{3}/) : [caption]; if (parts.length === 1 && vert && caption.length > 40) { const m = caption.lastIndexOf(' ', 40); parts.splice(0, 1, caption.slice(0, m), caption.slice(m + 1)); } parts.forEach((ln, i) => label(ln, hW / 2, hH - 12 - (parts.length - 1 - i) * 15, { align: 'center', mono: 1, s: 11, c: capCol })); }
  }

  // ---------------------------------------------------------------- the plate overlay (grid over your drawing, or the training digit)
  function plate() {
    gctx.clearRect(0, 0, 640, 480);
    if (mode === 'learn') {
      gctx.fillStyle = '#04060A'; gctx.fillRect(0, 0, 640, 480); const s = 24, x0 = (640 - SIDE * s) / 2, y0 = (480 - SIDE * s) / 2 - 8;
      for (let i = 0; i < NI; i++) { const g = Math.round(24 + clamp01(O.x[i] / GAIN) * 231); gctx.fillStyle = 'rgb(' + g + ',' + g + ',' + g + ')'; gctx.fillRect(x0 + (i % SIDE) * s, y0 + Math.floor(i / SIDE) * s, s - 1, s - 1); }
      gctx.strokeStyle = 'rgba(255,170,100,.6)'; gctx.lineWidth = 1.5; gctx.strokeRect(x0 - 1, y0 - 1, SIDE * s + 1, SIDE * s + 1);
      gctx.fillStyle = '#97A3B8'; gctx.font = '500 15px "Geist Mono", monospace'; gctx.textAlign = 'center'; gctx.fillText('training digit #' + (O.idx + 1) + '  ·  true label ' + O.y, 320, y0 + SIDE * s + 30);
      return;
    }
    if (!hasDrawing || !field) return;
    const f = field, cw = f.w / SIDE, ch = f.h / SIDE;
    for (let by = 0; by < SIDE; by++) for (let bx = 0; bx < SIDE; bx++) { const v = clamp01(DV.x[by * SIDE + bx] / GAIN); if (v > .01) { gctx.fillStyle = 'rgba(' + OR + ',' + (.06 + .4 * v) + ')'; gctx.fillRect(f.x0 + bx * cw, f.y0 + by * ch, cw, ch); } }
    gctx.strokeStyle = 'rgba(255,170,100,.22)'; gctx.lineWidth = 1; gctx.beginPath();
    for (let n = 0; n <= SIDE; n++) { gctx.moveTo(f.x0 + n * cw, f.y0); gctx.lineTo(f.x0 + n * cw, f.y0 + f.h); gctx.moveTo(f.x0, f.y0 + n * ch); gctx.lineTo(f.x0 + f.w, f.y0 + n * ch); } gctx.stroke();
    gctx.strokeStyle = 'rgba(255,170,100,.85)'; gctx.lineWidth = 1.5; gctx.strokeRect(f.x0, f.y0, f.w, f.h);
  }

  // ---------------------------------------------------------------- frame loop
  function easeDV() {
    let moving = false; const fast = reduced();
    const go = (a, i, t, k) => { const d = t - a[i]; if (fast) { a[i] = t; return; } if (Math.abs(d) > .004) { a[i] += d * k; moving = true; } else a[i] = t; };
    const live = hasDrawing || mode === 'learn';
    for (let i = 0; i < NI; i++) go(DV.x, i, live ? O.x[i] : 0, .45);
    for (let j = 0; j < NH; j++) go(DV.h, j, live ? O.h[j] : 0, .3);
    for (let k = 0; k < NO; k++) go(DV.p, k, live ? O.p[k] : 0, .3);
    return moving;
  }
  function trainTick(now) {
    if (mode !== 'learn' || !(L.running || L.oneShot || L.anim)) return;
    if (L.speed === 'fast' || L.speed === 'turbo') {
      const K = L.speed === 'fast' ? 6 : 90; for (let n = 0; n < K; n++) { loadTrain(nextIdx()); applyStep(); }
      L.fastN = (L.fastN || 0) + 1; if (L.speed === 'turbo' ? L.fastN % 4 === 0 : L.fastN % 8 === 0) { L.testAcc = evalTest(); pushHist(); }
      L.oneShot = false;
    } else {
      if (!L.anim && (L.running || L.oneShot)) { loadTrain(nextIdx()); L.anim = { t0: now, dur: L.speed === 'slow' ? 2800 : 1100, applied: false }; }
      if (L.anim) { const u = (now - L.anim.t0) / L.anim.dur; if (u >= .72 && !L.anim.applied) { applyStep(); L.anim.applied = true; L.testAcc = evalTest(); pushHist(); buildInsets(); } if (u >= 1) { L.anim = null; L.oneShot = false; } }
    }
  }
  function tick(now) {
    raf = 0; if (!visible) return;
    trainTick(now); if (mode === 'learn' && (L.speed === 'fast' || L.speed === 'turbo') && L.running) buildInsets();
    const moving = easeDV(); scene(now); plate();
    if (mode === 'learn' && now - L.lastStat > 120) { L.lastStat = now; stats(); charts(); inspect(true); }
    const flowing = mode === 'learn' ? (L.running || !!L.anim || L.oneShot) : (!!teachAnim || (story && (now - story.t0) < 1700) || (hasDrawing && now < flowUntil && !reduced()));
    if (moving || flowing) raf = requestAnimationFrame(tick);
  }
  function kick() { if (!raf && visible) raf = requestAnimationFrame(tick); }
  function redraw() { scene(performance.now()); plate(); }

  // ---------------------------------------------------------------- feeding from the plate
  function feed() {
    const r = window.NCApp && NCApp.result && NCApp.result();
    if (mode === 'learn') return;
    if (!r) { hasDrawing = false; field = null; other = null; O.x.fill(0); forward(O.x, O); storyExit(); }
    else {
      pool14(r.img28, O.x); O.src = 'draw'; hasDrawing = true; forward(O.x, O); O.dz.fill(0); O.dh.fill(0);
      other = NCApp.getEngine() === 'cnn' ? r.mlp : r.cnn;
      const sx = (r.box.x1 - r.box.x0) / r.small.tw, sy = (r.box.y1 - r.box.y0) / r.small.th;
      field = { x0: r.box.x0 - r.offset[0] * sx, y0: r.box.y0 - r.offset[1] * sy, w: 28 * sx, h: 28 * sy }; flowUntil = performance.now() + 5000;
    }
    syncUI(); inspect(false); why(); say(); kick();
  }
  function say() { clearTimeout(sayT); sayT = setTimeout(() => { const el = $('hg-live'); if (!el) return; el.textContent = hasDrawing && mode === 'read' ? 'The visible network reads this as ' + O.p.indexOf(Math.max(...O.p)) + ' with ' + pct(Math.max(...O.p)) + ' confidence.' : ''; }, 900); }

  // ---------------------------------------------------------------- inspector
  function mathHtml(hv, o, showErr) {
    if (hv.layer === 'h') {
      const j = hv.i, parts = []; for (let i = 0; i < NI; i++) parts.push([i, o.x[i] * W.W1[j * NI + i]]); parts.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])); const top = parts.slice(0, 5), rest = parts.slice(5).reduce((s, p) => s + p[1], 0);
      return '<h4>Hidden neuron ' + (j + 1) + ' of ' + NH + '</h4><p class="small muted">Adds up all 196 pixels, each times its own weight, then tanh squashes the sum into −1 to +1.</p><table class="mini">' + top.map(([i, c]) => '<tr><td>pixel r' + (Math.floor(i / SIDE) + 1) + ' c' + (i % SIDE + 1) + '</td><td>' + o.x[i].toFixed(2) + ' × ' + fmt(W.W1[j * NI + i]) + '</td><td>' + fmt(c) + '</td></tr>').join('') + '<tr><td>' + (NI - 5) + ' other pixels</td><td></td><td>' + fmt(rest) + '</td></tr><tr><td>bias</td><td></td><td>' + fmt(W.b1[j]) + '</td></tr><tr class="sum"><td>sum z</td><td></td><td>' + fmt(o.zh[j]) + '</td></tr><tr class="sum"><td>tanh(z)</td><td></td><td>' + fmt(o.h[j]) + '</td></tr></table>';
    }
    const k = hv.i, parts = []; for (let j = 0; j < NH; j++) parts.push([j, o.h[j] * W.W2[k * NH + j]]); parts.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])); const top = parts.slice(0, 5), rest = parts.slice(5).reduce((s, p) => s + p[1], 0);
    return '<h4>Output ' + k + '</h4><p class="small muted">Adds up the 24 hidden neurons, each times its own weight, to get a score. Softmax turns the ten scores into probabilities.</p><table class="mini">' + top.map(([j, c]) => '<tr><td>hidden ' + (j + 1) + '</td><td>' + fmt(o.h[j]) + ' × ' + fmt(W.W2[k * NH + j]) + '</td><td>' + fmt(c) + '</td></tr>').join('') + '<tr><td>' + (NH - 5) + ' other neurons</td><td></td><td>' + fmt(rest) + '</td></tr><tr><td>bias</td><td></td><td>' + fmt(W.b2[k]) + '</td></tr><tr class="sum"><td>score z</td><td></td><td>' + fmt(o.z[k]) + '</td></tr><tr class="sum"><td>probability</td><td></td><td>' + (o.p[k] * 100).toFixed(1) + '%</td></tr>' + (showErr ? '<tr class="grad"><td>error p − y</td><td>y = ' + (k === o.y ? 1 : 0) + '</td><td>' + fmt(o.dz[k]) + '</td></tr>' : '') + '</table>';
  }
  function inspect(force) {
    const now = performance.now(); if (!force && now - lastInspAt < 120) return; lastInspAt = now;
    const el = $('hg-insp'), hv = hover || sel || kb;
    if (hv && (hasDrawing || mode === 'learn')) { el.innerHTML = mathHtml(hv, O, mode === 'learn' && O.src === 'train'); return; }
    if (mode === 'learn') { el.innerHTML = '<h4>Hover a neuron</h4><p class="small muted">Point at any hidden tile or output to see the exact sum it computed for the digit on the plate.</p>'; return; }
    const big = O.p.indexOf(Math.max(...O.p));
    el.innerHTML = hasDrawing ? '<h4>What this network sees</h4><p class="small muted">Its answer is <b>' + big + '</b> at ' + pct(O.p[big]) + (other ? '; the ' + (NCApp.getEngine() === 'cnn' ? 'visible network' : 'high-accuracy CNN') + ' says <b>' + other.sum.digit + '</b> at ' + pct(other.sum.conf) : '') + '.</p><p class="small muted">Hover or click a hidden tile or an output to see its exact sum. Keyboard: Tab to the graph, then arrow keys and Enter.</p>' : '<h4>Waiting for a drawing</h4><p class="small muted">Draw a digit on the plate and the numbers behind every neuron appear here.</p>';
  }

  // ---------------------------------------------------------------- why this answer (first-order attribution, exact for this network)
  let whyK = null; const whyA = $('why-a'), whyB = $('why-b');
  function contrib(k, out) { for (let i = 0; i < NI; i++) { let s = 0; for (let j = 0; j < NH; j++) s += W.W2[k * NH + j] * (1 - O.h[j] * O.h[j]) * W.W1[j * NI + i]; out[i] = s * O.x[i]; } return out; }
  function heat(cv, c, mx, k) {
    const cx = cv.getContext('2d'), id = cx.createImageData(SIDE, SIDE);
    for (let i = 0; i < NI; i++) { const ink = clamp01(O.x[i] / GAIN) * 38, t = clamp(c[i] / mx), a = Math.pow(Math.abs(t), .75), col = t >= 0 ? [255, 122, 47] : [94, 168, 255]; for (let q = 0; q < 3; q++) id.data[i * 4 + q] = 8 + ink + (col[q] - 8 - ink) * a; id.data[i * 4 + 3] = 255; }
    cx.putImageData(id, 0, 0);
  }
  const clamp = v => Math.max(-1, Math.min(1, v));
  function why() {
    const box = $('why'); if (!box) return; box.hidden = !hasDrawing || mode !== 'read'; if (box.hidden) return;
    const order = Array.from(O.p, (v, i) => [v, i]).sort((a, b) => b[0] - a[0]), a = order[0][1], b = whyK !== null && whyK !== a ? whyK : order[1][1];
    const ca = contrib(a, new Float32Array(NI)), cb = contrib(b, new Float32Array(NI)), mx = Math.max(maxAbs(ca), maxAbs(cb), 1e-9);
    heat(whyA, ca, mx, a); heat(whyB, cb, mx, b);
    $('why-a-t').textContent = 'Toward ' + a + (whyK === null || whyK === a ? ' (the answer)' : ' (the answer)'); $('why-b-t').textContent = 'Toward ' + b + (whyK !== null && whyK !== a ? '' : ' (runner-up)');
    $('why-text').textContent = 'Orange pixels pushed the score of that digit up, blue pixels pushed it down. The answer ' + a + ' beats ' + b + ' by a score gap of ' + (O.z[a] - O.z[b]).toFixed(2) + '. This is a first-order estimate: each pixel times how strongly it moves that score.';
    [...$('why-digits').children].forEach(btn => btn.setAttribute('aria-pressed', String(+btn.dataset.d === b)));
  }
  (function () { const w = $('why-digits'); if (!w) return; for (let d = 0; d < NO; d++) { const bt = document.createElement('button'); bt.type = 'button'; bt.textContent = d; bt.dataset.d = d; bt.setAttribute('aria-label', 'Compare the answer with digit ' + d); bt.onclick = () => { whyK = d; why(); }; w.appendChild(bt); } })();

  // ---------------------------------------------------------------- walk-through
  function storyText(step) {
    const x = O.x, hmax = O.h.reduce((m, v, j) => Math.abs(v) > Math.abs(O.h[m]) ? j : m, 0), big = O.p.indexOf(Math.max(...O.p));
    if (step === 0) return { title: 'step 1 of 4: your drawing becomes 196 numbers', text: 'Your drawing was cropped, shrunk and centered, then every 2×2 block of the 28×28 picture was averaged into one square. Each of the 14×14 squares holds a number from 0 (empty) to 2 (full ink).' };
    if (step === 1) { const parts = []; for (let i = 0; i < NI; i++) parts.push([i, x[i] * W.W1[hmax * NI + i]]); parts.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])); const t3 = parts.slice(0, 3).map(([i, c]) => x[i].toFixed(1) + '×' + fmt(W.W1[hmax * NI + i]) + ' = ' + fmt(c)).join(', ');
      return { title: 'step 2 of 4: each hidden neuron adds up the pixels', text: 'Hidden neuron ' + (hmax + 1) + ' multiplies every pixel by its own weight (the tile shows all 196 weights) and adds them up. Its biggest terms: ' + t3 + '; with the other pixels and its bias the sum is ' + fmt(O.zh[hmax]) + ', and tanh squashes that to ' + fmt(O.h[hmax]) + '. All ' + NH + ' neurons do this at once, each looking for a different shape.' }; }
    if (step === 2) { const parts = []; for (let j = 0; j < NH; j++) parts.push([j, O.h[j] * W.W2[big * NH + j]]); parts.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])); const t3 = parts.slice(0, 3).map(([j, c]) => 'neuron ' + (j + 1) + ' ' + fmt(c)).join(', ');
      return { title: 'step 3 of 4: each output adds up the hidden neurons', text: 'Output ' + big + ' weights the 24 hidden values and adds them to get a score of ' + fmt(O.z[big]) + '. Its biggest contributions: ' + t3 + '. Every digit gets its own score from the same 24 values.' }; }
    return { title: 'step 4 of 4: softmax makes probabilities, the biggest wins', text: 'Softmax turns the ten scores into probabilities that add up to 100%. Output ' + big + ' gets ' + pct(O.p[big]) + ', so that is the answer. Learning, in the other tab, is nudging every weight so this number rises for the true digit.' };
  }
  function storyGo(step) {
    if (!hasDrawing) return; step = Math.max(0, Math.min(3, step)); const t = storyText(step); story = { step, t0: performance.now(), title: t.title }; $('st-caption').textContent = t.text; syncUI(); kick();
  }
  function storyExit() { if (!story) return; story = null; $('st-caption').textContent = ''; syncUI(); kick(); }
  $('st-start').onclick = () => storyGo(0); $('st-next').onclick = () => storyGo(story ? story.step + 1 : 0); $('st-back').onclick = () => storyGo(story ? story.step - 1 : 0); $('st-exit').onclick = storyExit;
  $('st-replay').onclick = () => { if (story) storyGo(story.step); };

  // ---------------------------------------------------------------- teaching
  function teach(label) {
    if (!hasDrawing || mode !== 'read') return;
    undo.push(snap()); if (undo.length > 30) undo.shift();
    const o = mkState(); o.x.set(O.x); o.y = label; forward(o.x, o); const before = o.p[label], was = o.p.indexOf(Math.max(...o.p)); let dz0 = null, dh0 = null;
    for (let n = 0; n < 5; n++) { forward(o.x, o); grads(o); if (!n) { dz0 = o.dz.slice(); dh0 = o.dh.slice(); } sgd(o, .06); }
    teachAnim = { t0: performance.now(), dz: dz0, dh: dh0 }; weightsChanged(true); L.touched = true; story = null; $('st-caption').textContent = '';
    teachMsg = 'Taught: probability of ' + label + ' went from ' + pct(before) + ' to ' + pct(O.p[label]) + (was !== O.p.indexOf(Math.max(...O.p)) ? '; the answer changed from ' + was + ' to ' + O.p.indexOf(Math.max(...O.p)) + '.' : '.') + ' Five small steps of backpropagation changed the weights you can see in the tiles.';
    syncUI(); why(); inspect(true); kick();
  }
  function teachUndo() { if (!undo.length) return; restore(undo.pop()); teachMsg = 'Last lesson undone.'; weightsChanged(true); syncUI(); why(); inspect(true); kick(); }
  (function () { const w = $('teach-digits'); for (let d = 0; d < NO; d++) { const b = document.createElement('button'); b.type = 'button'; b.textContent = d; b.setAttribute('aria-label', 'This drawing is a ' + d + '. Teach the network.'); b.onclick = () => teach(d); w.appendChild(b); } })();
  $('teach-undo').onclick = teachUndo;
  $('hg-pre').onclick = () => { loadPre(); syncUI(); why(); kick(); }; $('hg-rand').onclick = () => { randomize(); syncUI(); why(); kick(); };

  // ---------------------------------------------------------------- learning controls, stats, charts
  function chart(c, vals, maxY, fmtY, steps) {
    const w = c.clientWidth || 300, h = 130, d = Math.min(2, window.devicePixelRatio || 1); if (c.width !== Math.round(w * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
    const x = c.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0); x.clearRect(0, 0, w, h); x.font = '400 10px "Geist Mono", monospace'; x.textAlign = 'right'; x.fillStyle = '#6A778C';
    for (let g = 0; g <= 2; g++) { const y = 10 + (h - 28) * (g / 2); x.strokeStyle = 'rgba(151,163,184,.18)'; x.lineWidth = 1; x.beginPath(); x.moveTo(36, y); x.lineTo(w - 6, y); x.stroke(); x.fillText(fmtY(maxY * (1 - g / 2)), 31, y + 3); }
    if (vals.length < 2) return; const mx = Math.max(steps[steps.length - 1], 1), px = s => 40 + (w - 48) * s / mx, py = v => 10 + (h - 28) * (1 - Math.min(1, Math.max(0, v / maxY)));
    x.beginPath(); vals.forEach((v, i) => i ? x.lineTo(px(steps[i]), py(v)) : x.moveTo(px(steps[i]), py(v))); x.strokeStyle = '#FF8A3D'; x.lineWidth = 2; x.stroke();
    x.fillStyle = '#FFB45E'; x.beginPath(); x.arc(px(steps[steps.length - 1]), py(vals[vals.length - 1]), 3.5, 0, 7); x.fill(); x.textAlign = 'left'; x.fillStyle = '#6A778C'; x.fillText('step ' + steps[steps.length - 1].toLocaleString('en-US'), 40, h - 4);
  }
  function charts() { if (mode !== 'learn') return; const hs = L.hist; chart($('ch-loss'), hs.map(h => h.loss), 2.5, v => v.toFixed(1), hs.map(h => h.s)); chart($('ch-acc'), hs.map(h => h.acc), 1, v => Math.round(v * 100) + '%', hs.map(h => h.s)); }
  function stats() { $('s-step').textContent = L.step.toLocaleString('en-US'); $('s-epoch').textContent = (L.step / NTR).toFixed(2); $('s-loss').textContent = L.loss.toFixed(3); $('s-acc').textContent = (L.testAcc * 100).toFixed(1) + '%'; $('nl-lr-v').textContent = L.lr.toFixed(3); $('nl-run').textContent = L.running ? 'Pause' : (L.step ? 'Resume' : 'Start learning'); }
  $('nl-run').onclick = () => { L.running = !L.running; if (L.running) L.oneShot = false; if (!L.running && (L.speed === 'fast' || L.speed === 'turbo')) { L.testAcc = evalTest(); pushHist(); } stats(); kick(); };
  $('nl-step').onclick = () => { L.running = false; if (!L.anim) { L.oneShot = true; if (L.speed === 'fast' || L.speed === 'turbo') { L.speed = 'normal'; syncSpeed(); } } kick(); };
  $('nl-reset').onclick = () => { L.running = false; L.oneShot = false; randomize(); loadTrain(nextIdx()); kick(); redraw(); };
  $('nl-pre').onclick = () => { L.running = false; L.oneShot = false; L.anim = null; loadPre(); loadTrain(nextIdx()); kick(); redraw(); };
  function syncSpeed() { [...$('nl-speed').children].forEach(b => b.setAttribute('aria-checked', b.dataset.v === L.speed)); }
  $('nl-speed').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; L.speed = b.dataset.v; L.anim = null; syncSpeed(); kick(); });
  $('nl-lr').oninput = e => { L.lr = +e.target.value; stats(); };

  // ---------------------------------------------------------------- mode, notes, button states
  function note() { const el = $('hg-note'); if (el) el.textContent = L.touched ? 'These weights have been changed by learning or teaching. “Pretrained” restores the ones trained offline.' : 'Pretrained offline for ' + D.metrics.epochs + ' passes over 50,000 MNIST digits with stroke and slant variation: ' + (D.metrics.mlp_acc * 100).toFixed(1) + '% on all 10,000 test digits.'; }
  function syncUI() {
    const read = mode === 'read'; $('foot-read').hidden = !read; $('foot-learn').hidden = read; $('story-bar').hidden = !read;
    $('st-start').hidden = !!story; $('st-start').disabled = !hasDrawing; $('st-next').hidden = !story; $('st-back').hidden = !story || story.step === 0; $('st-replay').hidden = !story; $('st-exit').hidden = !story; $('st-next').disabled = !!story && story.step === 3;
    [...$('teach-digits').children].forEach(b => b.disabled = !hasDrawing || !read); $('teach-undo').disabled = !undo.length; $('teach-msg').textContent = teachMsg || (hasDrawing ? 'Wrong answer? Tell it what you drew and watch the weights change.' : 'Draw something first, then teach the network what it was.');
    $('hg-wrap').classList.toggle('stepping', !!story); note(); if (read) document.querySelector('.hero').classList.remove('learning'); else document.querySelector('.hero').classList.add('learning');
  }
  function setMode(m) {
    if (m === mode) return; mode = m; [...$('mode-tabs').children].forEach(b => b.setAttribute('aria-selected', String(b.dataset.k === m))); sel = hover = kb = null; storyExit();
    $('stage').classList.toggle('learning', m === 'learn');
    if (m === 'learn') { L.running = false; if (!L.touched && !L.step) { randomize(); } O.src = 'train'; loadTrain(nextIdx()); stats(); charts(); syncSpeed(); }
    else { L.running = false; L.anim = null; L.oneShot = false; hasDrawing = false; feed(); if (window.NCApp && NCApp.refreshMlp) NCApp.refreshMlp(); }
    syncUI(); inspect(true); why(); layout(); redraw(); kick();
  }
  $('mode-tabs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) setMode(b.dataset.k); });

  // ---------------------------------------------------------------- pointer and keyboard on the graph
  function hit(e) {
    const r = hcv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, T = lay;
    for (let j = 0; j < NH; j++) if (Math.abs(x - T.hid[j].x) < T.ts / 2 + 4 && Math.abs(y - T.hid[j].y) < T.ts / 2 + 4) return { layer: 'h', i: j };
    for (let k = 0; k < NO; k++) if (Math.hypot(x - T.out[k].x, y - T.out[k].y) < 17) return { layer: 'o', i: k };
    return null;
  }
  const same = (a, b) => (!a && !b) || (a && b && a.layer === b.layer && a.i === b.i);
  hcv.addEventListener('pointermove', e => { const h = hit(e); if (!same(h, hover)) { hover = h; hcv.style.cursor = h ? 'pointer' : 'default'; inspect(true); kick(); redraw(); } });
  hcv.addEventListener('pointerleave', () => { if (hover) { hover = null; inspect(true); redraw(); } });
  hcv.addEventListener('click', e => { const h = hit(e); sel = h && !same(sel, h) ? h : null; if (h) kb = null; inspect(true); kick(); redraw(); });
  hcv.addEventListener('keydown', e => {
    const k = e.key; if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Enter', ' ', 'Escape'].includes(k)) return; e.preventDefault();
    if (k === 'Escape') { sel = kb = null; } else if (k === 'Enter' || k === ' ') { sel = kb && !same(sel, kb) ? kb : null; } else {
      kb = kb || { layer: 'h', i: 0 };
      if (k === 'ArrowLeft') kb = { layer: 'h', i: Math.min(kb.i, NH - 1) }; if (k === 'ArrowRight') kb = { layer: 'o', i: Math.min(kb.i, NO - 1) };
      if (k === 'ArrowDown') kb = { layer: kb.layer, i: (kb.i + 1) % (kb.layer === 'h' ? NH : NO) }; if (k === 'ArrowUp') kb = { layer: kb.layer, i: (kb.i + (kb.layer === 'h' ? NH : NO) - 1) % (kb.layer === 'h' ? NH : NO) };
    }
    inspect(true); kick(); redraw();
  });
  hcv.addEventListener('blur', () => { kb = null; redraw(); });

  // ---------------------------------------------------------------- lifecycle
  let inView = true; const setVis = () => { visible = inView && !document.hidden; if (visible) kick(); };
  new IntersectionObserver(es => { inView = es[0].isIntersecting; setVis(); }).observe($('lab')); document.addEventListener('visibilitychange', setVis);
  let rt = 0; new ResizeObserver(() => { clearTimeout(rt); rt = setTimeout(() => { layout(); redraw(); charts(); }, 60); }).observe(hwrap);

  restore(PRE); L.testAcc = evalTest(); L.order = shuffle(); buildInsets(); layout(); forward(O.x, O); stats(); syncUI(); note(); inspect(true); redraw();
  return { feed, predict, setMode: setMode, getMode: () => mode, getWeightsTouched: () => L.touched };
})();
