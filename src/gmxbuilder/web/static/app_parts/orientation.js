// Shared by the atomistic and Martini bilayer wizards. Distances are nm
// until drawing. No coordinates from this viewer go back to the server.
window.GMXOrientation = (() => {
  const roles = {
    span: 'TM · either direction', up: 'TM · −Z to +Z', down: 'TM · +Z to −Z',
    extra_to_cyto: 'TM · extracellular → cytosol', cyto_to_extra: 'TM · cytosol → extracellular',
    extracellular: 'Extracellular · +Z', cytosolic: 'Cytosolic · −Z',
    outside: 'Outside core', upper: 'Water · +Z', lower: 'Water · −Z', interface: 'Interface · exempt'
  };
  const keys = ['z', 'tilt', 'phi'];
  const zero = {z_offset: 0, tilt: 0, phi: 0};
  const origin = [0, 0, 0];

  // Rows of the forward rotation are the inverse images of the three
  // membrane axes. The pivot is the full model centroid, not its bounding box.
  function axes({tilt, phi}) {
    const t = tilt * Math.PI / 180, p = phi * Math.PI / 180;
    const a = -Math.sin(p), b = Math.cos(p), c = Math.cos(t), s = Math.sin(t);
    const xy = a*b*(1-c);
    return [[c+a*a*(1-c), xy, b*s], [xy, c+b*b*(1-c), -a*s], [-b*s, a*s, c]];
  }

  function point(center, basis, offset, x, y, z) {
    return center.map((v, i) => v + x*basis[0][i] + y*basis[1][i] + (z-center[2]-offset)*basis[2][i]);
  }

  // Project the five physical planes with 3Dmol's own camera. During a
  // drag only 20 vertices move; neither molecular geometry nor the WebGL
  // scene is re-uploaded. Camera changes reproject the same vertices.
  const overlays = new WeakMap();
  function projection(viewer, target) {
    const cached = overlays.get(viewer);
    if (cached?.svg.parentNode === target) return cached;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.classList.add('pose-planes');
    svg.setAttribute('aria-hidden', 'true');
    const polygons = ['head','core','mid','core','head'].map(name => {
      const poly = document.createElementNS(svg.namespaceURI, 'polygon');
      poly.classList.add(name);
      svg.append(poly);
      return poly;
    });
    const labels = ['−Z','+Z'].map(text => {
      const node = document.createElementNS(svg.namespaceURI, 'text');
      node.textContent = text;
      svg.append(node);
      return node;
    });
    target.append(svg);
    const layer = {svg, vertices:[], project() {
      if (!layer.vertices.length || !svg.isConnected) return;
      const box = svg.getBoundingClientRect();
      const projected = viewer.modelToScreen(layer.vertices).map(p =>
        [p.x - box.left - window.scrollX, p.y - box.top - window.scrollY]);
      polygons.forEach((poly, i) => {
        const points = projected.slice(4*i,4*i+4);
        poly.setAttribute('points', points.join(' '));
        if (i === 0 || i === 4) {
          const label = labels[i/4];
          const [x,y] = points.reduce((p,q) => p[0] > q[0] ? p : q);
          label.setAttribute('x', x+4);
          label.setAttribute('y', y+4);
        }
      });
    }};
    viewer.setViewChangeCallback(layer.project);
    overlays.set(viewer, layer);
    return layer;
  }

  function draw(viewer, target, center, settings, radius, half, head) {
    if (!viewer) return;
    const layer = projection(viewer, target);
    const basis = axes(settings);
    const corners = [[-radius,-radius], [radius,-radius], [radius,radius], [-radius,radius]];
    layer.vertices = [-head,-half,0,half,head].flatMap(height =>
      corners.map(([x,y]) => {
        const [u,v,w] = point(center, basis, settings.z_offset, x, y, height);
        return {x:10*u, y:10*v, z:10*w};
      }));
    layer.project();
  }

  function sideView(viewer) {
    // A side view exposes the two leaflets without changing the saved pose.
    const view = viewer.getView();
    const angle = -74 * Math.PI / 360;
    view.splice(4, 4, Math.sin(angle), 0, 0, Math.cos(angle));
    viewer.setView(view);
  }

  function element(tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    if (tag === 'button') el.type = 'button';
    return el;
  }

  function controller(cg) {
    const prefix = cg ? 'cg-orient' : 'orient';
    const step = cg ? 'cg_orientation' : 'orient';
    const el = suffix => document.getElementById(prefix + '-' + suffix);
    const inGuide = name => el('guide').querySelector('.tm-' + name);
    const number = key => el('manual-' + key + '-num');
    const checkButton = () => cg ? document.getElementById('cg-orientation-check') : el('check-btn');
    const mode = () => cg ? _cgOrientMode : _orientMode;
    const viewer = () => cg ? window._cgViewers?.['cg-orientation-viewer']?.viewer : window._orientViewer;
    const halfNow = () => cg ? Number(document.getElementById('cg-orientation-half-thickness').value || 1.4)
      : orientationHydrophobicHalfThickness();
    let frame, half, referencePdb, optimized, ranges = [], active = 0, pickStart = null;
    let busy = false, checking = false, legacy = false, version = 0, drawing = 0, radius = 5;
    let saved = null, currentTask, dirty = false, loaded = false, autoPose = null;

    function status(text, problem = false) {
      if (el('preview-status').textContent === text) return;
      el('preview-status').textContent = text;
      el('preview-status').style.color = problem ? '#dc2626' : '';
    }

    function interrupt() {
      if (cg) ++_cgOrientPreviewRequestId;
      else ++_orientPreviewRequestId;
      cancelAnimationFrame(drawing);
      drawing = 0;
      busy = false;
      ++version;
    }

    function guard() {
      const task = state.taskId, nav = _taskNavigation, stamp = version;
      return () => stamp === version && task === state.taskId && nav === _taskNavigation;
    }

    function setMode(next) {
      if (cg) { _cgOrientMode = next; syncCgOrientationMode(); }
      else { _orientMode = next; _setOrientationModeUI(); }
      el('guide').classList.toggle('hidden', next !== 'tm_guided');
      el('reset').classList.toggle('hidden', next !== 'manual');
      el('basis').textContent = legacy
        ? 'Legacy task · absolute values relative to the PPM normal. Switch to Auto and back to use relative adjustments.'
        : 'Zero is the current ' + (cg ? 'PPM' : _orientAlgorithm.toUpperCase()) +
          ' pose. Positive Z raises the protein. A positive tilt points toward +X at 0° and +Y at 90°.';
    }

    function writeValues(config) {
      keys.forEach(key => {
        const value = Number(config[key === 'z' ? 'z_offset' : key] || 0);
        number(key).value = value;
        el('manual-' + key).value = value;
        el('manual-' + key + '-val').textContent = value.toFixed(2);
      });
    }

    let savedQuality = null;
    function restore(config) {
      if (currentTask !== state.taskId || !config) savedQuality = null;
      renderOrientationQuality({}, cg);
      interrupt();
      currentTask = state.taskId;
      saved = config?.method ? config : null;
      dirty = checking = loaded = false;
      frame = optimized = referencePdb = autoPose = null;
      ranges = (saved?.tm_segments || []).map(row => ({...row}));
      active = 0;
      pickStart = null;
      half = saved?.half_thickness;
      legacy = !cg && saved?.method === 'manual' && !saved.base_method;
      const next = ['manual', 'tm_guided'].includes(saved?.method) ? saved.method : 'ppm';
      if (!cg) _orientAlgorithm = next === 'ppm' ? saved?.method || 'ppm' : saved?.base_method || 'ppm';
      setMode(next);
      writeValues(saved || zero);
      inGuide('summary').replaceChildren();
      inGuide('residues').replaceChildren();
      inGuide('rows').replaceChildren();
      refresh();
    }

    function settings() {
      const tilt = number('tilt').valueAsNumber;
      return {tilt: legacy && tilt <= 0.01 ? 0 : tilt,
        phi: number('phi').valueAsNumber, z_offset:number('z').valueAsNumber};
    }

    function config() {
      if (saved && !dirty) return {...saved};
      const method = mode() === 'ppm' ? (cg ? 'ppm' : _orientAlgorithm) : mode();
      const result = {method, half_thickness:half || halfNow()};
      if (mode() === 'ppm') return result;
      if (frame) result.reference_id = frame.reference_id;
      if (method === 'manual') {
        if (!cg && !legacy) result.base_method = _orientAlgorithm;
        Object.assign(result, settings(), {tilt:number('tilt').valueAsNumber});
      } else {
        result.tm_segments = ranges.map(row => ({...row}));
        if (optimized) result.optimization_id = optimized.optimization_id;
      }
      return result;
    }

    function updateDepthRange() {
      if (!frame || mode() !== 'manual') return;
      const pose = settings();
      if (!Number.isFinite(pose.tilt) || !Number.isFinite(pose.phi)) return;
      const [a,b,c] = axes(pose)[2], [x,y,z] = frame.center;
      let low = -10, high = 10;
      for (const [u,v,w] of frame.protein_vertices || []) {
        const depth = z + a*(u-x) + b*(v-y) + c*(w-z);
        low = Math.min(low, -depth - half);
        high = Math.max(high, -depth + half);
      }
      low = Math.floor(low*100 + 1e-9)/100;
      high = Math.ceil(high*100 - 1e-9)/100;
      const slider = el('manual-z'), field = number('z');
      for (const input of [slider,field]) {
        input.min = low.toFixed(2);
        input.max = high.toFixed(2);
      }
      // A restored value may have been clamped by the previous task's slider.
      // Do not silently rewrite a typed value when the angle narrows the range.
      if (field.value !== '') slider.value = field.value;
      el('manual-z-range').textContent = low.toFixed(2) + ' to ' + high.toFixed(2) + ' nm';
    }

    function validManual() {
      return keys.every(k => Number.isFinite(number(k).valueAsNumber) && number(k).validity.valid);
    }

    function ready() {
      return !checking && !busy && (mode() === 'ppm' ||
        (frame && (mode() === 'manual' ? validManual() : !!optimized)));
    }

    function refresh() {
      checkButton().disabled = !ready();
      el('manual').inert = checking || busy || !frame;
      el('reset').disabled = checking || !frame;
      el('undo').classList.toggle('hidden', !saved || !dirty);
      el('undo').disabled = checking;
      el('guide').inert = checking || busy || !frame;
      el('optimize').disabled = checking || busy || !frame || !ranges.length ||
        ranges.some(row => !Number.isInteger(row.start) || !Number.isInteger(row.end));
      document.querySelectorAll('.' + prefix + '-tab').forEach(tab => { tab.disabled = checking; });
      el('rerun-btn').disabled = checking;
      if (!cg) el('algorithm').disabled = checking;
    }

    function invalidate() {
      interrupt();
      if (!dirty || _checkedSteps.has(step)) {
        if (cg) invalidateCoarseGrainedFrom(step);
        else invalidateOrientationCheck();
      }
      dirty = true;
      renderOrientationQuality({}, cg);
      optimized = null;
      refresh();
    }

    function planes(v, pdb) {
      if (pdb) {
        const size = _proteinExtent(pdb);
        radius = Math.max(3, 0.62 * Math.max(size.x, size.y, size.z));
      }
      const core = half || halfNow();
      const head = cg ? core / 0.8 : orientationHeadgroupHalfThickness();
      const legend =
        'Core ±' + core.toFixed(2) + ' nm · heads ≈ ±' + head.toFixed(2) + ' nm';
      const depth = el('key').querySelector('.pose-depth');
      if (depth.textContent !== legend) depth.textContent = legend;
      const live = mode() === 'manual' && frame && validManual();
      const target = document.getElementById(cg ? 'cg-orientation-viewer' : 'orient-viewer');
      draw(v, target, live ? frame.center : origin, live ? settings() : zero, radius, core, head);
    }

    // Display the checked coordinates in the original camera frame. Apply
    // the inverse to this display copy only. Step 5 uses the unmodified file.
    function displayPdb(pdb) {
      if (!pdb || mode() !== 'manual' || !frame) return pdb;
      const pose = settings(), basis = axes(pose), c = frame.center;
      return pdb.split('\n').map(line => {
        if (!/^(ATOM  |HETATM)/.test(line)) return line;
        const xyz = [30,38,46].map(i => Number(line.slice(i,i+8))/10);
        const coords = point(c, basis, pose.z_offset, xyz[0]-c[0], xyz[1]-c[1], xyz[2]);
        return line.slice(0,30) + coords.map(x => (x*10).toFixed(3).padStart(8)).join('') + line.slice(54);
      }).join('\n');
    }

    function editManual() {
      if (checking || !frame) return;
      if (!drawing) {
        if (!dirty || _checkedSteps.has(step)) invalidate();
        drawing = requestAnimationFrame(() => {
          drawing = 0;
          if (!validManual()) return;
          const v = viewer();
          if (v) planes(v);
        });
      }
      checkButton().disabled = !ready();
      status(!validManual() ? 'Enter values within the slider ranges.' :
        viewer() ? 'Live preview · not saved. Check to apply.' : '3D preview unavailable. Check to apply.',
        !validManual());
    }

    async function show(pdb, preserve = false) {
      if (cg) {
        return renderCoarseGrainedViewer(step, pdb, preserve);
      }
      _orientedPdbContent = pdb;
      window._redrawOrientViewer(preserve);
      return !!viewer();
    }

    function decorate() {
      if (!frame || !optimized) return;
      const v = viewer(), summary = inGuide('summary');
      const buried = new Set(optimized.buried);
      summary.replaceChildren(element('p', 'TM (teal) · ' + optimized.spans.map(span =>
        span.label + ' (' + span.start_nm.toFixed(2) + ' → ' + span.end_nm.toFixed(2) + ' nm)'
      ).join(' · ')));
      const deepest = optimized.buried.reduce((max,i) =>
        Math.max(max, half - Math.abs(frame.residues[i].xyz[2])), 0);
      // An unplaced input has no physical membrane origin. Compare against
      // the same task's automatic baseline only when it has been calculated.
      const base = autoPose?.data.frame;
      let change = '';
      if (base && base.reference_id === frame.reference_id) {
        const before = optimized.non_tm_sites.filter(i => Math.abs(base.residues[i].xyz[2]) < half);
        change = 'Auto ' + before.length + ' → optimized ' + buried.size + '. ';
      }
      summary.append(element('p', change + 'Non-TM backbone sites in the core (red) · ' +
        buried.size + (buried.size ? ', deepest ' + deepest.toFixed(2) + ' nm inside.' : '.')));
      if (optimized.sidechain_contacts.length) {
        summary.append(element('p', optimized.sidechain_contacts.length +
          ' additional non-TM side chains reach the core. Atomic clashes are assessed during packing.'));
      }
      if (!ranges.some(r => !['span','outside','interface'].includes(r.role))) {
        const reverse = element('button', 'Try opposite direction', 'btn');
        reverse.addEventListener('click', () => {
          if (!optimized || busy || checking) return;
          const span = optimized.spans[0];
          ranges.find(r => r.role === 'span').role = span.start_nm < span.end_nm ? 'down' : 'up';
          drawRows();
          changed();
          prepare(true);
        });
        summary.append(reverse);
      }
      const hits = element('div', null, 'tm-hits');
      // 3Dmol batches all spheres per model. Match the existing ligand
      // sphere material in AA and the bead material in Martini.
      const opacity = cg ? 1 : 0.8;
      const markers = [];
      if (v) {
        const spanIndices = optimized.span_sites.map(i => frame.residues[i].index);
        v.addStyle({index:spanIndices}, {sphere:{radius:0.85, color:'#099687', opacity}});
      }
      for (const i of buried) {
        const r = frame.residues[i];
        markers.push(r.index);
        const btn = element('button', r.chain + ':' + r.name + r.number + ' ' + r.xyz[2].toFixed(2) + ' nm');
        btn.addEventListener('click', () => { v?.zoomTo({index:r.index}); v?.render(); });
        hits.append(btn);
      }
      summary.append(hits);
      if (v && markers.length) v.addStyle({index:markers}, {sphere:{radius:1.3, color:'#ef4444', opacity}});
      v?.render();
    }

    function changed() {
      if (checking || busy) return;
      if (optimized && referencePdb) show(referencePdb).then(bindSites);
      invalidate();
      inGuide('summary').textContent = 'Selection changed. Optimize before Check.';
      status('Unoptimized input · no changes saved.');
    }

    function bindSites() {
      const v = viewer();
      if (mode() !== 'tm_guided' || !frame || !v?.setClickable) return;
      const sites = new Map(frame.residues.map(r => [r.index,r]));
      v.setClickable({index:[...sites.keys()]}, true, atom => {
        if (mode() === 'tm_guided' && sites.has(atom.index)) pick(sites.get(atom.index));
      });
      v.render();
    }

    function pick(r) {
      if (busy || checking) return;
      const row = ranges[active];
      if (!row) return;
      if (!pickStart || pickStart.chain !== r.chain) {
        pickStart = r;
        Object.assign(row, {chain:r.chain, start:r.number, end:null});
      } else {
        row.end = r.number;
        pickStart = null;
      }
      drawRows();
      changed();
    }

    function sequence() {
      const target = inGuide('residues');
      if (!frame || !inGuide('sequence').open || target.childElementCount) return;
      const fragment = document.createDocumentFragment();
      frame.residues.forEach(r => {
        const btn = element('button', (r.chain || '∅') + ':' + r.name + r.number);
        btn.title = r.source ? 'Original ' + r.source : 'Processed numbering';
        btn.addEventListener('click', () => pick(r));
        fragment.append(btn);
      });
      target.replaceChildren(fragment);
    }

    function drawRows() {
      const container = inGuide('rows');
      container.replaceChildren();
      const chains = [...new Set(frame.residues.map(r => r.chain))];
      ranges.forEach((row, i) => {
        const line = element('div', null, 'tm-range');
        line.dataset.active = String(active === i);
        for (const [key, title] of Object.entries({chain:'Chain', start:'Start', end:'End', role:'Role'})) {
          const label = element('label', title);
          const select = key === 'role' || key === 'chain';
          const input = element(select ? 'select' : 'input');
          if (select) {
            const items = key === 'chain' ? chains.map(c => [c, c || '(blank)']) : Object.entries(roles);
            items.forEach(([value, name]) => input.add(new Option(name, value)));
          } else { input.type = 'number'; input.step = '1'; }
          input.value = row[key] ?? '';
          input.addEventListener('focus', () => {
            active = i;
            pickStart = null;
            [...container.children].forEach(node => { node.dataset.active = String(node === line); });
          });
          input.addEventListener(select ? 'change' : 'input', () => {
            row[key] = select ? input.value : input.value === '' ? null : input.valueAsNumber;
            changed();
          });
          label.append(input);
          line.append(label);
        }
        const remove = element('button', '×', 'btn');
        remove.setAttribute('aria-label', 'Remove range ' + (i+1));
        remove.addEventListener('click', () => {
          ranges.splice(i,1);
          active = Math.max(0, ranges.length-1);
          pickStart = null;
          drawRows();
          changed();
        });
        line.append(remove);
        container.append(line);
      });
      inGuide('add').disabled = ranges.length >= 64;
      sequence();
    }

    function add() {
      if (!frame || !frame.residues.length) return;
      active = ranges.length;
      ranges.push({chain:frame.residues[0].chain, start:null, end:null, role:'span'});
      pickStart = null;
      drawRows();
      inGuide('rows').lastElementChild.scrollIntoView({block:'nearest'});
      changed();
    }

    async function prepare(optimize = false) {
      if (!state.taskId || checking) return;
      if (mode() === 'ppm') return cg ? runCgAutomaticOrientationPreview() : runPPMAuto();
      if (optimize) invalidate();
      else interrupt();
      const valid = guard();
      busy = true;
      refresh();
      const manual = mode() === 'manual';
      const request = optimize ? config() : manual ? {...config(), ...zero}
        : {method:'tm_reference', half_thickness:half || halfNow()};
      status(optimize ? 'Optimizing rigid placement…' : 'Loading reference pose…');
      try {
        const url = (cg ? '/api/cg-orient-preview/' : '/api/orient-preview/') + state.taskId;
        let data;
        if (manual && !legacy && autoPose && autoPose.method === (cg ? 'ppm' : request.base_method)
            && autoPose.half === request.half_thickness && autoPose.task === state.taskId) {
          data = autoPose.data;
        } else {
          const response = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'},
            body:JSON.stringify({config:request})});
          data = await response.json();
          if (!valid()) return;
          if (!response.ok) throw new Error(data.error || 'Orientation preview unavailable.');
        }
        if (data.status !== 'ok' || !data.frame || !data.oriented_pdb)
          throw new Error(data.error || 'Orientation preview unavailable.');
        if (!cg) await window._createOrientViewer();
        if (!valid()) return;
        frame = data.frame;
        half = request.half_thickness || halfNow();
        if (manual) updateDepthRange();
        if (!optimize) referencePdb = data.oriented_pdb;
        optimized = optimize ? frame.guide : null;
        if (manual && !legacy && !autoPose) {
          rememberAutomatic(cg ? 'ppm' : request.base_method, half, data);
        }
        if (!manual) {
          if (!frame.residues.length) throw new Error('No protein backbone found.');
          if (!ranges.length) ranges.push({chain:frame.residues[0].chain, start:null, end:null, role:'span'});
          drawRows();
        }
        const rendered = await show(data.oriented_pdb);
        if (!valid()) return;
        loaded = true;
        if (optimized) decorate();
        if (!manual) bindSites();
        renderOrientationQuality(optimize ? (cg ? data.orientation : data.orientation_quality) : {}, cg);
        status(!rendered ? '3D preview unavailable.' : optimize ? 'Optimized preview · Check to save.' :
          manual ? 'Live preview · Check to save.' : 'Input pose · select ranges and click Optimize.');
      } catch (error) {
        if (!valid()) return;
        optimized = null;
        status(error.message, true);
      } finally {
        if (valid()) { busy = false; refresh(); }
      }
    }

    function switchTo(next) {
      if (checking) return;
      if (mode() === next && loaded && frame) return;
      frame = referencePdb = null;
      loaded = legacy = false;
      half = halfNow();
      if (next === 'manual') writeValues(zero);
      setMode(next);
      inGuide('summary').replaceChildren();
      invalidate();
      prepare();
    }

    function init() {
      document.querySelectorAll('.' + prefix + '-tab').forEach(tab =>
        tab.addEventListener('click', () => switchTo(tab.dataset.method)));
      keys.forEach(key => {
        const slider = el('manual-' + key), field = number(key);
        for (const control of [slider,field]) control.addEventListener('input', () => {
          if (control === slider) field.value = slider.value;
          else if (field.value !== '') slider.value = field.value;
          el('manual-' + key + '-val').textContent = field.value || '—';
          if (key !== 'z') updateDepthRange();
          editManual();
        });
      });
      el('undo').addEventListener('click', () => {
        if (!saved || checking) return;
        restore(saved);
        enter();
      });
      el('reset').addEventListener('click', () => { writeValues(zero); updateDepthRange(); editManual(); });
      inGuide('add').addEventListener('click', add);
      inGuide('sequence').addEventListener('toggle', sequence);
      el('optimize').addEventListener('click', () => prepare(true));
      refresh();
    }

    async function enter() {
      if (currentTask !== state.taskId) restore(null);
      autoPose = null;
      const valid = guard();
      if (!cg && !dirty) {
        try {
          const ts = await (await fetch('/api/task/' + state.taskId)).json();
          if (!valid()) return;
          _restoreOrientationConfig(ts);
        } catch (_) { if (!valid()) return; }
      }
      if (dirty || !saved) return prepare();
      const task = state.taskId;
      if (mode() !== 'ppm') await prepare();
      if (task !== state.taskId || busy) return;
      if (dirty || !saved) return;
      await loadChecked(guard(), false);
    }

    async function loadChecked(stillCurrent, preserve = true) {
      const pdb = await _loadStepViewerPdb(step);
      if (!stillCurrent()) return false;
      if (!pdb) {
        if (!preserve) await prepare();
        else status('Check saved. The saved viewer could not be reloaded.', true);
        return false;
      }
      if (!cg) await window._createOrientViewer();
      if (!stillCurrent()) return false;
      const rendered = await show(displayPdb(pdb), preserve);
      if (!stillCurrent()) return false;
      if (!preserve) {
        bindSites();
        renderOrientationQuality(savedQuality, cg);
      }
      status(rendered ? 'Showing saved Step 4 coordinates' : 'Saved viewer unavailable.', !rendered);
      return rendered;
    }

    function lock() {
      interrupt();
      checking = true;
      refresh();
      return guard();
    }

    function unlock() { checking = false; refresh(); }
    function setQuality(quality) { savedQuality = quality; }
    function committed(value, quality) {
      setQuality(quality);
      renderOrientationQuality(quality, cg);
      saved = {...value};
      dirty = false;
      if (optimized) decorate();
      bindSites();
    }
    function rememberAutomatic(method, thickness, data) {
      autoPose = {method, half:thickness, data, task:state.taskId};
      half = thickness;
    }

    function algorithmChanged() {
      autoPose = null;
      half = halfNow();
      invalidate();
    }
    return {init, restore, config, enter, guard, ready, lock, unlock, setQuality, committed,
      algorithmChanged, rememberAutomatic, planes, loadChecked};
  }
  return {aa:controller(false), cg:controller(true), sideView};
})();
window.__gmxbuilderLoaded = window.__gmxbuilderLoaded || [];
window.__gmxbuilderLoaded.push('app_parts/orientation.js');
