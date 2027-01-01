/**
 * Ion Step — multi-species selection with per-ion concentration
 */
(function() {
  'use strict';

  var _ionCations = [{ name: "NA", charge: 1, conc: 0.15 }];
  var _ionAnions = [{ name: "CL", charge: -1, conc: 0.15 }];
  var _ionsChecked = false;
  var _systemConfirmed = false;
  var _ionViewer = null;
  var WATER_RESIDUES = ['SOL', 'HOH', 'WAT', 'TIP', 'TIP3', 'SPC', 'SPCE'];
  var ION_RESIDUES = ['NA', 'CL', 'K', 'LI', 'CS', 'CA', 'MG', 'ZN', 'BR', 'I'];

  var ION_POOL = {
    cations: [
      { name: "NA", label: "Na⁺", charge: 1, mass: 22.99 },
      { name: "K", label: "K⁺", charge: 1, mass: 39.10 },
      { name: "LI", label: "Li⁺", charge: 1, mass: 6.94 },
      { name: "CS", label: "Cs⁺", charge: 1, mass: 132.91 },
      { name: "CA", label: "Ca²⁺", charge: 2, mass: 40.08 },
      { name: "MG", label: "Mg²⁺", charge: 2, mass: 24.31 },
      { name: "ZN", label: "Zn²⁺", charge: 2, mass: 65.38 }
    ],
    anions: [
      { name: "CL", label: "Cl⁻", charge: -1, mass: 35.45 },
      { name: "BR", label: "Br⁻", charge: -1, mass: 79.90 },
      { name: "I", label: "I⁻", charge: -1, mass: 126.90 }
    ]
  };

  function getIonConc(ion) {
    return (typeof ion.conc === 'number') ? ion.conc : 0.15;
  }

  function invalidateIonCheck() {
    _ionsChecked = false;
    _systemConfirmed = false;
    revokeStepPass('ions');
    var status = document.getElementById('ion-check-status');
    if (status) { status.textContent = 'Changed — Check again'; status.style.color = '#d97706'; }
    var confirm = document.getElementById('ion-confirm-system-btn');
    if (confirm) confirm.disabled = true;
    var confirmStatus = document.getElementById('ion-confirm-system-status');
    if (confirmStatus) {
      confirmStatus.textContent = 'Ion settings changed. Run Check again before confirming.';
      confirmStatus.style.color = '#d97706';
    }
    updateNextButtonState();
  }

  function updateIonMethodWarning() {
    var method = document.getElementById('ion-method')?.value || 'random';
    var warning = document.getElementById('ion-method-warning');
    if (warning) warning.classList.toggle('hidden', method === 'random');
  }

  function renderIonCards() {
    var catC = document.getElementById("ion-cation-cards");
    var aniC = document.getElementById("ion-anion-cards");
    if (catC) catC.innerHTML = _ionCations.map(function(ion, i) { return cardHTML(i, ion, "cation"); }).join("");
    if (aniC) aniC.innerHTML = _ionAnions.map(function(ion, i) { return cardHTML(i, ion, "anion"); }).join("");
    wireEvents();
  }

  function cardHTML(idx, ion, type) {
    var pool = type === "cation" ? ION_POOL.cations : ION_POOL.anions;
    var opts = pool.map(function(p, pi) {
      var sel = p.name === ion.name ? " selected" : "";
      return '<option value="' + pi + '"' + sel + '>' + p.label + '</option>';
    }).join("");
    var c = getIonConc(ion);
    const row = (type === 'cation' ? 'Cation ' : 'Anion ') + (idx + 1);
    return '<div class="ion-card">' +
      '<select class="ion-species-sel" aria-label="' + row + ' species" data-type="' + type + '" data-idx="' + idx + '">' + opts + '</select>' +
      '<span class="ion-name">' + ion.name + '</span>' +
      '<span class="ion-charge">' + (ion.charge >= 0 ? '+' : '') + ion.charge + '</span>' +
      '<input class="ion-conc-input" aria-label="' + row + ' concentration (M)" type="number" data-type="' + type + '" data-idx="' + idx +
        '" value="' + c + '" step="any" required min="0" max="2.0" style="width:70px;" title="Concentration (M)">' +
      '<span class="hint" style="font-size:11px;">M</span>' +
      '<button type="button" class="ion-remove" aria-label="Remove ' + row + '" data-type="' + type + '" data-idx="' + idx + '" title="Remove">×</button>' +
      '</div>';
  }

  function wireEvents() {
    // Species change
    document.querySelectorAll(".ion-species-sel").forEach(function(sel) {
      sel.onchange = function() {
        var type = sel.dataset.type;
        var idx = parseInt(sel.dataset.idx);
        var pool = type === "cation" ? ION_POOL.cations : ION_POOL.anions;
        var chosen = pool[parseInt(sel.value)];
        if (chosen) {
          var arr = type === "cation" ? _ionCations : _ionAnions;
          var oldConc = arr[idx].conc;
          arr[idx] = { name: chosen.name, charge: chosen.charge, conc: oldConc };
          const card = sel.closest('.ion-card');
          card.querySelector('.ion-name').textContent = chosen.name;
          card.querySelector('.ion-charge').textContent = (chosen.charge > 0 ? '+' : '') + chosen.charge;
          invalidateIonCheck();
        }
      };
    });

    // Concentration change
    document.querySelectorAll(".ion-conc-input").forEach(function(inp) {
      inp.oninput = inp.onchange = function() {
        const arr = inp.dataset.type === 'cation' ? _ionCations : _ionAnions;
        const ion = arr[Number(inp.dataset.idx)];
        if (ion) ion.conc = inp.valueAsNumber;
        invalidateIonCheck();
      };
    });

    // Remove
    document.querySelectorAll(".ion-remove").forEach(function(btn) {
      btn.onclick = function() {
        var type = btn.dataset.type;
        var idx = parseInt(btn.dataset.idx);
        var arr = type === "cation" ? _ionCations : _ionAnions;
        if (arr.length > 1) {
          arr.splice(idx, 1);
          renderIonCards();
          document.querySelectorAll('#ion-' + type + '-cards select')[Math.min(idx, arr.length - 1)].focus();
          invalidateIonCheck();
        }
      };
    });
  }

  function addIonSpecies(type) {
    var arr = type === "cation" ? _ionCations : _ionAnions;
    var pool = type === "cation" ? ION_POOL.cations : ION_POOL.anions;
    var used = {};
    arr.forEach(function(i) { used[i.name] = true; });
    var avail = pool[0];
    for (var k = 0; k < pool.length; k++) {
      if (!used[pool[k].name]) { avail = pool[k]; break; }
    }
    arr.push({ name: avail.name, charge: avail.charge, conc: 0.15 });
    renderIonCards();
    document.querySelectorAll('#ion-' + type + '-cards select')[arr.length - 1].focus();
    invalidateIonCheck();
  }

  function renderIonSummary(metrics) {
    var salt = metrics.salt_counts || {};
    var neutralizing = metrics.neutralizing_counts || {};
    var totals = metrics.total_counts || {};
    var concentrations = metrics.concentrations_m || {};
    var tbody = document.getElementById("ion-summary-body");
    var resultDiv = document.getElementById("ion-result");
    var footer = document.getElementById("ion-summary-footer");
    if (!tbody) return;
    var rows = "";
    Object.keys(totals).forEach(function(name) {
      var pool = ION_POOL.cations.concat(ION_POOL.anions);
      var ion = pool.find(function(item) { return item.name === name; }) || { charge: 0 };
      rows += '<tr><td>' + escapeHtml(String(name)) + '</td><td>' + (ion.charge > 0 ? '+' : '') + ion.charge +
        '</td><td>' + Number(salt[name] || 0) + '</td><td>' + Number(neutralizing[name] || 0) +
        '</td><td><b>' + Number(totals[name]) + '</b></td><td>' + Number(concentrations[name] ?? 0) + '</td></tr>';
    });
    tbody.innerHTML = rows;
    resultDiv.classList.remove("hidden");
    footer.textContent = '✓ Backend-validated: solute ' + Number(metrics.solute_charge_e || 0).toFixed(0) +
      ' e, ions ' + Number(metrics.ion_charge_e || 0).toFixed(0) + ' e, final ' +
      Number(metrics.final_charge_e || 0).toFixed(0) + ' e; replaced ' +
      (metrics.waters_replaced || 0) + ' complete water molecules.';
    footer.className = "ion-summary-footer ok";
  }

  function countWaterOxygens(pdb) {
    var count = 0;
    pdb.split('\n').forEach(function(line) {
      if (line.indexOf('ATOM  ') !== 0 && line.indexOf('HETATM') !== 0) return;
      var residue = line.substring(17, 20).trim();
      var element = line.length >= 78 ? line.substring(76, 78).trim().toUpperCase() : '';
      var atomName = line.substring(12, 16).trim().toUpperCase();
      if (WATER_RESIDUES.indexOf(residue) >= 0 &&
          (element === 'O' || atomName === 'O' || atomName === 'OW' || atomName === 'OH2')) {
        count += 1;
      }
    });
    return count;
  }

  function applyIonSystemStyles(viewer) {
    // Use the same water and ion representations as input and checkpoint views.
    viewer.setStyle({resn: WATER_RESIDUES}, {});
    viewer.setStyle({resn: WATER_RESIDUES, elem: 'O'}, GMXStyle.representation('SOLVENT', 'SOL'));
    ION_RESIDUES.forEach(name =>
      viewer.setStyle({resn: name}, GMXStyle.representation('IONS', name)));
  }

  async function renderIonViewer() {
    var host = document.getElementById('ion-viewer');
    if (!host || !state.taskId) return false;
    // 3Dmol positions its canvas absolutely. Keep it anchored to the
    // specified review panel instead of the page/viewport origin.
    host.style.position = 'relative';
    host.style.overflow = 'hidden';
    try { await GMXAssets.viewer(); } catch (error) {
      var unavailable = document.getElementById('ion-confirm-system-status');
      if (unavailable) {
        unavailable.textContent = '3D viewer library is unavailable; reload the page before confirmation.';
        unavailable.style.color = '#dc2626';
      }
      return false;
    }
    var pdb = await _loadStepViewerPdb('ions');
    if (!pdb) return false;
    if (_ionViewer) {
      try { _ionViewer.clear(); } catch (error) {}
      _ionViewer = null;
    }
    while (host.firstChild) host.removeChild(host.firstChild);
    _ionViewer = $3Dmol.createViewer(host, {backgroundColor: window.gmxViewerBackground(), antialias: true});
    var viewer = _ionViewer;
    viewer.setBackgroundColor(window.gmxViewerBackground());
    viewer.setSlab(-100000, 100000);
    viewer.addModel(pdb, 'pdb');
    if (typeof _applyUnifiedStyle === 'function') {
      _applyUnifiedStyle(viewer, pdb);
    } else {
      GMXStyle.apply(viewer, GMXStyle.pdbAtoms(viewer, pdb));
    }
    applyIonSystemStyles(viewer);
    var waterCount = countWaterOxygens(pdb);
    var viewerLabel = document.getElementById('ion-viewer-label');
    if (viewerLabel) {
      viewerLabel.textContent = waterCount > 0
        ? waterCount.toLocaleString() + ' waters shown in blue; ions shown as large spheres.'
        : 'No water molecules are present in this checked system; ions are shown as large spheres.';
      viewerLabel.style.color = waterCount > 0 ? '#64748b' : '#d97706';
    }

    var boxA = 0, boxB = 0, boxC = 0;
    pdb.split('\n').some(function(line) {
      if (line.indexOf('CRYST1') !== 0) return false;
      boxA = Number(line.substring(6, 15));
      boxB = Number(line.substring(15, 24));
      boxC = Number(line.substring(24, 33));
      return true;
    });
    if (boxA > 0 && boxB > 0 && boxC > 0 && typeof drawOrthogonalBox === 'function') {
      drawOrthogonalBox(viewer, boxA, boxB, boxC, {x: 0, y: 0, z: 0});
    }
    viewer.zoomTo();
    viewer.render();
    viewer.setSlab(-100000, 100000);
    return true;
  }

  function confirmSimulationSystem() {
    if (!_ionsChecked || !_ionViewer) return;
    _systemConfirmed = true;
    var status = document.getElementById('ion-confirm-system-status');
    if (status) {
      status.textContent = '✓ Simulation system confirmed. Next is now enabled.';
      status.style.color = '#059669';
    }
    updateNextButtonState();
    updateStepNavHighlight();
  }

  async function runIonCheck() {
    var statusEl = document.getElementById("ion-check-status");
    var button = document.getElementById('ion-check-btn');
    if (!state.taskId) {
      statusEl.textContent = '✗ No task loaded';
      statusEl.style.color = '#dc2626';
      return;
    }
    if (_stepRunning) {
      statusEl.textContent = 'Please wait — another step is running';
      statusEl.style.color = '#d97706';
      return;
    }
    const invalid = document.querySelector('.ion-conc-input:invalid, #ion-exclusion:invalid');
    if (invalid) {
      invalidateIonCheck();
      invalid.reportValidity();
      return;
    }
    revokeStepPass('ions');
    var progress = startStepProgress('ions', 'ion-check-btn', 'ion-check-status');
    const current = stepResponseGuard('ions', progress);
    try {
      _stepRunning = true;
      button.disabled = true;
      statusEl.textContent = '';
      statusEl.style.color = '#d97706';
      const cfg = buildModuleConfig('ions').ions;
      if (!cfg || !Array.isArray(cfg.cations) || !Array.isArray(cfg.anions) ||
          !cfg.concentration || !Number.isFinite(cfg.exclusion_radius) ||
          ![...cfg.cations, ...cfg.anions].every(name => Number.isFinite(cfg.concentration[name]))) {
        throw new Error('Ion settings are incomplete. Check the solvent and ion selections.');
      }
      var result = await _apiFetch('/api/step/' + state.taskId + '/ions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: cfg })
      });
      if (!current()) return;
      if (result.status !== 'ok') throw new Error(result.error || 'Ion placement failed');
      finishStepProgress(progress, true);
      var metrics = (result.metrics || {}).ions || {};
      renderIonSummary(metrics);
      _ionsChecked = true;
      _checkedSteps.add('ions');
      _checkedConfig = _checkedConfig || {};
      _checkedConfig.ions = cfg;
      (result.invalidated_steps || []).forEach(function(step) {
        _checkedSteps.delete(step);
        clearStepProgress(step);
      });
      statusEl.textContent = '';
      statusEl.style.color = '#059669';
      _systemConfirmed = false;
      if (window.invalidateFinalReview) window.invalidateFinalReview();
      statusEl.textContent = '✓ Ion Check complete. Continue to Final Structure Review.';
      updateStepNavHighlight();
    } catch (error) {
      if (!current()) return;
      finishStepProgress(progress, false, error.message || 'Ion check failed');
      invalidateIonCheck();
      statusEl.textContent = '';
      statusEl.style.color = '#dc2626';
    } finally {
      _stepRunning = false;
      button.disabled = false;
      finishUnfinishedStepProgress(progress);
      updateNextButtonState();
    }
  }

  // ---- init ----
  document.addEventListener("DOMContentLoaded", function() {
    var addCat = document.getElementById("ion-add-cation");
    var addAni = document.getElementById("ion-add-anion");
    var checkBtn = document.getElementById("ion-check-btn");
    var neutCb = document.getElementById("ion-neutralize");
    var neutPair = document.getElementById("ion-neutralize-pair");
    var confirmSystem = document.getElementById('ion-confirm-system-btn');

    if (neutCb && neutPair) {
      neutCb.onchange = function() {
        if (neutCb.checked) neutPair.classList.remove("hidden");
        else neutPair.classList.add("hidden");
        invalidateIonCheck();
      };
      if (neutCb.checked) neutPair.classList.remove("hidden");
      else neutPair.classList.add("hidden");
    }

    if (addCat) addCat.onclick = function() { addIonSpecies("cation"); };
    if (addAni) addAni.onclick = function() { addIonSpecies("anion"); };
    if (checkBtn) checkBtn.onclick = function() { runIonCheck(); };

    ["ion-method", "ion-exclusion", "ion-neutralize-cation", "ion-neutralize-anion"].forEach(function(id) {
      var element = document.getElementById(id);
      if (element) element.addEventListener('change', function() {
        invalidateIonCheck();
        if (id === 'ion-method') updateIonMethodWarning();
      });
    });

    renderIonCards();
    updateIonMethodWarning();

    document.getElementById('ion-exclusion')?.addEventListener('input', invalidateIonCheck);
    window.restoreIonConfig = function(cfg) {
      function species(kind, fallback) {
        const names = cfg[kind + 's'] || [cfg[kind] || fallback];
        return names.map(raw => {
          const name = String(raw).trim().toUpperCase();
          const match = ION_POOL[kind + 's'].find(item => item.name === name);
          if (!match) throw new Error('Unsupported saved ion species.');
          const conc = typeof cfg.concentration === 'object' && cfg.concentration
            ? cfg.concentration[name] ?? 0 : cfg.concentration ?? 0.15;
          return {...match, conc: Number(conc)};
        });
      }
      _ionCations = species('cation', 'NA');
      _ionAnions = species('anion', 'CL');
      neutCb.checked = cfg.neutralize !== false;
      neutPair.classList.toggle('hidden', !neutCb.checked);
      for (const [kind, ions, fallback] of [['cation', _ionCations, 'NA'], ['anion', _ionAnions, 'CL']]) {
        const control = document.getElementById('ion-neutralize-' + kind);
        const name = String(cfg['neutralize_' + kind] || ions[0]?.name || fallback).trim().toUpperCase();
        if (![...control.options].some(option => option.value === name)) {
          const item = ION_POOL[kind + 's'].find(entry => entry.name === name);
          if (!item) throw new Error('Unsupported saved neutralizing ion.');
          control.add(new Option(item.label, name));
        }
        control.value = name;
      }
      document.getElementById('ion-method').value = cfg.ion_method || 'random';
      document.getElementById('ion-exclusion').value = cfg.exclusion_radius ?? 0.35;
      renderIonCards();
      updateIonMethodWarning();
    };
    window._getIonCations = function() { return _ionCations.map(function(i) { return i.name; }); };
    window._getIonAnions = function() { return _ionAnions.map(function(i) { return i.name; }); };
    window._getIonConcs = function() {
      var result = {};
      _ionCations.forEach(function(i) { result[i.name] = i.conc; });
      _ionAnions.forEach(function(i) { result[i.name] = i.conc; });
      return result;
    };
    window._isIonsChecked = function() { return _ionsChecked; };
    window._setIonsChecked = function(v) {
      _ionsChecked = Boolean(v);
      _systemConfirmed = false;
      if (confirmSystem) confirmSystem.disabled = true;
    };
    window._setSystemConfirmed = function(v) {
      _systemConfirmed = Boolean(v) && _ionsChecked;
      if (confirmSystem) confirmSystem.disabled = true;
    };
    window._isSystemConfirmed = function() { return _systemConfirmed; };
    window._renderIonViewer = renderIonViewer;
    window._applyIonSystemStyles = applyIonSystemStyles;
    window._countIonViewerWaters = countWaterOxygens;
  });

})();

window.__gmxbuilderLoaded = window.__gmxbuilderLoaded || [];
window.__gmxbuilderLoaded.push('ions.js');
