"""Exercise pH edits, async suggestion races and the actual force-field payload."""

import pytest

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_ph_edit_invalidates_old_charge_and_discards_late_responses(page):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys
    from selenium.webdriver.support.ui import WebDriverWait

    # Function declarations exist before async page initialization has wired
    # the pH handlers. Drive an initialized page, as the real workflow does.
    WebDriverWait(page, 20).until(
        lambda driver: driver.execute_script("return initCustomLipidModal._done === true")
    )
    page.execute_async_script("""
        const done = arguments[0];
        state.taskId = 'ligand-ph-browser-test';
        state.taskType = {pipeline: 'solvator', visible_modules: ['forcefield']};
        document.getElementById('panel-forcefield').classList.add('active');
        document.getElementById('panel-forcefield').style.display = 'block';
        document.getElementById('ff-protein').value = 'amber14sb';
        initSimParams();
        window.phRequests = [];
        const originalFetch = window.fetch;
        window.fetch = async function(url, options) {
          if (String(url).includes('forcefield-compatibility')) {
            return {ok: true, json: async () => ({family: 'amber', ligand_names: ['AMP'],
              lipid_options: [{value: 'none', label: 'None', enabled: true}],
              ligand_options: [{value: 'gaff2', label: 'GAFF2', enabled: true}], ligands: []})};
          }
          if (String(url).includes('ligand-charge-suggestions')) {
            const pH = JSON.parse(options.body).pH;
            return new Promise(resolve => phRequests.push({pH, resolve}));
          }
          return originalFetch(url, options);
        };
        refreshForceFieldCompatibility().then(done);
    """)
    assert page.execute_script("return phRequests[0].pH;") == 7.0
    pH = page.find_element(By.ID, "ff-ligand-ph")
    pH.clear()
    pH.send_keys("13", Keys.TAB)
    WebDriverWait(page, 10).until(
        lambda d: d.execute_script("return phRequests.some(r => r.pH === 13);")
    )
    page.execute_script("""
        // Resolve by requested state, not the number of browser change events.
        phRequests.filter(r => r.pH === 13).forEach(r => r.resolve({ok:true,
          json: async () => ({pH:13, suggestions:{AMP:{status:'ok', net_charge:0,
          pH:13, formula:'C9H13N'}}})}));
        phRequests.filter(r => r.pH === 7).forEach(r => r.resolve({ok:true,
          json: async () => ({pH:7, suggestions:{AMP:{status:'ok', net_charge:1,
          pH:7, formula:'C9H14N+'}}})}));
    """)
    charge = page.find_element(By.CSS_SELECTOR, '[data-ligand-charge="AMP"]')
    WebDriverWait(page, 10).until(lambda d: charge.get_attribute("value") == "0")
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield;")
    assert config["ligand_pH"] == 13.0
    assert config["ligand_charges"] == {"AMP": 0}
    assert float(page.find_element(By.ID, "proc-pH").get_attribute("value")) == 13.0
    pH.clear()
    assert charge.get_attribute("value") == ""
    assert "solution pH" in page.execute_script("""
        try { buildModuleConfig('forcefield'); return 'unexpected success'; }
        catch (e) { return e.message; }
    """)
    charge.send_keys("1")  # An explicit user override survives the next pH edit.
    pH.send_keys("7.4", Keys.TAB)
    WebDriverWait(page, 10).until(
        lambda d: d.execute_script("return phRequests.some(r => r.pH === 7.4);")
    )
    assert charge.get_attribute("value") == "1"
    assert (
        page.execute_script("return buildModuleConfig('forcefield').forcefield.ligand_pH;") == 7.4
    )
    page.execute_script("""
        const input = document.getElementById('proc-pH');
        input.value = '8'; input.dispatchEvent(new Event('input', {bubbles:true}));
    """)
    assert pH.get_attribute("value") == "8"
    assert page.execute_script("return buildModuleConfig('forcefield').forcefield.ligand_pH;") == 8


def test_charmm_records_ph_without_silently_changing_explicit_state(page):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait

    WebDriverWait(page, 10).until(lambda d: d.execute_script("return !!window._forceFieldOptions;"))
    page.execute_script("""
        state.taskId = 'charmm-ph-browser-test';
        state.taskType = {pipeline:'solvator', visible_modules:['forcefield']};
        document.getElementById('ff-protein').value = 'charmm36m';
        document.getElementById('panel-forcefield').style.display = 'block';
        document.getElementById('ff-ligand').innerHTML =
          '<option value="charmm_compat">Local</option>';
        window._ffCompatibility = {ligand_names:['AMP']};
        initSimParams();
        renderLigandChargeInputs();
        setLigandEnvironmentPH(7.4);
    """)
    from selenium.webdriver.support.ui import Select

    Select(
        page.find_element(By.CSS_SELECTOR, '[data-charmm-identity-source="AMP"]')
    ).select_by_value("smiles")
    page.find_element(By.CSS_SELECTOR, '[data-charmm-smiles="AMP"]').send_keys(
        "C[C@H]([NH3+])Cc1ccccc1"
    )
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield;")
    assert config["ligand_pH"] == 7.4
    assert config["charmm_compat_smiles"]["AMP"] == "C[C@H]([NH3+])Cc1ccccc1"
    assert "overrides retain their supplied state" in page.execute_script(
        "return document.getElementById('ff-ligand-charges').textContent;"
    )


@pytest.mark.parametrize("workflow", ["membrane-bilayer", "solvator"])
@pytest.mark.parametrize("ligand", ["none", "gaff2", "cgenff", "charmm_compat"])
def test_protein_ph_change_respects_checked_ligand_dependency(page, workflow, ligand):
    result = page.execute_async_script(
        """
        const [workflow,ligand,done]=arguments;
        (async()=>{
          const steps=['input','forcefield','structure',workflow==='solvator'?'solvation':'orient'];
          Object.assign(state,{taskId:'pH',taskType:{id:workflow,visible_modules:steps},
                               currentStepIdx:2,wizardSteps:steps});
          document.querySelectorAll('.panel').forEach(el=>el.classList.toggle('active',el.id==='panel-structure'));
          markStepComplete(0);markStepComplete(1);markStepComplete(2);
          window._checkedConfig={forcefield:{ligand_ff:ligand,ligand_pH:7},structure:{pH:7}};
          const input=document.getElementById('proc-pH');
          for (const v of ['', '7.4']) {
            input.value=v;
            input.dispatchEvent(new Event('input',{bubbles:true}));
          }
          const prior=_checkedSteps.has('forcefield'),stale=_checkedSteps.has('structure');
          // Isolate the navigation logic from the pKa engine.
          window.validateStructureProtonationReady=()=>'';
          const sent=[];
          window._apiFetch=async(url, options)=>{
            sent.push(JSON.parse(options.body).config.pH);
            return {status:'ok',metrics:{}};
          };
          await _doCheckStep('structure','structure-check-status','structure-check-btn');
          const panel=document.getElementById('panel-structure');
          const next=panel.querySelector('.next-btn');
          const enabled=!next.disabled, back=panel.querySelector('.missing-prerequisite button');
          window.GMXOrientation.aa.enter=()=>{};
          next.click();
          return {prior,stale,sent,enabled,step:state.currentStepIdx,
                  recovery:!!back?.textContent.includes('Step 2')};
        })().then(done,e=>done({error:e.message}));
        """,
        workflow,
        ligand,
    )
    free = ligand == "none"
    assert result == dict(
        prior=free,
        stale=False,
        sent=[7.4] if free else [],
        enabled=free,
        step=3 if free else 2,
        recovery=not free,
    )


@pytest.mark.parametrize("workflow", ["membrane-bilayer", "solvator"])
def test_revisiting_checked_structure_preserves_protonation_until_edit(page, workflow):
    result = page.execute_async_script(
        """
        const [workflow,done]=arguments;
        (async()=>{
          const steps=['input','forcefield','structure',workflow==='solvator'?'solvation':'orient'];
          Object.assign(state,{taskId:'test',taskType:{id:workflow,visible_modules:steps},
                               currentStepIdx:2,wizardSteps:steps});
          document.querySelectorAll('.panel').forEach(el=>el.classList.toggle('active',el.id==='panel-structure'));
          markStepComplete(0);markStepComplete(1);
          window._checkedConfig={forcefield:{ligand_ff:'none',ligand_pH:7}};
          window.validateStructureProtonationReady=()=>'';
          const calls=[];
          window._apiFetch=async()=>{calls.push('check');return {status:'ok',metrics:{}}};
          window.runProtonation=()=>calls.push('compute');
          window.alert=()=>calls.push('alert');
          window.GMXOrientation.aa.enter=()=>{};
          await _doCheckStep('structure','structure-check-status','structure-check-btn');
          const panel=document.getElementById('panel-structure');
          const next=panel.querySelector('.next-btn');
          goToWizardStep(2);
          next.click();
          const first=state.currentStepIdx;
          goToWizardStep(2);
          await new Promise(resolve=>setTimeout(resolve,650));
          next.click();
          const second=state.currentStepIdx;
          goToWizardStep(2);
          const input=document.getElementById('proc-pH');
          input.value='8';input.dispatchEvent(new Event('input',{bubbles:true}));
          next.click();
          return {first,second,calls,edited:state.currentStepIdx,disabled:next.disabled,
                  stale:!!panel.querySelector('.step-progress[data-state=done]')};
        })().then(done,e=>done({error:e.message}));
        """,
        workflow,
    )
    assert result == dict(first=3, second=3, calls=["check"], edited=2, disabled=True, stale=False)
