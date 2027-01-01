"""Exercise the actual CHARMM selector, local inputs, upload toggle and payload."""

import pytest

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_local_default_inputs_research_toggle_and_upload_preservation(page):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select, WebDriverWait

    page.execute_async_script("""
        const done = arguments[arguments.length - 1];
        window.identityErrors = [];
        window.addEventListener('error', event => identityErrors.push(event.message));
        state.taskId = 'local-compat-browser-test';
        state.taskType = {pipeline: 'solvator', visible_modules: ['forcefield']};
        const panel = document.getElementById('panel-forcefield');
        panel.classList.add('active'); panel.style.display = 'block';
        document.getElementById('ff-protein').value = 'charmm36m';
        initSimParams();
        const originalFetch = window.fetch;
        window.fetch = async function(url, options) {
          if (String(url).includes('forcefield-compatibility')) {
            return {ok: true, json: async () => ({family: 'charmm', ligand_names: ['LIG'],
              lipid_options: [{value: 'none', label: 'None', enabled: true}],
              ligand_options: [
                {value: 'charmm_compat', label: 'Local CHARMM-compatible builder', enabled: true},
                {value: 'cgenff', label: 'CGenFF / ParamChem import', enabled: true}],
                ligands: []})};
          }
          return originalFetch(url, options);
        };
        refreshForceFieldCompatibility().then(done);
    """)
    selector = Select(page.find_element(By.ID, "ff-ligand"))
    assert selector.first_selected_option.get_attribute("value") == "charmm_compat"
    assert len(selector.options) == 2
    Select(
        page.find_element(By.CSS_SELECTOR, '[data-charmm-identity-source="LIG"]')
    ).select_by_value("smiles")
    smiles = page.find_element(By.CSS_SELECTOR, '[data-charmm-smiles="LIG"]')
    smiles.send_keys("CCCCO")
    checkbox = page.find_element(By.ID, "ff-charmm-research")
    assert not checkbox.is_selected()
    checkbox.click()
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield;")
    assert config["charmm_compat_smiles"] == {"LIG": "CCCCO"}
    assert config["charmm_compat_allow_research"] is True
    selector.select_by_value("cgenff")
    WebDriverWait(page, 5).until(
        lambda _: page.find_elements(By.CSS_SELECTOR, '[data-cgenff-mol2="LIG"]')
    )
    assert page.find_elements(By.CSS_SELECTOR, '[data-cgenff-mol2="LIG"]'), page.execute_script("""
        return {errors: identityErrors, source: document.getElementById('ff-ligand').value,
          contents: document.getElementById('ff-ligand-charges').innerHTML};
    """)
    assert not page.find_elements(By.ID, "ff-charmm-research")
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield;")
    assert config["charmm_compat_smiles"] == {}
    assert config["charmm_compat_allow_research"] is False
    page.execute_async_script(
        "const done=arguments[0]; refreshForceFieldCompatibility().then(done);"
    )
    assert selector.first_selected_option.get_attribute("value") == "cgenff"
    page.execute_script("""
        _cgenffUploads.LIG = {ready: true, force_field: 'charmm36m'};
        const original = window.fetch;
        const errorBody = JSON.stringify({error: 'Validation queue is full'});
        window.fetch = (url, options) => String(url).includes('/api/cgenff-upload/')
          ? Promise.resolve(new Response(errorBody, {status: 503}))
          : original(url, options);
        const inputs = [['[data-cgenff-mol2]', 'LIG.mol2'], ['[data-cgenff-str]', 'LIG.str']];
        for (const [selector, filename] of inputs) {
          const transfer = new DataTransfer();
          transfer.items.add(new File(['candidate'], filename));
          document.querySelector(selector).files = transfer.files;
        }
        document.querySelector('[data-cgenff-status="LIG"]').previousElementSibling.click();
    """)
    WebDriverWait(page, 5).until(
        lambda _: (
            "Last confirmed package"
            in page.find_element(By.CSS_SELECTOR, '[data-cgenff-status="LIG"]').text
        )
    )
    assert page.execute_script("return collectCGenFFParameters()") == {"LIG": {"uploaded": True}}
    selector.select_by_value("charmm_compat")
    page.execute_script("_cgenffUploads.LIG = {ready: true, force_field: 'charmm36m'};")
    assert (
        page.execute_script("return buildModuleConfig('forcefield').forcefield.cgenff_parameters;")
        == {}
    )
    assert (
        page.find_element(By.CSS_SELECTOR, '[data-charmm-smiles="LIG"]').get_attribute("value")
        == "CCCCO"
    )
    assert page.find_element(By.ID, "ff-charmm-research").is_selected()


def test_real_mol2_upload_is_available_and_selected_in_payload(page, tmp_path, monkeypatch):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select, WebDriverWait

    from tests.test_ligand_identity import ethanol_mol2, task

    task_id = task(tmp_path, monkeypatch)
    page.execute_script(
        """
        state.taskId = arguments[0];
        state.taskType = {pipeline:'solvator', visible_modules:['forcefield']};
        document.getElementById('panel-forcefield').style.display = 'block';
        document.getElementById('ff-protein').value = 'charmm36m';
        document.getElementById('ff-ligand').innerHTML =
          '<option value="charmm_compat">Local</option>';
        window._ffCompatibility = {ligand_names:['LIG']};
        initSimParams(); renderLigandChargeInputs();
    """,
        task_id,
    )
    Select(
        page.find_element(By.CSS_SELECTOR, '[data-charmm-identity-source="LIG"]')
    ).select_by_value("mol2")
    file = page.find_element(By.CSS_SELECTOR, '[data-charmm-mol2="LIG"]')
    assert file.is_displayed()

    def select_file(contents):
        # Firefox may run in a separate /tmp namespace. Supply a real browser
        # File and dispatch the same change event as the native file picker.
        page.execute_script(
            """
            const transfer = new DataTransfer();
            transfer.items.add(new File([arguments[1]], 'ligand.mol2', {type:'chemical/x-mol2'}));
            arguments[0].files = transfer.files;
            arguments[0].dispatchEvent(new Event('change', {bubbles:true}));
        """,
            file,
            contents,
        )

    select_file(ethanol_mol2().decode())
    WebDriverWait(page, 15).until(
        lambda _: (
            "supplied MOL2"
            in page.find_element(By.CSS_SELECTOR, '[data-ligand-identity-status="LIG"]').text
        )
    )
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield")
    assert config["charmm_compat_smiles"] == {}
    assert config["charmm_compat_mol2"]["LIG"]["uploaded"] is True
    assert len(config["charmm_compat_mol2"]["LIG"]["sha256"]) == 64
    select_file("not a molecule")
    WebDriverWait(page, 15).until(
        lambda _: (
            "MOL2 must contain"
            in page.find_element(By.CSS_SELECTOR, '[data-ligand-identity-status="LIG"]').text
        )
    )
    assert (
        page.execute_script(
            "return buildModuleConfig('forcefield').forcefield.charmm_compat_mol2.LIG.sha256"
        )
        is None
    )


def test_automatic_default_and_late_identification_cannot_replace_override(page):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select, WebDriverWait

    page.execute_script("""
        state.taskId = 'identity-race';
        state.taskType = {pipeline:'solvator', visible_modules:['forcefield']};
        document.getElementById('panel-forcefield').style.display = 'block';
        document.getElementById('ff-protein').value = 'charmm36m';
        document.getElementById('ff-ligand').innerHTML =
          '<option value="charmm_compat">Local</option>';
        window._ffCompatibility = {ligand_names:['LIG']};
        window.identityRequests = [];
        const originalFetch = window.fetch;
        window.fetch = function(url, options) {
          if (String(url).includes('/api/ligand-chemistry/')) {
            return new Promise(resolve => identityRequests.push({
              body:JSON.parse(options.body), resolve}));
          }
          return originalFetch(url, options);
        };
        initSimParams(); renderLigandChargeInputs();
    """)
    mode = Select(page.find_element(By.CSS_SELECTOR, '[data-charmm-identity-source="LIG"]'))
    assert mode.first_selected_option.get_attribute("value") == "auto"
    assert not page.find_element(By.CSS_SELECTOR, '[data-charmm-smiles="LIG"]').is_displayed()
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield;")
    assert config["charmm_compat_smiles"] == {}
    assert config["charmm_compat_mol2"] == {}
    WebDriverWait(page, 10).until(
        lambda _: page.execute_script("return identityRequests.length > 0")
    )
    page.execute_script("setLigandEnvironmentPH(8.0)")
    WebDriverWait(page, 10).until(
        lambda _: page.execute_script("return identityRequests.length >= 2")
    )
    page.execute_script("""
        identityRequests.at(-1).resolve({ok:true,json:async()=>({ligands:{LIG:{
          status:'needs_input',error:'ambiguous at new pH'}}})});
    """)

    def status():
        return page.find_element(By.CSS_SELECTOR, '[data-ligand-identity-status="LIG"]').text

    WebDriverWait(page, 10).until(lambda _: "ambiguous at new pH" in status())
    page.execute_script("""
        identityRequests[0].resolve({ok:true,json:async()=>({ligands:{LIG:{status:'ok',smiles:'OLD',source:'coordinate_perception',net_charge:0}}})});
    """)
    assert "OLD" not in status()
    mode.select_by_value("smiles")
    page.find_element(By.CSS_SELECTOR, '[data-charmm-smiles="LIG"]').send_keys("CCO")
    assert page.execute_script(
        "return buildModuleConfig('forcefield').forcefield.charmm_compat_smiles"
    ) == {"LIG": "CCO"}
    Select(
        page.find_element(By.CSS_SELECTOR, '[data-charmm-identity-source="LIG"]')
    ).select_by_value("auto")
    assert (
        page.execute_script(
            "return buildModuleConfig('forcefield').forcefield.charmm_compat_smiles"
        )
        == {}
    )


def test_cgenff_download_and_review_require_explicit_confirmation(page):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait

    page.execute_script("""
        state.taskId = 'test-download';
        initSimParams();
        state.taskType = {pipeline: 'solvator', visible_modules: ['forcefield']};
        const panel = document.getElementById('panel-forcefield');
        panel.classList.add('active'); panel.style.display = 'block';
        document.getElementById('ff-protein').value = 'charmm36m';
        document.getElementById('ff-ligand').replaceChildren(new Option('CGenFF','cgenff'));
        window._ffCompatibility={ligand_names:['LIG']};
        setLigandEnvironmentPH(7.4);
        _cgenffUploads.LIG={ready:true,force_field:'charmm36m'};
        const original = window.fetch;
        window.fetch=async (url,options)=>{
          if (!String(url).includes('/api/ligand-chemistry/')) return original(url,options);
          const {backend,ligand_pH}=JSON.parse(options.body);
          const result=backend==='cgenff_prepare' ?
            {mol2:'candidate',filename:'LIG.mol2',net_charge:1,smiles:'[NH4+]'} :
            {review:{status:'mismatch',mol2_residue:'MOL',str_residue:'S-EXT',
              net_charge:0,predicted_charge:1,pH:ligand_pH,confirmation:'token'+ligand_pH,
              differences:[{atom:'N1',uploaded_h:2,predicted_h:3}]}};
          return new Response(JSON.stringify(result));
        };
        document.addEventListener('click', e=>{
          if (e.target.download) { e.preventDefault(); window.downloaded = e.target.download; }
        });
        renderLigandChargeInputs();
    """)
    wait = WebDriverWait(page, 5)
    check = '[data-cgenff-confirm="LIG"]'
    wait.until(lambda _: page.find_elements(By.CSS_SELECTOR, check))
    assert "S-EXT" in page.find_element(By.CSS_SELECTOR, "[data-cgenff-review]").text

    def selected():
        return page.execute_script(
            "return buildModuleConfig('forcefield').forcefield.cgenff_confirmations;"
        )

    assert selected() == {}
    page.find_element(By.CSS_SELECTOR, "[data-cgenff-download]").click()
    wait.until(lambda _: page.execute_script("return window.downloaded") == "LIG.mol2")
    assert selected() == {}
    page.find_element(By.CSS_SELECTOR, check).click()
    assert selected() == {"LIG": "token7.4"}
    page.execute_script("setLigandEnvironmentPH(7)")
    assert selected() == {}
    wait.until(lambda _: page.find_elements(By.CSS_SELECTOR, check))
    assert not page.find_element(By.CSS_SELECTOR, check).is_selected()


def test_multi_ligand_opt_in_and_gaff_explicit_state_payload(page):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select, WebDriverWait

    page.execute_script("""
        state.taskId='ligand-state-browser';
        state.taskType={pipeline:'solvator',visible_modules:['forcefield']};
        document.getElementById('panel-forcefield').classList.add('active');
        initSimParams();
        const select=document.getElementById('ff-ligand');
        select.replaceChildren(new Option('Local','charmm_compat'),new Option('GAFF2','gaff2'));
        window._ffCompatibility={family:'charmm',ligand_names:['LIG','ABC']};
        window.requests=[];
        window.fetch=async (url,options) => {
          if (String(url).includes('/api/ligand-charge-suggestions/')) {
            const inputs=JSON.parse(options.body);
            requests.push(inputs);
            const manual=!!inputs.charmm_compat_smiles.LIG;
            return {ok:true,json:async()=>({pH:7,suggestions:{LIG:{pH:7,status:'ok',
              method:manual?'user_smiles':'auto',net_charge:manual?-1:0,
              formula:manual?'C2H5O-':'C2H6O'}}})};
          }
          return {ok:true,json:async()=>({ligands:{}})};
        };
        renderLigandChargeInputs();
    """)
    assert not page.find_element(By.ID, "ff-amber-hint").is_displayed()
    page.find_element(By.ID, "ff-charmm-research-1").click()
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield")
    assert config["charmm_compat_research_ligands"] == ["ABC"]
    page.execute_script("""
        window._ffCompatibility.family='amber';
        document.getElementById('ff-ligand').value='gaff2';
        renderLigandChargeInputs();
    """)
    Select(
        page.find_element(By.CSS_SELECTOR, '[data-charmm-identity-source="LIG"]')
    ).select_by_value("smiles")
    page.find_element(By.CSS_SELECTOR, '[data-charmm-smiles="LIG"]').send_keys("CC[O-]")
    WebDriverWait(page, 5).until(
        lambda d: (
            d.find_element(By.CSS_SELECTOR, '[data-ligand-charge="LIG"]').get_attribute("value")
            == "-1"
        )
    )
    config = page.execute_script("return buildModuleConfig('forcefield').forcefield")
    assert config["charmm_compat_smiles"] == {"LIG": "CC[O-]"}
    assert config["charmm_compat_allow_research"] is False
    assert "charmm_compat_research_ligands" not in config
    assert page.execute_script("return requests.at(-1).charmm_compat_smiles.LIG") == "CC[O-]"
