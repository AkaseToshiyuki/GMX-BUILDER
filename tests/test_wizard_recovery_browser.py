"""Browser regressions for navigation, recovery and the actual submitted settings."""

import pytest

from gmxbuilder.web.task_types import get_task_type_detail

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def scenario(page, body, *args, workflow="pure-membrane"):
    """Use the real page, replacing only task data, the viewer and installed catalogs."""
    result = page.execute_async_script(
        """
        const [task, args, done] = arguments;
        const id = 'a'.repeat(32), other = 'b'.repeat(32);
        const el = name => document.getElementById(name);
        const visible = name => !!el(name).getClientRects().length;
        const json = (data, status=200) => Response.json(data, {status});
        const saved = {task_id:id, task_type:task, task_type_id:task.id, pdb_info:{num_atoms:0},
          steps_completed:task.visible_modules.slice(0,-2), resume_step:'final_review'};
        const posts = [];
        const option = value => ({value, label:value, enabled:true});
        const report = {family:'amber', lipid_options:['lipid21','gaff2'].map(option),
          ligand_options:[option('none')], ligand_names:[]};
        window._forceFieldOptions = ['amber14sb','charmm36m'].map(name=>(
          {name, installed:true, water_model:'tip3p'}));
        window._allWaterModels = [
          {name:'tip3p', full_name:'TIP3P', n_atoms:3},
          {name:'spce', full_name:'SPCE', n_atoms:3, supported_force_fields:['charmm36m']}];
        renderProteinForceFieldOptions();
        window.v4CompositionErrors = () => [];
        window.loadTaskCustomLipids = async () => {};
        window.GMXViewer.render = async () => null;
        window.renderFinalReview = async () => {};
        window.fetch = async (url, options={}) => {
          if (options.method === 'POST') posts.push([url, JSON.parse(options.body)]);
          if (url.endsWith('/resume')) return json(saved);
          if (url.startsWith('/api/steps/')) return json({steps:saved.steps_completed});
          if (url.startsWith('/api/task-type/')) return json(task);
          if (url.startsWith('/api/forcefield-compatibility/')) return json(report);
          if (url === '/api/tasks') return json({task_id:other});
          if (url === '/api/build') return json({status:'started',task_id:id});
          if (url.startsWith('/api/step/')) return json({status:'ok',metrics:{}});
          return json({});
        };
        (async () => {
        """
        + body
        + """
        })().then(done, error=>done({scenarioError:String(error), stack:error.stack}));
        """,
        get_task_type_detail(workflow),
        args,
    )
    assert not isinstance(result, dict) or "scenarioError" not in result, result
    return result


@pytest.mark.parametrize("dry,cycle", [(True, False), (False, True), (False, False)])
def test_ion_recipe_after_solvent_changes(page, dry, cycle):
    result = scenario(
        page,
        """
        saved.resume_step = 'solvation';
        saved.step_solvation_config = {enabled:!args[0]};
        saved.steps_completed = ['forcefield','membrane'];
        if (args[0]) task.visible_modules = task.visible_modules.filter(name=>name!=='ions');
        await resumeTask(id);
        const toggle = el('pure-membrane-include-solvent');
        if (args[1]) toggle.click();
        const dry = !toggle.checked && !state.wizardSteps.includes('ions') &&
          !buildModuleConfig().ions;
        if (!toggle.checked) toggle.click();
        await _doCheckStep('solvation','solv-check-status','solv-check-btn');
        goToNextStep();
        const cation = el('ion-cation-cards').querySelector('select');
        cation.focus();
        cation.value='1';
        cation.dispatchEvent(new Event('change'));
        const focused = document.activeElement === cation;
        el('ion-add-anion').click();
        const added = document.activeElement.getAttribute('aria-label');
        el('ion-anion-cards').querySelectorAll('button')[1].click();
        const after = document.activeElement.getAttribute('aria-label');
        for (const input of document.querySelectorAll('.ion-conc-input')) {
          input.value='0.25'; input.dispatchEvent(new Event('input'));
        }
        el('ion-neutralize-cation').value = 'K';
        el('ion-exclusion').value = '0.48';
        el('prod-dt-0').value = '3';
        el('ion-check-btn').click();
        while (_stepRunning) await new Promise(requestAnimationFrame);
        const sent = posts.find(([url])=>url.endsWith('/ions'))?.[1]?.config;
        return {dry, focused, added, after, sent, visible:visible('panel-ions'),
          checked:_checkedConfig?.ions, labels:[cation.getAttribute('aria-label'),
            el('ion-cation-cards').querySelector('input').getAttribute('aria-label'),
            el('ion-cation-cards').querySelector('button').getAttribute('aria-label')]};
        """,
        dry,
        cycle,
    )
    assert result["dry"] == (dry or cycle)
    assert result["focused"] and result["visible"]
    assert result["added"] == "Anion 2 species" and result["after"] == "Anion 1 species"
    assert result["labels"] == ["Cation 1 species", "Cation 1 concentration (M)", "Remove Cation 1"]
    assert (
        result["sent"]
        == result["checked"]
        == {
            "cations": ["K"],
            "anions": ["CL"],
            "concentration": {"K": 0.25, "CL": 0.25},
            "neutralize": True,
            "neutralize_cation": "K",
            "neutralize_anion": "CL",
            "exclusion_radius": 0.48,
            "ion_method": "random",
        }
    )


@pytest.mark.parametrize(
    "protein,water,lipid",
    [("charmm36m", "spce", "charmm36m"), ("amber14sb", "tip3p", "gaff2")],
)
def test_saved_forcefield_visible_and_rechecked_despite_invalid_later_stage(
    page, protein, water, lipid
):
    result = scenario(
        page,
        """
        const [name,water_model,lipid_ff] = args;
        if (name === 'charmm36m') {
          report.family='charmm'; report.lipid_options=[option(lipid_ff)];
        }
        saved.step_forcefield_config = {name,water_model,lipid_ff,
          ligand_ff:'none',system_name:'trial'};
        saved.resume_step='membrane';
        await resumeTask(id);
        const initial = ['ff-protein','ff-water-model','ff-lipid','system-name',
          'water-model-display']
          .map(key=>el(key).value);
        el('prod-dt-0').value='3';
        goToWizardStep(0);
        await refreshForceFieldCompatibility();
        await _doCheckStep('forcefield','forcefield-check-status','forcefield-check-btn');
        const payload = posts.find(([url])=>url.endsWith('/forcefield'))[1].config;
        await runBuild();
        return {initial, checked:_checkedSteps.has('forcefield'),
          sent:[payload.name,payload.water_model,payload.lipid_ff,payload.system_name],
          build:posts.some(([url])=>url==='/api/build')};
        """,
        protein,
        water,
        lipid,
    )
    expected = [protein, water, lipid, "trial"]
    assert result["initial"] == [*expected, water.upper()]
    assert result["sent"] == expected
    assert result["checked"] and not result["build"]


@pytest.mark.parametrize("key,field", [("lipid_ff", "ff-lipid"), ("water_model", "ff-water-model")])
def test_unavailable_saved_option_requires_explicit_reselection(page, key, field):
    result = scenario(
        page,
        """
        saved.step_forcefield_config={name:'amber14sb', water_model:'tip3p',
          lipid_ff:'gaff2', ligand_ff:'none', [args[0]]:'retired'};
        await resumeTask(id);
        await refreshForceFieldCompatibility();
        const stateBefore = [visible('panel-forcefield'), _checkedSteps.has('forcefield'),
          el(args[1]).value, el('forcefield-check-btn').disabled,
          el('ff-compatibility-status').textContent.includes('retired')];
        el(args[1]).selectedIndex=0;
        el(args[1]).dispatchEvent(new Event('change'));
        await refreshForceFieldCompatibility();
        return [...stateBefore, el('forcefield-check-btn').disabled,
          _checkedSteps.has('forcefield')];
        """,
        key,
        field,
    )
    assert result == [True, False, "", True, True, False, False]


@pytest.mark.parametrize("workflow", ["martini3-bilayer", "martini3-solvent"])
def test_new_and_partially_saved_martini_settings_start_from_defaults(page, workflow):
    result = scenario(
        page,
        """
        await selectTaskType(task.id);
        const read = () => [buildModuleConfig('simparams'),
          buildModuleConfig('cg_mapping').cg_mapping];
        const change = () => {
          el('cg-eq1').checked=false;
          for (const [key,value] of Object.entries({'cg-production-ns':350,'cg-eq2-temperature':342,
              'cg-threads':24,'cg-elastic-force':950,'cg-secondary-string':'HHH','cg-gpu-ids':'3',
              'cg-mini-steps':5000,'cg-output-ps':50,'cg-comm-mode':'None'})) el(key).value=value;
        };
        const baseline=read();
        change();
        await selectTaskType(task.id);
        const fresh=read();
        change();
        saved.step_simparams_config={production_ns:222};
        saved.resume_step='input';
        await resumeTask(id);
        const restored=read();
        return {baseline,fresh,restored,gpu:el('cg-gpu-ids').value,
          invalid:[...document.querySelectorAll('#cg-simparams :invalid')].map(f=>f.id)};
        """,
        workflow=workflow,
    )
    baseline = result["baseline"]
    assert result["fresh"] == baseline
    assert baseline[0]["simparams"]["production_ns"] == 1000
    assert baseline[0]["simparams"]["equilibration_1"] is True
    assert result["gpu"] == "0" and result["invalid"] == []
    baseline[0]["simparams"]["production_ns"] = 222
    assert result["restored"] == baseline


@pytest.mark.parametrize("workflow", ["pure-membrane", "martini3-bilayer"])
def test_invalid_simulation_drafts_block_build_and_focus_until_corrected(page, workflow):
    result = scenario(
        page,
        """
        await selectTaskType(task.id);
        document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('active',p.id==='panel-simparams'));
        const cg = isCoarseGrainedWorkflow();
        const fields = cg ? ['cg-mini-steps','cg-production-ns','cg-eq1-duration','cg-threads'] :
          ['prod-repeat-0','prod-temperature-0','prod-dt-0','eq-tau-t-0','sim-hw-cpu'];
        const focus = [];
        for (const key of fields) {
          const field = el(key), value = field.value;
          field.value=key===fields[0]?'2.5':'';
          field.dispatchEvent(new Event('input'));
          await runBuild();
          focus.push(document.activeElement.id);
          field.value=value;
          field.dispatchEvent(new Event('input'));
        }
        const disabled = cg ? 'cg-eq1' : 'eq-enabled-0';
        el(disabled).checked=false;
        el(cg ? 'cg-eq1-duration' : 'eq-dt-0').value='';
        el(cg ? 'cg-production-ns' : 'prod-repeat-0').value='7';
        await runBuild();
        const builds = posts.filter(([url])=>url==='/api/build');
        const settings = builds[0]?.[1].modules.simparams;
        return {focus, fields, builds:builds.length, value:cg ? settings?.production_ns :
            settings?.prod_iters[0]?.repeat};
        """,
        workflow=workflow,
    )
    assert result["focus"] == result["fields"]
    assert result["builds"] == 1 and result["value"] == 7


@pytest.mark.parametrize(
    "status,same_task,has_archive",
    [
        ("started", False, True),
        ("queued", False, False),
        ("failed", False, True),
        ("completed", True, True),
        ("lost", True, False),
    ],
)
def test_late_build_receipt_cannot_overwrite_new_navigation(page, status, same_task, has_archive):
    result = scenario(
        page,
        """
        const [status,same,archive] = args;
        const next = same ? id : other;
        const completed = (task_id, num_atoms) => ({task_id,status:'completed',
          download_available:true,
          result:{task_id,num_atoms,download_url:'/api/task/'+task_id+'/download'}});
        saved.build_status = completed(id,456);
        await resumeTask(id);
        let release;
        const original = window.fetch;
        window.fetch = async (url,options) => url==='/api/build' ?
          new Promise((resolve,reject)=>{release=()=>status==='lost' ? reject(Error('lost')) :
            resolve(json(status==='completed' ? completed(id,456) : {status,task_id:id}));}) :
          original(url,options);
        const pending = runBuild();
        saved.task_id = next;
        saved.build_status = archive ? completed(next,913) : {};
        await resumeTask(next);
        release();
        await pending;
        return [state.taskId,state.buildRunning,el('run-btn').disabled,visible('result-section'),
          el('result-details').textContent,el('download-link').getAttribute('href'),
          window._buildPollTimers.length];
        """,
        status,
        same_task,
        has_archive,
    )
    task = ("a" if same_task else "b") * 32
    assert result[:4] == [task, False, False, has_archive]
    assert ("913" in result[4]) == has_archive and "456" not in result[4]
    assert result[5] == (f"/api/task/{task}/download" if has_archive else None)
    assert result[6] == 0


@pytest.mark.parametrize("terminal", ["completed", "failed", "expired", "unavailable", "wrong"])
def test_reconnect_receipt_stays_visible_without_confirming_review(page, terminal):
    result = scenario(
        page,
        """
        const terminal = args[0];
        let poll, stopped=false, status;
        const start=GMXPoll.start;
        GMXPoll.start=(fn,interval,...rest)=>{
          if (interval!==2000) return start(fn,interval,...rest);
          poll=fn; return {stop:()=>{stopped=true;}};
        };
        const original=window.fetch;
        window.fetch = async (url,options) => url.endsWith('/queue-status') ? status.clone() :
          original(url,options);
        saved.build_status={status:'queued',queue_position:2};
        await resumeTask(id);
        const queued=[visible('compute-queue-status'),visible('progress-section'),
          state.buildRunning];
        status=json({status:'running',progress:45,phase:'Preflight'});
        await poll();
        const running=el('progress-section').innerText;
        status=new Response('Gateway page',{status:404});
        await poll();
        const transient=[stopped,state.buildRunning];
        if (terminal==='unavailable') {
          await poll();
        } else if (terminal==='expired') {
          status=json({error:'Task not found or expired'},404);
        } else if (terminal==='failed') {
          status=json({status:'failed',error:'Export refused'});
        } else status=json({status:'completed',result:{task_id:id,num_atoms:456,
          download_url:'/api/task/'+(terminal==='wrong'?other:id)+'/download'}});
        await poll();
        return {queued,running,transient,stopped,result:visible('result-section'),
          message:el('result-details').innerText,link:visible('download-link'),
          approved:checkpointReady('final_review'),panel:visible('panel-final_review'),
          disabled:el('run-btn').disabled,active:state.buildRunning,
          replay:posts.some(([url])=>url==='/api/build')};
        """,
        terminal,
    )
    assert all(result["queued"]) and "45%" in result["running"] and "Preflight" in result["running"]
    assert result["transient"] == [False, True]
    assert result["stopped"] and result["result"] and result["panel"]
    assert not any(result[key] for key in ("approved", "disabled", "active", "replay"))
    assert result["link"] == (terminal == "completed")
    assert {
        "completed": "456",
        "failed": "Export refused",
        "expired": "Task not found or expired",
        "unavailable": "Status unavailable",
        "wrong": "does not match",
    }[terminal] in result["message"]


@pytest.mark.parametrize("failure", ["rejected", "lost", "superseded"])
def test_task_creation_failure_is_visible_and_never_replayed(page, failure):
    result = scenario(
        page,
        """
        let count=0, release, entered;
        const started = new Promise(resolve=>{entered=resolve;});
        const original=window.fetch;
        window.fetch = async (url,options) => {
          if (url!=='/api/tasks') return original(url,options);
          count++;
          if (args[0]==='lost') throw new TypeError('Network lost');
          if (args[0]==='superseded') {
            entered();
            await new Promise(resolve=>{release=resolve;});
          }
          return json({error:'Service unavailable'},503);
        };
        const pending=selectTaskType(task.id);
        if (args[0]==='superseded') {
          await started;
          await resumeTask(id);
          release();
        }
        await pending;
        return [count,location.pathname,visible('panel-task-type'),state.taskId,
          el('task-resume-error')?.textContent||'',document.activeElement.id];
        """,
        failure,
    )
    assert result[0] == 1
    if failure == "superseded":
        assert result[2:5] == [False, "a" * 32, ""]
    else:
        assert result[1:4] == ["/", True, None] and result[5] == "task-resume-error"
        assert ("No retry was sent" if failure == "lost" else "Service unavailable") in result[4]


def test_completed_archive_accessible_on_review_refresh_without_approval(page):
    result = scenario(
        page,
        """
        saved.build_status={status:'completed',download_available:true,result:{task_id:id}};
        await resumeTask(id,task.visible_modules.indexOf('final_review'));
        return [visible('panel-final_review'),visible('download-link'),visible('progress-section'),
          checkpointReady('final_review'),visible('run-btn')];
        """,
    )
    assert result == [True, True, True, False, False]


def test_membrane_ring_warning_visible_at_check_and_after_resume(page):
    result = scenario(
        page,
        """
        const message='DGDG has 1/8 galactose rings with differing CCD torsion signs.';
        const metrics={membrane_composition_warnings:[
          {code:'galactose_ring_geometry',message,blocking:false,severity:'warning'}]};
        const original=window.fetch;
        window.fetch = async (url,options) => {
          if (url.endsWith('/membrane')) return json({status:'ok',metrics});
          if (url.startsWith('/api/steps/')) return json({steps:saved.steps_completed.map(name=>
            ({name,has_checkpoint:true,membrane_metrics:name==='membrane'?metrics:null}))});
          return original(url,options);
        };
        window.refreshV4LipidAvailability=async()=>true;
        window.renderMembraneViewer=async()=>{};
        const visibleAdvice = () => {
          const box=document.querySelector('.panel.active .membrane-composition-advice');
          return !!box?.getClientRects().length && box.innerText.includes(message);
        };
        await selectTaskType(task.id);
        markStepComplete(0);
        await refreshForceFieldCompatibility();
        goToWizardStep(1);
        await checkComposition();
        const live=[visibleAdvice(),checkpointReady('membrane'),
          el('step-progress-check-composition-btn').dataset.state];
        await resumeTask(id);
        const review=[visible('panel-final_review'),visibleAdvice(),
          checkpointReady('final_review')];
        saved.build_status={status:'completed',download_available:true,result:{task_id:id}};
        await resumeTask(id);
        const archived=[visibleAdvice(),visible('download-link')];
        await selectTaskType(task.id);
        return {live,review,archived,cleared:!document.body.textContent.includes(message)};
        """,
    )
    assert result == {
        "live": [True, True, "warning"],
        "review": [True, True, False],
        "archived": [True, True],
        "cleared": True,
    }
