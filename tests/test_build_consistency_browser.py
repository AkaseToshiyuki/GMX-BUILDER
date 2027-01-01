"""Exercise the live wizard with deterministic saved task and in-flight Check replies."""

import pytest

pytestmark = [pytest.mark.browser, pytest.mark.slow]


@pytest.mark.parametrize("workflow", ["martini3-solvent", "martini3-bilayer"])
def test_restored_martini_padding_and_edit_during_check(page, workflow):
    page.execute_async_script("selectTaskType(arguments[0]).then(arguments[1])", workflow)
    result = page.execute_async_script("""
        const done = arguments[0];
        (async () => {
          const wet = state.taskType.id === 'martini3-solvent';
          restoreCoarseGrainedConfig({step_cg_solvation_config:{include_solvent:wet,padding_nm:3.75}});
          syncCoarseGrainedInputControls(false);
          const padding = document.getElementById('cg-padding');
          const restored = buildModuleConfig('cg_solvation').cg_solvation;
          const disabled = [padding.disabled, document.getElementById('cg-salt').disabled];
          const step = 'cg_solvation', index = state.wizardSteps.indexOf(step);
          state.taskId = '1'.repeat(32);
          state.currentStepIdx=index;
          state.wizardSteps.forEach((name,i)=>markStepComplete(i));
          const solvent=document.getElementById('cg-include-solvent');
          solvent.checked=true;
          syncCoarseGrainedInputControls(false);
          let finish;
          window._apiFetch = () => new Promise(resolve => {finish = resolve});
          const check = _doCheckStep(step,'cg-solvation-status','cg-solvation-check');
          if (!finish) throw Error('Check did not start');
          padding.value='1.75';
          padding.dispatchEvent(new Event('input',{bubbles:true}));
          finish({status:'ok',metrics:{}});
          await check;
          done({restored,disabled,checked:_checkedSteps.has(step),nav:canGoToStep(index+1),
            saved:_checkedConfig?.[step]??null,complete:state.completedSteps.has(index)});
        })().catch(e=>done({error:String(e)}));
    """)
    wet = workflow == "martini3-solvent"
    assert result == dict(
        restored=dict(include_solvent=wet, padding_nm=3.75),
        disabled=[not wet, not wet],
        checked=False,
        nav=False,
        saved=None,
        complete=False,
    )


@pytest.mark.parametrize("wet", [True, False])
def test_resume_pure_membrane_uses_exact_saved_ion_recipe_and_checkpoint(page, wet):
    result = page.execute_async_script(
        """
        const [wet,done] = arguments, original = window.fetch;
        const id='3'.repeat(32);
        const saved={task_type_id:'pure-membrane',task_type:{requires_input:false},
          step_solvation_config:{enabled:wet}, resume_step:'final_review',
          step_ions_config:{cations:['K','MG'],anions:['CL'],concentration:{K:.30,MG:.01,CL:.32},
          neutralize:true,neutralize_cation:'K',neutralize_anion:'CL',ion_method:'mc',exclusion_radius:.48}};
        const steps=['forcefield','membrane',...(wet?['solvation','ions']:[])];
        // Isolate resume from the installed V4 catalog on this machine.
        window.v4CompositionErrors = () => [];
        let source;
        GMXViewer.render=async (host,step)=>{source=step;return null};
        window.fetch=(url,opt)=>{
          if(String(url).endsWith('/'+id+'/resume')) return Promise.resolve(
            {ok:true,json:async()=>saved});
          if(String(url).endsWith('/steps/'+id)) return Promise.resolve(
            {ok:true,json:async()=>({steps})});
          return original(url,opt);
        };
        (async()=>{
          await resumeTask(id);
          const ions=buildModuleConfig().ions;
          done({source:source||null,checked:_checkedSteps.has('ions'),
            ions:ions||null,steps:state.wizardSteps,visible:state.wizardSteps[state.currentStepIdx],
            error:document.getElementById('task-resume-error')?.textContent||''});
        })().catch(e=>done({error:String(e)}));
    """,
        wet,
    )
    assert result["error"] == "", result
    assert result["visible"] == "final_review", result
    assert result["source"] == ("ions" if wet else "membrane"), result
    assert ("ions" in result["steps"]) == result["checked"] == wet
    assert result["ions"] == (
        dict(
            cations=["K", "MG"],
            anions=["CL"],
            concentration={"K": 0.30, "MG": 0.01, "CL": 0.32},
            neutralize=True,
            neutralize_cation="K",
            neutralize_anion="CL",
            ion_method="mc",
            exclusion_radius=0.48,
        )
        if wet
        else None
    )


def test_lipid_count_duplicate_rows_tie_and_fractional_input(page):
    page.execute_async_script("selectTaskType('martini3-bilayer').then(arguments[0])")
    page.execute_async_script("loadMartiniLipidCapabilities().then(arguments[0])")
    result = page.execute_script("""
        restoreCoarseGrainedConfig({step_cg_environment_config:{n_lipids_per_leaflet:75,
          upper_leaflet:[{name:'POPG',ratio:34},{name:'POPC',ratio:35},{name:'POPC',ratio:31}]}});
        state.taskType={id:'pure-membrane',pipeline:'pure_membrane',visible_modules:['membrane']};
        state.wizardSteps=['membrane'];
        document.getElementById('n-lipids-per-leaflet').value='150.9';
        let error='';
        try {buildModuleConfig('membrane')} catch(e) {error=e.message}
        return [document.getElementById('cg-upper-lipid-counts').textContent,error]
    """)
    assert "POPC: 50" in result[0] and "POPG: 25" in result[0]
    assert "whole number" in result[1], result


@pytest.mark.parametrize(
    ("step", "button", "field"),
    [
        ("solvation", "solv-check-btn", "box-padding"),
        ("membrane", "check-composition-btn", "n-lipids-per-leaflet"),
        ("ions", "ion-check-btn", "ion-exclusion"),
    ],
)
def test_edits_cannot_reaccept_pending_atomistic_check(page, step, button, field):
    from tests.test_operation_feedback_browser import ready_input

    ready_input(page, "pure-membrane" if step == "membrane" else "solvator")
    result = page.execute_async_script(
        """
        const [step, button, field, done] = arguments;
        (async () => {
          state.wizardSteps=[step, 'final_review', 'simparams'];
          state.currentStepIdx=0;
          document.getElementById('panel-'+step).classList.add('active');
          markStepComplete(0);
          let finish;
          const pending=()=>new Promise(resolve=>{finish=resolve});
          const original=window.fetch;
          window._apiFetch=pending;
          window.fetch=async (url,options)=>{
            if (url==='/api/lipid-library-list') return {ok:true,json:async()=>({
              library_version:4, entries:[{lipid_name:'POPC',lipid_ff:'lipid21',ready:true}]})};
            if (String(url).endsWith('/membrane'))
              return pending().then(body=>({ok:true,json:async()=>body}));
            return original(url,options);
          };
          if (step==='membrane') {
            document.getElementById('ff-protein').value='amber14sb';
            document.getElementById('ff-lipid').innerHTML=
              '<option value="lipid21">Lipid21</option>';
            await refreshV4LipidAvailability();
          }
          document.getElementById(button).click();
          for(let i=0;!finish && i<80;i++) await new Promise(r=>setTimeout(r,10));
          if(!finish) throw Error('Check never started');
          const control=document.getElementById(field);
          const old=control.value;
          for (const v of [step==='membrane'?170:1.25,old]) {
            control.value=v;
            control.dispatchEvent(new Event('input',{bubbles:true}));
          }
          finish({status:'ok',metrics:{}});
          for(let i=0;_stepRunning && i<80;i++) await new Promise(r=>setTimeout(r,10));
          done([_stepRunning,_checkedSteps.has(step),state.completedSteps.has(0),canGoToStep(1)]);
        })().catch(e=>done(String(e)));
    """,
        step,
        button,
        field,
    )
    assert result == [False] * 4


@pytest.mark.parametrize("workflow", ["martini3-bilayer", "pure-membrane", "membrane-bilayer"])
def test_independent_layer_payload_restore_and_invalidation(page, workflow):
    page.execute_async_script("selectTaskType(arguments[0]).then(arguments[1])", workflow)
    result = page.execute_script("""
      const cg = state.taskType.id==='martini3-bilayer';
      const step = cg?'cg_solvation':'solvation', tag = cg?'cg':'box';
      state.currentStepIdx = state.wizardSteps.indexOf(step);
      window.v4CompositionErrors = () => [];
      const saved = {padding_upper_nm:4.9, padding_lower_nm:1.7};
      if(cg) restoreCoarseGrainedConfig({step_cg_solvation_config:saved});
      else {
        window._membraneActualCounts = {z_padding:{minimum_nm:4.9,cutoff_nm:1.2,protrusion_nm:3.63},
          z_padding_sides:{upper:{minimum_nm:4.9},lower:{minimum_nm:1.7}}};
        restoreLayers('box',saved);
        updateSolvationPadding();
      }
      const read = () => buildModuleConfig(step)[step];
      const restored = read();
      const field = document.getElementById(tag+'-padding-upper');
      const split = !document.getElementById(tag+'-layer-fields').classList.contains('hidden');
      _checkedSteps.add(step);
      field.value='4.8';
      field.dispatchEvent(new Event('input',{bubbles:true}));
      const checked = _checkedSteps.has(step);
      const error = cg || !!solvationPaddingError();
      const min = layerMinimum("upper");
      const toggle = document.getElementById(tag+'-layers');
      toggle.value='equal';
      toggle.dispatchEvent(new Event(cg?'change':'input',{bubbles:true}));
      return {restored,checked,error,split,min,equal:read()};
    """)
    assert result["split"] and result["error"] and not result["checked"], result
    if not workflow.startswith("martini"):
        assert result["min"] == 4.9
    assert result["restored"]["padding_lower_nm"] == 1.7
    assert result["restored"]["padding_upper_nm"] == 4.9
    assert "padding_lower_nm" not in result["equal"]
    key = "padding_nm" if workflow.startswith("martini") else "box_padding"
    assert key not in result["restored"] and key in result["equal"]
