"""Restoring a checked panel must agree with the next button and the step list."""

import pytest

from gmxbuilder.web.task_types import get_task_type_detail

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def restore(page, workflow, target, *, wet=True, missing=None):
    return page.execute_async_script(
        """
        const [type,target,wet,missing,done]=arguments;
        const id='c'.repeat(32), steps=type.visible_modules;
        const checked=steps.slice(0,steps.indexOf(target)+1).filter(s=>s!==missing);
        const saved={task_id:id,task_type_id:type.id,task_type:type,pdb_info:{num_atoms:0},
          step_forcefield_config:{name:'charmm36m',ligand_ff:'none'},
          step_solvation_config:{enabled:wet,box_padding:3.7},
          steps_completed:checked,resume_step:target};
        const records=checked.map(name=>({name,has_checkpoint:true,membrane_metrics:
          name==='membrane'?{membrane:{requested_lipids_per_leaflet:64,
            n_lipids_upper:59,n_lipids_lower:61},box_dimensions_nm:[8,8,12]}:null}));
        window.alerts=[]; window.alert=msg=>alerts.push(msg);
        window.v4CompositionErrors=()=>[];
        window.loadTaskCustomLipids=async()=>{};
        window.GMXViewer.render=async()=>null;
        window.GMXOrientation.aa.enter=window.GMXOrientation.cg.enter=async()=>{};
        const original=window.fetch;
        window.fetch=async (url,options)=>{
          if(url==='/api/task/'+id+'/resume')return Response.json(saved);
          if(url==='/api/steps/'+id)return Response.json({steps:records});
          return original(url,options);
        };
        resumeTask(id,steps.indexOf(target)).then(ok=>done({ok,
          visible:state.wizardSteps[state.currentStepIdx],error:document.getElementById('task-resume-error')?.textContent||''}),
          error=>done({error:String(error)}));
        """,
        get_task_type_detail(workflow),
        target,
        wet,
        missing,
    )


@pytest.mark.parametrize(
    "workflow,step,following",
    [
        ("membrane-bilayer", "structure", "orient"),
        ("membrane-bilayer", "solvation", "ions"),
        ("pure-membrane", "solvation", "ions"),
        ("solvator", "solvation", "ions"),
        ("solvator", "ions", "final_review"),
        ("martini3-bilayer", "cg_mapping", "cg_orientation"),
        ("martini3-bilayer", "cg_solvation", "cg_system"),
        ("martini3-solvent", "cg_solvation", "cg_system"),
        ("martini3-solvent", "cg_system", "final_review"),
    ],
)
def test_next_after_resume_and_back(page, workflow, step, following):
    result = restore(page, workflow, step)
    assert result == dict(ok=True, visible=step, error="")
    observations = page.execute_script("""
        const trace=[];
        for(let i=0;i<2;i++){
          const next=document.querySelector('.panel.active .next-btn');
          const unlocked=canGoToStep(state.currentStepIdx+1);
          next.click();
          trace.push([!next.disabled,unlocked,state.wizardSteps[state.currentStepIdx],
                      document.getElementById('step-nav').classList.contains('shake'),alerts.slice()]);
          if(!i)goToPrevStep();
        }
        return trace;
    """)
    assert observations == [[True, True, following, False, []]] * 2


@pytest.mark.parametrize("workflow", ["pure-membrane", "membrane-bilayer"])
def test_restore_membrane_keeps_actual_counts_until_an_edit(page, workflow):
    assert restore(page, workflow, "membrane")["ok"]
    result = page.execute_script("""
        const before=membraneCountWarning();
        const field=document.getElementById('n-lipids-per-leaflet');
        field.value='75';field.dispatchEvent(new Event('input',{bubbles:true}));
        return [before,membraneCountWarning(),
                document.querySelector('.panel.active .next-btn').disabled];
    """)
    assert "constructed upper 59 and lower 61" in result[0]
    assert result[1:] == ["", True]


def test_edit_after_restore_revokes_solvation_before_advancing(page):
    assert restore(page, "solvator", "solvation")["ok"]
    assert page.execute_script("""
        const field=document.getElementById('box-padding');
        field.value='4.1';field.dispatchEvent(new Event('input',{bubbles:true}));
        const next=document.querySelector('.panel.active .next-btn');
        next.click();
        return [next.disabled,canGoToStep(state.currentStepIdx+1),
                state.wizardSteps[state.currentStepIdx]];
    """) == [True, False, "solvation"]


@pytest.mark.parametrize(
    "workflow,step,missing",
    [
        ("solvator", "ions", "solvation"),
        ("membrane-bilayer", "solvation", "orient"),
        ("martini3-bilayer", "cg_system", "cg_solvation"),
    ],
)
def test_deep_link_stops_at_first_missing_checkpoint(page, workflow, step, missing):
    assert restore(page, workflow, step, missing=missing)["visible"] == missing
    assert page.execute_script("""
        const idx=state.currentStepIdx, target=idx+1;
        const sidebar=document.querySelectorAll('#step-nav [data-step-module]')[target];
        const next=document.querySelector('.panel.active .next-btn');
        state.completedSteps.add(idx); // a stale numerical marker cannot authorize a jump
        updateStepNavHighlight();updateNextButtonState();
        sidebar.click();next.click();goToWizardStep(target);
        return [sidebar.disabled,next.disabled,state.currentStepIdx===idx,
          document.getElementById('step-nav').getAnimations().length,alerts];
    """) == [True, True, True, 0, []]


def test_dry_membrane_can_revisit_solvation_but_must_confirm_final_review(page):
    assert restore(page, "pure-membrane", "solvation", wet=False)["ok"]
    assert page.execute_script("""
        const next=()=>document.querySelector('.panel.active .next-btn');
        goToPrevStep();next().click();next().click();
        const panel=state.wizardSteps[state.currentStepIdx];
        goToNextStep();
        return [panel,state.wizardSteps[state.currentStepIdx],next().disabled,
          state.wizardSteps.includes('ions'),alerts];
    """) == ["final_review", "final_review", True, False, []]


def test_quick_step_change_cancels_stale_preview(page):
    page.execute_script("""
        window.stalePreviews=0;
        window.renderSolvationViewer=()=>stalePreviews++;
    """)
    assert restore(page, "solvator", "solvation")["ok"]
    assert page.execute_async_script("""
        const done=arguments[0];
        document.querySelector('#step-nav [data-step-module="ions"]').click();
        setTimeout(()=>done([state.wizardSteps[state.currentStepIdx],stalePreviews]),550);
    """) == ["ions", 0]
