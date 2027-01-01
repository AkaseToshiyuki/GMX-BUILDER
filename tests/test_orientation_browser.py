"""Interaction with real preview / Check APIs. Substitute only the WebGL renderer."""

import numpy as np
import pytest

from gmxbuilder.core.system import System
from gmxbuilder.pipeline.step_executor import StepRunner
from gmxbuilder.web.server import task_manager
from tests.test_membrane_pose import complex_system

pytestmark = [pytest.mark.browser, pytest.mark.slow]


@pytest.mark.parametrize("cg", [False, True])
def test_drag_check_and_tm_receipt(page, monkeypatch, cg):
    # Start at the already processed backbone. The wizard, StepRunner and the
    # backend operate on real, isolated task files throughout.
    monkeypatch.setattr(StepRunner, "input_validation_current", lambda self: True)
    task = task_manager.create_task(filename="helix.pdb")["task_id"]
    workflow = "martini3-bilayer" if cg else "membrane-bilayer"
    task_manager.update_state(task, {"task_type_id": workflow})
    steps = task_manager.get_task_dir(task) / "steps"
    complex_system(cg).save_checkpoint(steps / ("cg_mapping" if cg else "structure"))
    step = "cg_orientation" if cg else "orient"
    result = page.execute_async_script(
        """
        const [cg,task,workflow,step,done] = arguments;
        (async () => {
          const panel=document.getElementById('panel-'+step);
          panel.classList.add('active');
          Object.assign(state,{taskId:task,taskType:{id:workflow,visible_modules:[step]},
            wizardSteps:[step],currentStepIdx:0});
          const ctrl = cg ? GMXOrientation.cg : GMXOrientation.aa;
          ctrl.restore(null);
          const prefix=cg?'cg-orient':'orient', field=k=>document.getElementById(prefix+'-'+k);
          const check=cg?document.getElementById('cg-orientation-check'):field('check-btn');
          const calls=[], origFetch=window.fetch;
          window.fetch=(url,options={})=>{
            if (options.method==='POST') calls.push(String(url));
            return origFetch(url,options);
          };
          const timeout=()=>new Promise(r=>setTimeout(r,20));
          async function wait(condition) {
            for (let i=0;i<400;i++) { if(condition()) return; await timeout(); }
            throw Error('Timeout '+condition+JSON.stringify([calls,check.disabled,ctrl.config(),
              _stepRunning,[..._checkedSteps],panel.innerText.slice(-500)]));
          }
          function type(el,v) { el.value=v; el.dispatchEvent(new Event('input',{bubbles:true})); }
          let count=0, shapes=[];
          const v={modelToScreen(points){shapes=points;return points},
            setViewChangeCallback(){},getView(){return []},setView(){},
            render(){},resize(){},zoomTo(){},addStyle(){},setSlab(){},removeAllModels(){},
            addModel(){count++}};
          if (cg) {
            window._cgViewers={'cg-orientation-viewer':{viewer:v}};
            window.renderCoarseGrainedViewer=async (_,pdb)=>{
              count++;ctrl.planes(v,pdb);return true;
            };
          } else {
            window._orientViewer=v;
            window._applyUnifiedStyle=()=>{};
          }
          field('tab-manual').click();
          await wait(()=>!check.disabled);
          const baseline=ctrl.config();
          const before=calls.length;
          for (let i=0;i<200;i++) type(field('manual-z'),(i%100)/10);
          type(field('manual-z-num'),-0.51);
          type(field('manual-tilt-num'),19.33);
          type(field('manual-phi-num'),127.25);
          await new Promise(r=>setTimeout(r,300));
          const snapshot={calls:calls.length-before,count,baseline,submitted:ctrl.config(),
            planes:Array.from({length:5},(_,i)=>shapes.slice(i*4,i*4+4))};
          check.click();
          snapshot.locked=field('manual').inert && field('tab-tm').disabled;
          await wait(()=>!_stepRunning && _checkedSteps.has(step));
          snapshot.saved=await (await fetch('/api/step/'+task+'/'+step+'/viewer.pdb')).text();
          type(field('manual-z-num'),12);
          snapshot.revoked=!_checkedSteps.has(step)&&check.disabled;
          field('tab-tm').click();
          await wait(()=>panel.querySelector('.tm-range') && !field('guide').inert);
          const [start,end]=panel.querySelectorAll('.tm-range input');
          type(start,1);type(end,11);
          const role=panel.querySelectorAll('.tm-range select')[1];
          role.value='cyto_to_extra';
          role.dispatchEvent(new Event('change',{bubbles:true}));
          snapshot.blocked=check.disabled && !field('optimize').disabled;
          field('optimize').click();
          await wait(()=>!check.disabled);
          snapshot.guide=ctrl.config();
          snapshot.report=field('quality-report').textContent;
          check.click();
          await wait(()=>!_stepRunning && _checkedSteps.has(step));
          snapshot.checkedReport=field('quality-report').textContent;
          type(panel.querySelector('.tm-range input'),2);
          snapshot.cleared=!field('quality-report').textContent;
          snapshot.changed=check.disabled&&!_checkedSteps.has(step)&&!ctrl.config().optimization_id;
          snapshot.posts=calls;
          return snapshot;
        })().then(done,e=>done({error:String(e),stack:e.stack,errors:window.__browserErrors}));
        """,
        cg,
        task,
        workflow,
        step,
    )
    assert "error" not in result, result
    assert result["calls"] == 0 and result["count"] == 1
    assert all(result[key] for key in ["locked", "revoked", "blocked", "changed"])
    assert len([s for s in result["posts"] if s.endswith("/" + step)]) == 2
    assert all(result["baseline"][k] == 0 for k in ("tilt", "phi", "z_offset"))
    if not cg:
        assert result["submitted"]["base_method"] == "ppm"
    assert result["submitted"]["tilt"] == 19.33
    assert result["guide"]["optimization_id"]
    assert result["guide"]["tm_segments"][0]["role"] == "cyto_to_extra"
    assert "Chain A" in result["report"] and "Chain B" in result["report"]
    assert result["report"] == result["checkedReport"] and result["cleared"]
    assert (steps / step / "system.npz").exists()
    checked = System.load_checkpoint(steps / step)
    assert checked.metadata["tm_guidance"]["optimization_id"] == result["guide"]["optimization_id"]
    # Cross-check the rendered midplane against actual saved depths rather
    # than a second implementation of the Javascript transform.
    from gmxbuilder.modules.martini3_bilayer import CGOrientationModule
    from gmxbuilder.modules.membrane.orient_module import OrientModule

    module = CGOrientationModule() if cg else OrientModule()
    config = result["baseline"]
    if cg:
        config.update(_task_dir=str(steps.parent), _step_dir=str(steps / "test_ref"))
    ref = module.execute(complex_system(cg), config).system.coordinates
    assert len(result["planes"]) == 5
    mid = np.array([[p["x"], p["y"], p["z"]] for p in result["planes"][2]]) / 10
    normal = np.cross(mid[1] - mid[0], mid[2] - mid[0])
    z = (ref - mid.mean(0)) @ (normal / np.linalg.norm(normal))
    z_saved = [
        float(s[46:54]) / 10
        for s in result["saved"].splitlines()
        if s.startswith(("ATOM", "HETATM"))
    ]
    np.testing.assert_allclose(z, z_saved, atol=0.0001)


def test_old_task_and_stale_optimize_response(page):
    result = page.execute_async_script("""
      const done=arguments[0];
      (async () => {
        state.taskId='fixture';
        state.taskType={id:'membrane-bilayer',visible_modules:['orient']};
        state.wizardSteps=['orient'];
        const p=GMXOrientation.aa;
        const get=s=>document.getElementById('orient-'+s);
        _restoreOrientationConfig({step_orient_config:{
          method:'manual',tilt:3.25,phi:35,z_offset:-1.1,half_thickness:1.52}});
        const old=p.config();
        window._orientViewer={};
        window._redrawOrientViewer=()=>{};
        let resolve;
        const reply=(name)=>new Response(JSON.stringify({
          status:'ok',oriented_pdb:name,frame:{center:[0,0,0],reference_id:name,
            residues:[{name:'ALA',chain:'A',number:1,index:0,xyz:[0,0,0]}]}}));
        window.fetch=async(url,options)=>{
          const cfg=JSON.parse(options.body).config;
          if(cfg.method==='tm_guided') return new Promise(r=>{resolve=r});
          return reply(cfg.method);
        };
        const tick=()=>new Promise(r=>setTimeout(r,50));
        get('tab-tm').click();
        await tick();
        get('guide').querySelectorAll('.tm-range input').forEach((el,i)=>{
          el.value=1+i*20;
          el.dispatchEvent(new Event('input'));
        });
        get('optimize').click();
        await tick();
        get('tab-manual').click();
        await tick();
        resolve(reply('late'));
        await tick();
        return {old,fresh:p.config()};
      })().then(done,e=>done({error:e.message}));
    """)
    assert "error" not in result, result
    assert "base_method" not in result["old"] and result["old"]["tilt"] == 3.25
    assert result["fresh"]["reference_id"] == "manual"
    assert result["fresh"]["base_method"] == "ppm"
    assert result["fresh"]["z_offset"] == result["fresh"]["tilt"] == result["fresh"]["phi"] == 0


@pytest.mark.parametrize("cg", [False, True])
def test_relative_z_range_follows_tilt_and_reset(page, cg):
    result = page.execute_async_script(
        """
      const [cg,done]=arguments;
      (async()=>{
        const step=cg?'cg_orientation':'orient';
        Object.assign(state,{taskId:'depth',taskType:{visible_modules:[step]},wizardSteps:[step],currentStepIdx:0});
        const ctrl=cg?GMXOrientation.cg:GMXOrientation.aa;
        const el=k=>document.getElementById((cg?'cg-orient-':'orient-')+k);
        window._orientViewer=null;
        GMXAssets.viewer=async()=>{throw Error('WebGL unavailable')};
        window.renderCoarseGrainedViewer=async()=>false;
        window.fetch=async()=>new Response(JSON.stringify({
          status:'ok',oriented_pdb:'pose',frame:{center:[0,0,12],reference_id:'large',
          protein_vertices:[[0,0,24.5879],[0,0,4.8621],[-31,0,12],[35,0,12]],residues:[]}}));
        ctrl.restore(null);
        el('tab-manual').click();
        await new Promise(r=>setTimeout(r,60));
        const field=el('manual-z-num'),slider=el('manual-z');
        const bounds=()=>[+field.min,+field.max,+slider.min,+slider.max];
        const base=bounds(),half=ctrl.config().half_thickness;
        const tilt=el('manual-tilt');
        tilt.value=45;tilt.dispatchEvent(new Event('input'));
        const tilted=bounds();
        el('reset').click();
        return {base,tilted,reset:bounds(),half};
      })().then(done,e=>done({error:e.message}));
    """,
        cg,
    )
    half = result["half"]
    assert result["base"] == result["reset"] == [np.floor((-24.5879 - half) * 100) / 100, 10] * 2
    assert (
        result["tilted"]
        == [
            np.floor((-12 - 31 / np.sqrt(2) - half) * 100) / 100,
            np.ceil((-12 + 35 / np.sqrt(2) + half) * 100) / 100,
        ]
        * 2
    )
