import pytest

pytestmark = pytest.mark.browser


def test_ion_precision_and_protonation_pages(page):
    result = page.execute_script(""" const results={};
      window.state.taskType={id:'solvator',
      visible_modules:['ions']};

 for(const input of document.querySelectorAll('.ion-conc-input')){
   input.value='0.005';
   input.dispatchEvent(new Event('input',{bubbles:true}));
   input.dispatchEvent(new Event('change',{bubbles:true}));
 }
 const ex=document.getElementById('ion-exclusion');ex.value='0';
 results.ions={visible:[...document.querySelectorAll('.ion-conc-input')].map(x=>x.value),
      internal:_getIonConcs(),
       config:buildModuleConfig().ions};

 const setup=n=>{
   _procChains=['A'];
      _procResidues=Array.from({length:n},
      (_,
      index)=>({chain:'A',
      index,
      resid:index+1,
      resname:index%4===0?'ASP':'ALA'}));

   _procAssignments=_procResidues.map(r=>({...r,
      original:r.resname,
      assigned_name:r.resname,
      is_titratable:r.index%4===0,
      charge:r.index%4===0?-1:0,
      pKa:3.9,
      prediction_source:'PROPKA',
      state_label:'deprotonated',
      alternatives:[{name:'ASP',
      charge:-1,
      label:'deprotonated'},
      {name:'ASH',
      charge:0,
      label:'protonated'}]}));

    window.state.pdbInfo={sequences:[{chain_id:'A',
      residues:_procResidues}]};
      loadProcResidues();
      restoreStructureProcessingConfig({protonation:_procAssignments});
      const titr=_procAssignments.filter(a=>a.is_titratable);

   return {method:'PROPKA',
      pH:7,
      assigned_charge_e:-titr.length,
      titratable_count:titr.length,
      titratable_residues:titr};

 };
 const table=document.getElementById('proc-chain-tables');
 renderProtonationTables(setup(1));
 const sel=table.querySelector('select.proc-override');
 const snapshot=()=>({summary:table.querySelectorAll('p')[1].textContent,
      fields:[...sel.closest('tr').cells].slice(0,
      8).map(x=>x.textContent.trim()),
      modelCharge:window._getSystemNetCharge()});

 results.before=snapshot();
      sel.value='ASH';
      sel.dispatchEvent(new Event('change',
      {bubbles:true}));
      results.after=snapshot();


    renderProtonationTables(setup(1000));
    const first=table.querySelector('.proc-override');
    first.value='ASH';
    first.dispatchEvent(new Event('change',{bubbles:true}));
    table.querySelector('[data-page="1"]').click();
    results.other=table.querySelector('.proc-override').dataset.idx;
    table.querySelector('[data-page="0"]').click();
    results.returned=table.querySelector('.proc-override').value;
    return results;
    """)
    assert result["ions"]["visible"] == ["0.005", "0.005"]
    assert result["ions"]["config"]["concentration"] == {"NA": 0.005, "CL": 0.005}
    assert result["ions"]["config"]["exclusion_radius"] == 0
    assert result["after"]["fields"][-2:] == ["PROPKA (manual)", "protonated"]
    assert "+0 e" in result["after"]["summary"]
    assert result["other"] == "800" and result["returned"] == "ASH"


def test_xtc_disabled_and_overrides(page):
    output = page.execute_script("""
    const pr={nsteps:100,nstxout_compressed:0};
    const disabled=xtcSummary(pr,3);
    pr.mdp_overrides_text='nstxout-compressed = 25';
    return [disabled,xtcSummary(pr,3)];
    """)
    assert output == ["XTC disabled", "12 frames (XTC intervals)"]
