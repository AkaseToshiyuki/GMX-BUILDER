"""Exercise the upload and simulation controls for individual input ions."""

import pytest

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_ion_controls(page):
    result = page.execute_script("""
        state.taskId='ion-controls';
        state.taskType={pipeline:'membrane-bilayer',visible_modules:['forcefield']};
        initSimParams();
        const ions=[1,2].map(i => ({chain:'C',resname:'NA',resid:i,ion_sites:[
          {id:String(i).repeat(64),label:'C NA '+i,contacts:[{atom:'A ASP 79 OD1',distance_A:2.27}]}
        ]}));
        renderSmallMolecules(ions);
        const first=ions[0].ion_sites[0].id, second=ions[1].ion_sites[0].id;
        const keep = () => [...document.querySelectorAll('#small-molecules [data-keep-ion]')];
        const restrain = () => [...document.querySelectorAll('[data-restrain-ion]')];
        const payload=()=>buildModuleConfig().export.ion_restraints || [];
        const defaults=payload();
        const detail=document.getElementById('small-molecules').textContent;
        const schedule=document.getElementById('ion-schedule').textContent;
        restrain()[0].click();
        const selected=payload();
        keep()[0].click();
        const remaining=restrain().map(el=>el.dataset.restrainIon);
        const after=payload();
        restoreInputIons({exclude_ion_ids:[second]},[first,second]);
        const restored=payload(), kept=keep().map(el=>el.checked);
        resetInputIons();
        return {detail,defaults,schedule,selected,remaining,after,restored,kept,reset:payload()};
    """)
    assert "A ASP 79 OD1 2.27 Å" in result["detail"]
    assert "1000 → 500" in result["schedule"] and result["schedule"].endswith("→ 0")
    assert result["defaults"] == result["after"] == result["reset"] == []
    assert result["remaining"] == ["2" * 64]
    assert result["selected"] == result["restored"] == ["1" * 64]
    assert result["kept"] == [True, False]
