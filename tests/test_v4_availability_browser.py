"""Browser selection, refresh and request-failure behavior; no molecular jobs."""

import pytest

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_v4_list_unlocks_only_accepted_pair_and_blocks_on_refresh_failure(page):
    page.execute_async_script("selectTaskType('pure-membrane').then(arguments[0])")
    result = page.execute_async_script("""
      const done = arguments[0];
      (async () => {
        const original = window.fetch;
        let ready = false, fail = false, posts = 0;
        window.fetch = async (url, options) => {
          if (String(url) === '/api/lipid-library-list') {
            if (fail) throw new Error('offline');
            return {ok:true,json:async()=>({library_version:4,entries:[
              {lipid_name:'POPC',lipid_ff:'charmm36m',ready,
                validation_scope:{kind:'initialization',label:'Initialization only'}},
              {lipid_name:'DOPC',lipid_ff:'charmm36',ready:true,
                validation_scope:{kind:'pre_equilibrated',label:'Pre-equilibrated'}}
            ],conditions:{POPC:{charmm36m:{temperature_K:308.15,environment:'pure'}}}})};
          }
          if (String(url).endsWith('/membrane') && options?.method === 'POST') {
            posts++; throw new Error('must not submit');
          }
          return original(url, options);
        };
        document.getElementById('ff-protein').value = 'charmm36m';
        document.getElementById('ff-lipid').innerHTML =
          '<option value="charmm36m">CHARMM36m</option><option value="charmm36">CHARMM36</option>';
        _mixUpper = [{name:'POPC',ratio:100}]; _asymmetric = false;
        await refreshV4LipidAvailability();
        renderLipidList('popc');
        const blocked = document.querySelector('[data-lipid-name="POPC"]').disabled;
        await checkComposition();
        ready = true;
        await refreshV4LipidAvailability();
        renderLipidList('popc');
        const unlocked = !document.querySelector('[data-lipid-name="POPC"]').disabled;
        const card = document.querySelector('[data-lipid-name="POPC"]').textContent;
        const summary = document.querySelector('.library-summary').textContent;
        const canBuild = !document.getElementById('check-composition-btn').disabled;
        _compositionChecked = true;
        await refreshV4LipidAvailability();
        const keptCheck = _compositionChecked;
        document.getElementById('ff-lipid').value = 'charmm36';
        renderLipidList('popc');
        const otherBlocked = document.querySelector('[data-lipid-name="POPC"]').disabled;
        _compositionChecked = false;
        _checkedSteps.add('membrane');
        fail = true;
        await refreshV4LipidAvailability();
        const failureBlocked = document.getElementById('check-composition-btn').disabled;
        const failureMessage = document.getElementById('v4-lipid-availability').textContent;
        const revokedResume = !_checkedSteps.has('membrane');
        window.fetch = original;
        const meterCleared = !document.querySelector('#v4-coverage').hasAttribute('value');
        done({card,summary,meterCleared,blocked,unlocked,canBuild,keptCheck,
          otherBlocked,failureBlocked,failureMessage,revokedResume,posts});
      })().catch(error => done({error:String(error),stack:error.stack}));
    """)
    assert "error" not in result, result
    assert result["blocked"] and result["unlocked"] and result["canBuild"]
    assert result["otherBlocked"] and result["failureBlocked"] and result["keptCheck"]
    assert "could not be checked" in result["failureMessage"]
    assert not result["revokedResume"], "Transient polling failure must preserve the checkpoint"
    assert result["posts"] == 0
    assert "CHARMM36m" in result["card"]
    assert "2 / 2 combinations available" in result["summary"]
    visible = (result["card"] + result["summary"]).lower()
    assert "initialization" not in visible and "pre-equilibrated" not in visible
    assert result["meterCleared"]


def test_unchanged_catalog_heartbeat_does_not_reapply_selection(page):
    result = page.execute_async_script("""
        const done = arguments[0];
        (async () => {
          await ensureOptionsLoaded();
          await refreshV4LipidAvailability();
          const original = window.fetch;
          const label = document.getElementById('v4-coverage-label');
          const observer = new MutationObserver(records => { changes += records.length; });
          let calls = 0, tag = null, changes = 0;
          window.fetch = (url, options) => {
            if (url !== '/api/lipid-library-list') return original(url, options);
            if (++calls === 1) {
              const snapshot = {library_version:4,entries:[
                {lipid_name:'POPC',lipid_ff:'charmm36m',ready:true}
              ]};
              return Promise.resolve(new Response(JSON.stringify(snapshot),
                {headers:{ETag:'"unchanged"'}}));
            }
            tag = options.headers['If-None-Match'];
            return Promise.resolve(new Response(null, {status:304}));
          };
          try {
            await refreshV4LipidAvailability();
            observer.observe(label, {childList:true,subtree:true,characterData:true});
            const ok = await refreshV4LipidAvailability();
            return {ok, tag, calls, changes, label:label.textContent};
          } finally { window.fetch = original; observer.disconnect(); }
        })().then(done).catch(error => done({error:String(error)}));
    """)
    assert result == {
        "ok": True,
        "tag": '"unchanged"',
        "calls": 2,
        "changes": 0,
        "label": "1 / 1 combinations available",
    }


def test_v4_refresh_deadlines_and_visibility(page):
    """Advance the browser clock. Explicit composition checks still force a read."""
    result = page.execute_async_script("""
      const done=arguments[0];
      (async()=>{
        await ensureOptionsLoaded();
        await refreshV4LipidAvailability();
        const fetchReal=window.fetch, timeReal=window.Date.now, hour=3600000;
        let now=timeReal(), complete=false, requests=0, unchanged=false;
        const due=async()=>{await refreshV4IfDue();return requests;};
        const counts=[];
        try {
          window.Date.now=()=>now;
          Object.defineProperty(document,'hidden',{value:false,configurable:true});
          window.fetch=(url,options)=>{
            if (url!=='/api/lipid-library-list') return fetchReal(url,options);
            requests++;
            if(unchanged) return Promise.resolve(new Response(null,{status:304}));
            const entries=[{lipid_name:'POPC', lipid_ff:'charmm36m', ready:complete}];
            return Promise.resolve(new Response(
              JSON.stringify({library_version:4,status:'ready',entries}),
              {headers:{ETag:'"catalog"'}}));
          };
          await refreshV4LipidAvailability();
          now+=hour-1;
          document.dispatchEvent(new Event('visibilitychange'));
          counts.push(await due());
          now++;
          unchanged=true;
          counts.push(await due());
          counts.push(await due());
          now+=hour;
          unchanged=false;
          complete=true;
          counts.push(await due());
          now+=24*hour-1;
          counts.push(await due());
          now++;
          Object.defineProperty(document,'hidden',{value:true,configurable:true});
          counts.push(await due());
          Object.defineProperty(document,'hidden',{value:false,configurable:true});
          complete=false;
          document.dispatchEvent(new Event('visibilitychange'));
          counts.push(await due());
          now+=hour;
          counts.push(await due());
          await refreshV4LipidAvailability();
          counts.push(requests);
          return counts;
        } finally {
          window.fetch=fetchReal;
          window.Date.now=timeReal;
          delete document.hidden;
        }
      })().then(done,e=>done({error:String(e),stack:e.stack}));
    """)
    assert result == [1, 2, 2, 3, 3, 3, 4, 5, 6], result
