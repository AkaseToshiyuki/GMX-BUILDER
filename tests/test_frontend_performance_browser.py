"""Progressive startup and optional-library behavior in a real browser."""

import pytest
from selenium.webdriver.support.ui import WebDriverWait

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_workflow_entry_works_while_parameter_catalog_is_preparing(
    browser, live_server, monkeypatch
):
    from gmxbuilder.web.server_parts import option_catalog

    class Pending:
        def read(self, **kwargs):
            return {
                "status": "checking",
                "lipids": [],
                "force_fields": [],
                "water_models": [],
                "library_version": 4,
                "entries": [],
            }

    monkeypatch.setattr(option_catalog, "get_catalog", lambda: Pending())
    browser.get("about:blank")
    browser.get(live_server)
    wait = WebDriverWait(browser, 10)
    wait.until(
        lambda d: d.execute_script(
            "return !document.getElementById('task-grid').inert && initComputeQueueStatus._done"
        )
    )
    assert not browser.execute_script("return window._optionsReady")
    browser.find_element("css selector", '[data-task-id="membrane-bilayer"]').click()
    wait.until(
        lambda d: d.execute_script(
            "return document.getElementById('panel-input').classList.contains('active')"
        )
    )
    assert browser.find_elements("id", "options-load-status")
    browser.get("about:blank")


def test_homepage_defers_optional_libraries_and_shared_load_is_single(page):
    assert page.execute_script("return typeof $3Dmol") == "undefined"
    assert not page.execute_script(
        "return performance.getEntriesByType('resource')"
        ".some(r=>/3Dmol|smiles-drawer/.test(r.name))"
    )
    result = page.execute_async_script("""
      const done=arguments[0];
      Promise.all([GMXAssets.viewer(),GMXAssets.viewer()]).then(()=>done({
        loaded:typeof $3Dmol==='object',
        requests:performance.getEntriesByType('resource').filter(r=>r.name.includes('3Dmol-min')).length
      })).catch(e=>done({error:String(e)}));
    """)
    assert result == {"loaded": True, "requests": 1}


def test_saved_chemistry_resolves_current_identity_and_preserves_legacy_offsets(page):
    result = page.execute_script("""
      const residues = [
        {chain:'B', resid:3, resname:'GLU'}, {chain:'A', resid:3, resname:'ASP'},
        {chain:'A', resid:'3', resname:'GLU'}, {chain:'A', resid:3, resname:'GLU'}
      ];
      const target = {chain:'A', resid:'3', resname:'GLU'};
      const lookup = savedResidueResolver(residues);
      const first = [lookup(null, 1), lookup(target, 0), lookup({...target, chain:'B'}),
                     lookup({...target, resid:'invalid'}), lookup({...target, resname:'LYS'})];
      residues[2].resname = 'ASP';
      return [first, savedResidueResolver(residues)(target, 0)];
    """)
    assert result == [[1, 2, 0, -1, -1], 3]


def test_checking_catalog_survives_long_install_and_recovers_without_retry(page):
    result = page.execute_async_script("""
      const done = arguments[0];
      const originalJson = GMXHttp.json;
      const originalTimer = window.setTimeout;
      const originalNow = performance.now.bind(performance);
      const pauses = [];
      let checks = 0, clock = originalNow();
      GMXHttp.json = async (url, ...args) => {
        if (url === '/api/options' && ++checks <= 13) {
          return {status:'checking', lipids:[], force_fields:[], water_models:[]};
        }
        return originalJson(url, ...args);
      };
      Object.defineProperty(performance, 'now', {configurable:true, value:()=>clock});
      window.setTimeout = (callback, delay, ...args) => {
        if (delay >= 750 && delay <= 8000 && checks <= 13) {
          pauses.push(delay);
          clock += delay;
          return originalTimer(callback, 0, ...args);
        }
        return originalTimer(callback, delay, ...args);
      };
      window._optionsReady = false;
      loadOptions().then(ok => done({
        ok, ready:window._optionsReady, pauses,
        notice:!!document.querySelector('#options-load-status')
      })).catch(error => done({error:String(error)})).finally(() => {
        GMXHttp.json = originalJson;
        window.setTimeout = originalTimer;
        delete performance.now;
      });
    """)
    assert result["ok"] and result["ready"] and not result["notice"]
    pauses = result["pauses"]
    assert sum(pauses) > 60000
    assert pauses[0] < max(pauses) <= 8000


def test_catalog_error_still_offers_retry(page):
    result = page.execute_async_script("""
      const done = arguments[0];
      const original = GMXHttp.json;
      GMXHttp.json = async () => ({status:'checking', availability:{status:'error'},
        lipids:[], force_fields:[], water_models:[]});
      window._optionsReady = false;
      loadOptions().then(ok => {
        const retry = document.querySelector('#options-load-status button')?.textContent;
        GMXHttp.json = original;
        done({ok, retry, notice:document.querySelector('#options-load-status')?.textContent});
      });
    """)
    assert not result["ok"]
    assert result["retry"] == "Retry loading choices"
    assert "Parameter catalog refresh failed" in result["notice"]


def test_startup_recovers_from_real_rate_database_contention(browser, live_server, monkeypatch):
    import sqlite3
    import threading
    from contextlib import closing

    from gmxbuilder.web import server
    from gmxbuilder.web.security import RateLimitBusy

    limiter = server._rate_limiter()
    assert limiter.allow("warmup", "test", 1, 60)[0]
    original = limiter.allow
    busy = threading.Event()

    def observe(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except RateLimitBusy:
            busy.set()
            raise

    monkeypatch.setattr(limiter, "allow", observe)
    browser.get("about:blank")
    with closing(sqlite3.connect(limiter.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        browser.get(live_server)
        assert busy.wait(5)
        writer.rollback()
    WebDriverWait(browser, 30).until(
        lambda d: d.execute_script(
            """
            const urls = performance.getEntriesByType('resource').map(e=>new URL(e.name).pathname);
            return window._optionsReady && !document.getElementById('task-grid').inert &&
              ['/api/resource-policy','/api/task-types','/api/options'].some(
                path => urls.filter(url=>url===path).length >= 2
              );
            """
        )
    )
    assert not browser.execute_script("return !!document.getElementById('startup-load-error')")
    browser.get("about:blank")
