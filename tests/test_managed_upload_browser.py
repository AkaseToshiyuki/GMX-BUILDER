"""Drive real XHR upload controls across an independent 202/result HTTP contract."""

import json
import time
import uuid

import pytest
from fastapi.responses import JSONResponse

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def ready(page):
    from selenium.webdriver.support.ui import WebDriverWait

    WebDriverWait(page, 30).until(
        lambda d: d.execute_script(
            "return initComputeQueueStatus._done === true "
            "&& !document.getElementById('task-grid').inert"
        )
    )


@pytest.fixture
def queued_upload(monkeypatch, live_server):
    from gmxbuilder.web import server

    routes = {route.path: route for route in server.app.routes if hasattr(route, "dependant")}
    upload = routes["/api/upload-pdb"].dependant.call
    # Production IDs are unique; reusing one can replay a browser-cached 410
    # from a preceding expired-operation test.
    operation = uuid.uuid4().hex
    control = {"ready": False, "error": None, "uploads": 0}

    async def accept(*args, **kwargs):
        # Real multipart parsing, saved task and structure response. Only the
        # HTTP delivery schedule is controlled independently by this fixture.
        payload = await upload(*args, **kwargs)
        if isinstance(payload, JSONResponse):
            payload = json.loads(payload.body)
        control["payload"] = payload
        control["uploads"] += 1
        return JSONResponse(
            ticket(), status_code=202, headers={"X-GMXBUILDER-Operation": operation}
        )

    def ticket():
        return {
            "operation_id": operation,
            "task_id": control["payload"]["task_id"],
            "status": "queued",
            "queue_length": 1,
            "queue_position": 1,
            "ahead": 0,
            "waited_seconds": 1,
            "expires_at": time.time() + 86400,
            "response_ready": control["ready"],
        }

    async def status(operation_id, request):
        control["status_reads"] = control.get("status_reads", 0) + 1
        assert operation_id == operation
        if control.get("status_error"):
            return JSONResponse({"error": control["status_error"]}, status_code=410)
        return ticket()

    async def result(operation_id):
        assert operation_id == operation
        if not control["ready"]:
            return JSONResponse({"status": "queued"}, status_code=202)
        if control["error"]:
            return JSONResponse({"error": control["error"]}, status_code=422)
        return control["payload"]

    for path, function in [
        ("/api/upload-pdb", accept),
        ("/api/operations/{operation_id}", status),
        ("/api/operations/{operation_id}/result", result),
    ]:
        monkeypatch.setattr(routes[path].dependant, "call", function)
    return control


def test_xhr_waits_for_structure_then_refresh_restores_same_task(
    page, queued_upload, small_pdb_file
):
    from selenium.webdriver.support.ui import WebDriverWait

    ready(page)
    page.execute_async_script("selectTaskType('membrane-bilayer').then(arguments[0])")
    page.execute_script(
        """
        const input = document.getElementById('pdb-file');
        const files = new DataTransfer();
        files.items.add(new File([arguments[0]], 'test.pdb', {type:'chemical/x-pdb'}));
        input.files = files.files;
        input.dispatchEvent(new Event('change', {bubbles:true}));
    """,
        small_pdb_file.read_text(),
    )
    WebDriverWait(page, 30).until(lambda _: "payload" in queued_upload)
    WebDriverWait(page, 10).until(lambda d: d.execute_script("return !!state.taskId"))
    task_id = page.execute_script("return state.taskId")
    assert page.execute_script("return state.pdbInfo") is None
    assert not page.find_element("id", "upload-info").is_displayed()
    assert page.find_element("id", "upload-progress").is_displayed()
    assert not page.find_element("id", "input-check-btn").is_enabled()
    assert page.find_element("id", "compute-queue-copy").is_enabled()
    assert (
        page.execute_script("return !!document.querySelector('.modal-overlay:not(.hidden)')")
        is False
    )
    # A second file selection cannot issue a second request while processing.
    page.execute_script("handleFile(new File(['x'], 'second.pdb'))")
    assert queued_upload["uploads"] == 1
    queued_upload["ready"] = True
    WebDriverWait(page, 30).until(
        lambda d: d.execute_script("return !state.uploadRunning && state.pdbInfo?.num_atoms === 5")
    )
    assert page.find_element("id", "upload-info").is_displayed()
    assert page.execute_script("return document.querySelectorAll('.chain-check input').length") > 0
    page.refresh()
    ready(page)
    WebDriverWait(page, 30).until(
        lambda d: d.execute_script("return state.pdbInfo?.num_atoms === 5")
    )
    assert page.execute_script("return state.taskId") == task_id
    assert page.execute_script("return document.querySelector('.panel.active').id") == "panel-input"
    assert page.current_url.endswith("/BilayerBuilder/Step1")
    assert task_id not in page.current_url


@pytest.mark.parametrize("failure_phase", ["result", "status"])
def test_managed_upload_failure_is_visible_without_a_dialog(
    page, queued_upload, small_pdb_file, failure_phase
):
    from selenium.webdriver.support.ui import WebDriverWait

    ready(page)
    page.execute_async_script("selectTaskType('membrane-bilayer').then(arguments[0])")
    page.execute_script(
        """
        const input = document.getElementById('pdb-file');
        const files = new DataTransfer();
        files.items.add(new File([arguments[0]], 'test.pdb', {type:'chemical/x-pdb'}));
        input.files = files.files;
        input.dispatchEvent(new Event('change', {bubbles:true}));
    """,
        small_pdb_file.read_text(),
    )
    WebDriverWait(page, 30).until(lambda _: "payload" in queued_upload)
    if failure_phase == "status":
        queued_upload["status_error"] = "Structure contains no usable atoms"
    else:
        queued_upload["error"] = "Structure contains no usable atoms"
    queued_upload["ready"] = True
    WebDriverWait(page, 30).until(
        lambda d: d.execute_script("return state.uploadRunning === false")
    )
    assert "no usable atoms" in page.find_element("id", "validation-errors").text
    assert not page.find_element("id", "compute-queue-status").is_displayed()
    assert page.find_element("tag name", "body").text.count("no usable atoms") == 1
    assert page.find_element("id", "browse-btn").is_enabled()
    assert (
        page.execute_script("return !!document.querySelector('.modal-overlay:not(.hidden)')")
        is False
    )
    assert page.execute_script("return state.pdbInfo") is None


def test_upload_plain_text_server_error_is_actionable(
    page, live_server, small_pdb_file, monkeypatch
):
    from fastapi.responses import PlainTextResponse
    from selenium.webdriver.support.ui import WebDriverWait

    from gmxbuilder.web import server

    route = next(
        route for route in server.app.routes if getattr(route, "path", None) == "/api/upload-pdb"
    )

    async def fail_upload(*args, **kwargs):
        return PlainTextResponse("Internal Server Error", status_code=500)

    monkeypatch.setattr(route.dependant, "call", fail_upload)
    ready(page)
    page.execute_async_script("selectTaskType('membrane-bilayer').then(arguments[0])")
    page.execute_script(
        "handleFile(new File([arguments[0]], 'test.pdb', {type:'chemical/x-pdb'}))",
        small_pdb_file.read_text(),
    )
    WebDriverWait(page, 30).until(
        lambda driver: driver.execute_script("return state.uploadRunning === false")
    )
    message = page.find_element("id", "validation-errors").text
    assert "Upload failed (HTTP 500). Please retry." in message
    assert "Failed to execute 'json'" not in message
    assert page.find_element("id", "browse-btn").is_enabled()


def test_step_url_without_saved_context_returns_to_matching_workflow(page, live_server):
    from selenium.webdriver.support.ui import WebDriverWait

    ready(page)
    page.execute_script("sessionStorage.removeItem('gmxbuilder-current-task')")
    page.get(live_server + "/Solvator/Step5")
    ready(page)
    WebDriverWait(page, 15).until(lambda d: d.current_url.endswith("/Solvator/Step1"))
    assert page.execute_script("return document.querySelector('.panel.active').id") == "panel-input"
    assert page.execute_script("return state.taskType.id") == "solvator"


def test_expired_saved_task_reports_failure_and_resets_step(page, live_server):
    from selenium.webdriver.support.ui import WebDriverWait

    ready(page)
    page.execute_script("""
        sessionStorage.setItem('gmxbuilder-current-task', JSON.stringify({
          task_id:'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', workflow:'solvator', step:4
        }));
    """)
    page.get(live_server + "/Solvator/Step5")
    ready(page)
    WebDriverWait(page, 15).until(lambda d: d.current_url.endswith("/Solvator/Step1"))
    assert page.execute_script("return document.querySelector('.panel.active').id") == "panel-input"
    assert "Could not restore task" in page.find_element("id", "task-resume-error").text
    assert page.execute_script("return state.taskId") is None
    assert page.execute_script("return document.getElementById('panels').inert") is False


def test_exit_during_pending_upload_keeps_saved_task_resumable(
    page, queued_upload, small_pdb_file, live_server
):
    from selenium.webdriver.support.ui import WebDriverWait

    from gmxbuilder.web import server

    page.execute_async_script("selectTaskType('solvator').then(arguments[0])")
    page.execute_script(
        "handleFile(new File([arguments[0]], 'exit.pdb', {type:'chemical/x-pdb'}))",
        small_pdb_file.read_text(),
    )
    wait = WebDriverWait(page, 30)
    wait.until(lambda _: "payload" in queued_upload)
    wait.until(lambda d: d.execute_script("return !!state.taskId"))
    task_id = page.execute_script("return state.taskId")
    assert page.execute_script("return state.uploadRunning") is True, page.execute_script(
        "return {error:document.getElementById('validation-errors').textContent, "
        "info:state.pdbInfo, task:state.taskId}"
    )
    task_dir = server.task_manager.get_task_dir(task_id)
    saved_state = (task_dir / "state.json").read_bytes()
    saved_pdb = server.task_manager.get_pdb_path(task_id).read_bytes()
    # Record any request from the departing document, including unload callbacks.
    page.execute_script("""
        sessionStorage.setItem('exit-requests', '[]');
        const original = window.fetch;
        window.fetch = (url, options = {}) => {
          const requests = JSON.parse(sessionStorage.getItem('exit-requests'));
          requests.push({url:String(url),method:options.method || 'GET'});
          sessionStorage.setItem('exit-requests', JSON.stringify(requests));
          return original(url, options);
        };
    """)
    assert (
        page.execute_script("return document.getElementById('copy-task-id').nextElementSibling.id")
        == "exit-task"
    )
    page.find_element("id", "exit-task").click()
    wait.until(lambda d: d.current_url.rstrip("/") == live_server.rstrip("/"))
    ready(page)
    assert page.execute_script("return state.taskId") is None
    assert page.execute_script("return sessionStorage.getItem('gmxbuilder-current-task')") is None
    assert page.find_element("id", "panel-task-type").is_displayed()
    assert not page.find_element("id", "header-task-id").is_displayed()
    requests = page.execute_script("return JSON.parse(sessionStorage.getItem('exit-requests'))")
    assert all(row["method"] == "GET" and "cancel" not in row["url"] for row in requests)
    assert (task_dir / "state.json").read_bytes() == saved_state
    assert server.task_manager.get_pdb_path(task_id).read_bytes() == saved_pdb
    # The queued delivery can still complete after the old document has gone.
    queued_upload["ready"] = True
    page.refresh()
    ready(page)
    assert page.execute_script("return state.taskId") is None
    page.find_element("id", "resume-task-id").send_keys(task_id)
    page.find_element("id", "resume-task-btn").click()
    wait.until(lambda d: d.execute_script("return state.pdbInfo?.num_atoms === 5"))
    assert page.execute_script("return state.taskId") == task_id
    wait.until(lambda d: d.current_url.endswith("/Solvator/Step1"))
    assert queued_upload["uploads"] == 1


@pytest.mark.parametrize("navigation", ["exit", "task_type", "back"])
def test_leaving_managed_upload_clears_only_its_capabilities(
    page, queued_upload, small_pdb_file, navigation
):
    from selenium.webdriver.support.ui import WebDriverWait

    ready(page)
    page.execute_async_script("selectTaskType('membrane-bilayer').then(arguments[0])")
    page.execute_script(
        "handleFile(new File([arguments[0]], 'input.pdb'));", small_pdb_file.read_text()
    )
    wait = WebDriverWait(page, 15)
    wait.until(
        lambda d: d.execute_script(
            "return !!state.taskId && Object.keys(sessionStorage)"
            ".some(k=>k.startsWith('gmxbuilder-operation-'))"
        )
    )
    task = queued_upload["payload"]["task_id"]
    other = uuid.uuid4().hex
    page.execute_script(
        """sessionStorage.setItem('gmxbuilder-operation-'+arguments[0],
           JSON.stringify({task_id:arguments[0],operation_id:arguments[0]}));""",
        other,
    )
    if navigation == "exit":
        page.find_element("id", "exit-task").click()
    elif navigation == "task_type":
        page.find_element("css selector", "#step-nav .step").click()
    else:
        page.back()
    wait.until(
        lambda d: d.current_url.endswith("/") and d.execute_script("return state.taskId===null")
    )
    assert page.find_element("id", "task-id-display").get_attribute("textContent") == ""
    assert not page.find_element("id", "header-task-id").is_displayed()
    assert not page.execute_script("return state.uploadRunning")
    stored = page.execute_script("return Object.entries(sessionStorage)")
    assert any(key.endswith(other) for key, _ in stored)
    assert all(task not in value for _, value in stored)
    assert all(key != "gmxbuilder-current-task" for key, _ in stored)
    assert queued_upload["uploads"] == 1
    page.execute_script("sessionStorage.removeItem('gmxbuilder-operation-'+arguments[0])", other)


def test_delayed_managed_receipts_cannot_cross_visits_even_when_the_task_is_reopened(
    page, live_server, monkeypatch
):
    import asyncio
    import threading

    from selenium.webdriver.support.ui import WebDriverWait

    from gmxbuilder.web import server

    routes = {route.path: route for route in server.app.routes if hasattr(route, "dependant")}
    gates = {key: threading.Event() for key in ("old_a", "old_b")}
    entered = {key: threading.Event() for key in gates}
    operations = {}
    ready_for_results = False
    status_reads = []

    async def delayed_viewer(task_id, step_name, request):
        key = request.query_params["visit"]
        operation = operations.setdefault(task_id, uuid.uuid4().hex)
        if key in gates:
            entered[key].set()
            assert await asyncio.to_thread(gates[key].wait, 45)
        return JSONResponse(
            {"task_id": task_id, "operation_id": operation, "status": "queued"},
            status_code=202,
            headers={"X-GMXBUILDER-Operation": operation},
        )

    async def status(operation_id, request):
        status_reads.append(operation_id)
        return {"status": "running", "response_ready": ready_for_results}

    async def result(operation_id):
        return {"operation_id": operation_id}

    for path, handler in [
        ("/api/step/{task_id}/{step_name}/viewer.json", delayed_viewer),
        ("/api/operations/{operation_id}", status),
        ("/api/operations/{operation_id}/result", result),
    ]:
        monkeypatch.setattr(routes[path].dependant, "call", handler)
    wait = WebDriverWait(page, 20)
    a, b, c = page.execute_async_script("""
        const done=arguments[0];window.receipts={};
        (async()=>{
          const keys=[];
          for(let i=0;i<3;i++){
            const r=await fetch('/api/tasks',{method:'POST',
              headers:{'Content-Type':'application/json'},
              body:JSON.stringify({task_type:'pure-membrane'})
            });
            keys.push((await r.json()).task_id);
          }
          return keys;
        })().then(done);
    """)

    def resume(task):
        assert page.execute_async_script("resumeTask(arguments[0]).then(arguments[1])", task)

    def request(task, key):
        page.execute_script(
            """const [task,key]=arguments;
               fetch('/api/step/'+task+'/membrane/viewer.json?visit='+key)
                 .then(r=>r.json()).then(r=>{window.receipts[key]=r.operation_id})
                 .catch(e=>{window.receipts[key]=e.name});""",
            task,
            key,
        )

    try:
        resume(a)
        request(a, "old_a")
        assert entered["old_a"].wait(10)
        page.execute_script(
            """sessionStorage.setItem('gmxbuilder-operation-'+arguments[0],
                JSON.stringify({task_id:arguments[0],operation_id:arguments[0]}));""",
            a,
        )
        resume(b)
        assert (
            page.execute_script(
                "return sessionStorage.getItem('gmxbuilder-operation-'+arguments[0])", a
            )
            is None
        )
        request(b, "old_b")
        assert entered["old_b"].wait(10)
        resume(c)
        resume(a)
        request(a, "new_a")
        wait.until(lambda _: operations[a] in status_reads)
        for gate in gates.values():
            gate.set()
        wait.until(lambda d: d.execute_script("return receipts.old_a && receipts.old_b"))
        assert page.execute_script("return [receipts.old_a,receipts.old_b]") == ["AbortError"] * 2
        assert page.execute_script(
            "return !!sessionStorage.getItem('gmxbuilder-operation-'+arguments[0])", operations[a]
        )
        assert operations[b] not in status_reads
        ready_for_results = True
        wait.until(lambda d: d.execute_script("return receipts.new_a"))
        assert page.execute_script("return receipts.new_a") == operations[a]
        assert page.execute_script("return state.taskId") == a
    finally:
        for gate in gates.values():
            gate.set()


def test_refresh_during_pending_operation_recovers_saved_receipt(
    page, queued_upload, small_pdb_file
):
    from selenium.webdriver.support.ui import WebDriverWait

    wait = WebDriverWait(page, 20)
    page.execute_async_script("selectTaskType('solvator').then(arguments[0])")
    page.execute_script(
        "handleFile(new File([arguments[0]], 'input.pdb'))", small_pdb_file.read_text()
    )
    wait.until(lambda _: queued_upload.get("status_reads", 0) >= 1)
    task = queued_upload["payload"]["task_id"]

    def tickets():
        return page.execute_script(
            "return Object.keys(sessionStorage).filter(k=>k.startsWith('gmxbuilder-operation-'))"
        )

    saved = tickets()
    assert len(saved) == 1
    page.refresh()
    wait.until(lambda d: d.execute_script("return state.taskId") == task)
    previous = queued_upload["status_reads"]
    wait.until(lambda _: queued_upload["status_reads"] > previous)
    assert tickets() == saved
    queued_upload["ready"] = True
    wait.until(lambda _: not tickets())
    assert queued_upload["uploads"] == 1


def test_resume_retries_status_and_truncated_result_with_same_receipt(page, monkeypatch):
    from fastapi.responses import Response

    from gmxbuilder.web import server

    ready(page)
    routes = {route.path: route for route in server.app.routes if hasattr(route, "dependant")}
    operation = uuid.uuid4().hex
    task = uuid.uuid4().hex
    calls = []

    async def resume(task_id, request):
        calls.append(("resume", task_id))
        return JSONResponse(
            {"task_id": task_id, "operation_id": operation, "status": "queued"},
            status_code=202,
            headers={"X-GMXBUILDER-Operation": operation},
        )

    async def status(operation_id, request):
        calls.append(("status", operation_id))
        if len(calls) == 2:
            return Response(status_code=502)
        return {"status": "completed", "response_ready": True}

    async def result(operation_id):
        calls.append(("result", operation_id))
        if len(calls) == 4:
            return Response('{"task_id":', media_type="application/json")
        return {"task_id": task}

    for path, handler in [
        ("/api/task/{task_id}/resume", resume),
        ("/api/operations/{operation_id}", status),
        ("/api/operations/{operation_id}/result", result),
    ]:
        monkeypatch.setattr(routes[path].dependant, "call", handler)
    payload = page.execute_async_script(
        """
        const [url, done] = arguments;
        fetch(url).then(r => r.json()).then(done).catch(e => done({error:String(e)}));
        """,
        f"/api/task/{task}/resume",
    )
    assert payload == {"task_id": task}
    assert calls == [("resume", task)] + [("status", operation)] * 2 + [("result", operation)] * 2
    assert (
        page.execute_script(
            "return sessionStorage.getItem('gmxbuilder-operation-'+arguments[0])", operation
        )
        is None
    )


def test_unavailable_resume_keeps_saved_context_for_manual_retry(page, live_server, monkeypatch):
    from selenium.webdriver.support.ui import WebDriverWait

    from gmxbuilder.web import server

    ready(page)
    task = uuid.uuid4().hex
    calls = []

    async def unavailable(task_id, request):
        calls.append(task_id)
        return JSONResponse({"error": "gateway"}, status_code=503)

    route = next(
        r for r in server.app.routes if getattr(r, "path", None) == "/api/task/{task_id}/resume"
    )
    monkeypatch.setattr(route.dependant, "call", unavailable)
    page.execute_script(
        """sessionStorage.setItem('gmxbuilder-current-task', JSON.stringify({
          task_id:arguments[0], workflow:'solvator', step:4
        }));""",
        task,
    )
    page.get(live_server + "/Solvator/Step5")
    ready(page)
    WebDriverWait(page, 15).until(
        lambda d: d.execute_script(
            "return document.querySelector('#task-resume-error')?.textContent.includes('HTTP 503')"
            " && !document.getElementById('panels').inert"
        )
    )
    assert calls == [task, task]
    assert page.current_url.endswith("/Solvator/Step5")
    assert "expired" not in page.find_element("id", "task-resume-error").text.lower()
    assert page.find_element("id", "resume-task-id").get_attribute("value") == task
    assert page.find_element("id", "resume-task-btn").is_enabled()
    saved = page.execute_script(
        "return JSON.parse(sessionStorage.getItem('gmxbuilder-current-task'))"
    )
    assert saved == {"task_id": task, "workflow": "solvator", "step": 4}


def test_manual_resume_keeps_id_and_uses_served_workflow_after_gateway_recovers(page, monkeypatch):
    from selenium.webdriver.common.keys import Keys
    from selenium.webdriver.support.ui import WebDriverWait

    from gmxbuilder.web import server

    ready(page)
    task = page.execute_async_script("""
        const done = arguments[0];
        fetch('/api/tasks', {method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({task_type:'pure-membrane'})})
          .then(r=>r.json()).then(data=>done(data.task_id));
    """)
    routes = {route.path: route for route in server.app.routes if hasattr(route, "dependant")}
    resume = routes["/api/task/{task_id}/resume"].dependant.call
    calls = []

    async def flaky(task_id, request):
        calls.append(task_id)
        if len(calls) <= 2:
            return JSONResponse({"error": "gateway"}, status_code=502)
        return await resume(task_id=task_id, request=request)

    monkeypatch.setattr(routes["/api/task/{task_id}/resume"].dependant, "call", flaky)
    wait = WebDriverWait(page, 15)
    field = page.find_element("id", "resume-task-id")
    field.send_keys(task.upper(), Keys.ENTER)
    wait.until(
        lambda d: d.execute_script(
            "return document.querySelector('#task-resume-error')?.textContent.includes('HTTP 502')"
        )
    )
    assert field.get_attribute("value") == task
    page.find_element("id", "resume-task-btn").click()
    wait.until(
        lambda d: d.execute_script(
            "return state.taskId === arguments[0]"
            " && !document.getElementById('resume-task-btn').disabled",
            task,
        )
    )
    assert calls == [task] * 3
    assert page.execute_script("return state.taskType.id") == "pure-membrane"
    assert page.execute_script("return state.wizardSteps.includes('membrane')")
    assert page.execute_script("""
        return !performance.getEntriesByType('resource').some(
          e => e.name.endsWith('/api/task-type/pure-membrane'));
    """)
