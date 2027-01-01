/* One final-response contract for fetch and progress-reporting XHR uploads. */
(function () {
  'use strict';
  var nativeFetch = window.fetch.bind(window);
  var watched = new Map();
  // All receipts and updates belong to the page visit that initiated their request.
  let visit = 0;

  window.forgetManagedTask = function (taskId) {
    const previous = visit++;
    for (const [id, watcher] of watched) {
      if (watcher.visit === previous || watcher.taskId === taskId) {
        watcher.controller.abort();
        forget(id);
      }
    }
    if (!taskId) return;
    try {
      for (const key of Object.keys(sessionStorage)) {
        if (!key.startsWith('gmxbuilder-operation-')) continue;
        const value = sessionStorage.getItem(key);
        try { if (JSON.parse(value)?.task_id === taskId) sessionStorage.removeItem(key); }
        catch (_error) { /* Leave unrelated session data alone. */ }
      }
    } catch (_error) {}
  };

  function remember(ticket) {
    try { sessionStorage.setItem('gmxbuilder-operation-' + ticket.operation_id, JSON.stringify(ticket)); }
    catch (_error) { /* Explicit Task ID recovery remains available. */ }
  }
  function forget(id) {
    try { sessionStorage.removeItem('gmxbuilder-operation-' + id); } catch (_error) {}
    watched.delete(id);
  }
  function update(ticket, watcher) {
    if (watcher.visit !== visit || watcher.controller.signal.aborted) {
      throw new DOMException('Task changed', 'AbortError');
    }
    remember(ticket);
    if (typeof showComputeQueueStatus === 'function') showComputeQueueStatus(ticket);
  }
  // Retry only idempotent network reads. A receipt must never replay the
  // POST that created it, even when its status or response was interrupted.
  const gatewayErrors = new Set([408, 502, 503, 504]);
  async function readWithRetry(url, options, consume, timeout, attempts) {
    const origin = visit;
    const parent = options.signal;
    for (let n = 1; ; n++) {
      if (origin !== visit || parent?.aborted) throw new DOMException('Request aborted', 'AbortError');
      const controller = new AbortController();
      const abort = () => controller.abort();
      parent?.addEventListener('abort', abort, {once:true});
      const timer = setTimeout(abort, timeout);
      let delay = 400 * n;
      try {
        const response = await nativeFetch(url, {...options, signal:controller.signal});
        if (!gatewayErrors.has(response.status)) return await consume(response);
        if (n >= attempts) return {response};
        delay = GMXHttp.retryDelay(response, delay);
        response.body?.cancel().catch(() => {});
      } catch (error) {
        if (origin !== visit || parent?.aborted) throw new DOMException('Request aborted', 'AbortError');
        if (!controller.signal.aborted && !['TypeError','SyntaxError','NetworkError'].includes(error.name)) throw error;
        if (n >= attempts) throw new Error('Connection interrupted. Retry using the same Task ID.');
      } finally {
        clearTimeout(timer);
        parent?.removeEventListener('abort', abort);
      }
      await new Promise(resolve => setTimeout(resolve, delay));
    }
  }

  async function readError(response) {
    try { return await response.clone().json() || {}; }
    catch (error) {
      if (error.name === 'AbortError') throw error;
      return {};
    }
  }

  async function awaitResult(ticket, watcher) {
    const signal = watcher.controller.signal;
    var id = ticket.operation_id;
    update(ticket, watcher);
    let preferWait = false;
    let firstCheck = true;
    while (true) {
      if (signal && signal.aborted) throw new DOMException('Request aborted', 'AbortError');
      const {response, status, failure} = await readWithRetry('/api/operations/' + id, {
        signal, headers: preferWait ? {Prefer:'wait=1'} : {}
      }, async response => response.ok ?
        {response, status:await response.json()} : {response, failure:await readError(response)}, 8000, 3);
      if (!response.ok) {
        if (gatewayErrors.has(response.status)) {
          throw new Error('Operation status temporarily unavailable (HTTP ' + response.status + '). Retry using the same Task ID.');
        }
        update(Object.assign({}, ticket, {status:'failed',
          error:failure.error || 'Operation status is unavailable (HTTP ' + response.status + '). Resume the Task ID to retry.'}), watcher);
        forget(id);
        if (ticket.request_url?.endsWith('/resume') && [404, 410].includes(response.status)) {
          throw new Error('The operation receipt is no longer available. Resume the Task ID again.');
        }
        return response;
      }
      ticket = Object.assign({}, ticket, status);
      update(ticket, watcher);
      if (ticket.response_ready || ['failed', 'cancelled'].includes(ticket.status)) {
        const isResume = ticket.request_url?.endsWith('/resume');
        const {response:result, detail} = await readWithRetry('/api/operations/' + id + '/result',
          {signal}, async response => {
            // A 200 can be followed by a broken stream. Verify the complete
            // JSON before discarding the receipt for large task restores.
            if (isResume && response.status === 200) await response.clone().json();
            return response.ok ? {response} : {response, detail:await readError(response)};
          }, 90000, 3);
        if (gatewayErrors.has(result.status)) {
          throw new Error('Operation result temporarily unavailable (HTTP ' + result.status + '). Retry using the same Task ID.');
        }
        if (result.status !== 202) {
          var error = null;
          if (!result.ok) {
            error = detail.error || detail.detail || 'Operation failed (HTTP ' + result.status + '). Review the step below.';
            if (typeof error !== 'string') error = JSON.stringify(error);
          }
          update(Object.assign({}, ticket, {status:result.ok ? 'completed' : 'failed', error:error}), watcher);
          forget(id);
          return result;
        }
      }
      // A bounded server wait wakes on worker exit. Older servers and queued
      // jobs retain paced polling; check a freshly enqueued operation once early.
      const running = ticket.status === 'running' && !ticket.response_ready;
      const supportsWait = !preferWait || response.headers.get('Preference-Applied') === 'wait=1';
      if (!running || !supportsWait) {
        await new Promise(resolve => setTimeout(resolve, firstCheck ? 200 : 1000));
      }
      firstCheck = false;
      preferWait = running;
    }
  }

  function watch(ticket, signal) {
    const id = ticket.operation_id;
    if (watched.has(id)) return watched.get(id).promise;
    const controller = new AbortController();
    const abort = () => controller.abort();
    if (signal?.aborted) abort();
    else signal?.addEventListener('abort', abort, {once:true});
    const watcher = {taskId:ticket.task_id, visit, controller};
    watched.set(id, watcher);
    watcher.promise = awaitResult(ticket, watcher).catch(error => {
      if (signal?.aborted && watched.get(id) === watcher) forget(id);
      throw error;
    }).finally(() => {
      signal?.removeEventListener('abort', abort);
      if (watched.get(id) === watcher) watched.delete(id);
    });
    return watcher.promise;
  }

  window.resolveManagedResponse = async function (response, options) {
    options = options || {};
    var id = response.headers.get('X-GMXBUILDER-Operation');
    if (response.status !== 202 || !id) return response;
    const origin = options.visit ?? visit;
    var ticket = await response.json();
    if (!/^[a-f0-9]{32}$/.test(id) || ticket.operation_id !== id) throw new Error('Invalid operation receipt');
    ticket.request_url = String(options.requestUrl || '');
    if (origin !== visit) throw new DOMException('Task changed', 'AbortError');
    if (options.current && !options.current()) throw new DOMException('Task changed', 'AbortError');
    if (ticket.request_url === '/api/upload-pdb' && typeof acceptedManagedUpload === 'function') {
      acceptedManagedUpload(ticket);
    }
    return (await watch(ticket, options.signal)).clone();
  };
  window.fetch = async function (input, options) {
    const origin = visit;
    const resume = typeof input === 'string' && /^\/api\/task\/[a-f0-9]+\/resume$/.test(input) &&
      (options?.method || 'GET').toUpperCase() === 'GET';
    const response = resume ? (await readWithRetry(input, options || {}, async response => {
      if (response.ok) await response.clone().json();
      else if (response.status === 404 || response.status === 410) await readError(response);
      return {response};
    }, 45000, 2)).response : await nativeFetch(input, options);
    return window.resolveManagedResponse(response, {
      visit:origin,
      requestUrl: typeof input === 'string' ? input : input.url,
      signal: (options && options.signal) || (input && input.signal)
    });
  };

  document.addEventListener('DOMContentLoaded', function () {
    GMXHttp.json('/api/resource-policy', {}, {
      timeoutMs: 12000, firstAttemptMs: 5000,
      validate: policy => Number.isFinite(policy.task_lifetime_hours)
    }).then(function (policy) {
      var notice = document.getElementById('task-retention-notice');
      if (!notice || !policy) return;
      notice.textContent = 'Tasks expire ' + policy.task_lifetime_hours +
        ' hours after creation, including queue time. Viewing or downloading does not extend this time.';
    }).catch(function () {});
    // Refresh reconstructs authoritative task state through resumeTask. These
    // watchers retain progress until its queued resume can return that state;
    // they never replay a completed Check or turn a ticket into structure data.
    var current = null;
    try { current = JSON.parse(sessionStorage.getItem('gmxbuilder-current-task')); } catch (_error) {}
    if (!current || window.location.pathname === '/') return;
    try {
      Object.keys(sessionStorage).filter(function (key) {
        return key.startsWith('gmxbuilder-operation-');
      }).forEach(function (key) {
        var ticket;
        try { ticket = JSON.parse(sessionStorage.getItem(key)); } catch (_error) { return; }
        if (!ticket || ticket.task_id !== current.task_id || !/^[a-f0-9]{32}$/.test(ticket.operation_id)) return;
        watch(ticket).catch(function () { /* A refresh can reconnect using the retained ticket. */ });
      });
    } catch (_error) {}
  });
}());
window.__gmxbuilderLoaded = window.__gmxbuilderLoaded || [];
window.__gmxbuilderLoaded.push('resource_queue.js');
