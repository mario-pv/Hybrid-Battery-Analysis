export async function fetchJson(fetchImpl, url, options) {
  const response = await fetchImpl(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === 'string' ? body.detail : response.statusText;
    throw new Error(`HTTP ${response.status}${detail ? `: ${detail}` : ''}`);
  }
  return response.json();
}

// Each new selection invalidates all older requests, including their errors.
export function createSessionLoader(fetchImpl, publish) {
  let requestId = 0;
  const load = async function (sessionId) {
    const id = ++requestId;
    const empty = { sessionId, telemetry: null, diagnosis: null, error: '' };
    publish({ ...empty, loading: true });
    try {
      const [telemetry, diagnosis] = await Promise.all([
        fetchJson(fetchImpl, `/api/telemetry/${encodeURIComponent(sessionId)}?max_points=350`),
        fetchJson(fetchImpl, `/api/diagnose/${encodeURIComponent(sessionId)}`, { method: 'POST' }),
      ]);
      if (id === requestId) publish({ sessionId, telemetry, diagnosis, error: '', loading: false });
    } catch (error) {
      if (id === requestId) publish({ ...empty, error: error.message, loading: false });
    }
  };
  load.cancel = () => { requestId += 1; };
  return load;
}
