import { apiAddress, safeSourceURL, plainVerdict } from './shared.js';

const $ = (id) => document.getElementById(id);
const isExtension = Boolean(globalThis.chrome?.runtime?.id);
document.body.classList.toggle('web-client', !isExtension);
const catalog = await (await fetch('./languages.json')).json();
const languages = Object.fromEntries(catalog.map((entry) => [entry.code, entry]));
let endpoint = isExtension ? 'http://127.0.0.1:8000' : location.origin;
let accessKey = '';
let capturedURL = null;
let busy = false;
let revision = 0;
let lastResult = null;
let currentJob = null;
const storage = isExtension ? chrome.storage.local : {
  async get(keys) { const all = JSON.parse(sessionStorage.getItem('record.preferences') || '{}'); return Object.fromEntries(keys.filter((key) => key in all).map((key) => [key, all[key]])); },
  async set(values) { sessionStorage.setItem('record.preferences', JSON.stringify({ ...JSON.parse(sessionStorage.getItem('record.preferences') || '{}'), ...values })); },
  async remove(key) { const values = JSON.parse(sessionStorage.getItem('record.preferences') || '{}'); delete values[key]; sessionStorage.setItem('record.preferences', JSON.stringify(values)); },
};

for (const language of catalog) {
  const option = document.createElement('option');
  option.value = language.code;
  option.textContent = `${language.native} · ${language.name}`;
  $('language').append(option);
}

function localize(code = $('language').value) {
  const language = languages[code] || languages.en;
  document.documentElement.lang = language.code;
  document.documentElement.dir = language.dir;
  $('headline').textContent = language.ui.headline;
  $('lede').textContent = language.ui.lede;
  if (lastResult) {
    $('scope').textContent = language.ui.scope;
    $('verdict').textContent = lastResult.degraded ? language.ui.withheld : plainVerdict(lastResult);
  }
  const mapping = { check: 'check', selection: 'useSelection', page: 'usePage', clear: 'clear', languageLabel: 'language', questionLabel: 'question', ask: 'ask', evidenceLabel: 'evidence' };
  for (const [id, key] of Object.entries(mapping)) $(id).textContent = language.ui[key];
}
function message(text = '', error = false) {
  $('message').textContent = text;
  $('message').classList.toggle('error', error);
}
function setBusy(value) {
  busy = value;
  for (const id of ['check', 'ask', 'selection', 'page', 'language', 'save', 'deleteResult', 'refreshHistory', 'eraseHistory']) $(id).disabled = value;
  $('text').readOnly = value;
  $('question').readOnly = value;
  $('message').setAttribute('aria-busy', String(value));
}
async function request(path, payload, method = payload ? 'POST' : 'GET') {
  const headers = {};
  if (payload) headers['Content-Type'] = 'application/json';
  if (accessKey) headers.Authorization = `Bearer ${accessKey}`;
  const response = await fetch(`${endpoint}${path}`, {
    method, headers, body: payload ? JSON.stringify(payload) : undefined,
    signal: AbortSignal.timeout(25000), credentials: 'omit',
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : `API returned ${response.status}`);
  }
  return response.status === 204 ? null : response.json();
}
async function connection() {
  try {
    const health = await request('/healthz');
    $('connection').textContent = 'Connected';
    $('indexState').textContent = `${health.rag.documents} indexed documents · search: ${health.search || 'none'} · generation: ${health.generation} · private history: ${health.retention_days || 7} days`;
    if (health.auth_required && !accessKey) {
      $('connection').textContent = 'Access key needed';
      document.querySelector('.settings').open = true;
    }
    if (!health.auth_required || accessKey) await request('/v1/me');
    await refreshHistory();
  } catch (error) {
    $('connection').textContent = 'Connection failed';
    $('indexState').textContent = error.message;
  }
}
function renderSummary(rag, container) {
  container.replaceChildren();
  container.hidden = !rag.summary?.length;
  if (!rag.summary?.length) return;
  const label = document.createElement('p');
  label.className = 'eyebrow';
  label.textContent = 'AI interpretation · check the sources';
  container.append(label);
  for (const sentence of rag.summary) {
    const paragraph = document.createElement('p');
    paragraph.dir = 'auto';
    paragraph.textContent = `${sentence.text} ${sentence.citations.map((id) => `[${id}]`).join(' ')}`;
    container.append(paragraph);
  }
}
function renderCitations(rag, container) {
  container.replaceChildren();
  if (!rag.citations.length) {
    const note = document.createElement('p');
    note.className = 'scope'; note.textContent = rag.answer; note.dir = 'auto'; container.append(note);
  }
  rag.citations.forEach((citation, position) => {
    const item = document.createElement('article'); item.className = 'citation';
    const url = safeSourceURL(citation.url);
    const title = document.createElement(url ? 'a' : 'span');
    title.textContent = `[${position + 1}] ${citation.title || citation.url}`; title.dir = 'auto';
    if (url) { title.href = url; title.target = '_blank'; title.rel = 'noopener noreferrer'; }
    const quote = document.createElement('blockquote'); quote.textContent = citation.quote; quote.dir = 'auto';
    const meta = document.createElement('div'); meta.className = 'source-meta';
    meta.textContent = `${url ? new URL(url).hostname : 'Source'} · ${languages[citation.language]?.native || citation.language} · ${citation.source_kind === 'live_web' ? 'fetched from web' : 'indexed source'}`;
    item.append(title, quote, meta); container.append(item);
  });
  if (rag.warnings?.some((warning) => warning.startsWith('generator_fallback'))) {
    const note = document.createElement('p'); note.className = 'hint';
    note.textContent = 'AI generation was unavailable or failed its citation checks. Showing exact source excerpts.'; container.append(note);
  }
}
function showResult(result) {
  lastResult = result;
  $('text').value = result.claims.map((claim) => claim.text).join('\n');
  $('count').textContent = `${$('text').value.length.toLocaleString()} / 12,000`;
  capturedURL = result.source_url || null;
  localize(result.language);
  renderSummary(result.rag, $('synthesis'));
  renderCitations(result.rag, $('citations'));
  $('sourceCount').textContent = String(new Set(result.rag.citations.map((citation) => citation.url)).size);
  const web = result.rag.web;
  $('retrievalState').textContent = web ? `Live search: ${web.status}. ${web.fetched || 0} source pages fetched. Search rankings and repeated reports are not independent confirmation.` : '';
  $('claims').replaceChildren();
  result.claims.forEach((claim) => { const item = document.createElement('li'); item.dir = 'auto'; item.textContent = claim.text; $('claims').append(item); });
  $('followupAnswer').replaceChildren(); $('results').hidden = false;
}
async function refreshHistory() {
  try {
    const response = await request('/v1/history');
    $('history').replaceChildren();
    $('historyEmpty').hidden = response.analyses.length > 0;
    $('historyEmpty').textContent = 'No saved checks yet. Paste a news passage to begin.';
    for (const analysis of response.analyses) {
      const button = document.createElement('button'); button.type = 'button'; button.className = 'history-item';
      const title = document.createElement('span'); title.textContent = analysis.title; title.dir = 'auto';
      const date = document.createElement('small'); date.textContent = `${languages[analysis.language]?.native || analysis.language} · ${new Date(analysis.created * 1000).toLocaleString()}`;
      button.append(title, date);
      button.addEventListener('click', async () => {
        if (busy) return;
        try {
          showResult(await request(`/v1/analysis/${encodeURIComponent(analysis.id)}`));
          const messages = await request(`/v1/analysis/${encodeURIComponent(analysis.id)}/messages`);
          for (const entry of messages.messages) appendFollowup(entry.question, entry.answer);
          message();
        } catch (error) { message(error.message, true); }
      });
      $('history').append(button);
    }
  } catch (error) { $('historyEmpty').textContent = error.message; $('historyEmpty').hidden = false; }
}
function appendFollowup(question, rag) {
  const heading = document.createElement('h3'); heading.textContent = question; heading.dir = 'auto';
  const summary = document.createElement('div'); summary.className = 'synthesis'; renderSummary(rag, summary);
  const citations = document.createElement('div'); renderCitations(rag, citations);
  $('followupAnswer').append(heading, summary, citations);
}
async function pollJob(jobId, kind, question = '') {
  currentJob = { id: jobId, kind, question };
  await storage.set({ pendingJob: { id: jobId, kind, endpoint, analysisId: lastResult?.id || null } });
  const activeRevision = revision;
  const deadline = Date.now() + 240000;
  while (Date.now() < deadline && activeRevision === revision) {
    const job = await request(`/v1/jobs/${encodeURIComponent(jobId)}`);
    if (activeRevision !== revision) return;
    if (job.state === 'completed') {
      if (kind === 'followup') appendFollowup(question || 'Follow-up answer', job.result);
      else showResult(job.result);
      await storage.remove('pendingJob'); currentJob = null;
      message(); await refreshHistory(); return;
    }
    if (job.state === 'failed') { await storage.remove('pendingJob'); currentJob = null; throw new Error('Analysis could not finish. Please retry.'); }
    message(job.state === 'queued' ? 'Your check is queued. You can reopen the extension to resume.' : 'Reading sources and preparing the answer… You can reopen this panel to resume.');
    await new Promise((done) => setTimeout(done, 1200));
  }
  if (activeRevision === revision) throw new Error('This check is still processing. Reopen the panel to resume.');
}
async function capture(selectionOnly) {
  if (!isExtension) { message('Page capture works inside the installed extension. Paste text in the web app.', true); return; }
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id || !/^https?:\/\//.test(tab.url || '')) throw new Error('Open an ordinary web page first. Protected browser pages cannot be read.');
    const [result] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: (onlySelection) => {
        const selected = window.getSelection()?.toString().trim() || '';
        const article = document.querySelector('article') || document.querySelector('main') || document.body;
        return { text: (onlySelection ? selected : article.innerText).slice(0, 12000), url: location.origin + location.pathname, title: document.title };
      }, args: [selectionOnly],
    });
    if (!result?.result?.text) throw new Error('Select a passage on the page or paste the relevant text.');
    $('text').value = result.result.text; capturedURL = result.result.url;
    $('origin').textContent = result.result.title.slice(0, 65); updateInput();
    message('Review the text, then press check when ready.');
  } catch (error) { message(error.message, true); }
}
function updateInput() {
  $('count').textContent = `${$('text').value.length.toLocaleString()} / 12,000`;
  $('results').hidden = true; lastResult = null; revision += 1;
}
$('text').addEventListener('input', updateInput);
$('selection').addEventListener('click', () => capture(true));
$('page').addEventListener('click', () => capture(false));
$('language').addEventListener('change', async () => { localize(); await storage.set({ language: $('language').value }); });
$('clear').addEventListener('click', async () => {
  if (currentJob) { await request(`/v1/jobs/${encodeURIComponent(currentJob.id)}`, undefined, 'DELETE').catch(() => {}); currentJob = null; await storage.remove('pendingJob'); }
  $('text').value = ''; $('question').value = ''; $('followupAnswer').replaceChildren();
  capturedURL = null; $('origin').textContent = 'No page content collected'; updateInput(); setBusy(false); message();
});
$('check').addEventListener('click', async () => {
  if (busy) return;
  const text = $('text').value.trim();
  if (text.length < 3) { message('Add the news passage you want to check.', true); return; }
  setBusy(true); message('Starting your check…');
  try {
    const job = await request('/v1/jobs', { text, url: capturedURL, language: $('language').value, use_web: $('useWeb').checked });
    await pollJob(job.id, 'analysis');
  } catch (error) { message(error.message, true); }
  finally { setBusy(false); }
});
$('ask').addEventListener('click', async () => {
  if (busy || !lastResult) return;
  const question = $('question').value.trim();
  if (question.length < 3) { message('Enter a question about this news.', true); return; }
  setBusy(true); message('Looking for evidence for your question…');
  try {
    const job = await request('/v1/questions', { question, analysis_id: lastResult.id, language: $('language').value === 'auto' ? lastResult.language : $('language').value, use_web: $('useWeb').checked });
    await pollJob(job.id, 'followup', question); $('question').value = '';
  } catch (error) { message(error.message, true); }
  finally { setBusy(false); }
});
$('question').addEventListener('keydown', (event) => { if (event.key === 'Enter') $('ask').click(); });
$('save').addEventListener('click', async () => {
  try {
    const next = apiAddress($('api').value);
    if (isExtension && next.startsWith('https:')) {
      const allowed = await chrome.permissions.request({ origins: [`${next}/*`] });
      if (!allowed) throw new Error('Backend permission was not granted.');
    }
    endpoint = next; accessKey = $('accessKey').value.trim();
    await storage.set({ endpoint, accessKey });
    message('Connection saved.'); await connection();
  } catch (error) { message(error.message, true); }
});
$('refreshHistory').addEventListener('click', refreshHistory);
$('deleteResult').addEventListener('click', async () => {
  if (!lastResult) return;
  try { await request(`/v1/analysis/${encodeURIComponent(lastResult.id)}`, undefined, 'DELETE'); $('clear').click(); await refreshHistory(); message('Check deleted.'); }
  catch (error) { message(error.message, true); }
});
$('eraseHistory').addEventListener('click', async () => {
  if (!confirm('Delete your saved checks, conversations, and queued jobs?')) return;
  try { await request('/v1/history', undefined, 'DELETE'); $('clear').click(); await refreshHistory(); message('Your server history has been deleted.'); }
  catch (error) { message(error.message, true); }
});
$('export').addEventListener('click', () => {
  if (!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob); const link = document.createElement('a');
  link.href = url; link.download = `record-${lastResult.id}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
const saved = await storage.get(['endpoint', 'language', 'accessKey', 'pendingJob']);
try { endpoint = apiAddress(saved.endpoint || endpoint); } catch { /* Invalid saved address falls back to the current backend. */ }
accessKey = saved.accessKey || ''; $('accessKey').value = accessKey;
if (saved.language === 'auto' || languages[saved.language]) $('language').value = saved.language;
$('api').value = endpoint; localize(); await connection();
if (saved.pendingJob?.endpoint === endpoint) {
  setBusy(true);
  try {
    if (saved.pendingJob.analysisId) showResult(await request(`/v1/analysis/${encodeURIComponent(saved.pendingJob.analysisId)}`));
    await pollJob(saved.pendingJob.id, saved.pendingJob.kind);
  } catch (error) { message(error.message, true); }
  finally { setBusy(false); }
}
