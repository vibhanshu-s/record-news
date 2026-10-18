import test from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from '@playwright/test';
import { spawn } from 'node:child_process';
import { mkdtemp, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'node:net';

const extension = fileURLToPath(new URL('..', import.meta.url));
const root = resolve(extension, '../..');
const preview = process.env.RECORD_BROWSER_PREVIEW === '1';

test(`${preview ? 'Browser popup preview' : 'Real MV3 popup'} talks to the shared API, cites sources, localizes and fails honestly`, { timeout: 90000 }, async () => {
  const directory = await mkdtemp(resolve(tmpdir(), 'record-extension-'));
  const port = await new Promise((done) => {
    const server = createServer();
    server.listen(0, '127.0.0.1', () => { const value = server.address().port; server.close(() => done(value)); });
  });
  const localPython = process.platform === 'win32' ? resolve(root, '.venv/Scripts/python.exe') : resolve(root, '.venv/bin/python');
  const python = process.env.RECORD_TEST_PYTHON || (existsSync(localPython) ? localPython : 'python');
  const api = spawn(python, ['-m', 'tests.serve_extension_fixture'], {
    cwd: root, env: { ...process.env, RECORD_DATA_DIR: directory, RECORD_SEARCH_PROVIDER: 'none', RECORD_LLM_PROVIDER: 'none', RAG_DB_PATH: resolve(directory, 'test.sqlite3'), TEST_API_PORT: String(port), OLLAMA_MODEL: '', RAG_EMBEDDING_MODEL: '' }, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true,
  });
  let log = '';
  api.stderr.on('data', (data) => { log += data; });
  let context;
  try {
    let ready = false;
    for (let i = 0; i < 100; i++) {
      try { const response = await fetch(`http://127.0.0.1:${port}/healthz`); ready = response.ok; if (ready) break; } catch {}
      if (api.exitCode !== null) throw new Error(log);
      await new Promise((done) => setTimeout(done, 100));
    }
    assert.ok(ready, `Test API did not start: ${log}`);
    context = await chromium.launchPersistentContext(resolve(directory, 'profile'), {
      channel: preview ? 'chrome' : 'chromium', headless: true, viewport: { width: 420, height: 800 },
      ignoreDefaultArgs: preview ? [] : ['--disable-extensions'],
      args: preview ? [] : [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`],
    });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto(preview ? `http://127.0.0.1:${port}/app/popup.html` : 'chrome-extension://babbfdkblbpojimiabihmmiioakcfjnc/popup.html');
    await page.locator('#check').waitFor();
    await page.locator('.settings summary').click();
    await page.locator('#api').fill(`http://127.0.0.1:${port}`);
    await page.locator('#save').click();
    await page.waitForFunction(() => document.querySelector('#connection').textContent === 'Connected');
    await page.locator('.settings summary').click();
    assert.equal(await page.locator('#language option').count(), 25);
    const screenshots = resolve(root, 'artifacts');
    await mkdir(screenshots, { recursive: true });
    await page.screenshot({ path: resolve(screenshots, 'extension-en.png'), fullPage: true, animations: 'disabled' });

    await page.locator('#text').fill('Turnout in the northern districts reached 61 percent.');
    await page.locator('#check').click();
    await page.locator('#results').waitFor({ state: 'visible' });
    assert.ok(await page.locator('#citations .citation').count() > 0);
    assert.ok(await page.locator('#history .history-item').count() > 0);
    assert.match(await page.locator('#verdict').textContent(), /withheld/);
    await page.locator('#question').fill('What does the final register say about turnout?');
    await page.locator('#ask').click();
    await page.locator('#followupAnswer .citation').first().waitFor();
    if (preview) {
      await page.setViewportSize({ width: 1280, height: 900 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.screenshot({ path: resolve(screenshots, 'web-app-desktop.png'), fullPage: true, animations: 'disabled' });
      await page.setViewportSize({ width: 420, height: 800 });
    }
    const savedID = await page.evaluate(async (base) => (await (await fetch(`${base}/v1/history`)).json()).analyses[0].id, `http://127.0.0.1:${port}`);
    const report = await (await fetch(`http://127.0.0.1:${port}/v1/analysis/${savedID}`)).json();
    assert.ok(report.rag.citations[0].quote_sha256);

    await page.locator('#clear').click();
    await page.locator('#language').selectOption('hi');
    await page.locator('#text').fill('उत्तरी जिलों में मतदान 61 प्रतिशत रहा।');
    await page.locator('#check').click();
    await page.locator('#results').waitFor({ state: 'visible' });
    assert.match(await page.locator('#citations').textContent(), /61 प्रतिशत/);
    assert.equal(await page.locator('#evidenceLabel').textContent(), 'स्रोत के अंश');
    await page.screenshot({ path: resolve(screenshots, 'extension-hi.png'), fullPage: true, animations: 'disabled' });

    await page.locator('#language').selectOption('ur');
    assert.equal(await page.locator('html').getAttribute('dir'), 'rtl');
    await page.screenshot({ path: resolve(screenshots, 'extension-ur.png'), fullPage: true, animations: 'disabled' });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);

    await page.locator('#clear').click();
    await page.locator('#language').selectOption('en');
    await page.locator('#text').fill('Volcanic lava observatory readings');
    await page.locator('#check').click();
    await page.locator('#results').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#citations .citation').count(), 0);
    assert.match(await page.locator('#citations').textContent(), /No relevant evidence/);
    if (!preview) assert.equal(await page.evaluate(async () => Object.keys(await chrome.storage.local.get(null)).some((key) => ['text', 'question', 'history'].includes(key))), false);
    await page.reload();
    assert.equal(await page.locator('#text').inputValue(), '');
    await page.locator('#history .history-item').first().click();
    await page.locator('#results').waitFor({ state: 'visible' });
    await page.locator('#deleteResult').click();
    await page.locator('#results').waitFor({ state: 'hidden' });
    assert.deepEqual(errors, []);
  } finally {
    if (context) await context.close();
    api.kill();
  }
});
