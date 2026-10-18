import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { apiAddress, safeSourceURL, plainVerdict } from '../shared.js';

test('API settings cannot redirect article text to a remote site', () => {
  assert.equal(apiAddress('http://127.0.0.1:8000/'), 'http://127.0.0.1:8000');
  assert.equal(apiAddress('https://record-demo.herokuapp.com'), 'https://record-demo.herokuapp.com');
  for (const value of ['http://example.org', 'http://localhost.evil.com', 'http://user:pass@localhost:8000', 'file:///etc/passwd', 'http://localhost:8000/?secret=x']) assert.throws(() => apiAddress(value));
});
test('source links reject script schemes and embedded credentials', () => {
  assert.equal(safeSourceURL('javascript:alert(1)'), null);
  assert.equal(safeSourceURL('https://user:pass@example.org'), null);
  assert.equal(safeSourceURL('https://example.org/report'), 'https://example.org/report');
});
test('degraded results do not inherit a supported verdict', () => {
  assert.match(plainVerdict({ degraded: true, verdict: { status: 'supported' } }), /withheld/);
});
test('extension has only gesture-based page access and loopback host permissions', async () => {
  const manifest = JSON.parse(await readFile(new URL('../manifest.json', import.meta.url)));
  assert.equal(manifest.manifest_version, 3);
  assert.deepEqual(manifest.permissions, ['activeTab', 'scripting', 'storage']);
  assert.ok(manifest.host_permissions.every((host) => /localhost|127\.0\.0\.1/.test(host)));
  assert.equal(manifest.content_scripts, undefined);
  const publicKey = Buffer.from(manifest.key, 'base64');
  const id = [...createHash('sha256').update(publicKey).digest().subarray(0, 16)].map((value) => String.fromCharCode(97 + (value >> 4), 97 + (value & 15))).join('');
  const api = await readFile(new URL('../../../services/api/main.py', import.meta.url), 'utf8');
  assert.ok(api.includes(`chrome-extension://${id}`), 'API origin must match the packaged public key');
});
