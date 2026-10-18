import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'node:net';
import EmbeddedPostgres from 'embedded-postgres';

const root = fileURLToPath(new URL('../../..', import.meta.url));
test('real Postgres migrations, Unicode evidence and durable owner-scoped state', { timeout: 120000 }, async () => {
  const directory = await mkdtemp(resolve(tmpdir(), 'record-pg-'));
  const port = await new Promise((done) => { const server = createServer(); server.listen(0, '127.0.0.1', () => { const value = server.address().port; server.close(() => done(value)); }); });
  const pg = new EmbeddedPostgres({ databaseDir: resolve(directory, 'database'), user: 'postgres', password: 'test-only', port, persistent: true, initdbFlags: ['--encoding=UTF8', '--locale=C'], onLog: () => {}, onError: () => {} });
  try {
    await pg.initialise(); await pg.start(); await pg.createDatabase('record_test');
    const local = resolve(root, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
    const python = process.env.RECORD_TEST_PYTHON || (existsSync(local) ? local : 'python');
    const code = await new Promise((done, reject) => {
      const child = spawn(python, ['-m', 'pytest', '-q', 'tests/test_deployment.py'], { cwd: root, windowsHide: true, stdio: 'inherit', env: { ...process.env, TEST_POSTGRES_URL: `postgresql://postgres:test-only@127.0.0.1:${port}/record_test` } });
      child.on('error', reject); child.on('exit', done);
    });
    assert.equal(code, 0);
  } finally { await pg.stop(); }
});
