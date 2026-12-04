import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { test } from 'node:test';

import { loadSource } from './load-source.mjs';

const testDir = path.dirname(fileURLToPath(import.meta.url));
const appDir = path.resolve(testDir, '..');

const { isAllowedNavigationUrl } = loadSource()('src/main/utils/external-url.ts');

test('isAllowedNavigationUrl confines production navigations to the renderer index.html file', () => {
  const htmlPath = path.resolve(appDir, 'out', 'renderer', 'index.html');
  const baseFileUrl = pathToFileURL(htmlPath).toString();
  const options = { isDev: false, prodRendererHtmlPath: htmlPath };

  assert.equal(isAllowedNavigationUrl(baseFileUrl, options), true);
  assert.equal(isAllowedNavigationUrl(`${baseFileUrl}#/wallet`, options), true);
  assert.equal(isAllowedNavigationUrl(`${baseFileUrl}?tab=send#/send`, options), true);

  const blocked = [
    pathToFileURL(path.resolve(appDir, 'package.json')).toString(),
    'file:///etc/passwd',
    'https://example.com',
    'http://127.0.0.1:5173/',
    'javascript:alert(1)',
    'data:text/html,<h1>hi</h1>',
    'about:blank',
    '',
  ];
  for (const url of blocked) {
    assert.equal(isAllowedNavigationUrl(url, options), false, `expected blocked in prod: ${url}`);
  }
});

test('isAllowedNavigationUrl confines dev navigations to ELECTRON_RENDERER_URL origin', () => {
  const htmlPath = path.resolve(appDir, 'out', 'renderer', 'index.html');
  const options = {
    isDev: true,
    devRendererUrl: 'http://localhost:5173',
    prodRendererHtmlPath: htmlPath,
  };

  assert.equal(isAllowedNavigationUrl('http://localhost:5173/', options), true);
  assert.equal(isAllowedNavigationUrl('http://localhost:5173/#/unlock', options), true);

  const blocked = [
    'http://localhost:5174/',
    'https://localhost:5173/',
    'https://evil.example/',
    'file:///etc/passwd',
    'javascript:alert(1)',
  ];
  for (const url of blocked) {
    assert.equal(isAllowedNavigationUrl(url, options), false, `expected blocked in dev: ${url}`);
  }
});

test('createMainWindow enforces sandbox, CJS preload, devTools=is.dev, windowOpenHandler, and navigation guards', async () => {
  for (const isDev of [false, true]) {
    let capturedOpts;
    let windowOpenHandler;
    const webContentsListeners = new Map();
    const openedExternal = [];

    class FakeBrowserWindow {
      constructor(opts) {
        capturedOpts = opts;
        this.webContents = {
          setWindowOpenHandler: handler => {
            windowOpenHandler = handler;
          },
          on: (event, listener) => {
            webContentsListeners.set(event, listener);
          },
        };
      }
      on() {}
      show() {}
      loadFile() {}
      loadURL() {}
    }

    const { createMainWindow } = loadSource({
      electron: {
        BrowserWindow: FakeBrowserWindow,
        shell: {
          openExternal: async url => {
            openedExternal.push(url);
            if (url.includes('fail-open')) {
              throw new Error('simulated open failure');
            }
          },
        },
      },
      '@electron-toolkit/utils': { is: { dev: isDev } },
    })('src/main/services/window-service/create-window.ts');

    const prevRendererUrl = process.env['ELECTRON_RENDERER_URL'];
    if (isDev) {
      process.env['ELECTRON_RENDERER_URL'] = 'http://localhost:5173';
    } else {
      delete process.env['ELECTRON_RENDERER_URL'];
    }

    try {
      createMainWindow();

      assert.equal(capturedOpts.webPreferences.sandbox, true);
      assert.equal(capturedOpts.webPreferences.nodeIntegration, false);
      assert.equal(capturedOpts.webPreferences.contextIsolation, true);
      assert.equal(capturedOpts.webPreferences.devTools, isDev);
      assert.equal(
        capturedOpts.webPreferences.preload.endsWith(path.join('preload', 'index.cjs')),
        true,
        `expected CJS preload, got ${capturedOpts.webPreferences.preload}`
      );

      for (const badUrl of [
        'file:///etc/passwd',
        'javascript:alert(1)',
        'smb://evil/share',
        'ms-msdt:/id',
        'http://example.com',
      ]) {
        assert.deepEqual(windowOpenHandler({ url: badUrl }), { action: 'deny' });
      }
      assert.deepEqual(openedExternal, []);

      assert.deepEqual(windowOpenHandler({ url: 'https://pearl.network/docs' }), { action: 'deny' });
      assert.deepEqual(windowOpenHandler({ url: 'https://fail-open.example/' }), { action: 'deny' });
      await new Promise(resolve => setImmediate(resolve));
      assert.deepEqual(openedExternal, ['https://pearl.network/docs', 'https://fail-open.example/']);

      for (const eventName of ['will-navigate', 'will-redirect']) {
        const handler = webContentsListeners.get(eventName);
        assert.equal(typeof handler, 'function', `expected ${eventName} handler`);

        let prevented = false;
        handler({ preventDefault: () => (prevented = true) }, 'https://evil.example/');
        assert.equal(prevented, true, `${eventName} should block external URL`);

        prevented = false;
        handler({ preventDefault: () => (prevented = true) }, 'file:///etc/passwd');
        assert.equal(prevented, true, `${eventName} should block arbitrary file:// URL`);

        const allowedTarget = isDev
          ? 'http://localhost:5173/#/wallet'
          : `${pathToFileURL(path.resolve(appDir, 'src/main/services/renderer/index.html')).toString()}#/wallet`;
        prevented = false;
        handler({ preventDefault: () => (prevented = true) }, allowedTarget);
        assert.equal(prevented, false, `${eventName} should allow same-origin renderer navigation`);
      }
    } finally {
      if (prevRendererUrl === undefined) {
        delete process.env['ELECTRON_RENDERER_URL'];
      } else {
        process.env['ELECTRON_RENDERER_URL'] = prevRendererUrl;
      }
    }
  }
});

test('renderer index.html enforces strict CSP without unsafe-eval, inline scripts, or external font requests', () => {
  const htmlFiles = [
    path.join(appDir, 'src', 'renderer', 'index.html'),
    path.join(appDir, 'out', 'renderer', 'index.html'),
  ];
  for (const file of htmlFiles) {
    if (!fs.existsSync(file)) continue;
    const html = fs.readFileSync(file, 'utf8');
    assert.equal(html.includes('fonts.googleapis.com'), false, `${file} must not reference fonts.googleapis.com`);
    assert.equal(html.includes('fonts.gstatic.com'), false, `${file} must not reference fonts.gstatic.com`);
    assert.equal(html.includes("'unsafe-eval'"), false, `${file} must not allow unsafe-eval`);

    const cspMatch = html.match(/http-equiv="Content-Security-Policy"\s+content="([^"]+)"/i);
    assert.ok(cspMatch, `${file} must declare a Content-Security-Policy meta tag`);
    const csp = cspMatch[1];
    assert.match(csp, /script-src\s+'self'\s*;/, `${file} script-src must be strictly 'self'`);
    assert.match(csp, /object-src\s+'none'\s*;/, `${file} must set object-src 'none'`);
    assert.match(csp, /connect-src\s+'self'\s*;/, `${file} must set connect-src 'self'`);
  }
});
