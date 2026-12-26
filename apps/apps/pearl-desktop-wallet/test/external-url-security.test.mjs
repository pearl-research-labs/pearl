import assert from 'node:assert/strict';
import { test } from 'node:test';

import { loadSource } from './load-source.mjs';

const {
  isAllowedExternalUrl,
  isAllowedGithubReleaseUrl,
  resolveGithubReleaseUrl,
} = loadSource()('src/main/utils/external-url.ts');

test('isAllowedExternalUrl only permits https URLs without embedded credentials', () => {
  assert.equal(isAllowedExternalUrl('https://github.com/pearl-research-labs/pearl/releases'), true);
  assert.equal(isAllowedExternalUrl('https://pearl.network/docs?page=1#top'), true);

  const blocked = [
    '',
    'not-a-url',
    'http://example.com',
    'file:///etc/passwd',
    'file:///Applications/Calculator.app',
    'javascript:alert(1)',
    'smb://attacker.example/share/payload.exe',
    'ms-msdt:/id PCWDiagnostic /skip force',
    'data:text/html,<script>alert(1)</script>',
    'ftp://example.com/file',
    'mailto:user@example.com',
    'https://user:pass@example.com/',
    'https://user@example.com/',
  ];
  for (const url of blocked) {
    assert.equal(isAllowedExternalUrl(url), false, `expected blocked: ${url}`);
  }
});

test('isAllowedGithubReleaseUrl and resolveGithubReleaseUrl pin github.com and owner/repo releases path', () => {
  const owner = 'pearl-research-labs';
  const repo = 'pearl';
  const fallback = `https://github.com/${owner}/${repo}/releases`;

  const valid = [
    'https://github.com/pearl-research-labs/pearl/releases/tag/pearl-wallet-v3.0.1',
    'https://github.com/pearl-research-labs/pearl/releases/latest',
    'https://GITHUB.COM/pearl-research-labs/pearl/releases/tag/v1.0.0',
  ];
  for (const url of valid) {
    assert.equal(isAllowedGithubReleaseUrl(url, owner, repo), true, `expected valid: ${url}`);
    assert.equal(resolveGithubReleaseUrl(url, owner, repo), new URL(url).toString());
  }

  const invalid = [
    null,
    undefined,
    '',
    'file:///etc/passwd',
    'javascript:alert(1)',
    'smb://evil.com/share',
    'ms-msdt:/id',
    'http://github.com/pearl-research-labs/pearl/releases/tag/v1',
    'https://github.com.evil.com/pearl-research-labs/pearl/releases/tag/v1',
    'https://evilgithub.com/pearl-research-labs/pearl/releases/tag/v1',
    'https://github.com:8443/pearl-research-labs/pearl/releases/tag/v1',
    'https://user@github.com/pearl-research-labs/pearl/releases/tag/v1',
    'https://github.com/other-org/pearl/releases/tag/v1',
    'https://github.com/pearl-research-labs/other-repo/releases/tag/v1',
    'https://github.com/pearl-research-labs/pearl/releases/../../other/repo/releases/tag/v1',
    'https://github.com/pearl-research-labs/pearl/issues/1',
    'https://github.com\\@evil.com/pearl-research-labs/pearl/releases/tag/v1',
  ];
  for (const url of invalid) {
    if (typeof url === 'string') {
      assert.equal(isAllowedGithubReleaseUrl(url, owner, repo), false, `expected invalid: ${url}`);
    }
    assert.equal(resolveGithubReleaseUrl(url, owner, repo), fallback, `expected fallback for: ${url}`);
  }
});

test('UpdateService rejects malicious release html_url and falls back to default releases URL', async () => {
  const openedUrls = [];
  let openExternalImpl = async url => {
    openedUrls.push(url);
  };
  let nextReleaseUrl = 'file:///Applications/Calculator.app';

  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => ({
    ok: true,
    json: async () => [
      {
        tag_name: 'pearl-wallet-v4.0.0',
        name: 'v4.0.0',
        html_url: nextReleaseUrl,
        draft: false,
        prerelease: false,
        published_at: '2026-12-01T00:00:00Z',
      },
    ],
  });

  try {
    const { UpdateService } = loadSource({
      '../../config/peer-settings': {externalSignal: () => new AbortController().signal},
      electron: {
        app: { getVersion: () => '3.0.0' },
        shell: { openExternal: url => openExternalImpl(url) },
      },
      'electron-log': { warn: () => {}, info: () => {} },
    })('src/main/services/update-service/update-service.ts');

    const svc = new UpdateService({
      owner: 'pearl-research-labs',
      repo: 'pearl',
      tagPrefix: 'pearl-wallet-v',
    });

    const badStatus = await svc.checkForUpdates({ force: true });
    assert.equal(badStatus.releaseUrl, null);
    await svc.openReleasePage();
    assert.deepEqual(openedUrls, ['https://github.com/pearl-research-labs/pearl/releases']);

    nextReleaseUrl = 'https://github.com/pearl-research-labs/pearl/releases/tag/pearl-wallet-v4.0.0';
    const goodStatus = await svc.checkForUpdates({ force: true });
    assert.equal(goodStatus.releaseUrl, nextReleaseUrl);
    await svc.openReleasePage();
    assert.deepEqual(openedUrls, [
      'https://github.com/pearl-research-labs/pearl/releases',
      nextReleaseUrl,
    ]);

    // Rejected shell.openExternal must be caught rather than rejecting openReleasePage.
    openExternalImpl = async () => {
      throw new Error('open failed');
    };
    await assert.doesNotReject(() => svc.openReleasePage());
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('unused open-external IPC channel and preload API are removed', () => {
  const registeredChannels = [];
  let exposedBridge;
  const load = loadSource({
    electron: {
      app: { getVersion: () => '3.0.0' },
      dialog: {},
      ipcMain: { handle: channel => registeredChannels.push(channel) },
      ipcRenderer: { invoke: () => {}, on: () => {}, removeListener: () => {} },
      contextBridge: {
        exposeInMainWorld: (_name, bridge) => {
          exposedBridge = bridge;
        },
      },
    },
  });

  const { WindowService } = load('src/main/services/window-service/window-service.ts');
  const { registerWindowIpc } = load('src/main/ipc/register-window-ipc.ts');
  load('src/preload/index.ts');

  const ws = new WindowService({});
  registerWindowIpc(ws);

  assert.equal('openExternal' in ws, false);
  assert.equal(registeredChannels.includes('open-external'), false);
  assert.equal('openExternal' in exposedBridge.window, false);
});
