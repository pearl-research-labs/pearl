import { BrowserWindow, shell } from 'electron';
import { join } from 'path';
import { is } from '@electron-toolkit/utils';
import { isAllowedExternalUrl, isAllowedNavigationUrl } from '../../utils/external-url';

function createMainWindow(): BrowserWindow {
  const htmlPath = join(__dirname, '../renderer/index.html');
  const devRendererUrl = process.env['ELECTRON_RENDERER_URL'];

  const mainWindow = new BrowserWindow({
    width: 1000,
    height: 900,
    minWidth: 800,
    minHeight: 600,
    maxWidth: 2000,
    maxHeight: 2000,
    resizable: true,
    show: false,
    autoHideMenuBar: true,
    webPreferences: {
      // Sandboxed preload scripts must be CommonJS; electron.vite.config.ts emits index.cjs.
      preload: join(__dirname, '../preload/index.cjs'),
      sandbox: true,
      nodeIntegration: false,
      contextIsolation: true,
      devTools: is.dev,
    },
    useContentSize: false,
  });

  mainWindow.on('ready-to-show', () => {
    mainWindow.show();
  });

  mainWindow.webContents.setWindowOpenHandler(details => {
    if (isAllowedExternalUrl(details.url)) {
      void shell.openExternal(details.url).catch(error => {
        console.error('[Main] Failed to open external URL:', error);
      });
    } else {
      console.warn('[Main] Blocked opening disallowed external URL');
    }
    return { action: 'deny' };
  });

  const guardNavigation = (event: { preventDefault: () => void }, url: string) => {
    if (
      !isAllowedNavigationUrl(url, {
        isDev: is.dev,
        devRendererUrl,
        prodRendererHtmlPath: htmlPath,
      })
    ) {
      console.warn('[Main] Blocked unexpected renderer navigation');
      event.preventDefault();
    }
  };

  mainWindow.webContents.on('will-navigate', guardNavigation);
  mainWindow.webContents.on('will-redirect', guardNavigation);

  mainWindow.webContents.on('did-fail-load', (_, errorCode, errorDescription, validatedURL) => {
    console.error('[Main] Renderer failed to load:', errorCode, errorDescription, validatedURL);
  });

  mainWindow.webContents.on('render-process-gone', () => {
    console.error('[Main] Renderer process crashed');
  });

  if (is.dev && devRendererUrl) {
    mainWindow.loadURL(devRendererUrl);
  } else {
    mainWindow.loadFile(htmlPath);
  }

  return mainWindow;
}

export { createMainWindow };
