interface QuitEvent {
  preventDefault(): void;
}

// Repeat before-quit events while async cleanup is in flight must also be prevented so Electron does not exit
// mid-flush.
function createBeforeQuitHandler(cleanup: () => Promise<void>, quit: () => void): (event: QuitEvent) => void {
  let state: 'idle' | 'cleaning' | 'done' = 'idle';

  return event => {
    if (state === 'done') return;
    event.preventDefault();
    if (state === 'cleaning') return;
    state = 'cleaning';
    void (async () => {
      try {
        await cleanup();
      } catch {
        // Always finish quitting even if cleanup throws so the app cannot get trapped open.
      } finally {
        state = 'done';
        quit();
      }
    })();
  };
}

export {createBeforeQuitHandler};
export type {QuitEvent};
