// Electron main script that single-instance.test.mjs runs before it launches the app. Under the same
// environment and command line as the app, it records where the app would write (home directory, userData,
// electron-log file) to the JSON file named by PROBE_OUT, without creating any of those paths.

const fs = require('node:fs');
const os = require('node:os');
const { app } = require('electron');

// The app's name comes from its package.json; electron-log derives its log directory from it.
app.setName(process.env.PROBE_APP_NAME);
const log = require(process.env.PROBE_ELECTRON_LOG);

// getFile() creates the log file and its directory. Let electron-log resolve the path, then abort.
const fileTransport = log.transports.file;
const resolveLogPath = fileTransport.resolvePathFn;
let logFile;
fileTransport.resolvePathFn = (vars, message) => {
  logFile = resolveLogPath(vars, message);
  throw new Error('log path resolved');
};
try {
  fileTransport.getFile();
} catch {
  // expected
}

fs.writeFileSync(
  process.env.PROBE_OUT,
  JSON.stringify({
    homedir: os.homedir(),
    userData: app.getPath('userData'),
    sessionData: app.getPath('sessionData'),
    logFile,
  }),
);
app.exit(0);
