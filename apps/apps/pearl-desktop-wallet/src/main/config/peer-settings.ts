import * as fs from 'fs';
import { isIP } from 'net';
import * as path from 'path';
import { getCurrentNetwork, type Network } from './network-config';
import { NETWORK_SETTINGS_FILE, saveSettings } from './network-settings';

type Profile = {
  mode?: 'automatic' | 'exclusive';
  customPeerAddress?: string;
  customPeerPort?: number;
};

const file = path.join(path.dirname(NETWORK_SETTINGS_FILE), 'peer-settings.json');

function profiles(): Record<Network, Profile> {
  let raw: string;
  try {
    raw = fs.readFileSync(file, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { mainnet: {}, testnet: {} };
    throw error;
  }
  const all = JSON.parse(raw);
  for (const profile of [all?.mainnet, all?.testnet]) {
    if (!profile || typeof profile !== 'object' || Array.isArray(profile)) {
      throw new Error('Invalid profile in ' + file);
    }
  }
  return all;
}

function validPeer(address: string, port: number): boolean {
  if (typeof address !== 'string' || !Number.isInteger(port) || port < 1 || port > 65535) return false;
  if (isIP(address)) return address !== '0.0.0.0' && address !== '::' && !address.includes('%');
  return address.length <= 253 && !/^[0-9.]+$/.test(address) && !/\.onion\.?$/i.test(address) &&
    address.replace(/\.$/, '').split('.').every(label => /^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$/i.test(label));
}

export function getPeerSettings() {
  const network = getCurrentNetwork();
  const profile = profiles()[network];
  const address = profile.customPeerAddress ?? '';
  const port = profile.customPeerPort;
  const automatic = Object.keys(profile).length === 0 ||
    (profile.mode === 'automatic' && Object.keys(profile).length === 1);
  const exclusive = profile.mode === 'exclusive' && validPeer(address, port ?? 0);
  return {
    network,
    customPeerAddress: typeof address === 'string' ? address : '',
    customPeerPort: typeof port === 'number' ? port : undefined,
    isCustom: !automatic,
    needsReview: !automatic && !exclusive,
  };
}

export function getCustomPeer() {
  const settings = getPeerSettings();
  if (settings.needsReview) throw new Error('Choose Automatic or Only my node in Peer Settings first.');
  if (!settings.isCustom) return null;
  return { address: settings.customPeerAddress, port: settings.customPeerPort! };
}

function save(profile: Profile) {
  const all = profiles();
  all[getCurrentNetwork()] = profile;
  saveSettings(file, all);
}

export function setCustomPeer(address: string, port: number) {
  if (!validPeer(address, port)) throw new Error('Enter a valid IP address or hostname and P2P port.');
  save({ mode: 'exclusive', customPeerAddress: address, customPeerPort: port });
}

export function resetToDefaultPeer() {
  save({ mode: 'automatic' });
}

// Start closed. Revoke the previous signal before changing a network or
// stopping its daemon, including requests started by manual IPC actions.
let external: AbortController | undefined;

export function suspendExternalRequests() {
  external?.abort();
  external = undefined;
}

export function applyPeerPolicy() {
  suspendExternalRequests();
  if (!getPeerSettings().isCustom) external = new AbortController();
}

export function externalSignal() {
  return external?.signal;
}
