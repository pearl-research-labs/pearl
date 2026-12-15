import * as fs from 'fs';
import { BlockList, isIP } from 'net';
import * as path from 'path';
import { getCurrentNetwork, getCurrentNetworkConfig, type Network } from './network-config';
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

// Match NormalizePeer in the SPV service. BlockList also handles expanded
// IPv6 and IPv4-mapped IPv6 representations of these addresses.
const invalidIPs = new BlockList();
invalidIPs.addAddress('0.0.0.0');
invalidIPs.addAddress('::', 'ipv6');
invalidIPs.addSubnet('224.0.0.0', 4);
invalidIPs.addSubnet('ff00::', 8, 'ipv6');

function validPeer(address: string, port: number): boolean {
  if (typeof address !== 'string' || !Number.isInteger(port) || port < 1 || port > 65535) return false;
  const family = isIP(address);
  if (family) return !address.includes('%') && !invalidIPs.check(address, family === 6 ? 'ipv6' : 'ipv4');
  const name = address.replace(/\.$/, '');
  return name.length <= 253 && !/^[0-9.]+$/.test(name) && !/\.onion$/i.test(name) &&
    name.split('.').every(label => /^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$/i.test(label));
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
    defaultPeerPort: getCurrentNetworkConfig().p2pPort,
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

// Check the endpoint and read the current settings before stopping a wallet.
// The manager commits the change only after the old daemon has stopped.
export function preparePeerChange(peer: { address: string; port: number } | null) {
  if (peer && !validPeer(peer.address, peer.port)) {
    throw new Error('Enter a valid IP address or hostname and P2P port.');
  }
  const all = profiles();
  all[getCurrentNetwork()] = peer
    ? { mode: 'exclusive', customPeerAddress: peer.address, customPeerPort: peer.port }
    : { mode: 'automatic' };
  return () => saveSettings(file, all);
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
