import { externalSignal } from '../config/peer-settings';
import { getCurrentNetwork, type Network } from '../config/network-config';

const BlockbookBaseUrlMap: Record<Network, string> = {
    testnet: 'https://blockbook.testnet2.pearlnetwork.net',
    mainnet: 'https://blockbook.pearlnetwork.net',
};

function getBaseUrl(): string {
    return BlockbookBaseUrlMap[getCurrentNetwork()];
}

export const BlockbookClient = {
    async estimateFee(numBlocks: number) {
        const signal = externalSignal();
        if (!signal) throw new Error('External fee estimates disabled by peer settings');
        const response = await fetch(`${getBaseUrl()}/api/v1/estimatefee/${numBlocks}`, {signal});
        const data = await response.json();
        return data.result;
    },
};
