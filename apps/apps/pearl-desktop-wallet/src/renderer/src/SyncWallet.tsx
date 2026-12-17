import {useEffect} from 'react';
import {useLocation} from 'react-router-dom';
import {useWalletStore} from './store/walletStore';

const UNLOCKED_ROUTES = ['/wallet', '/send', '/receive', '/activity', '/change-password'];

export function SyncWallet() {
  const syncWalletData = useWalletStore(s => s.syncWalletData);
  const active = UNLOCKED_ROUTES.includes(useLocation().pathname);
  useEffect(() => {
    if (!active) return;
    // Keep polling after reaching the tip so losing the final peer clears readiness.
    void syncWalletData();
    const timer = setInterval(syncWalletData, 5000);
    return () => clearInterval(timer);
  }, [active, syncWalletData]);
  return null;
}
