import {useCallback, useEffect, useRef, useState} from 'react';
import type {Transaction} from '../../../types/transaction';

// The service sorts the full history before slicing it. Reload the visible
// rows together so a newly confirmed or removed transaction cannot shift
// the next page or hide another payment to the same address.
export function usePagination({pageSize = 20, recentIds}: {pageSize?: number; recentIds?: string} = {}) {
  const [activities, setActivities] = useState<Transaction[]>([]);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [hasMore, setHasMore] = useState(false);
  const limit = useRef(pageSize);
  const current = useRef(0);

  const reload = useCallback(async () => {
    const request = ++current.current;
    setLoading(true);
    try {
      const rows = await window.appBridge.wallet.listTransactions(limit.current + 1, 0);
      if (request !== current.current) return;
      setActivities(rows.slice(0, limit.current));
      setHasMore(rows.length > limit.current);
      setFailed(false);
    } catch {
      if (request === current.current) setFailed(true);
    } finally {
      if (request === current.current) setLoading(false);
    }
  }, []);

  function loadMore() {
    if (loading || !hasMore) return;
    limit.current += pageSize;
    return reload();
  }

  useEffect(() => {
    void reload();
  }, [reload, recentIds]);

  return {activities, loading, failed, hasMore, loadMore, reload};
}
