'use client';

import { useEffect, useState, useSyncExternalStore } from 'react';
import { usePathname, useSearchParams } from 'next/navigation';
import { Loader2 } from 'lucide-react';
import {
  clearNavigation,
  getPendingNavigation,
  subscribeNavigation,
} from '@/lib/navigation-feedback';

// Round 26: navigation feedback. The top bar appears on the same frame as the
// click; the "Loading…" pill only if the wait is noticeable (avoids flicker on
// instant navigations). Cleared when pathname/search actually change, or after
// a safety timeout so it can never get stuck.
const SHOW_PILL_AFTER_MS = 180;
const SAFETY_TIMEOUT_MS = 10000;

export function NavigationProgress() {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const routeKey = `${pathname}?${searchParams?.toString() ?? ''}`;
  const pending = useSyncExternalStore(
    subscribeNavigation,
    getPendingNavigation,
    () => null
  );
  const [showPill, setShowPill] = useState(false);

  // Route settled (also covers browser back/forward): clear the indicator.
  useEffect(() => {
    clearNavigation();
  }, [routeKey]);

  // Never leave the indicator stuck if a navigation fails silently.
  useEffect(() => {
    if (!pending) return;
    const timeout = window.setTimeout(() => clearNavigation(), SAFETY_TIMEOUT_MS);
    return () => window.clearTimeout(timeout);
  }, [pending]);

  useEffect(() => {
    if (!pending) {
      setShowPill(false);
      return;
    }
    const timer = window.setTimeout(() => setShowPill(true), SHOW_PILL_AFTER_MS);
    return () => window.clearTimeout(timer);
  }, [pending]);

  if (!pending) return null;

  return (
    <div
      className="pointer-events-none fixed inset-x-0 top-0 z-[100]"
      role="status"
      aria-live="polite"
      aria-label="Loading page"
    >
      <div className="h-0.5 w-full overflow-hidden bg-blue-100">
        <div className="animate-nav-progress h-full w-1/3 rounded-full bg-blue-600" />
      </div>
      {showPill && (
        <div className="mx-auto mt-2 flex w-fit items-center gap-1.5 rounded-full border border-blue-200 bg-white px-3 py-1 text-xs font-medium text-blue-700 shadow-md">
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
          <span>Loading…</span>
        </div>
      )}
    </div>
  );
}

export default NavigationProgress;
