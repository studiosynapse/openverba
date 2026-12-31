'use client';

import { useMemo } from 'react';
import { useRouter } from 'next/navigation';
import { startNavigation } from '@/lib/navigation-feedback';

/**
 * Router wrapper with immediate loading feedback (round 26).
 * Use it instead of useRouter() for user-triggered route changes:
 * push/replace mark the navigation as pending so NavigationProgress shows
 * a top bar right away, and `prefetch` can warm the route on hover.
 */
export function useAppNavigate() {
  const router = useRouter();

  return useMemo(
    () => ({
      push(href: string) {
        startNavigation(href);
        router.push(href);
      },
      replace(href: string) {
        startNavigation(href);
        router.replace(href);
      },
      prefetch(href: string) {
        router.prefetch(href);
      },
    }),
    [router]
  );
}
