// Round 26: tiny client-side store for immediate navigation feedback.
// Next.js 14 App Router has no router events, so user-triggered route changes
// (useAppNavigate push/replace) mark the target as pending here, and the
// NavigationProgress component clears it once the route (pathname + search)
// actually changes. No React state lives here: plain module store for
// useSyncExternalStore.

type Listener = () => void;

let pending: string | null = null;
const listeners = new Set<Listener>();

function emit(): void {
  listeners.forEach((listener) => listener());
}

function currentLocation(): string {
  if (typeof window === 'undefined') return '';
  return `${window.location.pathname}${window.location.search}`;
}

function normalizeTarget(href: string): string {
  if (typeof window === 'undefined') return href;
  try {
    const url = new URL(href, window.location.href);
    return `${url.pathname}${url.search}`;
  } catch {
    return href;
  }
}

/** Mark a navigation as started (shows the loading indicator immediately). */
export function startNavigation(href: string): void {
  if (typeof window === 'undefined') return;
  // Clicking the current route: Next does nothing, so do not show a spinner.
  if (normalizeTarget(href) === currentLocation()) return;
  pending = href;
  emit();
}

/** Navigation settled (or timed out): hide the indicator. */
export function clearNavigation(): void {
  if (pending === null) return;
  pending = null;
  emit();
}

export function getPendingNavigation(): string | null {
  return pending;
}

export function subscribeNavigation(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
