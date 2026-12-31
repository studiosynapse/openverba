import React from 'react';
import { Info } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';

// Round 27 (public repo): OpenVerba ships with no analytics.
// The upstream consent switch (PostHog opt-in) has been removed from the UI
// and the PostHog client is left unconfigured in the Rust backend, so no
// usage data is ever sent anywhere. This component is kept (same name/import
// sites) as a static privacy notice, in About and in Preferences.
const PRIVACY_POLICY_URL = 'https://github.com/studiosynapse/openverba/blob/main/PRIVACY_POLICY.md';

export default function AnalyticsConsentSwitch() {
  const handlePrivacyPolicyClick = async () => {
    try {
      await invoke('open_external_url', { url: PRIVACY_POLICY_URL });
    } catch (error) {
      console.error('Failed to open privacy policy link:', error);
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h3 className="text-base font-semibold text-gray-800 mb-2">Usage Analytics</h3>
        <p className="text-sm text-gray-600 mb-4">
          OpenVerba does not collect usage analytics. There is no telemetry and no analytics provider configured: your meetings, transcripts, and recordings remain completely private and local.
        </p>
      </div>

      <div className="flex items-start gap-2 p-2 bg-blue-50 rounded border border-blue-200">
        <Info className="w-4 h-4 text-blue-600 mt-0.5 flex-shrink-0" />
        <div className="text-xs text-blue-700">
          <p className="mb-1">
            Your meetings, transcripts, and recordings remain completely private and local.
          </p>
          <button
            onClick={handlePrivacyPolicyClick}
            className="text-blue-600 hover:text-blue-800 underline hover:no-underline"
          >
            View Privacy Policy
          </button>
        </div>
      </div>
    </div>
  );
}
