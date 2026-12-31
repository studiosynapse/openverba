"use client";

import { MODEL_GUIDE_LINKS, MODEL_GUIDE_NOTE, MODEL_GUIDE_ROWS } from '@/lib/modelGuideData';

/**
 * Round 22-23 in-app guide: which ASR model to pick, with our measured Italian
 * WER (FLEURS IT, 100 phrases), supported languages and official comparison
 * links (English / other languages benchmarks). Collapsible, static text only.
 */
export function ModelGuide() {
  return (
    <details className="rounded-md border border-border bg-muted/30 px-3 py-2 text-xs text-muted-foreground">
      <summary className="cursor-pointer select-none font-medium text-foreground">
        Which model should I use? — measured Italian WER, languages and official links
      </summary>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-border/60">
              <th className="py-1 pr-3 font-medium">Model</th>
              <th className="py-1 pr-3 font-medium">Languages</th>
              <th className="py-1 pr-3 font-medium">Where</th>
              <th className="py-1 pr-3 font-medium text-right">WER IT</th>
              <th className="py-1 pr-3 font-medium text-right">RTF</th>
              <th className="py-1 font-medium">When</th>
            </tr>
          </thead>
          <tbody>
            {MODEL_GUIDE_ROWS.map((row) => (
              <tr key={row.model} className="border-b border-border/40 last:border-0">
                <td className="py-1 pr-3 font-medium text-foreground whitespace-nowrap">{row.model}</td>
                <td className="py-1 pr-3">{row.languages}</td>
                <td className="py-1 pr-3 whitespace-nowrap">{row.modes}</td>
                <td className="py-1 pr-3 text-right whitespace-nowrap">{row.wer}</td>
                <td className="py-1 pr-3 text-right whitespace-nowrap">{row.rtf}</td>
                <td className="py-1">{row.advice}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2">{MODEL_GUIDE_NOTE}</p>
      <p className="mt-2">
        <span className="font-medium text-foreground">Official comparisons (vendor-reported scores, EN and multilingual):</span>{' '}
        {MODEL_GUIDE_LINKS.map((link, i) => (
          <span key={link.url}>
            {i > 0 && ' · '}
            <a
              href={link.url}
              target="_blank"
              rel="noopener noreferrer"
              className="underline hover:text-foreground"
            >
              {link.label}
            </a>
          </span>
        ))}
      </p>
    </details>
  );
}
