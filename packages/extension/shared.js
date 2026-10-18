export function apiAddress(value) {
  let url;
  try { url = new URL(value); } catch { throw new Error('Enter a local HTTP API address.'); }
  const local = ['127.0.0.1', 'localhost'].includes(url.hostname);
  if (!['http:', 'https:'].includes(url.protocol) || (url.protocol === 'http:' && !local) || url.username || url.password || url.search || url.hash || !['', '/'].includes(url.pathname)) {
    throw new Error('Use an HTTPS backend address, or HTTP on localhost.');
  }
  return url.origin;
}

export function safeSourceURL(value) {
  try {
    const url = new URL(value);
    return ['https:', 'http:'].includes(url.protocol) && !url.username && !url.password ? url.href : null;
  } catch { return null; }
}

export function plainVerdict(result) {
  if (result.degraded) return 'A truth verdict is withheld: one or more verification checks are unavailable. Retrieved passages are still shown above.';
  if (!result.claims.length) return 'No factual claim was selected for a verdict. The retrieved excerpts provide context only.';
  if (!result.verdict || result.verdict.abstained) return 'The available evidence does not justify a truth verdict. A source quotation is not independent confirmation.';
  const label = { supported: 'Evidence supports the selected claim.', refuted: 'Evidence contradicts the selected claim.', mixed: 'Evidence is mixed.', not_yet_resolvable: 'The selected claim is not yet resolvable.' }[result.verdict.status] || 'No conclusion.';
  return `${label} This concerns one selected claim; the remainder was not assessed.`;
}
