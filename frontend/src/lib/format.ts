export function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '–'
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞'
  const a = Math.abs(v)
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(2).replace('e+', 'e')
  if (Number.isInteger(v) && a < 1e6) return v.toLocaleString('en-US')
  const d = a >= 1000 ? 1 : a >= 100 ? 2 : digits
  return v.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: 0 })
}

/** Fixed number of significant digits (for tables where values of very different size sit side by side). */
export function fmtSig(v: number | null | undefined, sig = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '–'
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞'
  const a = Math.abs(v)
  if (a === 0) return '0'
  if (a >= 1e7 || a < 1e-4) return v.toExponential(sig - 1).replace('e+', 'e')
  if (Number.isInteger(v)) return v.toLocaleString('en-US')
  const decimals = Math.max(0, sig - 1 - Math.floor(Math.log10(a)))
  return v.toLocaleString('en-US', { maximumFractionDigits: decimals, minimumFractionDigits: 0 })
}

export const fmtInt = (v: number | null | undefined) => (v === null || v === undefined ? '–' : Math.round(v).toLocaleString('en-US'))
export const pct = (v: number | null | undefined, digits = 1) => (v === null || v === undefined || Number.isNaN(v) ? '–' : `${(v * 100).toFixed(digits)}%`)

export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || Number.isNaN(p)) return '–'
  if (p < 0.0001) return '< 0.0001'
  return p.toFixed(4)
}

export function fmtBytes(mb: number): string {
  if (mb < 1) return `${Math.round(mb * 1000)} KB`
  if (mb < 1000) return `${mb.toFixed(1)} MB`
  return `${(mb / 1000).toFixed(2)} GB`
}

export function timeAgo(ts: number): string {
  const s = Date.now() / 1000 - ts
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  const d = Math.floor(s / 86400)
  return d === 1 ? 'yesterday' : `${d} days ago`
}

export function toCSV(header: string[], rows: (string | number | null | undefined)[][]): string {
  const esc = (v: any) => {
    if (v === null || v === undefined) return ''
    const s = String(v)
    return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  return [header.map(esc).join(','), ...rows.map((r) => r.map(esc).join(','))].join('\n')
}
