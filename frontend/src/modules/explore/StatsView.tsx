import { useMemo, useState } from 'react'
import { ArrowDown, ArrowUp, Download } from 'lucide-react'
import { useApp } from '../../lib/store'
import { fmt, fmtP, fmtSig, pct, toCSV } from '../../lib/format'
import { saveContent } from '../../lib/native'
import { Button, Card, Notice, Sparkline, Toggle } from '../../components/ui'
import { useGet } from '../common'
import { ROLE_META } from '../dataset/roles'
import type { ExploreState } from './ExplorePage'

const COLS: { key: string; label: string; f?: (v: any, r: any) => string; title?: string }[] = [
  { key: 'n', label: 'N', f: (v) => fmt(v) },
  { key: 'missing', label: 'Missing', f: (v, r) => (v ? `${v} (${pct(r.missing_frac, 1)})` : '0') },
  { key: 'mean', label: 'Mean', f: (v) => fmtSig(v) },
  { key: 'std', label: 'SD', f: (v) => fmtSig(v) },
  { key: 'min', label: 'Min', f: (v) => fmtSig(v) },
  { key: 'q1', label: 'Q1', f: (v) => fmtSig(v) },
  { key: 'median', label: 'Median', f: (v) => fmtSig(v) },
  { key: 'q3', label: 'Q3', f: (v) => fmtSig(v) },
  { key: 'max', label: 'Max', f: (v) => fmtSig(v) },
  { key: 'iqr', label: 'IQR', f: (v) => fmtSig(v) },
  { key: 'cv', label: 'CV', f: (v) => (v === null || v === undefined ? '–' : pct(v, 1)), title: 'Coefficient of variation (SD / |mean|)' },
  { key: 'skew', label: 'Skew', f: (v) => (v === null || v === undefined ? '–' : v.toFixed(2)) },
  { key: 'kurtosis', label: 'Kurt.', title: 'Excess kurtosis', f: (v) => (v === null || v === undefined ? '–' : v.toFixed(2)) },
  { key: 'outliers', label: 'Outliers', f: (v) => fmt(v), title: 'Points beyond 1.5 × IQR from the quartiles' },
  { key: 'unique', label: 'Unique', f: (v) => fmt(v) },
  { key: 'normality', label: 'Normal p', f: (v) => (v ? fmtP(v.p) : '–'), title: 'Shapiro–Wilk p-value (on ≤ 5000 values). Small p ⇒ not normal.' },
]

export default function StatsView({ st, set }: { st: ExploreState; set: (p: Partial<ExploreState>) => void }) {
  const go = useApp((s) => s.go)
  const { data, loading, error } = useGet<any>(`/univariate/stats?transformed=${st.transformed}`)
  const [sort, setSort] = useState<{ key: string; desc: boolean } | null>(null)
  const rows = useMemo(() => {
    const r = [...(data?.numeric ?? [])]
    if (sort) {
      const val = (x: any) => (sort.key === 'name' ? x.name : sort.key === 'normality' ? x.normality?.p ?? null : x[sort.key])
      r.sort((a, b) => {
        const va = val(a)
        const vb = val(b)
        if (va === null || va === undefined) return 1
        if (vb === null || vb === undefined) return -1
        const c = typeof va === 'string' ? va.localeCompare(vb) : va - vb
        return sort.desc ? -c : c
      })
    }
    return r
  }, [data, sort])

  const exportCsv = () => {
    const header = ['variable', 'role', ...COLS.map((c) => c.label)]
    const body = rows.map((r) => [r.name, r.role, ...COLS.map((c) => (c.key === 'normality' ? r.normality?.p ?? '' : r[c.key] ?? ''))])
    saveContent('statistics.csv', toCSV(header, body), 'csv')
  }
  const th = (key: string, label: string, title?: string, cls = 'num') => (
    <th key={key} className={'sortable ' + cls} title={title} onClick={() => setSort(sort?.key === key ? (sort.desc ? null : { key, desc: true }) : { key, desc: false })}>
      {label} {sort?.key === key && (sort.desc ? <ArrowDown size={10} /> : <ArrowUp size={10} />)}
    </th>
  )
  return (
    <div className="col" style={{ height: '100%', minHeight: 0, gap: 18 }}>
      <Card
        flush
        className="plot-card"
        style={{ flex: 2, minHeight: 260 }}
        title="Numeric variables"
        sub={data ? `${data.numeric.length} variables · ${data.n_rows.toLocaleString()} active rows · click a row to open its distribution` : 'Computing…'}
        busy={loading && !data ? 'Computing statistics…' : null}
        actions={
          <>
            <Toggle checked={st.transformed} onChange={(v) => set({ transformed: v })} label="Transformed values" />
            <Button size="sm" icon={<Download size={13} />} onClick={exportCsv} disabled={!data}>
              CSV
            </Button>
          </>
        }
      >
        {error && <div style={{ padding: 16 }}><Notice kind="error" title={error.message}>{error.hint}</Notice></div>}
        <div className="stat-table-wrap">
          <table className="tbl">
            <thead>
              <tr>
                {th('name', 'Variable', undefined, '')}
                <th>Distribution</th>
                {COLS.map((c) => th(c.key, c.label, c.title))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr
                  key={r.name}
                  style={{ cursor: 'pointer' }}
                  onClick={() => {
                    set({ variable: r.name })
                    go('explore:dist')
                  }}
                >
                  <td>
                    <span className="role-dot" style={{ background: ROLE_META[r.role as keyof typeof ROLE_META].color, display: 'inline-block', marginRight: 8 }} />
                    {r.name}
                  </td>
                  <td>
                    <Sparkline values={r.spark} accent={r.role === 'target'} />
                  </td>
                  {COLS.map((c) => {
                    const v = r[c.key]
                    const warn = (c.key === 'skew' && Math.abs(v) > 2) || (c.key === 'missing' && r.missing_frac > 0.2) || (c.key === 'normality' && v && v.p < 0.001)
                    return (
                      <td key={c.key} className="num" style={warn ? { color: 'var(--serious)' } : undefined}>
                        {c.f ? c.f(v, r) : fmt(v)}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      {data && data.categorical.length > 0 && (
        <Card flush className="plot-card" style={{ flex: 1, minHeight: 200 }} title="Categorical columns" sub="Levels and most frequent values">
          <div className="stat-table-wrap">
            <table className="tbl">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Role</th>
                  <th className="num">Levels</th>
                  <th className="num">Missing</th>
                  <th>Mode</th>
                  <th className="num">Mode share</th>
                  <th>Top levels</th>
                </tr>
              </thead>
              <tbody>
                {data.categorical.map((r: any) => (
                  <tr key={r.name} style={{ cursor: 'pointer' }} onClick={() => go('explore:cat')}>
                    <td>{r.name}</td>
                    <td style={{ color: ROLE_META[r.role as keyof typeof ROLE_META].color }}>{ROLE_META[r.role as keyof typeof ROLE_META].label}</td>
                    <td className="num">{fmt(r.levels)}</td>
                    <td className="num">{fmt(r.missing)}</td>
                    <td>{r.mode}</td>
                    <td className="num">{pct(r.mode_frac)}</td>
                    <td className="muted">{r.top.slice(0, 5).map((t: any) => `${t[0]} (${t[1]})`).join(' · ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  )
}
