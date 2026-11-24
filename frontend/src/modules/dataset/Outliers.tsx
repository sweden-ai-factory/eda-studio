import { useEffect, useMemo, useState } from 'react'
import { RotateCcw, ScanSearch, ShieldAlert, Trash2 } from 'lucide-react'
import { api } from '../../lib/api'
import { pushConfig, restoreAllRows } from '../../lib/actions'
import { useApp } from '../../lib/store'
import type { ColumnConfig, OutlierRule, Summary } from '../../lib/types'
import { fmt, pct } from '../../lib/format'
import { layout, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Button, Card, HelpTip, Modal, Notice, NumberInput, Segmented, Slider, Sparkline, Tile } from '../../components/ui'
import './setup.css'

export const DEFAULT_RULE: OutlierRule = { method: 'mad', action: 'remove', k: 3.5, lo: null, hi: null }

const METHOD_HELP: Record<OutlierRule['method'], string> = {
  mad: 'Robust z-score: distance from the median in robust standard deviations (MAD). Not fooled by the outliers themselves - the recommended default.',
  iqr: 'Box-plot fences: beyond k × IQR outside the quartiles. 1.5 = the usual box-plot whiskers, 3 = only extreme values.',
  percentile: 'Cut the lowest and highest few percent of values, whatever they are. Always flags about the same share.',
  range: 'Physically valid range: everything below the minimum or above the maximum you enter is treated as an error.',
}

export function ruleText(r: OutlierRule): string {
  const act = r.action === 'remove' ? 'remove' : 'clip'
  if (r.method === 'mad') return `${act} > ${r.k} robust SD`
  if (r.method === 'iqr') return `${act} beyond ${r.k}×IQR`
  if (r.method === 'percentile') return `${act} < P${r.lo ?? 1} / > P${r.hi ?? 99}`
  return `${act} outside [${r.lo ?? '−∞'}, ${r.hi ?? '∞'}]`
}

function allCols(summary: Summary) {
  return Object.fromEntries(summary.columns.map((c) => [c.name, c.config])) as Record<string, ColumnConfig>
}

export async function setRules(summary: Summary, rules: Record<string, OutlierRule | null>) {
  const cols = allCols(summary)
  for (const [name, rule] of Object.entries(rules)) if (cols[name]) cols[name] = { ...cols[name], outliers: rule }
  await pushConfig(cols)
}

/* ------------------------------------------------------------------ single variable */
export function OutlierDialog({ column, onClose }: { column: string; onClose: () => void }) {
  const summary = useApp((s) => s.summary)!
  const theme = useApp((s) => s.theme)
  const current = summary.columns.find((c) => c.name === column)?.config.outliers ?? null
  const [rule, setRule] = useState<OutlierRule>(current ?? DEFAULT_RULE)
  const [prev, setPrev] = useState<any>(null)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    const t = setTimeout(() => {
      api
        .post<any>('/dataset/outliers/preview', { column, rule })
        .then((d) => alive && (setPrev(d), setErr(null)))
        .catch((e) => alive && setErr(e.message))
    }, 120)
    return () => {
      alive = false
      clearTimeout(t)
    }
  }, [column, rule])

  // sensible defaults when switching method
  const setMethod = (m: OutlierRule['method']) => {
    if (m === 'mad') setRule({ ...rule, method: m, k: 3.5, lo: null, hi: null })
    else if (m === 'iqr') setRule({ ...rule, method: m, k: 1.5, lo: null, hi: null })
    else if (m === 'percentile') setRule({ ...rule, method: m, lo: 1, hi: 99 })
    else setRule({ ...rule, method: m, lo: prev ? +prev.min.toPrecision(4) : null, hi: prev ? +prev.max.toPrecision(4) : null })
  }

  const fig = useMemo(() => {
    if (!prev) return null
    const t = tokens()
    const e: number[] = prev.edges
    const x = e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2)
    const w = e[1] - e[0]
    const kept = prev.counts.map((c: number, i: number) => c - prev.flagged_counts[i])
    const shapes: any[] = []
    for (const [v, lbl] of [[prev.lo, 'lower'], [prev.hi, 'upper']] as [number | null, string][])
      if (v !== null && v >= e[0] - w && v <= e[e.length - 1] + w)
        shapes.push({ type: 'line', x0: v, x1: v, yref: 'paper', y0: 0, y1: 1, line: { color: t.accent, width: 2, dash: 'dash' }, label: { text: `${lbl} ${fmt(v)}`, textposition: 'end', font: { size: 10.5, color: t.text2 } } })
    return {
      data: [
        { type: 'bar', x, y: kept, width: w, name: 'kept', marker: { color: t.muted }, hovertemplate: '%{x:.4g}: %{y} kept<extra></extra>' },
        { type: 'bar', x, y: prev.flagged_counts, width: w, name: rule.action === 'remove' ? 'removed' : 'clipped', marker: { color: t.accent }, hovertemplate: `%{x:.4g}: %{y} ${rule.action === 'remove' ? 'removed' : 'clipped'}<extra></extra>` },
      ],
      layout: layout({ barmode: 'stack', bargap: 0.04, showlegend: false, margin: { t: 24, b: 36, l: 48, r: 12 }, shapes, xaxis: { title: { text: column } }, yaxis: { title: { text: 'Count' }, type: prev.n > 2000 ? 'log' : 'linear' } }),
    }
  }, [prev, theme, rule.action, column])

  const apply = async (r: OutlierRule | null) => {
    await setRules(summary, { [column]: r })
    onClose()
  }

  return (
    <Modal
      title={<span className="row" style={{ gap: 10 }}><ShieldAlert size={18} color="var(--accent)" /> Outliers in “{column}”</span>}
      sub="Choose how extreme values are detected and what happens to them. The original data is never changed."
      onClose={onClose}
      width={980}
      footer={
        <>
          {current && <Button icon={<Trash2 size={13} />} variant="danger" onClick={() => apply(null)}>Remove rule</Button>}
          <div className="spacer" />
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" onClick={() => apply(rule)} disabled={!prev}>Apply</Button>
        </>
      }
    >
      <div className="outlier-grid">
        <div className="col" style={{ gap: 16 }}>
          <div className="field">
            <label>1 · Detect with</label>
            <Segmented value={rule.method} onChange={setMethod} options={[{ value: 'mad', label: 'Robust z' }, { value: 'iqr', label: 'IQR' }, { value: 'percentile', label: 'Percentiles' }, { value: 'range', label: 'Valid range' }]} />
            <div className="field-hint" style={{ color: 'var(--text-3)' }}>{METHOD_HELP[rule.method]}</div>
          </div>
          {rule.method === 'mad' && <Slider label="Robust SD from the median" value={rule.k} min={2} max={10} step={0.5} onChange={(v) => setRule({ ...rule, k: v })} format={(v) => `${v}`} />}
          {rule.method === 'iqr' && <Slider label="IQR multiples beyond the quartiles" value={rule.k} min={1} max={6} step={0.5} onChange={(v) => setRule({ ...rule, k: v })} format={(v) => `${v}×`} />}
          {rule.method === 'percentile' && (
            <>
              <Slider label="Lower cut (percentile)" value={rule.lo ?? 1} min={0} max={10} step={0.5} onChange={(v) => setRule({ ...rule, lo: v })} format={(v) => `P${v}`} />
              <Slider label="Upper cut (percentile)" value={rule.hi ?? 99} min={90} max={100} step={0.5} onChange={(v) => setRule({ ...rule, hi: v })} format={(v) => `P${v}`} />
            </>
          )}
          {rule.method === 'range' && (
            <div className="row" style={{ gap: 12 }}>
              <div className="field grow"><label>Minimum valid</label><NumberInput width={140} value={rule.lo} onChange={(v) => setRule({ ...rule, lo: v })} placeholder="no limit" /></div>
              <div className="field grow"><label>Maximum valid</label><NumberInput width={140} value={rule.hi} onChange={(v) => setRule({ ...rule, hi: v })} placeholder="no limit" /></div>
            </div>
          )}
          <div className="field">
            <label>2 · Then <HelpTip text="Remove: the value becomes missing and is filled by the missing-value strategy (median by default), or the row is dropped if you chose 'Drop rows'. Clip: the value is set to the nearest limit (winsorising) - keeps the row but caps its influence." /></label>
            <Segmented value={rule.action} onChange={(v) => setRule({ ...rule, action: v })} options={[{ value: 'remove', label: 'Remove (set missing)' }, { value: 'clip', label: 'Clip to the limit' }]} />
          </div>
          {prev && (
            <div className="tiles" style={{ gridTemplateColumns: 'repeat(3, minmax(0,1fr))' }}>
              <Tile k="Flagged" v={prev.n_flagged.toLocaleString()} s={`${pct(prev.share, prev.share < 0.01 ? 2 : 1)} of ${prev.n.toLocaleString()}`} accent={prev.n_flagged > 0} />
              <Tile k="Lower limit" v={prev.lo === null ? '–' : fmt(prev.lo)} s={`min ${fmt(prev.min)}`} />
              <Tile k="Upper limit" v={prev.hi === null ? '–' : fmt(prev.hi)} s={`max ${fmt(prev.max)}`} />
            </div>
          )}
          {prev && prev.share > 0.05 && <Notice kind="warn" title="That is a lot of values">More than 5% would be treated - consider a looser limit, a log transform, or the valid-range rule.</Notice>}
        </div>
        <div className="col" style={{ gap: 12, minWidth: 0 }}>
          <div className="well" style={{ height: 280, padding: 6 }}>{fig && <Plot data={fig.data} layout={fig.layout} exportName={`outliers_${column}`} />}</div>
          {err && <Notice kind="error" title={err} />}
          {prev?.extremes?.length > 0 && (
            <div>
              <div className="eyebrow" style={{ marginBottom: 6 }}>Most extreme flagged values</div>
              <table className="tbl">
                <tbody>
                  {prev.extremes.map((e: any) => (
                    <tr key={e.row}>
                      <td title={e.label}>{e.label}</td>
                      <td className="num" style={{ color: 'var(--accent)', fontWeight: 700 }}>{fmt(e.value)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </Modal>
  )
}

/* ------------------------------------------------------------------ scan all variables */
export function OutlierScanDialog({ onClose, onEdit, only }: { onClose: () => void; onEdit: (c: string) => void; only?: string[] }) {
  const summary = useApp((s) => s.summary)!
  const [k, setK] = useState(3.5)
  const [data, setData] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    let alive = true
    setLoading(true)
    const t = setTimeout(() => {
      api
        .get<any>(`/dataset/outliers/scan?method=mad&k=${k}`)
        .then((d) => alive && setData(d))
        .finally(() => alive && setLoading(false))
    }, 150)
    return () => {
      alive = false
      clearTimeout(t)
    }
  }, [k, summary.version])
  const vars: any[] = (data?.variables ?? []).filter((v: any) => !only || only.includes(v.name))
  const untreated = vars.filter((v) => !v.rule && v.status === 'suggested')
  const nStructured = vars.filter((v) => !v.rule && v.status === 'structured').length
  const treatAll = (action: 'remove' | 'clip') => setRules(summary, Object.fromEntries(untreated.map((v) => [v.name, { ...DEFAULT_RULE, k, action }])))
  const clearAll = () => setRules(summary, Object.fromEntries(vars.filter((v) => v.rule).map((v) => [v.name, null])))
  const one = (name: string, action: 'remove' | 'clip') => setRules(summary, { [name]: { ...DEFAULT_RULE, k, action } })

  return (
    <Modal
      title={<span className="row" style={{ gap: 10 }}><ScanSearch size={18} color="var(--accent)" /> Scan for outliers</span>}
      sub="Values further than the chosen number of robust standard deviations from the median. Adjust the threshold, then treat variables one by one or all at once."
      onClose={onClose}
      width={1000}
      footer={
        <>
          {vars.some((v) => v.rule) && <Button variant="danger" icon={<Trash2 size={13} />} onClick={clearAll}>Clear all rules</Button>}
          <div className="spacer" />
          <Button disabled={!untreated.length} onClick={() => treatAll('clip')}>Clip suggested ({untreated.length})</Button>
          <Button variant="primary" disabled={!untreated.length} onClick={() => treatAll('remove')}>Remove suggested ({untreated.length})</Button>
        </>
      }
    >
      <div className="row" style={{ gap: 18, marginBottom: 12 }}>
        <div style={{ width: 280 }}>
          <Slider label="Threshold (robust SD from median)" value={k} min={2} max={10} step={0.5} onChange={setK} />
        </div>
        <span className="muted" style={{ fontSize: 'var(--fs-meta)' }}>
          3.5 is a common choice; 5 keeps only gross errors. {loading && <span className="spinner" style={{ display: 'inline-block', width: 12, height: 12, verticalAlign: -2 }} />}
        </span>
      </div>
      {nStructured > 0 && (
        <div style={{ marginBottom: 12 }}>
          <Notice kind="info" title={`${nStructured} variable(s) are skewed or multi-modal`}>
            A large share of their values lies far from the median - typically on/off or idle/running states. That is structure, not outliers, so they are
            not suggested for removal. Use a valid range (Custom…) for impossible values, or a row filter to analyse one operating state.
          </Notice>
        </div>
      )}
      <div className="well tbl-wrap" style={{ maxHeight: 440 }}>
        <table className="tbl">
          <thead>
            <tr>
              <th>Variable</th>
              <th>Distribution</th>
              <th className="num">Flagged</th>
              <th className="num">Share</th>
              <th className="num">Limits</th>
              <th>Assessment</th>
              <th>Treatment</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {vars.map((v) => (
              <tr key={v.name}>
                <td title={v.name} style={{ fontWeight: 700, color: 'var(--text)' }}>{v.name}</td>
                <td><Sparkline values={v.spark} accent={v.n_flagged > 0} /></td>
                <td className="num" style={v.n_flagged ? { color: 'var(--accent)', fontWeight: 700 } : undefined}>{v.n_flagged.toLocaleString()}</td>
                <td className="num">{pct(v.share, v.share < 0.01 ? 2 : 1)}</td>
                <td className="num dim">{fmt(v.lo)} … {fmt(v.hi)}</td>
                <td><StatusBadge status={v.status} /></td>
                <td>{v.rule ? <span className="chip accent">{ruleText(v.rule)}</span> : <span className="dim">none</span>}</td>
                <td>
                  <div className="row" style={{ gap: 6, justifyContent: 'flex-end' }}>
                    {!v.rule && (v.status === 'suggested' || v.status === 'check') && (
                      <>
                        <Button size="sm" onClick={() => one(v.name, 'remove')}>Remove</Button>
                        <Button size="sm" onClick={() => one(v.name, 'clip')}>Clip</Button>
                      </>
                    )}
                    <Button size="sm" variant="ghost" onClick={() => onEdit(v.name)}>{v.rule ? 'Edit…' : 'Custom…'}</Button>
                  </div>
                </td>
              </tr>
            ))}
            {!vars.length && !loading && (
              <tr><td colSpan={8} className="muted" style={{ textAlign: 'center', padding: 20 }}>No numeric variables to scan.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </Modal>
  )
}

function StatusBadge({ status }: { status: string }) {
  const m: Record<string, [string, string, string]> = {
    ok: ['clean', 'var(--good)', 'No values beyond the threshold'],
    suggested: ['outliers', 'var(--accent)', 'A few isolated extreme values (≤ 2 %) - suggested for treatment'],
    check: ['check', 'var(--warn)', '2-5 % flagged - look at the distribution before treating'],
    structured: ['multi-modal', 'var(--c1)', 'More than 5 % flagged: a second mode or heavy tail (e.g. on/off states), not outliers'],
  }
  const [label, color, tip] = m[status] ?? m.ok
  return <span className="chip" style={{ color }} title={tip}>{label}</span>
}

/* ------------------------------------------------------------------ setup card */
export function OutliersCard({ onScan, onEdit }: { onScan: () => void; onEdit: (c: string) => void }) {
  const summary = useApp((s) => s.summary)!
  const ruled = summary.columns.filter((c) => c.config.outliers)
  return (
    <Card
      title={<span className="row" style={{ gap: 8 }}><ShieldAlert size={14} color="var(--accent)" /> Outliers</span>}
      sub="Treat extreme values per variable, or exclude whole observations"
      actions={<Button size="sm" icon={<ScanSearch size={13} />} onClick={onScan}>Scan</Button>}
    >
      <div className="col" style={{ gap: 10 }}>
        {ruled.length === 0 ? (
          <div className="muted" style={{ fontSize: 'var(--fs-meta)' }}>No outlier rules. Scan all variables, or click the shield next to a column name.</div>
        ) : (
          <div className="col" style={{ gap: 6 }}>
            {ruled.map((c) => (
              <div key={c.name} className="rule-row" onClick={() => onEdit(c.name)}>
                <span className="ellipsis grow" style={{ fontWeight: 700 }}>{c.name}</span>
                <span className="chip accent">{ruleText(c.config.outliers!)}</span>
              </div>
            ))}
          </div>
        )}
        {summary.n_excluded > 0 && (
          <div className="rule-row" style={{ cursor: 'default' }}>
            <span className="grow"><b>{summary.n_excluded.toLocaleString()}</b> observation{summary.n_excluded > 1 ? 's' : ''} excluded</span>
            <Button size="sm" icon={<RotateCcw size={12} />} onClick={restoreAllRows}>Restore</Button>
          </div>
        )}
        <div className="dim" style={{ fontSize: 'var(--fs-meta)' }}>Exclude whole observations from PCA → Outliers (T² / DModX) or a lasso group.</div>
      </div>
    </Card>
  )
}
