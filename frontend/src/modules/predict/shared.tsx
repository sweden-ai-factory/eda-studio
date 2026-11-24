import { useEffect, useMemo, useState } from 'react'
import { Check, Square } from 'lucide-react'
import { api } from '../../lib/api'
import type { Job } from '../../lib/jobs'
import { hexToRgba, layout, tokens } from '../../lib/plot'
import { useApp } from '../../lib/store'
import Plot from '../../components/Plot'
import { Button, Card, ChoiceCards, Select } from '../../components/ui'
import '../multivariate/mv.css'
import './predict.css'

/** Live progress of a training job with its loss curves and a Cancel button. */
export function TrainingCard({ job, onCancel }: { job: Job; onCancel: () => void }) {
  const p = job.progress || {}
  const pct = Math.max(0.02, Math.min(1, p.pct ?? 0))
  return (
    <Card tight className="train-card">
      <div className="row" style={{ gap: 10 }}>
        <div className="spinner" style={{ width: 16, height: 16 }} />
        <div className="grow" style={{ minWidth: 0 }}>
          <div style={{ fontWeight: 700, fontSize: 'var(--fs-body)' }}>{job.status === 'queued' ? 'Waiting for another training to finish…' : p.stage || 'Training…'}</div>
          <div className="muted" style={{ fontSize: 'var(--fs-meta)' }}>
            {job.title} · {Math.round(job.seconds)} s{p.epoch ? ` · epoch ${p.epoch}` : ''}
          </div>
        </div>
        <Button size="sm" icon={<Square size={11} />} onClick={onCancel}>Cancel</Button>
      </div>
      <div className="train-bar"><i style={{ width: `${pct * 100}%` }} /></div>
      {p.curves && p.curves.some((c) => c.val.length > 1) && <LossPlot curves={p.curves} height={120} compact />}
    </Card>
  )
}

/** Training / validation loss per epoch (one pair of lines per fold). */
export function LossPlot({ curves, height, compact }: { curves: { train: number[]; val: number[] }[]; height?: number; compact?: boolean }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const traces: any[] = []
    curves.forEach((c, i) => {
      const x = c.val.map((_, j) => j + 1)
      const last = i === curves.length - 1
      traces.push({ type: 'scatter', mode: 'lines', x, y: c.train, name: curves.length > 1 ? `Fold ${i + 1} train` : 'Training loss', line: { color: hexToRgba(t.accent, last ? 0.9 : 0.3), width: last ? 2 : 1.2 }, showlegend: !compact && (last || curves.length === 1), hovertemplate: `fold ${i + 1} · epoch %{x}<br>train %{y:.4g}<extra></extra>` })
      traces.push({ type: 'scatter', mode: 'lines', x, y: c.val, name: curves.length > 1 ? `Fold ${i + 1} validation` : 'Validation loss', line: { color: hexToRgba(t.blue, last ? 0.95 : 0.3), width: last ? 2.2 : 1.2, dash: 'dot' }, showlegend: !compact && (last || curves.length === 1), hovertemplate: `fold ${i + 1} · epoch %{x}<br>validation %{y:.4g}<extra></extra>` })
    })
    return {
      data: traces,
      layout: layout(compact
        ? { margin: { l: 8, r: 6, t: 6, b: 20 }, showlegend: false, xaxis: { title: { text: '' }, nticks: 4 }, yaxis: { type: 'log', title: { text: '' }, showticklabels: false } }
        : { xaxis: { title: { text: 'Epoch' } }, yaxis: { type: 'log', title: { text: 'Loss (scaled units)' } }, legend: { orientation: 'h', y: 1.04, yanchor: 'bottom' }, margin: { t: 40 } }),
    }
  }, [curves, theme, compact])
  return (
    <div style={{ height: height ?? '100%', minHeight: 0 }}>
      <Plot data={fig.data} layout={fig.layout} exportName="training_curves" />
    </div>
  )
}

export const numOr = (v: number | null | undefined, d = 3) => (v === null || v === undefined || !Number.isFinite(v) ? '–' : Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : +v.toPrecision(d) + '')

/** One sentence saying which model did best; the first row is the model on screen. */
export function Verdict({ rows, metric, lowerIsBetter }: { rows: { name: string; v: number | null | undefined }[]; metric: string; lowerIsBetter?: boolean }) {
  const ok = rows.filter((r) => r.v !== null && r.v !== undefined && Number.isFinite(r.v))
  if (ok.length < 2 || !ok.includes(rows[0])) return null
  const sorted = [...ok].sort((a, b) => (lowerIsBetter ? a.v! - b.v! : b.v! - a.v!))
  const [best, second] = sorted
  const self = rows[0]
  const tie = Math.abs(best.v! - second.v!) <= 0.005 * Math.max(1, Math.abs(best.v!))
  const text = tie
    ? `${best.name} and ${second.name} are about equally good (${metric} ${numOr(best.v)} vs ${numOr(second.v)})`
    : best === self
      ? `${self.name} is the best on the same data (${metric} ${numOr(self.v)} vs ${numOr(second.v)} for ${second.name})`
      : `${best.name} did better on the same data (${metric} ${numOr(best.v)} vs ${numOr(self.v)})`
  return (
    <div className={'verdict' + (best === self && !tie ? ' win' : '')}>
      {best === self && !tie && <Check size={14} />}
      <span>{text}</span>
    </div>
  )
}

/* ---------------------------------------------------------------- cross-validation choice */
interface CvGroup { name: string; label: string; kind: string; role: string; n_groups: number; rows_per_group: number; suggested: boolean; unique: boolean }
interface CvInfo { auto: string; has_time: boolean; groups: CvGroup[] }

/** Request fields for a CV choice ('auto' | 'random' | 'time' | 'group:<column>'). */
export function cvBody(value: string): { cv: string; cv_group: string | null } {
  return value.startsWith('group:') ? { cv: 'group', cv_group: value.slice(6) || null } : { cv: value, cv_group: null }
}

/** Short label of a finished model's validation for KPI captions. */
export function cvShort(scheme: string | undefined, folds: number): string {
  return scheme === 'group' ? `${folds}-fold grouped CV` : scheme === 'time' ? `${folds} time blocks` : `${folds}-fold CV`
}

/** Short label of a CV setting (before a model exists), for folded settings. */
export function cvLabel(value: string): string {
  return value.startsWith('group:') ? `CV grouped by ${value.slice(6) || '…'}` : value === 'time' ? 'Time-block CV' : value === 'random' ? 'Random CV' : 'Auto CV'
}

const fmtRows = (v: number) => (v >= 100 ? Math.round(v).toLocaleString() : String(v))

/** Scheme (auto / time blocks / random / grouped) plus, for grouped, the column that keeps rows together. */
export function CvSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const version = useApp((s) => s.summary?.data_version)
  const [info, setInfo] = useState<CvInfo | null>(null)
  useEffect(() => {
    api.get<{ cv: CvInfo }>('/predict/info').then((r) => setInfo(r.cv)).catch(() => setInfo(null))
  }, [version])
  const groups = info?.groups ?? []
  const scheme = value.startsWith('group:') ? 'group' : value
  const groupCol = value.startsWith('group:') ? value.slice(6) : ''
  const chosen = groups.find((g) => g.name === groupCol)
  const schemes = [
    { value: 'auto', title: 'Automatic', desc: info ? `Uses ${info.auto}` : '…', badge: 'recommended' },
    ...(info?.has_time ? [{ value: 'time', title: 'Time blocks', desc: 'For time series: each period is predicted from the others' }] : []),
    { value: 'random', title: 'Random rows', desc: 'Only if the rows are independent of each other' },
    { value: 'group', title: 'Grouped by a column', desc: 'Rows of the same batch, run or ID stay together' },
  ]
  const groupOptions = groups.map((g) => ({
    value: g.name,
    label: g.label,
    group: g.kind === 'time' ? 'Time periods' : g.unique ? 'Unique per row (same as random)' : g.suggested ? 'Likely grouping columns' : 'Other columns',
    desc: `${g.n_groups.toLocaleString()} groups · ${fmtRows(g.rows_per_group)} rows each`,
    disabled: g.unique,
  }))
  const risky = scheme === 'random' ? groups.find((g) => g.role === 'id' && g.rows_per_group >= 1.5) : undefined
  const pickScheme = (v: string) => {
    if (v !== 'group') return onChange(v)
    const first = groups.find((g) => g.suggested && g.kind !== 'time') ?? groups.find((g) => !g.unique)
    onChange(`group:${groupCol || first?.name || ''}`)
  }
  return (
    <>
      <div className="field">
        <label>How to test the model (cross-validation)</label>
        <ChoiceCards value={schemes.some((o) => o.value === scheme) ? scheme : 'auto'} options={schemes} onChange={pickScheme} />
      </div>
      {scheme === 'group' && (
        <div className="field">
          <label>Group by (rows that belong together)</label>
          <Select value={groupCol || null} options={groupOptions} onChange={(v) => v && onChange(`group:${v}`)} placeholder="Choose a column…" popWidth={420} />
        </div>
      )}
      {(risky || scheme === 'group') && (
        <div className="side-note" style={{ marginTop: -4, color: risky || !chosen ? 'var(--serious)' : undefined }}>
          {risky
            ? `Rows of the same ${risky.name} (${fmtRows(risky.rows_per_group)} per ${risky.name}) will land in both training and test folds - scores will be too optimistic. Group by ${risky.name} instead.`
            : chosen
              ? `${chosen.n_groups.toLocaleString()} groups of about ${fmtRows(chosen.rows_per_group)} rows. The model is always tested on groups it has not seen.`
              : 'Choose the column that marks rows belonging together (batch, run, ID, day…).'}
        </div>
      )}
    </>
  )
}
