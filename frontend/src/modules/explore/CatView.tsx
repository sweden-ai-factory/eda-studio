import { useMemo } from 'react'
import { usePageState, useApp } from '../../lib/store'
import { fmtP } from '../../lib/format'
import { layout, levelColors, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Card, EmptyState, Notice, Segmented, Select } from '../../components/ui'
import { PieChart } from 'lucide-react'
import { groupOptions, StratifySelect, useAnalysis } from '../common'

export default function CatView() {
  const summary = useApp((s) => s.summary)!
  const theme = useApp((s) => s.theme)
  const opts = groupOptions(summary)
  const [cfg, setCfg] = usePageState('explore.cat', { column: null as string | null, by: null as string | null, norm: 'count' as 'count' | 'percent', stack: false })
  const column = cfg.column && opts.some((o) => o.value === cfg.column) ? cfg.column : opts[0]?.value
  const body = column ? { column, by: cfg.by && cfg.by !== column ? cfg.by : null, norm: cfg.norm } : null
  const { data, loading, error } = useAnalysis<any>('/univariate/categorical', body)

  const fig = useMemo(() => {
    if (!data) return null
    const t = tokens()
    const multi = data.groups.length > 1
    const colors = levelColors(data.groups.map((g: any) => g.name), data.colors)
    const many = data.levels.length > 10
    return {
      data: data.groups.map((g: any) => ({
        type: 'bar', x: data.levels, y: g.y, name: g.name, marker: { color: multi ? colors[g.name] : t.accent, line: { width: 0 } },
        hovertemplate: `${multi ? g.name + '<br>' : ''}%{x}: %{y:.4g}${cfg.norm === 'percent' ? '%' : ''}<extra></extra>`,
      })),
      layout: layout({
        barmode: cfg.stack ? 'stack' : 'group', bargap: 0.25, bargroupgap: 0.06, showlegend: multi,
        legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, margin: { t: 30, b: many ? 110 : 50 },
        xaxis: { type: 'category', tickangle: many ? -45 : 0, title: { text: column } },
        yaxis: { title: { text: cfg.norm === 'percent' ? (multi ? `% within ${cfg.by}` : 'Percent') : 'Count' } },
      }),
    }
  }, [data, cfg.stack, theme])

  if (!opts.length) return <EmptyState icon={<PieChart size={26} />} title="No categorical columns">Set a column's type to Categorical or its role to Group in Dataset setup.</EmptyState>
  return (
    <div className="explore-main" style={{ height: '100%' }}>
      <div className="card toolbar-card">
        <div className="grp">
          <span className="lbl">Column</span>
          <Select size="sm" value={column} options={opts} onChange={(v) => v && setCfg({ column: v })} width={200} popWidth={260} />
        </div>
        <div className="grp">
          <span className="lbl">Split by</span>
          <StratifySelect value={cfg.by} onChange={(v) => setCfg({ by: v })} />
        </div>
        <Segmented size="sm" value={cfg.norm} onChange={(v) => setCfg({ norm: v })} options={[{ value: 'count', label: 'Count' }, { value: 'percent', label: 'Percent' }]} />
        {cfg.by && <Segmented size="sm" value={cfg.stack ? 's' : 'g'} onChange={(v) => setCfg({ stack: v === 's' })} options={[{ value: 'g', label: 'Grouped' }, { value: 's', label: 'Stacked' }]} />}
        <div className="spacer" />
        {data?.chi2_p !== undefined && <span className={'chip' + (data.chi2_p < 0.05 ? ' accent' : '')} title="Chi-square test of independence">χ² p {fmtP(data.chi2_p)}</span>}
      </div>
      <Card flush className="plot-card" style={{ flex: 1 }} busy={loading ? 'Counting…' : null}>
        <div className="plot-area" style={{ padding: 6 }}>
          {error ? <div style={{ padding: 16 }}><Notice kind="error" title={error.message}>{error.hint}</Notice></div> : fig && <Plot data={fig.data} layout={fig.layout} exportName={`categories_${column}`} />}
        </div>
      </Card>
    </div>
  )
}
