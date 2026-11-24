import { useMemo } from 'react'
import { BarChart3, BoxSelect, Activity, TrendingUp, Spline } from 'lucide-react'
import { usePageState, useApp } from '../../lib/store'
import { fmt, fmtP, pct } from '../../lib/format'
import { hexToRgba, layout, levelColors, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Card, Field, Notice, OptionsPopover, Segmented, Slider, Tile, Toggle } from '../../components/ui'
import { StratifySelect, useAnalysis } from '../common'
import type { ExploreState } from './ExplorePage'
import { ruleText } from '../dataset/Outliers'

type Kind = 'hist' | 'violin' | 'box' | 'ecdf' | 'qq'

interface DistSettings {
  kind: Kind
  by: string | null
  bins: number
  autoBins: boolean
  norm: 'count' | 'percent' | 'density'
  kde: boolean
  clip: boolean
  points: boolean
}

export default function DistView({ variable, st, set }: { variable: string; st: ExploreState; set: (p: Partial<ExploreState>) => void }) {
  const theme = useApp((s) => s.theme)
  const [cfg, setCfg] = usePageState<DistSettings>('explore.dist', { kind: 'hist', by: null, bins: 30, autoBins: true, norm: 'count', kde: true, clip: false, points: true })
  const base = { column: variable, by: cfg.by, transformed: st.transformed }
  const hist = useAnalysis<any>('/univariate/histogram', cfg.kind === 'hist' ? { ...base, bins: cfg.autoBins ? null : cfg.bins, norm: cfg.norm, kde: cfg.kde, clip_outliers: cfg.clip } : null)
  const dist = useAnalysis<any>('/univariate/distribution', cfg.kind === 'violin' || cfg.kind === 'box' ? base : null)
  const ecdf = useAnalysis<any>('/univariate/ecdf', cfg.kind === 'ecdf' || cfg.kind === 'qq' ? base : null)
  const desc = useAnalysis<any>('/univariate/describe', base)
  const active = cfg.kind === 'hist' ? hist : cfg.kind === 'violin' || cfg.kind === 'box' ? dist : ecdf

  const fig = useMemo(() => {
    const d = active.data
    if (!d) return null
    const t = tokens()
    if (cfg.kind === 'hist') return histFig(d, cfg, variable, t)
    if (cfg.kind === 'violin' || cfg.kind === 'box') return violinFig(d, cfg, variable, t)
    if (cfg.kind === 'ecdf') return ecdfFig(d, variable)
    return qqFig(d, variable, t)
  }, [active.data, cfg.kind, cfg.points, theme, variable])

  return (
    <div className="explore-main">
      <div className="card toolbar-card">
        <Segmented
          value={cfg.kind}
          onChange={(v) => setCfg({ kind: v })}
          options={[
            { value: 'hist', label: 'Histogram', icon: <BarChart3 size={13} /> },
            { value: 'violin', label: 'Violin', icon: <Spline size={13} /> },
            { value: 'box', label: 'Box', icon: <BoxSelect size={13} /> },
            { value: 'ecdf', label: 'ECDF', icon: <TrendingUp size={13} /> },
            { value: 'qq', label: 'Q-Q', icon: <Activity size={13} /> },
          ]}
        />
        {cfg.kind !== 'qq' && (
          <div className="grp">
            <span className="lbl">Stratify</span>
            <StratifySelect value={cfg.by} onChange={(v) => setCfg({ by: v })} />
          </div>
        )}
        <div className="spacer" />
        <OptionsPopover
          changed={[
            st.transformed,
            cfg.kind === 'hist' && cfg.norm !== 'count',
            cfg.kind === 'hist' && !cfg.kde,
            cfg.kind === 'hist' && !cfg.autoBins,
            cfg.kind === 'hist' && cfg.clip,
            cfg.kind === 'violin' && !cfg.points,
          ].filter(Boolean).length}
        >
          {cfg.kind === 'hist' && (
            <>
              <Field label="Bar height">
                <Segmented size="sm" value={cfg.norm} onChange={(v) => setCfg({ norm: v })} options={[{ value: 'count', label: 'Count' }, { value: 'percent', label: '%' }, { value: 'density', label: 'Density' }]} />
              </Field>
              <Toggle checked={cfg.kde} onChange={(v) => setCfg({ kde: v })} label="Smoothed curve (KDE)" />
              <Toggle checked={cfg.autoBins} onChange={(v) => setCfg({ autoBins: v })} label="Choose the bins automatically" />
              {!cfg.autoBins && <Slider label="Bins" value={cfg.bins} min={3} max={150} onChange={(v) => setCfg({ bins: v })} />}
              <Toggle checked={cfg.clip} onChange={(v) => setCfg({ clip: v })} label="Trim 0.5% tails" title="Ignore extreme 0.5% on each side for the bin range" />
            </>
          )}
          {cfg.kind === 'violin' && <Toggle checked={cfg.points} onChange={(v) => setCfg({ points: v })} label="Show the points" />}
          <Toggle checked={st.transformed} onChange={(v) => set({ transformed: v })} label="Use transformed values" title="Apply the transform set in Dataset setup" />
        </OptionsPopover>
      </div>
      <div className="explore-body">
        <Card flush className="plot-card" busy={active.loading ? 'Computing…' : null}>
          <div className="plot-area" style={{ padding: '6px 6px 4px' }}>
            {active.error ? (
              <div style={{ padding: 16 }}>
                <Notice kind="error" title={active.error.message}>{active.error.hint}</Notice>
              </div>
            ) : (
              fig && <Plot data={fig.data} layout={fig.layout} exportName={`${variable}_${cfg.kind}`} />
            )}
          </div>
          {active.data?.note && <div style={{ padding: '0 16px 12px' }}><Notice>{active.data.note}</Notice></div>}
        </Card>
        <StatsPanel variable={variable} d={desc.data} by={cfg.by} />
      </div>
    </div>
  )
}

function histFig(d: any, cfg: DistSettings, variable: string, t: ReturnType<typeof tokens>) {
  const e: number[] = d.edges
  const centers = e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2)
  const width = e[1] - e[0]
  const multi = d.groups.length > 1
  const colors = levelColors(d.groups.map((g: any) => g.name), d.colors)
  const data: any[] = []
  d.groups.forEach((g: any) => {
    const c = multi ? colors[g.name] : t.accent
    data.push({
      type: 'bar', x: centers, y: g.y, width, name: g.name, legendgroup: g.name,
      marker: { color: hexToRgba(c.startsWith('#') ? c : tokens().accent, multi ? 0.42 : 0.62), line: { width: 0 } },
      hovertemplate: `${g.name}<br>%{x:.4g}: %{y:.4g}<extra></extra>`,
    })
    if (g.kde) data.push({ type: 'scatter', mode: 'lines', x: d.grid, y: g.kde, name: `${g.name} KDE`, legendgroup: g.name, showlegend: false, line: { color: multi ? c : t.amber, width: 2.2, shape: 'spline' }, hoverinfo: 'skip' })
  })
  const shapes: any[] = []
  const annotations: any[] = []
  if (!multi && d.stats?.mean !== undefined) {
    const add = (x: number, label: string, dash: string) => {
      shapes.push({ type: 'line', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1, line: { color: t.text3, width: 1.2, dash } })
      annotations.push({ x, yref: 'paper', y: 1, text: label, showarrow: false, yanchor: 'bottom', font: { size: 10.5, color: t.text3 } })
    }
    add(d.stats.mean, 'mean', 'dot')
    add(d.stats.median, 'median', 'dash')
  }
  return {
    data,
    layout: layout({
      barmode: 'overlay', bargap: 0.06, showlegend: multi, shapes, annotations,
      margin: { t: 26 },
      xaxis: { title: { text: variable } },
      yaxis: { title: { text: cfg.norm === 'count' ? 'Count' : cfg.norm === 'percent' ? 'Percent' : 'Density' } },
    }),
  }
}

function violinFig(d: any, cfg: DistSettings, variable: string, t: ReturnType<typeof tokens>) {
  const groups = d.groups
  const colors = levelColors(groups.map((g: any) => g.name), d.colors)
  const single = groups.length === 1
  const data: any[] = []
  const hw = 0.38
  groups.forEach((g: any, i: number) => {
    const c = single ? t.accent : d.colors?.[g.name] ?? (groups.length <= 8 ? colors[g.name] : t.accent)
    const b = g.box
    if (cfg.kind === 'violin') {
      const maxD = Math.max(...g.density, 1e-12)
      const xs = [...g.density.map((v: number) => i + (v / maxD) * hw), ...g.density.map((v: number) => i - (v / maxD) * hw).reverse()]
      const ys = [...g.grid, ...[...g.grid].reverse()]
      data.push({ type: 'scatter', mode: 'lines', x: xs, y: ys, fill: 'toself', fillcolor: hexToRgba(c.startsWith('#') ? c : tokens().accent, 0.22), line: { color: c, width: 1.4 }, name: g.name, hoverinfo: 'skip', showlegend: false })
      data.push({ type: 'scatter', mode: 'lines', x: [i, i], y: [b.lower, b.upper], line: { color: t.text2, width: 1.2 }, hoverinfo: 'skip', showlegend: false })
      data.push({ type: 'scatter', mode: 'lines', x: [i, i], y: [b.q1, b.q3], line: { color: t.text, width: 6 }, hoverinfo: 'skip', showlegend: false })
      data.push({
        type: 'scatter', mode: 'markers', x: [i], y: [b.median], marker: { color: t.surface, size: 7, line: { color: t.text, width: 1.5 } }, showlegend: false,
        hovertemplate: `<b>${g.name}</b><br>n = ${b.n}<br>median %{y:.4g}<br>Q1 ${fmt(b.q1)} · Q3 ${fmt(b.q3)}<br>mean ${fmt(b.mean)} ± ${fmt(b.sd)}<extra></extra>`,
      })
      if (cfg.points && g.points.length) {
        const jitter = g.points.map((_: any, k: number) => i + ((((k * 9301 + 49297) % 233280) / 233280) - 0.5) * hw * 0.5)
        data.push({ type: 'scattergl', mode: 'markers', x: jitter, y: g.points, marker: { size: 3, color: c, opacity: 0.35 }, hoverinfo: 'skip', showlegend: false })
      }
    } else {
      data.push({
        type: 'box', x: [i], q1: [b.q1], median: [b.median], q3: [b.q3], lowerfence: [b.lower], upperfence: [b.upper], mean: [b.mean], sd: [b.sd],
        boxmean: 'sd', name: g.name, marker: { color: c }, line: { color: c, width: 1.6 }, fillcolor: hexToRgba(c.startsWith('#') ? c : tokens().accent, 0.2), width: 0.5, showlegend: false,
        hoverinfo: 'y',
      })
      if (b.outliers.length)
        data.push({ type: 'scattergl', mode: 'markers', x: b.outliers.map(() => i), y: b.outliers, marker: { size: 4.5, color: c, opacity: 0.6, symbol: 'circle-open' }, name: `${g.name} outliers`, showlegend: false, hovertemplate: `${g.name}<br>outlier %{y:.4g}<extra></extra>` })
    }
  })
  const many = groups.length > 12
  return {
    data,
    layout: layout({
      showlegend: false,
      margin: { b: many ? 90 : 50, t: 12 },
      xaxis: { tickvals: groups.map((_: any, i: number) => i), ticktext: groups.map((g: any) => g.name), tickangle: many ? -45 : 0, zeroline: false, range: [-0.6, groups.length - 0.4], title: { text: d.by ?? '' } },
      yaxis: { title: { text: variable }, range: d.range },
    }),
  }
}

function ecdfFig(d: any, variable: string) {
  const colors = levelColors(d.groups.map((g: any) => g.name), d.colors)
  const multi = d.groups.length > 1
  return {
    data: d.groups.map((g: any) => ({
      type: 'scatter', mode: 'lines', x: g.x, y: g.y, name: g.name, line: { shape: 'hv', width: 2, color: multi ? colors[g.name] : tokens().accent },
      hovertemplate: `${g.name}<br>%{x:.4g} → %{y:.1%}<extra></extra>`,
    })),
    layout: layout({ showlegend: multi, xaxis: { title: { text: variable } }, yaxis: { title: { text: 'Cumulative share' }, tickformat: '.0%', range: [0, 1.02] } }),
  }
}

function qqFig(d: any, variable: string, t: ReturnType<typeof tokens>) {
  if (!d.qq) return null
  const [a, b] = d.qq.line
  const th = d.qq.theoretical
  const lo = th[0]
  const hi = th[th.length - 1]
  return {
    data: [
      { type: 'scatter', mode: 'lines', x: [lo, hi], y: [a + b * lo, a + b * hi], line: { color: t.text3, dash: 'dash', width: 1.4 }, name: 'Normal reference', hoverinfo: 'skip' },
      { type: 'scattergl', mode: 'markers', x: th, y: d.qq.sample, marker: { color: t.accent, size: 5, opacity: 0.8 }, name: variable, hovertemplate: 'theoretical %{x:.3f}<br>sample %{y:.4g}<extra></extra>' },
    ],
    layout: layout({ showlegend: false, xaxis: { title: { text: 'Theoretical quantiles (normal)' } }, yaxis: { title: { text: `Sample quantiles · ${variable}` } } }),
  }
}

function StatsPanel({ variable, d, by }: { variable: string; d: any; by: string | null }) {
  const a = d?.all
  const rule = useApp((s) => s.summary?.columns.find((c) => c.name === variable)?.config.outliers ?? null)
  return (
    <div className="stats-side">
      <Card tight>
        <div className="eyebrow">Statistics</div>
        <div className="big-title" title={variable}>{variable}</div>
        {rule && <div className="chip accent" style={{ marginTop: 6 }} title="Set in Dataset setup → Outliers">outliers {ruleText(rule)}</div>}
        {a ? (
          <>
            <div className="tiles" style={{ marginTop: 10 }}>
              <Tile k="N" v={fmt(a.n)} s={a.missing ? `${a.missing} missing (${pct(a.missing_frac)})` : 'no missing'} />
              <Tile k="Mean ± SD" v={fmt(a.mean)} s={`± ${fmt(a.std)}`} />
              <Tile k="Median" v={fmt(a.median)} s={`IQR ${fmt(a.iqr)}`} />
              <Tile k="Range" v={fmt(a.range)} s={`${fmt(a.min)} … ${fmt(a.max)}`} />
              <Tile k="Skewness" v={fmt(a.skew)} s={a.skew === undefined ? '' : Math.abs(a.skew) < 0.5 ? 'symmetric' : a.skew > 0 ? 'right-skewed' : 'left-skewed'} />
              <Tile k="Kurtosis" v={fmt(a.kurtosis)} s={a.kurtosis === undefined ? '' : a.kurtosis > 1 ? 'heavy tails' : a.kurtosis < -1 ? 'light tails' : 'normal-like'} />
              <Tile k="Outliers" v={fmt(a.outliers)} s="beyond 1.5 × IQR" />
              <Tile k="Normality" v={a.normality ? fmtP(a.normality.p) : '–'} s={a.normality ? (a.normality.p < 0.05 ? 'not normal (p < .05)' : 'consistent w. normal') : 'Shapiro–Wilk'} />
            </div>
            <div className="muted" style={{ fontSize: 'var(--fs-meta)', marginTop: 10 }}>
              P1–P99: {fmt(a.p1)} … {fmt(a.p99)} · CV {a.cv !== null && a.cv !== undefined ? pct(a.cv) : '–'}
            </div>
          </>
        ) : (
          <div className="spinner" style={{ marginTop: 12 }} />
        )}
      </Card>
      {by && d?.groups?.length > 0 && (
        <Card tight>
          <div className="eyebrow" style={{ marginBottom: 8 }}>By {by}</div>
          {d.tests && (
            <div className="row wrap" style={{ gap: 6, marginBottom: 10 }}>
              <span className={'chip' + (d.tests.kruskal_p < 0.05 ? ' accent' : '')} title="Kruskal–Wallis H-test (non-parametric)">KW p {fmtP(d.tests.kruskal_p)}</span>
              <span className="chip" title="One-way ANOVA">ANOVA p {fmtP(d.tests.anova_p)}</span>
            </div>
          )}
          <div className="tbl-wrap" style={{ maxHeight: 320 }}>
            <table className="tbl">
              <thead>
                <tr>
                  <th>Group</th>
                  <th className="num">N</th>
                  <th className="num">Mean</th>
                  <th className="num">Median</th>
                  <th className="num">SD</th>
                </tr>
              </thead>
              <tbody>
                {d.groups.map((g: any) => (
                  <tr key={g.name}>
                    <td title={g.name}>{g.name}</td>
                    <td className="num">{fmt(g.n)}</td>
                    <td className="num">{fmt(g.mean)}</td>
                    <td className="num">{fmt(g.median)}</td>
                    <td className="num">{fmt(g.std)}</td>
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
