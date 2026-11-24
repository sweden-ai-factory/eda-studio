import { useMemo } from 'react'
import { useApp } from '../../lib/store'
import { pct } from '../../lib/format'
import { layout, missingScale, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Card, Notice, Tile } from '../../components/ui'
import { useGet } from '../common'

export default function MissingView() {
  const theme = useApp((s) => s.theme)
  const { data, loading, error } = useGet<any>('/univariate/missing')

  const figs = useMemo(() => {
    if (!data) return null
    const t = tokens()
    const order = data.columns.map((c: string, i: number) => ({ c, f: data.frac[i] })).sort((a: any, b: any) => b.f - a.f)
    const bar = {
      data: [{ type: 'bar', x: order.map((o: any) => o.c), y: order.map((o: any) => o.f * 100), marker: { color: order.map((o: any) => (o.f > 0.2 ? t.orange : o.f > 0 ? t.amber : t.muted)) }, hovertemplate: '%{x}: %{y:.3g}% missing<extra></extra>' }],
      layout: layout({ margin: { t: 10, b: 90 }, xaxis: { tickangle: -45, type: 'category' }, yaxis: { ticksuffix: '%', title: { text: 'Missing' }, rangemode: 'tozero' } }),
    }
    const mids = data.row_edges.slice(0, -1).map((e: number, i: number) => Math.round((e + data.row_edges[i + 1]) / 2))
    const heat = {
      data: [
        {
          type: 'heatmap', z: data.pattern, x: data.columns, y: mids, zmin: 0, zmax: 1,
          colorscale: missingScale(),
          hovertemplate: '%{x}<br>rows around %{y}<br>%{z:.0%} missing<extra></extra>', colorbar: { thickness: 10, outlinewidth: 0, tickformat: '.0%' }, xgap: 1,
        },
      ],
      layout: layout({ margin: { t: 10, b: 90 }, xaxis: { tickangle: -45, type: 'category' }, yaxis: { autorange: 'reversed', title: { text: 'Row' } } }),
    }
    return { bar, heat }
  }, [data, theme])

  const nMissCols = data ? data.frac.filter((f: number) => f > 0).length : 0
  return (
    <div className="col" style={{ height: '100%', gap: 18, minHeight: 0 }}>
      {error && <Notice kind="error" title={error.message}>{error.hint}</Notice>}
      <div className="card tight">
        <div className="tiles">
          <Tile k="Complete rows" v={data ? pct(data.complete_rows) : '–'} s="no missing value" accent />
          <Tile k="Columns with gaps" v={data ? `${nMissCols} / ${data.columns.length}` : '–'} />
          <Tile k="Rows analysed" v={data ? data.n_rows.toLocaleString() : '–'} s="active rows" />
        </div>
      </div>
      <div className="split two" style={{ flex: 1, minHeight: 0 }}>
        <Card flush className="plot-card" title="Missing share per column" busy={loading ? 'Loading…' : null}>
          <div className="plot-area" style={{ padding: 6 }}>{figs && <Plot data={figs.bar.data} layout={figs.bar.layout} exportName="missing_per_column" />}</div>
        </Card>
        <Card flush className="plot-card" title="Where values are missing" sub="Rows grouped into bins, top to bottom">
          <div className="plot-area" style={{ padding: 6 }}>{figs && <Plot data={figs.heat.data} layout={figs.heat.layout} exportName="missing_map" />}</div>
        </Card>
      </div>
    </div>
  )
}
