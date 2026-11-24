import { useMemo, useState } from 'react'
import { Boxes, Sparkles } from 'lucide-react'
import { api } from '../../lib/api'
import { notify, runBusy, usePageState, useApp, useResult } from '../../lib/store'
import { fmt } from '../../lib/format'
import { divergingScale, layout, levelColors, tokens } from '../../lib/plot'
import type { ColorEncoding, Summary } from '../../lib/types'
import Plot from '../../components/Plot'
import { ExpandButton, PanePair, type PaneMode } from '../../components/PanePair'
import { Button, Card, EmptyState, HelpTip, Notice, NumberInput, RunButton, Segmented, SettingsFold, Slider, StaleBar } from '../../components/ui'
import { GroupsPanel, Kpi, ScoreMap } from './shared'

interface ClusterSettings {
  method: 'kmeans' | 'dbscan' | 'hdbscan'
  space: 'pcs' | 'variables'
  nPcs: number
  k: number
  eps: number | null
  minSamples: number
  minCluster: number
  colorBy: string | null
  comps: [number, number]
  view: PaneMode
}

export default function ClusterPage() {
  const summary = useApp((s) => s.summary)!
  const busy = useApp((s) => s.busy.cluster)
  const [st, set] = usePageState<ClusterSettings>('cluster', { method: 'kmeans', space: 'pcs', nPcs: 3, k: 3, eps: null, minSamples: 10, minCluster: 25, colorBy: null, comps: [0, 1], view: 'both' })
  const { data, stale } = useResult<any>('cluster')
  const [editing, setEditing] = useState(false)

  const run = (override: Partial<ClusterSettings> = {}) => {
    const c = { ...st, ...override }
    return runBusy('cluster', 'Clustering…', async () => {
      const d =
        c.method === 'kmeans'
          ? await api.post<any>('/cluster/kmeans', { space: c.space, n_pcs: c.nPcs, k: c.k, scan: true })
          : await api.post<any>('/cluster/density', { space: c.space, n_pcs: c.nPcs, method: c.method, eps: c.eps, min_samples: c.minSamples, min_cluster_size: c.minCluster })
      useApp.getState().setResult('cluster', d)
      useApp.getState().setSummary(d.summary as Summary)
      set({ colorBy: d.column })
      setEditing(false)
      notify(`${d.levels.filter((l: string) => l !== 'Noise').length} clusters found`, `Saved as column “${d.column}” - use it to color or stratify any plot.`)
    })
  }

  // preset encoding straight from the result (no extra round trip)
  const preset: ColorEncoding | null = useMemo(() => {
    if (!data || (st.colorBy && st.colorBy !== data.column)) return null
    return { type: 'categorical', name: data.column, values: data.labels, levels: data.levels }
  }, [data, st.colorBy])

  const theme = useApp((s) => s.theme)
  const centerTraces = useMemo(() => {
    if (!data || data.method !== 'kmeans' || !data.centers?.length) return []
    const t = tokens()
    const [a, b] = [Math.min(st.comps[0], data.axes.length - 1), Math.min(st.comps[1], data.axes.length - 1)]
    return [{
      type: 'scatter', mode: 'markers+text', x: data.centers.map((c: number[]) => c[a]), y: data.centers.map((c: number[]) => c[b]),
      text: data.center_levels, textposition: 'top center', textfont: { color: t.text, size: 12 }, showlegend: false, name: 'Centres',
      marker: { symbol: 'x-thin', size: 16, color: t.text, line: { width: 3, color: t.text } },
      hovertemplate: '%{text} centre<extra></extra>',
    }]
  }, [data, st.comps[0], st.comps[1], theme])
  const axes: string[] = data?.axes ?? []
  const axisLabels = data ? axes.map((a: string, i: number) => `${a} (${(data.r2x[i] * 100).toFixed(1)}%)`) : []
  const comps: [number, number] = data ? [Math.min(st.comps[0], axes.length - 1), Math.min(st.comps[1], axes.length - 1)] : [0, 1]
  const nClusters = data ? data.levels.filter((l: string) => l !== 'Noise').length : 0

  return (
    <div className="mv">
      <div className="mv-side">
        <Card tight>
          <RunButton label={data ? 'Re-cluster' : 'Find clusters'} sub={st.space === 'pcs' ? `on the first ${st.nPcs} principal components` : `on all ${(summary.matrix.n_features ?? 0) + (summary.matrix.n_onehot ?? 0)} preprocessed variables`} busy={!!busy} onClick={() => run()} stale={stale} disabled={!summary.matrix.ok} />
          <div style={{ marginTop: 14 }}>
          <SettingsFold
            folded={!!data && !editing}
            onUnfold={() => setEditing(true)}
            summary={[
              { kmeans: 'k-means', dbscan: 'DBSCAN', hdbscan: 'HDBSCAN' }[st.method],
              st.space === 'pcs' ? `${st.nPcs} PCs` : 'all variables',
              st.method === 'kmeans' ? `k = ${st.k}` : st.method === 'dbscan' ? `ε ${st.eps ?? 'auto'}, min. ${st.minSamples}` : `min. cluster ${st.minCluster}`,
            ]}
          >
          <div className="side-sec">
            <Segmented value={st.method} onChange={(v) => set({ method: v })} options={[{ value: 'kmeans', label: 'k-means' }, { value: 'dbscan', label: 'DBSCAN' }, { value: 'hdbscan', label: 'HDBSCAN' }]} />
            <div className="field">
              <label>
                Cluster on <HelpTip text="PCA scores: cluster in the first principal components (removes noise, recommended for many correlated variables). All variables: cluster on the full preprocessed data (same centring and scaling as PCA). Either way the result is shown in the PCA score plot." />
              </label>
              <Segmented size="sm" value={st.space} onChange={(v) => set({ space: v })} options={[{ value: 'pcs', label: 'PCA scores' }, { value: 'variables', label: 'All variables' }]} />
            </div>
            {st.space === 'pcs' && <Slider label="Principal components used" value={st.nPcs} min={2} max={10} onChange={(v) => set({ nPcs: v })} />}
            {st.method === 'kmeans' && <Slider label="Number of clusters (k)" value={st.k} min={2} max={15} onChange={(v) => set({ k: v })} />}
            {st.method === 'dbscan' && (
              <>
                <div className="row">
                  <span className="field-label grow">Radius ε</span>
                  <NumberInput value={st.eps} onChange={(v) => set({ eps: v })} min={0} width={90} placeholder="auto" />
                </div>
                <div className="dim" style={{ fontSize: 'var(--fs-meta)', marginTop: -6 }}>Empty = automatic (knee of the k-distance curve)</div>
                <Slider label="Min. samples" value={st.minSamples} min={2} max={100} onChange={(v) => set({ minSamples: v })} />
              </>
            )}
            {st.method === 'hdbscan' && (
              <>
                <Slider label="Min. cluster size" value={st.minCluster} min={5} max={500} step={5} onChange={(v) => set({ minCluster: v })} />
                <Slider label="Min. samples" value={st.minSamples} min={1} max={100} onChange={(v) => set({ minSamples: v })} />
              </>
            )}
          </div>
          </SettingsFold>
          </div>
        </Card>
        {data && (
          <Card tight title="Result">
            <div className="kpis">
              <Kpi label="Clusters" value={nClusters} sub={data.method.toUpperCase()} accent />
              <Kpi label="Silhouette" value={data.silhouette === null ? '–' : data.silhouette.toFixed(2)} sub={data.silhouette === null ? '' : data.silhouette > 0.5 ? 'strong structure' : data.silhouette > 0.25 ? 'reasonable' : 'weak structure'} />
              {data.n_noise !== undefined && <Kpi label="Noise" value={data.n_noise.toLocaleString()} sub="unassigned points" />}
              {data.eps !== undefined && <Kpi label="ε used" value={fmt(data.eps)} sub={st.eps ? 'manual' : 'automatic'} />}
              {data.scan && <Kpi label="Best k" value={data.scan.best_k} sub="by silhouette" />}
            </div>
            {data.scan && data.scan.best_k !== data.k && (
              <Button size="sm" icon={<Sparkles size={12} />} style={{ marginTop: 10 }} onClick={() => { set({ k: data.scan.best_k }); run({ k: data.scan.best_k }) }}>
                Use k = {data.scan.best_k}
              </Button>
            )}
            <div className="dim" style={{ fontSize: 'var(--fs-meta)', marginTop: 8 }}>Clustered on {data.space_desc}; shown in PCA space.</div>
            {data.note && <div className="dim" style={{ fontSize: 'var(--fs-meta)', marginTop: 4 }}>{data.note}</div>}
          </Card>
        )}
        <GroupsPanel />
      </div>
      <div className="mv-main">
        {stale && <StaleBar onRun={() => run()} />}
        {!data ? (
          <Card className="plot-card" style={{ flex: 1 }} busy={busy ? 'Clustering…' : null}>
            <EmptyState icon={<Boxes size={26} />} title="Clustering">
              k-means finds compact groups of a chosen number; DBSCAN and HDBSCAN find dense regions of any shape and flag outliers as noise. Cluster on the PCA scores or on all preprocessed variables - results are always shown in the PCA score plot and saved as a column you can use everywhere.
            </EmptyState>
          </Card>
        ) : (
          <>
            <div style={{ flex: 1.3, minHeight: 0, display: 'flex' }}>
              <PanePair
                mode={st.view}
                first={
                  <ScoreMap
                    model="pca" stamp={`${data.column}-${data.n_obs}-${summary.version}`} coords={data.coords} axes={axes} axisLabels={axisLabels} labels={data.obs}
                    colorBy={st.colorBy} onColorBy={(v: string | null) => set({ colorBy: v })} comps={comps} onComps={(c: [number, number]) => set({ comps: c })} presetEncoding={preset}
                    extraTraces={centerTraces}
                    title="Clusters in the score plot" sub={`${data.n_obs.toLocaleString()} observations · clustered on ${data.space_desc}`} allow3d
                    corner={<ExpandButton mode={st.view} which="first" onChange={(m) => set({ view: m })} name="score plot" />}
                  />
                }
                second={<SecondaryPlot data={data} theme={theme} corner={<ExpandButton mode={st.view} which="second" onChange={(m) => set({ view: m })} name="diagnostic plot" />} />}
              />
            </div>
            <ProfilePlot data={data} theme={theme} />
          </>
        )}
      </div>
    </div>
  )
}

function SecondaryPlot({ data, theme, corner }: any) {
  const fig = useMemo(() => {
    const t = tokens()
    if (data.scan) {
      const s = data.scan
      return {
        title: 'Choosing k',
        sub: 'Elbow (inertia, left) and silhouette (right) - higher silhouette is better',
        data: [
          { type: 'scatter', mode: 'lines+markers', x: s.k, y: s.inertia, name: 'Inertia', line: { color: t.text3, width: 2 }, marker: { size: 7 }, hovertemplate: 'k=%{x}: %{y:.4g}<extra>inertia</extra>' },
          { type: 'scatter', mode: 'lines+markers', x: s.k, y: s.silhouette, name: 'Silhouette', xaxis: 'x2', yaxis: 'y2', line: { color: t.accent, width: 2.2 }, marker: { size: s.k.map((k: number) => (k === data.k ? 13 : 7)), color: s.k.map((k: number) => (k === s.best_k ? t.amber : t.accent)) }, hovertemplate: 'k=%{x}: %{y:.3f}<extra>silhouette</extra>' },
        ],
        layout: layout({
          grid: { rows: 1, columns: 2, pattern: 'independent' }, showlegend: false,
          xaxis: { title: { text: 'k' }, dtick: 1 }, yaxis: { title: { text: 'Inertia' } },
          xaxis2: { title: { text: 'k' }, dtick: 1 }, yaxis2: { title: { text: 'Silhouette' } },
        }),
      }
    }
    const kd = data.kdist
    return {
      title: 'k-distance curve',
      sub: 'Sorted distance to the k-th neighbour; ε sits near the knee',
      data: [{ type: 'scatter', mode: 'lines', x: kd.x, y: kd.y, line: { color: t.accent, width: 2.2 }, hovertemplate: 'rank %{x}: %{y:.4g}<extra></extra>' }],
      layout: layout({
        xaxis: { title: { text: 'Points (sorted)' } }, yaxis: { title: { text: 'k-NN distance' } }, showlegend: false,
        shapes: data.eps !== undefined ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: data.eps, y1: data.eps, line: { color: t.amber, dash: 'dash', width: 1.5 }, label: { text: `ε = ${fmt(data.eps)}`, textposition: 'start', font: { size: 10.5, color: t.text2 } } }] : [],
      }),
    }
  }, [data, theme])
  return (
    <Card flush className="plot-card" title={fig.title} sub={fig.sub} actions={corner}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="cluster_diagnostics" /></div>
    </Card>
  )
}

function ProfilePlot({ data, theme }: any) {
  const fig = useMemo(() => {
    const p = data.profiles
    const colors = levelColors(p.levels)
    const zmax = Math.max(1, ...p.matrix.flat().map((v: number) => Math.abs(v ?? 0)))
    return {
      data: [{
        type: 'heatmap', z: p.matrix, x: p.names, y: p.levels.map((l: string) => `${l} (${data.sizes[l].toLocaleString()})`), zmid: 0, zmin: -zmax, zmax,
        colorscale: divergingScale(), xgap: 2, ygap: 2, hovertemplate: '%{y}<br>%{x}: %{z:.2f} SD from mean<extra></extra>',
        colorbar: { thickness: 10, outlinewidth: 0, title: { text: 'SD', side: 'right' } },
      }],
      layout: layout({ margin: { l: 110, b: 90, t: 8 }, xaxis: { tickangle: -40, showgrid: false }, yaxis: { showgrid: false, autorange: 'reversed', tickfont: { color: tokens().text2 } } }),
      colors,
    }
  }, [data, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 0.9, minHeight: 220 }} title="Cluster profiles" sub="Mean of each (scaled) variable per cluster - teal above, red below the overall mean">
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="cluster_profiles" /></div>
    </Card>
  )
}

export { Notice }
