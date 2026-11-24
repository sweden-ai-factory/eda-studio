import { useMemo } from 'react'
import { Waypoints } from 'lucide-react'
import { api } from '../../lib/api'
import { runBusy, usePageState, useApp, useResult } from '../../lib/store'
import { Card, EmptyState, Notice, RunButton, Segmented, Slider, StaleBar } from '../../components/ui'
import { GroupsPanel, Kpi, ScoreMap } from './shared'

interface TSNESettings {
  input: 'pcs' | 'variables'
  nPcs: number
  perplexity: number
  maxRows: number
  seed: number
  colorBy: string | null
}

export default function TSNEPage() {
  const summary = useApp((s) => s.summary)!
  const busy = useApp((s) => s.busy.tsne)
  const firstGroup = summary.columns.find((c) => c.config.role === 'group')?.name ?? null
  const [st, set] = usePageState<TSNESettings>('tsne', { input: 'pcs', nPcs: 10, perplexity: 30, maxRows: 5000, seed: 0, colorBy: firstGroup })
  const { data, stale } = useResult<any>('tsne')
  const nRows = summary.matrix.n_rows ?? 0
  const run = () =>
    runBusy('tsne', 'Running t-SNE…', async () => {
      const d = await api.post<any>('/tsne/run', { input: st.input, n_pcs: st.nPcs, perplexity: st.perplexity, max_rows: st.maxRows, seed: st.seed })
      useApp.getState().setResult('tsne', d)
    })
  const est = Math.max(2, Math.round((Math.min(nRows, st.maxRows) / 1000) * 1.6))
  const stamp = data ? `${data.seconds}-${data.n_used}-${data.kl}` : null
  return (
    <div className="mv">
      <div className="mv-side">
        <Card tight>
          <RunButton label={data ? 'Run again' : 'Run t-SNE'} sub={`≈ ${est}s for ${Math.min(nRows, st.maxRows).toLocaleString()} points`} busy={!!busy} onClick={run} stale={stale} disabled={!summary.matrix.ok} />
          <div className="side-sec" style={{ marginTop: 14 }}>
            <Segmented value={st.input} onChange={(v) => set({ input: v })} options={[{ value: 'pcs', label: 'On PCA scores' }, { value: 'variables', label: 'On variables' }]} />
            {st.input === 'pcs' && <Slider label="Principal components" value={st.nPcs} min={2} max={20} onChange={(v) => set({ nPcs: v })} />}
            <Slider label="Perplexity" value={st.perplexity} min={5} max={100} onChange={(v) => set({ perplexity: v })} />
            <Slider label="Max. observations" value={st.maxRows} min={500} max={30000} step={500} format={(v) => v.toLocaleString()} onChange={(v) => set({ maxRows: v })} />
            <Slider label="Random seed" value={st.seed} min={0} max={20} onChange={(v) => set({ seed: v })} />
          </div>
        </Card>
        {data && (
          <Card tight title="Embedding">
            <div className="kpis">
              <Kpi label="Points" value={data.n_used.toLocaleString()} sub={data.sampled ? `of ${data.n_total.toLocaleString()}` : 'all'} accent />
              <Kpi label="KL divergence" value={data.kl.toFixed(2)} sub="lower = tighter" />
              <Kpi label="Perplexity" value={Math.round(data.perplexity)} sub="neighbourhood size" />
              <Kpi label="Time" value={`${data.seconds}s`} sub={data.engine} />
            </div>
            <div className="dim" style={{ fontSize: 'var(--fs-meta)', marginTop: 8 }}>Input: {data.source}</div>
          </Card>
        )}
        <Notice kind="info" title="Reading a t-SNE map">
          Nearby points are similar. Cluster sizes and the distances between clusters are not meaningful - confirm structure with PCA.
        </Notice>
        <GroupsPanel />
      </div>
      <div className="mv-main">
        {stale && <StaleBar onRun={run} />}
        {!data ? (
          <Card className="plot-card" style={{ flex: 1 }} busy={busy ? 'Running t-SNE…' : null}>
            <EmptyState icon={<Waypoints size={26} />} title="t-SNE neighbour embedding">
              A non-linear 2-D map that keeps similar observations close together - great for spotting subgroups PCA cannot separate linearly.
            </EmptyState>
          </Card>
        ) : (
          <div style={{ flex: 1, minHeight: 0, display: 'flex' }}>
            <div style={{ flex: 1, display: 'flex', minWidth: 0 }}>
              <ScoreMap
                model="tsne" stamp={stamp} coords={data.coords} axes={['t-SNE 1', 't-SNE 2']} labels={data.labels}
                colorBy={st.colorBy} onColorBy={(v: string | null) => set({ colorBy: v })} comps={[0, 1]} title="t-SNE map" sub={data.sampled ? `Random sample of ${data.n_used.toLocaleString()} observations` : undefined}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
