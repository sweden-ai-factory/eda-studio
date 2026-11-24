import { useEffect, useMemo } from 'react'
import { isEnabled, usePageState, useApp } from '../../lib/store'
import { EmptyState, PageTabs } from '../../components/ui'
import { PAGES } from '../registry'
import { BarChart3 } from 'lucide-react'
import { numericVars, VarList } from '../common'
import StatsView from './StatsView'
import DistView from './DistView'
import TimeSeriesView from './TimeSeriesView'
import CorrView from './CorrView'
import ScatterView from './ScatterView'
import PairsView from './PairsView'
import CatView from './CatView'
import MissingView from './MissingView'
import './explore.css'

export interface ExploreState {
  variable: string | null
  tsVars: string[]
  pairVars: string[]
  transformed: boolean
}

export default function ExplorePage({ tab }: { tab: string }) {
  const enabled = useApp((s) => s.enabled)
  const go = useApp((s) => s.go)
  const tabs = PAGES.filter((p) => p.id.startsWith('explore:') && isEnabled(enabled, p.id))
  return (
    <div className="explore-shell">
      {tabs.length > 1 && <PageTabs value={'explore:' + tab} onChange={go} options={tabs.map((p) => ({ value: p.id, label: p.title, title: p.hint }))} />}
      <div className="explore-view">
        <ExploreView tab={tab} />
      </div>
    </div>
  )
}

function ExploreView({ tab }: { tab: string }) {
  const summary = useApp((s) => s.summary)!
  const vars = useMemo(() => numericVars(summary), [summary])
  const [st, set] = usePageState<ExploreState>('explore', { variable: null, tsVars: [], pairVars: [], transformed: false })

  // sensible defaults
  useEffect(() => {
    const names = vars.map((v) => v.name)
    const patch: Partial<ExploreState> = {}
    if (!st.variable || !names.includes(st.variable)) patch.variable = names[0] ?? null
    const ts = st.tsVars.filter((n) => names.includes(n))
    if (ts.length !== st.tsVars.length || ts.length === 0) patch.tsVars = ts.length ? ts : names.slice(0, 2)
    const pv = st.pairVars.filter((n) => names.includes(n))
    if (pv.length !== st.pairVars.length || pv.length === 0) {
      const targets = vars.filter((v) => v.config.role === 'target').map((v) => v.name)
      patch.pairVars = pv.length ? pv : [...names.filter((n) => !targets.includes(n)).slice(0, 4 - Math.min(targets.length, 2)), ...targets.slice(0, 2)]
    }
    if (Object.keys(patch).length) set(patch)
  }, [vars])

  const needsNumeric = ['dist', 'ts', 'scatter', 'pairs', 'corr', 'stats'].includes(tab)
  if (needsNumeric && vars.length === 0 && tab !== 'stats')
    return <EmptyState icon={<BarChart3 size={26} />} title="No numeric variables">Change column types or roles in Dataset setup.</EmptyState>

  const list = (multi: 'ts' | 'pairs' | null) =>
    multi === 'ts' ? (
      <VarList vars={vars} selected={st.tsVars} onSelect={(v) => set({ tsVars: v })} multi max={12} title="Series (pick up to 12)" />
    ) : multi === 'pairs' ? (
      <VarList vars={vars} selected={st.pairVars} onSelect={(v) => set({ pairVars: v })} multi max={10} title="Variables (2–10)" />
    ) : (
      <VarList vars={vars} selected={st.variable ? [st.variable] : []} onSelect={(v) => set({ variable: v[0] })} />
    )

  switch (tab) {
    case 'stats':
      return <StatsView st={st} set={set} />
    case 'dist':
      return (
        <div className="explore">
          {list(null)}
          {st.variable && <DistView variable={st.variable} st={st} set={set} />}
        </div>
      )
    case 'ts':
      return (
        <div className="explore">
          {list('ts')}
          <TimeSeriesView st={st} set={set} />
        </div>
      )
    case 'corr':
      return <CorrView st={st} set={set} />
    case 'scatter':
      return <ScatterView st={st} set={set} />
    case 'pairs':
      return (
        <div className="explore">
          {list('pairs')}
          <PairsView st={st} />
        </div>
      )
    case 'cat':
      return <CatView />
    case 'missing':
      return <MissingView />
    default:
      return null
  }
}
