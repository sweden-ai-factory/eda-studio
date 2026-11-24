import { Check, Cpu, Lock } from 'lucide-react'
import { useApp } from '../../lib/store'
import { taskFor } from '../../lib/build'
import { PAGES, SECTIONS } from '../registry'
import './project.css'

export const ALL_IDS = PAGES.map((p) => p.id)
const REQUIRED = PAGES.filter((p) => p.optional === false).map((p) => p.id)

export const PRESETS: { id: string; label: string; desc: string; ids: string[] }[] = [
  { id: 'all', label: 'Everything', desc: 'All views and models', ids: ALL_IDS },
  {
    id: 'quick', label: 'Quick look', desc: 'Statistics, distributions, correlations, PCA',
    ids: ['setup', 'table', 'explore:stats', 'explore:dist', 'explore:corr', 'explore:missing', 'pca'],
  },
  {
    id: 'process', label: 'Process & time series', desc: 'Trends, relationships, PCA, clusters, PLS, forecasts',
    ids: ['setup', 'table', 'explore:stats', 'explore:dist', 'explore:ts', 'explore:corr', 'explore:scatter', 'pca', 'cluster', 'pls', 'predict', 'forecast'],
  },
  {
    id: 'structure', label: 'Find structure', desc: 'Multivariate patterns and groups',
    ids: ['setup', 'explore:stats', 'explore:dist', 'explore:corr', 'explore:pairs', 'pca', 'cluster', 'tsne'],
  },
]

export function normalize(ids: string[]): string[] {
  return ALL_IDS.filter((id) => ids.includes(id) || REQUIRED.includes(id))
}

export default function MethodChooser({ value, onChange }: { value: string[]; onChange: (ids: string[]) => void }) {
  const summary = useApp((s) => s.summary)
  const toggle = (id: string) => onChange(normalize(value.includes(id) ? value.filter((x) => x !== id) : [...value, id]))
  const activePreset = PRESETS.find((p) => normalize(p.ids).join() === normalize(value).join())?.id
  return (
    <div className="chooser">
      <div className="presets">
        {PRESETS.map((p) => (
          <button key={p.id} className={'preset' + (activePreset === p.id ? ' on' : '')} onClick={() => onChange(normalize(p.ids))}>
            <b>{p.label}</b>
            <span>{p.desc}</span>
          </button>
        ))}
      </div>
      {SECTIONS.map((sec) => {
        const pages = PAGES.filter((p) => p.section === sec && p.id !== 'overview')
        const allOn = pages.every((p) => value.includes(p.id))
        return (
          <div key={sec} className="chooser-sec">
            <div className="row" style={{ marginBottom: 10 }}>
              <div className="eyebrow grow">{sec === 'Explore' ? 'Univariate & bivariate EDA' : sec}</div>
              <button className="linkish" onClick={() => onChange(normalize(allOn ? value.filter((id) => !pages.some((p) => p.id === id)) : [...value, ...pages.map((p) => p.id)]))}>
                {allOn ? 'Deselect all' : 'Select all'}
              </button>
            </div>
            <div className="method-grid">
              {pages.map((p) => {
                const on = value.includes(p.id)
                const locked = p.optional === false
                const task = taskFor(p.id)
                const blocked = task && summary ? task.blocked(summary) : null
                return (
                  <button key={p.id} className={'method-tile' + (on ? ' on' : '') + (locked ? ' locked' : '')} onClick={() => !locked && toggle(p.id)} aria-pressed={on}>
                    <span className="mt-ic">{p.icon}</span>
                    <span className="mt-body">
                      <span className="mt-title">{p.title}</span>
                      <span className="mt-hint">{p.hint}</span>
                      {task && task.id !== 'explore:stats' && !blocked && <span className="mt-tag"><Cpu size={10} /> built automatically</span>}
                      {blocked && <span className="mt-tag warn">{blocked}</span>}
                    </span>
                    <span className="mt-check">{locked ? <Lock size={11} /> : on ? <Check size={12} strokeWidth={3} /> : null}</span>
                  </button>
                )
              })}
            </div>
          </div>
        )
      })}
    </div>
  )
}
