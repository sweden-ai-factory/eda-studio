import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, ArrowLeft, ArrowRight, Check, CheckCircle2, Hammer, MinusCircle, Rocket, Search, X } from 'lucide-react'
import { pushConfig, renameDataset } from '../../lib/actions'
import { BUILD_TASKS, runBuild, TaskState } from '../../lib/build'
import { saveDefaultEnabled, useApp } from '../../lib/store'
import type { ColumnConfig, Kind, Role } from '../../lib/types'
import { Button, IconButton, KindBadge, Sparkline, Tile, Toggle } from '../../components/ui'
import { BrandMark } from '@theme/Brand'
import { ROLE_META, ROLE_ORDER, RolePicker } from '../dataset/roles'
import { PAGES } from '../registry'
import MethodChooser, { ALL_IDS, normalize } from './MethodChooser'
import './project.css'

const ALLOWED: Record<Kind, Role[]> = {
  numeric: ['feature', 'target', 'id', 'group', 'time', 'excluded'],
  categorical: ['feature', 'target', 'id', 'group', 'excluded'],
  text: ['id', 'group', 'excluded'],
  datetime: ['feature', 'id', 'time', 'excluded'],
}

const STEPS = [
  { id: 'data', label: 'Data' },
  { id: 'roles', label: 'Roles' },
  { id: 'methods', label: 'Methods' },
  { id: 'build', label: 'Build' },
] as const

export default function Wizard() {
  const wizard = useApp((s) => s.wizard)!
  const setWizard = useApp((s) => s.setWizard)
  const enabled = useApp((s) => s.enabled)
  const [methods, setMethods] = useState<string[]>(normalize(enabled ?? ALL_IDS))
  const [remember, setRemember] = useState(false)
  const stepIdx = STEPS.findIndex((s) => s.id === wizard.step)
  const nOptional = methods.filter((id) => PAGES.find((p) => p.id === id)?.optional !== false).length

  const close = () => setWizard(null)
  const startBuild = () => {
    useApp.getState().setEnabled(methods.length === ALL_IDS.length ? null : methods)
    if (remember) saveDefaultEnabled(methods.length === ALL_IDS.length ? null : methods)
    setWizard({ step: 'build' })
  }

  const adding = useApp((s) => (s.workspace?.datasets.length ?? 1) > 1)
  const projectName = useApp((s) => s.projectName)
  return (
    <div className="wizard">
      <div className="wiz-head">
        <div className="row" style={{ gap: 12, width: 220 }}>
          <BrandMark />
          <div className="brand-text">
            <div className="brand-name">{adding ? 'New dataset' : 'New project'}</div>
            <div className="brand-sub">{adding ? projectName || 'EDA Studio' : 'EDA Studio'}</div>
          </div>
        </div>
        <div className="stepper">
          {STEPS.map((s, i) => (
            <div key={s.id} className="row" style={{ gap: 8 }}>
              {i > 0 && <div className={'step-line' + (i <= stepIdx ? ' done' : '')} />}
              <div className={'step' + (i < stepIdx ? ' done' : i === stepIdx ? ' on' : '')}>
                <span className="num">{i < stepIdx ? <Check size={14} strokeWidth={3} /> : i + 1}</span>
                {s.label}
              </div>
            </div>
          ))}
        </div>
        <div style={{ width: 220, display: 'flex', justifyContent: 'flex-end' }}>
          {wizard.step !== 'build' && <IconButton icon={<X size={16} />} title="Skip the wizard (all methods, nothing pre-built)" onClick={close} />}
        </div>
      </div>
      {wizard.step === 'roles' && <RolesStep />}
      {wizard.step === 'methods' && (
        <div className="wiz-body">
          <div className="wiz-inner">
            <div>
              <div className="eyebrow">Step 3 · Methods</div>
              <h2 className="wiz-title">What should this analysis include?</h2>
              <p className="wiz-lead">Pick a preset or individual methods. Only these appear in the sidebar; models marked “built automatically” are computed for you in the next step. You can change this any time via the Methods button.</p>
            </div>
            <MethodChooser value={methods} onChange={setMethods} />
          </div>
        </div>
      )}
      {wizard.step === 'build' && <BuildStep ids={methods} />}
      {wizard.step !== 'build' && (
        <div className="wiz-foot">
          {wizard.step === 'roles' ? (
            <span className="muted" style={{ fontSize: 'var(--fs-meta)' }}>Everything here can be refined later in Dataset setup.</span>
          ) : (
            <>
              <Button icon={<ArrowLeft size={14} />} onClick={() => setWizard({ step: 'roles' })}>Back</Button>
              <Toggle checked={remember} onChange={setRemember} label="Use this selection as my default" />
            </>
          )}
          <div className="spacer" />
          {wizard.step === 'roles' ? (
            <Button variant="primary" onClick={() => setWizard({ step: 'methods' })}>
              Choose methods <ArrowRight size={14} />
            </Button>
          ) : (
            <Button variant="primary" icon={<Hammer size={15} />} onClick={startBuild}>
              Build analysis · {nOptional} method{nOptional === 1 ? '' : 's'}
            </Button>
          )}
        </div>
      )}
    </div>
  )
}

/* ------------------------------------------------------------------ step 2: roles */
function RolesStep() {
  const summary = useApp((s) => s.summary)!
  const projectName = useApp((s) => s.projectName)
  const setProjectName = useApp((s) => s.setProjectName)
  const newProject = useApp((s) => (s.workspace?.datasets.length ?? 1) <= 1)
  const [title, setTitle] = useState(summary.title)
  const [q, setQ] = useState('')
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    summary.columns.forEach((x) => (c[x.config.role] = (c[x.config.role] || 0) + 1))
    return c
  }, [summary])
  const cols = summary.columns.filter((c) => !q || c.name.toLowerCase().includes(q.toLowerCase()))
  const setRole = (name: string, role: Role) => {
    const all = Object.fromEntries(summary.columns.map((c) => [c.name, c.config])) as Record<string, ColumnConfig>
    const cur = all[name]
    const patch: Partial<ColumnConfig> = { role }
    if (role === 'feature' && (cur.kind === 'categorical' || cur.kind === 'text')) patch.onehot = true
    if (role === 'excluded' || role === 'id') patch.onehot = false
    all[name] = { ...cur, ...patch }
    pushConfig(all)
  }
  const setOnehot = (name: string, v: boolean) => {
    const all = Object.fromEntries(summary.columns.map((c) => [c.name, c.config])) as Record<string, ColumnConfig>
    all[name] = { ...all[name], onehot: v }
    pushConfig(all)
  }
  return (
    <div className="wiz-body">
      <div className="wiz-inner">
        <div className="row" style={{ alignItems: 'flex-end', gap: 24 }}>
          <div className="grow">
            <div className="eyebrow">Step 2 · Roles</div>
            <h2 className="wiz-title">Tell EDA Studio what each column is</h2>
            <p className="wiz-lead">
              Roles were suggested automatically from “{summary.name}”. Mark what you want to predict as <b style={{ color: 'var(--accent)' }}>Target</b>, labels as <b>ID</b> and categories to compare as <b style={{ color: 'var(--c3)' }}>Group</b>.
            </p>
          </div>
          {newProject && (
            <div className="field" style={{ width: 300 }}>
              <label>Project name</label>
              <input className="input name-input" value={projectName} onChange={(e) => setProjectName(e.target.value)} placeholder="My analysis" />
            </div>
          )}
          <div className="field" style={{ width: 300 }}>
            <label>Dataset name</label>
            <input
              className="input name-input"
              value={title}
              maxLength={120}
              onChange={(e) => setTitle(e.target.value)}
              onBlur={async () => {
                const t = title.trim()
                if (!t) setTitle(summary.title)
                else if (t !== summary.title && !(await renameDataset(summary.id, t))) setTitle(summary.title)
              }}
              onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
            />
          </div>
        </div>
        <div className="card tight">
          <div className="tiles" style={{ gridTemplateColumns: 'repeat(6, minmax(0,1fr))' }}>
            <Tile hero k="Rows" v={summary.n_rows.toLocaleString()} s="observations" />
            <Tile hero k="Columns" v={summary.n_cols} s="variables" />
            {(['feature', 'target', 'group', 'id'] as Role[]).map((r) => (
              <Tile key={r} k={ROLE_META[r].label + 's'} v={counts[r] || 0} s={r === 'feature' ? 'model inputs' : r === 'target' ? 'to predict (PLS)' : r === 'group' ? 'for coloring' : 'labels'} accent={r === 'target' && !!counts[r]} />
            ))}
          </div>
          {!counts.target && (
            <div className="row" style={{ gap: 8, marginTop: 12, fontSize: 'var(--fs-meta)', color: 'var(--text-3)' }}>
              <AlertTriangle size={14} color="var(--warn)" /> No target yet - PLS regression needs at least one. Everything else works without.
            </div>
          )}
        </div>
        <div className="card">
          <div className="row" style={{ marginBottom: 12, gap: 16 }}>
            <div className="role-legend grow">
              {ROLE_ORDER.map((r) => {
                const I = ROLE_META[r].icon
                return (
                  <span key={r} style={{ color: ROLE_META[r].color }}>
                    <I size={13} /> <b>{ROLE_META[r].label}</b>
                  </span>
                )
              })}
            </div>
            <div className="input-wrap" style={{ width: 220 }}>
              <Search size={13} />
              <input className="input sm" placeholder="Find column…" value={q} onChange={(e) => setQ(e.target.value)} />
            </div>
          </div>
          <div className="roles-list">
            <div className="roles-row head">
              <span>Column</span>
              <span>Type</span>
              <span>Role</span>
              <span>Use as input</span>
              <span>Values</span>
            </div>
            {cols.map((c) => {
              const cat = c.config.kind === 'categorical' || c.config.kind === 'text'
              return (
                <div key={c.name} className="roles-row">
                  <span className="nm" title={c.name}>
                    <span className="role-dot" style={{ background: ROLE_META[c.config.role].color, display: 'inline-block', marginRight: 8 }} />
                    {c.name}
                  </span>
                  <span><KindBadge kind={c.config.kind} /></span>
                  <RolePicker value={c.config.role} onChange={(r) => setRole(c.name, r)} allowed={ALLOWED[c.config.kind]} />
                  <span>
                    {cat ? (
                      <Toggle checked={c.config.onehot} onChange={(v) => setOnehot(c.name, v)} disabled={c.config.role === 'excluded'} label={<span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>one-hot</span>} />
                    ) : (
                      <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>{c.config.role === 'feature' || c.config.role === 'target' ? 'numeric' : '–'}</span>
                    )}
                  </span>
                  <span className="row" style={{ gap: 8, minWidth: 0 }}>
                    {c.spark ? <Sparkline values={c.spark} accent={c.config.role === 'target'} /> : null}
                    <span className="dim" style={{ fontSize: 'var(--fs-meta)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      {c.top ? c.top.slice(0, 3).map(([k]) => k).join(' · ') : c.config.kind === 'datetime' ? `${String(c.min ?? '').slice(0, 10)} → ${String(c.max ?? '').slice(0, 10)}` : ''}
                      {c.missing ? ` · ${c.missing} missing` : ''}
                    </span>
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ step 4: build */
function BuildStep({ ids }: { ids: string[] }) {
  const setWizard = useApp((s) => s.setWizard)
  const go = useApp((s) => s.go)
  const tasks = BUILD_TASKS.filter((t) => ids.includes(t.id))
  const [states, setStates] = useState<Record<string, TaskState>>(() => Object.fromEntries(tasks.map((t) => [t.id, { status: 'pending' }])))
  const [finished, setFinished] = useState(false)
  const started = useRef(false)
  useEffect(() => {
    if (started.current) return
    started.current = true
    runBuild(ids, (id, st) => setStates((prev) => ({ ...prev, [id]: st }))).then(() => setFinished(true))
  }, [])
  const done = Object.values(states).filter((s) => s.status !== 'pending' && s.status !== 'running').length
  const ready = PAGES.filter((p) => ids.includes(p.id) && !tasks.some((t) => t.id === p.id) && p.optional !== false)
  const open = () => {
    setWizard(null)
    go('overview')
  }
  const icon = (st: TaskState) =>
    st.status === 'running' ? <div className="spinner" style={{ borderColor: 'color-mix(in srgb, currentColor 30%, transparent)', borderTopColor: 'currentColor', width: 16, height: 16 }} />
      : st.status === 'done' ? <CheckCircle2 size={17} />
      : st.status === 'error' ? <AlertTriangle size={17} />
      : st.status === 'skipped' ? <MinusCircle size={17} />
      : <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>…</span>
  return (
    <>
      <div className="wiz-body">
        <div className="wiz-inner" style={{ maxWidth: 820 }}>
          <div>
            <div className="eyebrow">Step 4 · Build</div>
            <h2 className="wiz-title">{finished ? 'Your analysis is ready' : 'Building your analysis…'}</h2>
            <p className="wiz-lead">{finished ? 'All selected models are computed. Open the overview to start exploring.' : 'Fitting the selected models with sensible defaults. You can change every setting afterwards.'}</p>
          </div>
          <div className="progress">
            <i style={{ width: `${tasks.length ? (done / tasks.length) * 100 : 100}%` }} />
          </div>
          <div className="build-list">
            {tasks.map((t) => {
              const st = states[t.id] ?? { status: 'pending' }
              return (
                <div key={t.id} className={'build-item ' + st.status}>
                  <span className="bi-ic">{icon(st)}</span>
                  <div className="grow">
                    <div className="bi-t">{t.label}</div>
                    <div className="bi-d">
                      {st.status === 'pending' ? 'Waiting' : st.status === 'running' ? 'Running…' : st.detail}
                      {st.status === 'skipped' ? ' - skipped' : ''}
                    </div>
                  </div>
                  {st.seconds !== undefined && <span className="dim num" style={{ fontSize: 'var(--fs-meta)' }}>{st.seconds.toFixed(1)}s</span>}
                </div>
              )
            })}
            {ready.length > 0 && (
              <div className="build-item done">
                <span className="bi-ic"><CheckCircle2 size={17} /></span>
                <div className="grow">
                  <div className="bi-t">{ready.length} interactive view{ready.length > 1 ? 's' : ''} ready</div>
                  <div className="bi-d">{ready.map((p) => p.title).join(' · ')}</div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
      <div className="wiz-foot" style={{ maxWidth: 892 }}>
        <div className="spacer" />
        {!finished && <span className="muted" style={{ fontSize: 'var(--fs-meta)' }}>You can keep this window open - it only takes a moment.</span>}
        <Button variant="primary" icon={<Rocket size={15} />} disabled={!finished} onClick={open}>
          Open analysis
        </Button>
      </div>
    </>
  )
}
