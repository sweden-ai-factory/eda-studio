import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, CheckCircle2, Filter, Info, Plus, ScanSearch, Search, ShieldAlert, Trash2, Wand2, X } from 'lucide-react'
import { api } from '../../lib/api'
import { pushConfig } from '../../lib/actions'
import { notify, notifyError, usePageState, useApp } from '../../lib/store'
import type { ColumnConfig, ColumnInfo, FilterEffect, FilterRule, GlobalConfig, Kind, Role, Summary } from '../../lib/types'
import { fmt, pct } from '../../lib/format'
import { Button, Card, ChoiceCards, Expandable, Field, HelpTip, IconButton, KindBadge, MultiSelect, Notice, PageTabs, Segmented, Select, Slider, Sparkline, Tile, Toggle } from '../../components/ui'
import { ROLE_META, ROLE_ORDER, RolePicker } from './roles'
import { OutlierDialog, OutlierScanDialog, OutliersCard, ruleText } from './Outliers'
import './setup.css'

const ALLOWED: Record<Kind, Role[]> = {
  numeric: ['feature', 'target', 'id', 'group', 'time', 'excluded'],
  categorical: ['feature', 'target', 'id', 'group', 'excluded'],
  text: ['id', 'group', 'excluded'],
  datetime: ['feature', 'id', 'time', 'excluded'],
}

const TRANSFORMS = [
  { value: 'none', label: 'None' },
  { value: 'log10', label: 'log₁₀(x)' },
  { value: 'ln', label: 'ln(x)' },
  { value: 'log1p', label: 'ln(1 + x)' },
  { value: 'sqrt', label: '√x' },
  { value: 'inverse', label: '1 / x' },
]

export default function SetupPage() {
  const summary = useApp((s) => s.summary)!
  const [saving, setSaving] = useState(false)

  const push = async (columns: Record<string, ColumnConfig>, global: Partial<GlobalConfig> = {}) => {
    setSaving(true)
    await pushConfig(columns, global)
    setSaving(false)
  }

  const allCols = () => Object.fromEntries(summary.columns.map((c) => [c.name, c.config])) as Record<string, ColumnConfig>
  const updateCols = (names: string[], patch: Partial<ColumnConfig> | ((c: ColumnInfo) => Partial<ColumnConfig>)) => {
    const cols = allCols()
    for (const n of names) {
      const info = summary.columns.find((c) => c.name === n)!
      const p = typeof patch === 'function' ? patch(info) : patch
      cols[n] = { ...cols[n], ...p }
    }
    return push(cols)
  }
  const setGlobal = (g: Partial<GlobalConfig>) => push(allCols(), g)
  const [outlierCol, setOutlierCol] = useState<string | null>(null)
  const [scan, setScan] = useState<{ only?: string[] } | null>(null)
  const [st, set] = usePageState<{ tab: 'columns' | 'prep' | 'rows' }>('setup', { tab: 'columns' })
  const nRules = summary.config.filters.filter((f) => f.enabled).length + summary.columns.filter((c) => c.config.outliers).length + (summary.n_excluded ? 1 : 0)

  return (
    <>
      <OverviewCard summary={summary} saving={saving} />
      <HealthLine summary={summary} updateCols={updateCols} onReviewOutliers={(cols) => setScan({ only: cols })} />
      <PageTabs
        value={st.tab}
        onChange={(v) => set({ tab: v })}
        options={[
          { value: 'columns', label: 'Columns & roles' },
          { value: 'prep', label: 'Preprocessing' },
          { value: 'rows', label: nRules ? `Filters & outliers · ${nRules}` : 'Filters & outliers' },
        ]}
      />
      {st.tab === 'columns' ? (
        <ColumnsCard summary={summary} updateCols={updateCols} onOutliers={setOutlierCol} />
      ) : st.tab === 'prep' ? (
        <div className="setup-narrow">
          <PreprocessCard config={summary.config} setGlobal={setGlobal} />
        </div>
      ) : (
        <div className="setup-rows">
          <FiltersCard summary={summary} setGlobal={setGlobal} />
          <OutliersCard onScan={() => setScan({})} onEdit={setOutlierCol} />
        </div>
      )}
      {scan && <OutlierScanDialog only={scan.only} onClose={() => setScan(null)} onEdit={(c) => { setScan(null); setOutlierCol(c) }} />}
      {outlierCol && <OutlierDialog column={outlierCol} onClose={() => setOutlierCol(null)} />}
    </>
  )
}

/* -------------------------------------------------------------- overview */
function OverviewCard({ summary, saving }: { summary: Summary; saving: boolean }) {
  const roles = useMemo(() => {
    const c: Record<string, number> = {}
    summary.columns.forEach((x) => (c[x.config.role] = (c[x.config.role] || 0) + 1))
    return c
  }, [summary])
  const m = summary.matrix
  return (
    <Card>
      <div className="row wrap" style={{ gap: 18, alignItems: 'stretch' }}>
        <div className="tiles grow" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(112px, 1fr))' }}>
          <Tile hero k="Rows" v={summary.n_active_rows.toLocaleString()} s={summary.n_active_rows !== summary.n_rows ? `of ${summary.n_rows.toLocaleString()}${summary.n_excluded ? ` · ${summary.n_excluded.toLocaleString()} excluded` : ' (filtered)'}` : 'observations'} />
          <Tile hero k="Columns" v={summary.n_cols} s="variables" />
          <Tile k="Features" v={(m.n_features ?? 0) + (m.n_onehot ?? 0)} s={m.n_onehot ? `${m.n_onehot} one-hot` : 'numeric inputs'} />
          <Tile k="Targets" v={roles.target || 0} s={summary.config.include_targets ? 'in model fit' : 'passive'} accent={!!roles.target} />
          <Tile k="IDs · Groups" v={`${roles.id || 0} · ${roles.group || 0}`} s="labels & strata" />
          <Tile k="Excluded" v={roles.excluded || 0} s="ignored" />
        </div>
        <div className="matrix-status">
          {m.ok ? (
            <>
              <div className="row" style={{ gap: 8 }}>
                <CheckCircle2 size={16} color="var(--good)" />
                <b>Ready for modelling</b>
                {saving && <div className="spinner" style={{ width: 13, height: 13 }} />}
              </div>
              <div className="muted num">
                {m.n_rows?.toLocaleString()} × {(m.n_features ?? 0) + (m.n_onehot ?? 0)} matrix · {scalingLabel(summary.config.scaling)}
              </div>
            </>
          ) : (
            <>
              <div className="row" style={{ gap: 8 }}>
                <AlertTriangle size={16} color="var(--warn)" />
                <b>Not ready for models</b>
              </div>
              <div className="muted">{m.error}</div>
              {m.hint && <div className="dim" style={{ fontSize: 'var(--fs-meta)' }}>{m.hint}</div>}
            </>
          )}
        </div>
      </div>
      {(summary.notes.length > 0 || (m.warnings?.length ?? 0) > 0) && (
        <div className="row wrap" style={{ gap: 8, marginTop: 14 }}>
          {[...summary.notes, ...(m.warnings ?? [])].map((n, i) => (
            <span key={i} className="note-pill">
              <Info size={12} /> {n}
            </span>
          ))}
        </div>
      )}
    </Card>
  )
}

const scalingLabel = (s: string) => ({ uv: 'unit variance scaled', pareto: 'Pareto scaled', center: 'mean-centred', none: 'unscaled' })[s] ?? s

/* -------------------------------------------------------------- columns */
function ColumnsCard({ summary, updateCols, onOutliers }: { summary: Summary; updateCols: (n: string[], p: any) => Promise<void>; onOutliers: (c: string) => void }) {
  const [q, setQ] = useState('')
  const [roleFilter, setRoleFilter] = useState<'all' | Role>('all')
  const [sel, setSel] = useState<string[]>([])
  const cols = summary.columns.filter(
    (c) => (roleFilter === 'all' || c.config.role === roleFilter) && (!q || c.name.toLowerCase().includes(q.toLowerCase())),
  )
  const counts = useMemo(() => {
    const r: Record<string, number> = { all: summary.columns.length }
    summary.columns.forEach((c) => (r[c.config.role] = (r[c.config.role] || 0) + 1))
    return r
  }, [summary])
  useEffect(() => setSel((s) => s.filter((n) => summary.columns.some((c) => c.name === n))), [summary.columns])

  const setRole = (names: string[], role: Role) =>
    updateCols(names, (c: ColumnInfo) => {
      const allowed = ALLOWED[c.config.kind].includes(role)
      if (!allowed) return {}
      const patch: Partial<ColumnConfig> = { role }
      if (role === 'feature' && (c.config.kind === 'categorical' || c.config.kind === 'text')) patch.onehot = true
      if (role === 'excluded' || role === 'id') patch.onehot = false
      return patch
    })

  const allSel = cols.length > 0 && cols.every((c) => sel.includes(c.name))
  const deleteDerived = async (name: string) => {
    try {
      useApp.getState().setSummary(await api.del<Summary>(`/dataset/derived?name=${encodeURIComponent(name)}`))
      notify('Column removed', name)
    } catch (e) {
      notifyError(e)
    }
  }

  return (
    <Card
      title="Columns"
      sub="Click an icon to set a column's role. Changes apply instantly."
      actions={
        <div className="input-wrap" style={{ width: 200 }}>
          <Search size={13} />
          <input className="input sm" placeholder="Find column…" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      }
      style={{ minWidth: 0 }}
    >
      <div className="row wrap" style={{ gap: 10, marginBottom: 12 }}>
        <Segmented
          size="sm"
          value={roleFilter}
          onChange={(v) => setRoleFilter(v as any)}
          options={[
            { value: 'all', label: `All ${counts.all}` },
            ...ROLE_ORDER.filter((r) => counts[r]).map((r) => ({ value: r, label: `${ROLE_META[r].label} ${counts[r]}` })),
          ]}
        />
      </div>
      {sel.length > 0 && (
        <div className="bulk-bar">
          <b>{sel.length} selected</b>
          <span className="muted">Set role:</span>
          {ROLE_ORDER.map((r) => {
            const I = ROLE_META[r].icon
            return (
              <Button key={r} size="sm" icon={<I size={13} color={ROLE_META[r].color} />} onClick={() => setRole(sel, r)}>
                {ROLE_META[r].label}
              </Button>
            )
          })}
          <div className="spacer" />
          <IconButton icon={<X size={13} />} size="sm" title="Clear selection" onClick={() => setSel([])} />
        </div>
      )}
      <div className="cols-scroll">
      <div className="cols-table">
        <div className="cols-row head">
          <span>
            <Check on={allSel} onClick={() => setSel(allSel ? [] : cols.map((c) => c.name))} />
          </span>
          <span>Column</span>
          <span>Type</span>
          <span>Role</span>
          <span>
            One-hot <HelpTip text="Expand a categorical column into 0/1 indicator columns so it can be used as a model input (features) or as a PLS-DA target." />
          </span>
          <span>Transform</span>
          <span className="r">Missing</span>
          <span className="r">Unique</span>
          <span>Distribution</span>
        </div>
        {cols.map((c) => (
          <ColumnRow
            key={c.name}
            c={c}
            selected={sel.includes(c.name)}
            onSelect={(v) => setSel(v ? [...sel, c.name] : sel.filter((x) => x !== c.name))}
            onRole={(r) => setRole([c.name], r)}
            onKind={(k) => updateCols([c.name], { kind: k, onehot: false, transform: 'none', role: ALLOWED[k].includes(c.config.role) ? c.config.role : k === 'text' ? 'excluded' : k === 'datetime' ? 'time' : 'group' })}
            onOnehot={(v) => updateCols([c.name], { onehot: v })}
            onTransform={(t) => updateCols([c.name], { transform: t })}
            onDelete={c.derived ? () => deleteDerived(c.name) : undefined}
            onOutliers={() => onOutliers(c.name)}
          />
        ))}
        {cols.length === 0 && <div className="muted" style={{ padding: 20, textAlign: 'center' }}>No columns match.</div>}
      </div>
      </div>
    </Card>
  )
}

function Check({ on, onClick }: { on: boolean; onClick: () => void }) {
  return (
    <span className={'cbox' + (on ? ' on' : '')} onClick={onClick} role="checkbox" aria-checked={on}>
      {on && <svg width="10" height="10" viewBox="0 0 12 12"><path d="M2 6.5L5 9.5L10 3" style={{ stroke: 'var(--on-accent)' }} strokeWidth="2.2" fill="none" strokeLinecap="round" strokeLinejoin="round" /></svg>}
    </span>
  )
}

function ColumnRow(props: {
  c: ColumnInfo
  selected: boolean
  onSelect: (v: boolean) => void
  onRole: (r: Role) => void
  onKind: (k: Kind) => void
  onOnehot: (v: boolean) => void
  onTransform: (t: any) => void
  onDelete?: () => void
  onOutliers: () => void
}) {
  const { c } = props
  const cfg = c.config
  const isCat = cfg.kind === 'categorical' || cfg.kind === 'text'
  const excluded = cfg.role === 'excluded'
  return (
    <div className={'cols-row' + (props.selected ? ' sel' : '') + (excluded ? ' excl' : '')}>
      <span>
        <Check on={props.selected} onClick={() => props.onSelect(!props.selected)} />
      </span>
      <span className="nm" title={c.name}>
        <span className="role-dot" style={{ background: ROLE_META[cfg.role].color }} />
        <span className="ellipsis">{c.name}</span>
        {c.derived && <span className="chip accent" style={{ height: 18 }}>app</span>}
        {c.constant && <span className="chip" style={{ height: 18 }}>constant</span>}
        {cfg.kind === 'numeric' && (cfg.outliers ? (
          <button className="chip accent outlier-chip" onClick={props.onOutliers} title={`Outliers: ${ruleText(cfg.outliers)} - click to edit`}>
            <ShieldAlert size={11} /> {cfg.outliers.action === 'remove' ? 'removed' : 'clipped'}
          </button>
        ) : (
          <IconButton icon={<ShieldAlert size={12} />} size="xs" className="outlier-btn" title="Outlier handling" onClick={props.onOutliers} />
        ))}
        {props.onDelete && <IconButton icon={<Trash2 size={12} />} size="xs" title="Delete app-created column" onClick={props.onDelete} />}
      </span>
      <span>
        <Select
          size="sm"
          value={cfg.kind}
          width={76}
          compact
          popWidth={170}
          icon={<KindBadge kind={cfg.kind} />}
          onChange={(v) => v && v !== cfg.kind && props.onKind(v as Kind)}
          options={[
            { value: 'numeric', label: 'Numeric', desc: c.detected === 'numeric' ? 'detected' : undefined },
            { value: 'categorical', label: 'Categorical', desc: c.detected === 'categorical' ? 'detected' : undefined },
            { value: 'datetime', label: 'Date / time', desc: c.detected === 'datetime' ? 'detected' : undefined },
            { value: 'text', label: 'Text', desc: c.detected === 'text' ? 'detected' : undefined },
          ]}
        />
      </span>
      <span>
        <RolePicker value={cfg.role} onChange={props.onRole} allowed={ALLOWED[cfg.kind]} />
      </span>
      <span>{isCat ? <Toggle checked={cfg.onehot} onChange={props.onOnehot} disabled={excluded} title={cfg.onehot ? `${c.unique} indicator columns` : 'Create indicator columns'} /> : <span className="dim">–</span>}</span>
      <span>
        {cfg.kind === 'numeric' ? (
          <Select size="sm" width={100} value={cfg.transform} options={TRANSFORMS} onChange={(v) => v && props.onTransform(v)} />
        ) : (
          <span className="dim">–</span>
        )}
      </span>
      <span className="r num">
        {c.missing > 0 ? (
          <span className="miss" title={`${c.missing.toLocaleString()} missing`}>
            <i style={{ width: `${Math.max(6, c.missing_frac * 100)}%` }} />
            {pct(c.missing_frac, c.missing_frac < 0.01 ? 1 : 0)}
          </span>
        ) : (
          <span className="dim">0</span>
        )}
      </span>
      <span className="r num muted">{c.unique.toLocaleString()}</span>
      <span className="dist">
        {cfg.kind === 'numeric' && c.spark ? (
          <span className="row" style={{ gap: 8 }}>
            <Sparkline values={c.spark} accent={cfg.role === 'target'} />
            <span className="dim num" style={{ fontSize: 'var(--fs-meta)' }}>
              {fmt(c.min as number)} – {fmt(c.max as number)}
            </span>
          </span>
        ) : c.top ? (
          <span className="dim ellipsis" style={{ fontSize: 'var(--fs-meta)' }}>
            {c.top.slice(0, 3).map(([k, v]) => `${k} (${v})`).join(' · ')}
          </span>
        ) : cfg.kind === 'datetime' ? (
          <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>
            {String(c.min ?? '').slice(0, 10)} → {String(c.max ?? '').slice(0, 10)}
          </span>
        ) : null}
      </span>
    </div>
  )
}

/* -------------------------------------------------------------- preprocessing */
function PreprocessCard({ config, setGlobal }: { config: GlobalConfig; setGlobal: (g: Partial<GlobalConfig>) => void }) {
  const [maxMiss, setMaxMiss] = useState(Math.round(config.max_missing_col * 100))
  useEffect(() => setMaxMiss(Math.round(config.max_missing_col * 100)), [config.max_missing_col])
  return (
    <Card title="Preprocessing" sub="Applied to all multivariate models">
      <div className="col" style={{ gap: 16 }}>
        <Field label="Scaling" help="All models are mean-centred first. Scaling decides how much each variable can weigh in PCA, PLS and clustering.">
          <ChoiceCards
            value={config.scaling}
            onChange={(v) => setGlobal({ scaling: v as any })}
            options={[
              { value: 'uv', title: 'Unit variance', badge: 'recommended', desc: 'Divides by the standard deviation - every variable weighs the same, whatever its unit.' },
              { value: 'pareto', title: 'Pareto', desc: 'Divides by √SD - large-variance variables keep some extra weight.' },
              { value: 'center', title: 'Centre only', desc: 'No scaling - for variables measured on the same scale.' },
              { value: 'none', title: 'None', desc: 'Raw values (PCA and PLS still centre internally).' },
            ]}
          />
        </Field>
        <Field label="Missing values" help="How gaps in model variables are handled. Imputation keeps all rows; dropping keeps only complete rows.">
          <Segmented
            size="sm"
            value={config.missing}
            onChange={(v) => setGlobal({ missing: v as any })}
            options={[
              { value: 'median', label: 'Impute median' },
              { value: 'mean', label: 'Impute mean' },
              { value: 'drop_rows', label: 'Drop rows' },
            ]}
          />
        </Field>
        <Slider label="Ignore variables with more missing than" value={maxMiss} min={5} max={100} step={5} format={(v) => `${v}%`} onChange={setMaxMiss} onCommit={(v) => setGlobal({ max_missing_col: v / 100 })} />
        <div className="col" style={{ gap: 10 }}>
          <div className="row">
            <Toggle checked={config.include_targets} onChange={(v) => setGlobal({ include_targets: v })} label="Include targets in PCA / clustering fit" />
            <HelpTip text="Off (recommended): targets are projected passively onto the model - they are shown in the loading plot in their own colour but do not shape the components. On: targets are treated as ordinary variables." />
          </div>
          <div className="row">
            <Toggle checked={config.onehot_drop_first} onChange={(v) => setGlobal({ onehot_drop_first: v })} label="One-hot: drop first level" />
            <HelpTip text="Reference coding: leaves out the first level of each one-hot encoded column (k-1 indicators)." />
          </div>
        </div>
      </div>
    </Card>
  )
}

/* -------------------------------------------------------------- filters */
const OPS_NUM = ['>', '>=', '<', '<=', '==', '!=', 'missing', 'not missing']
const OPS_CAT = ['in', 'not in', 'missing', 'not missing']
const OP_LABEL: Record<string, string> = { in: 'is one of', 'not in': 'is none of', missing: 'is missing', 'not missing': 'is not missing' }
/** the opposite condition: 'keep where x < 1' removes the same rows as 'remove where x >= 1', except rows where x is missing */
const OP_NOT: Record<string, FilterRule['op']> = { '<': '>=', '>=': '<', '>': '<=', '<=': '>', '==': '!=', '!=': '==', in: 'not in', 'not in': 'in' }

function FiltersCard({ summary, setGlobal }: { summary: Summary; setGlobal: (g: Partial<GlobalConfig>) => void }) {
  const filters = summary.config.filters
  const colOpts = summary.columns.map((c) => ({ value: c.name, label: c.name, desc: c.config.kind }))
  const kindOf = (name: string) => summary.columns.find((c) => c.name === name)?.config.kind ?? 'numeric'
  const save = (f: FilterRule[]) => setGlobal({ filters: f })
  const add = () => {
    const c = summary.columns.find((x) => x.config.role !== 'excluded') ?? summary.columns[0]
    const isNum = c.config.kind === 'numeric' || c.config.kind === 'datetime'
    save([...filters, { column: c.name, op: isNum ? '>' : 'in', value: isNum ? c.min ?? 0 : [], enabled: true, mode: 'keep' }])
  }
  const off = summary.n_rows - summary.n_active_rows
  return (
    <Card
      title="Row filters"
      sub={
        filters.length || summary.n_excluded
          ? `${summary.n_active_rows.toLocaleString()} of ${summary.n_rows.toLocaleString()} rows used in every analysis${off ? ` (${off.toLocaleString()} removed)` : ''}`
          : 'All rows are used'
      }
      actions={<Button size="sm" icon={<Plus size={13} />} onClick={add}>Add</Button>}
    >
      {filters.length === 0 ? (
        <div className="muted" style={{ fontSize: 'var(--fs-meta)' }}>
          <Filter size={12} style={{ verticalAlign: -2 }} /> Keep or remove rows in every analysis, e.g. one reactor, a time window or only the running state.
        </div>
      ) : (
        <div className="col" style={{ gap: 10 }}>
          {filters.map((f, i) => (
            <FilterRow
              key={i}
              f={f}
              kind={kindOf(f.column)}
              colOpts={colOpts}
              effect={summary.filter_effects?.[i]}
              onChange={(nf) => save(filters.map((x, j) => (j === i ? nf : x)))}
              onDelete={() => save(filters.filter((_, j) => j !== i))}
            />
          ))}
          {filters.length > 1 && (
            <div className="dim" style={{ fontSize: 'var(--fs-meta)' }}>A row is used only if it passes every active filter.</div>
          )}
        </div>
      )}
    </Card>
  )
}

function FilterEffectLine({ f, effect, onChange }: { f: FilterRule; effect?: FilterEffect; onChange: (f: FilterRule) => void }) {
  if (!effect) return null
  if (effect.error) return <div className="filter-effect warn">{effect.error}</div>
  const n = effect.n_removed
  const verb = f.enabled ? 'Removes' : 'Off - would remove'
  const inverse = OP_NOT[f.op]
  return (
    <div className={`filter-effect${f.enabled ? '' : ' off'}`}>
      {n ? `${verb} ${n.toLocaleString()} row${n === 1 ? '' : 's'}` : f.enabled ? 'Removes no rows' : 'Off'}
      {effect.n_missing > 0 && (
        <>
          {' '}- {effect.n_missing.toLocaleString()} of them only because <b>{f.column}</b> is missing
          <HelpTip text={`A missing value never satisfies "${f.op} ${f.value}", so keeping rows where the condition holds also drops the rows without a value.`} />
          {inverse && (
            <>
              {' '}
              <button
                className="linkish"
                onClick={() => onChange({ ...f, mode: 'remove', op: inverse })}
                title={`Same filter written as "Remove rows where ${f.column} ${OP_LABEL[inverse] ?? inverse} …" - rows without a value are then kept`}
              >
                Keep those rows
              </button>
            </>
          )}
        </>
      )}
    </div>
  )
}

function FilterRow({ f, kind, colOpts, effect, onChange, onDelete }: { f: FilterRule; kind: Kind; colOpts: any[]; effect?: FilterEffect; onChange: (f: FilterRule) => void; onDelete: () => void }) {
  const isNum = kind === 'numeric' || kind === 'datetime'
  const [levels, setLevels] = useState<[string, number][]>([])
  const [txt, setTxt] = useState(String(f.value ?? ''))
  useEffect(() => setTxt(Array.isArray(f.value) ? '' : String(f.value ?? '')), [f.value])
  useEffect(() => {
    if (isNum) return
    api.get<{ levels: [string, number][] }>(`/dataset/values?column=${encodeURIComponent(f.column)}`).then((r) => setLevels(r.levels)).catch(() => setLevels([]))
  }, [f.column, isNum])
  const ops = isNum ? OPS_NUM : OPS_CAT
  const needsValue = !['missing', 'not missing'].includes(f.op)
  const mode = f.mode ?? 'keep'
  return (
    <div className={`filter-row${f.enabled ? '' : ' off'}`}>
      <div className="filter-line">
        <Toggle checked={f.enabled} onChange={(v) => onChange({ ...f, enabled: v })} title={f.enabled ? 'Filter on - click to switch it off' : 'Filter off - click to apply it'} />
        <Segmented
          size="sm"
          value={mode}
          onChange={(m) => onChange({ ...f, mode: m })}
          options={[
            { value: 'keep', label: 'Keep', title: 'Keep only the rows where the condition holds' },
            { value: 'remove', label: 'Remove', title: 'Remove the rows where the condition holds' },
          ]}
        />
        <span className={`filter-where ${mode}`}>rows where</span>
        <div className="filter-col">
          <Select
            size="sm"
            value={f.column}
            options={colOpts}
            onChange={(v) => {
              if (!v) return
              const k = colOpts.find((o) => o.value === v)?.desc
              const num = k === 'numeric' || k === 'datetime'
              onChange({ ...f, column: v, op: num ? '>' : 'in', value: num ? 0 : [] })
            }}
          />
        </div>
        <Select size="sm" width={!needsValue ? 150 : isNum ? 76 : 112} value={f.op} options={ops.map((o) => ({ value: o, label: OP_LABEL[o] ?? o }))} onChange={(v) => v && onChange({ ...f, op: v as any })} />
        {needsValue &&
          (isNum ? (
            <input
              className="input sm filter-val"
              value={txt}
              placeholder={kind === 'datetime' ? '2026-01-31' : 'value'}
              onChange={(e) => setTxt(e.target.value)}
              onBlur={() => onChange({ ...f, value: kind === 'datetime' ? txt : Number(txt.replace(',', '.')) })}
              onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
            />
          ) : (
            <div className="filter-val">
              <MultiSelect
                size="sm"
                values={Array.isArray(f.value) ? f.value : []}
                options={levels.map(([k, n]) => ({ value: k, label: k, desc: n.toLocaleString() }))}
                onChange={(v) => onChange({ ...f, value: v })}
                placeholder="choose levels…"
              />
            </div>
          ))}
        <div className="spacer" />
        <IconButton icon={<Trash2 size={13} />} size="xs" title="Delete filter" onClick={onDelete} />
      </div>
      <div style={{ paddingLeft: 46 }}>
        <FilterEffectLine f={f} effect={effect} onChange={onChange} />
      </div>
    </div>
  )
}

/* -------------------------------------------------------------- health */
function HealthLine({ summary, updateCols, onReviewOutliers }: { summary: Summary; updateCols: (n: string[], p: any) => Promise<void>; onReviewOutliers: (cols: string[]) => void }) {
  const [items, setItems] = useState<any[] | null>(null)
  useEffect(() => {
    api.get<{ findings: any[] }>('/dataset/health').then((r) => setItems(r.findings)).catch(() => setItems([]))
  }, [summary.data_version])
  if (!items) return null
  const nWarn = items.filter((f) => f.level === 'warn').length
  const nTip = items.filter((f) => f.level !== 'warn' && f.level !== 'good').length
  const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`
  const title = nWarn || nTip
    ? `Data health: ${[nWarn && plural(nWarn, 'warning'), nTip && plural(nTip, 'tip')].filter(Boolean).join(' and ')}${nWarn ? ` - ${items.find((f) => f.level === 'warn')?.title}` : ''}`
    : 'Data health: no problems found'
  return (
    <Expandable kind={nWarn ? 'warn' : nTip ? 'info' : 'good'} title={title}>
      {items.length > 0 && (
        <div className="col" style={{ gap: 8 }}>
          {items.map((f, i) => (
            <Notice key={i} kind={f.level === 'warn' ? 'warn' : f.level === 'good' ? 'good' : 'info'} title={f.title}>
              <ClampText text={f.detail} />
              {f.action?.type === 'outliers' && (
                <div style={{ marginTop: 8 }}>
                  <Button size="sm" icon={<ScanSearch size={12} />} onClick={() => onReviewOutliers(f.action.columns)}>
                    Review outliers
                  </Button>
                </div>
              )}
              {f.action?.type === 'log' && f.action.columns?.length > 0 && (
                <div style={{ marginTop: 8 }}>
                  <Button size="sm" icon={<Wand2 size={12} />} onClick={() => updateCols(f.action.columns, { transform: 'log10' })}>
                    Apply log₁₀ to {f.action.columns.length}
                  </Button>
                </div>
              )}
            </Notice>
          ))}
        </div>
      )}
    </Expandable>
  )
}

/** Long details (e.g. lists of column names) are cut after a few lines. */
function ClampText({ text, max = 220 }: { text?: string; max?: number }) {
  const [all, setAll] = useState(false)
  if (!text) return null
  if (all || text.length <= max) return <>{text}</>
  return (
    <>
      {text.slice(0, text.lastIndexOf(' ', max) > max * 0.6 ? text.lastIndexOf(' ', max) : max)}…{' '}
      <button className="linkish" onClick={() => setAll(true)}>more</button>
    </>
  )
}
