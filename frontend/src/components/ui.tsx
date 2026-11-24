import { createPortal } from 'react-dom'
import { ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, Check, CheckCircle2, ChevronDown, Info, Play, RefreshCw, Search, SlidersHorizontal, X, XCircle } from 'lucide-react'
import { setHoveredToast, useApp } from '../lib/store'

/* ------------------------------------------------------------------ Card */
export function Card(props: {
  title?: ReactNode
  sub?: ReactNode
  actions?: ReactNode
  children?: ReactNode
  className?: string
  style?: React.CSSProperties
  flush?: boolean
  tight?: boolean
  busy?: string | null | false
}) {
  const cls = ['card', props.flush && 'flush', props.tight && 'tight', props.className].filter(Boolean).join(' ')
  return (
    <section className={cls} style={props.style}>
      {(props.title || props.actions) && (
        <div className="card-head" style={props.flush ? { padding: '16px 18px 0' } : undefined}>
          <div className="titles">
            {props.title && <div className="card-title">{props.title}</div>}
            {props.sub && <div className="card-sub">{props.sub}</div>}
          </div>
          {props.actions && <div className="card-actions">{props.actions}</div>}
        </div>
      )}
      {props.children}
      {props.busy ? <LoadingVeil label={props.busy} /> : null}
    </section>
  )
}

export function LoadingVeil({ label }: { label?: string }) {
  const [sec, setSec] = useState(0)
  useEffect(() => {
    const t0 = Date.now()
    const id = setInterval(() => setSec(Math.floor((Date.now() - t0) / 1000)), 500)
    return () => clearInterval(id)
  }, [])
  return (
    <div className="loading-veil">
      <div className="spinner lg" />
      <div>{label || 'Working…'}</div>
      {sec >= 3 && <div className="dim num" style={{ fontSize: 'var(--fs-meta)' }}>{sec}s</div>}
    </div>
  )
}

/* ------------------------------------------------------------------ Buttons */
type BtnProps = React.ButtonHTMLAttributes<HTMLButtonElement> & { icon?: ReactNode; variant?: 'primary' | 'ghost' | 'danger'; size?: 'sm'; busy?: boolean }
export function Button({ icon, variant, size, busy, children, className, ...rest }: BtnProps) {
  const cls = ['btn', variant, size, className].filter(Boolean).join(' ')
  return (
    <button className={cls} {...rest} disabled={rest.disabled || busy}>
      {busy ? <div className="spinner" style={{ width: 14, height: 14 }} /> : icon}
      {children}
    </button>
  )
}

export function IconButton({ icon, title, active, size, className, ...rest }: React.ButtonHTMLAttributes<HTMLButtonElement> & { icon: ReactNode; active?: boolean; size?: 'sm' | 'xs' }) {
  const ref = useRef<HTMLButtonElement>(null)
  return (
    <>
      <button ref={ref} className={['icon-btn', size, active && 'active', className].filter(Boolean).join(' ')} aria-label={title} {...rest}>
        {icon}
      </button>
      {title && <Tip anchor={ref} text={title} />}
    </>
  )
}

export function RunButton({ onClick, busy, label, sub, disabled, stale }: { onClick: () => void; busy?: boolean; label: string; sub?: ReactNode; disabled?: boolean; stale?: boolean }) {
  return (
    <div className="run-wrap">
      <span className="run-ring">
      <button className="run-btn" onClick={onClick} disabled={busy || disabled} aria-label={label}>
        {busy ? <div className="spinner" style={{ borderColor: 'color-mix(in srgb, currentColor 30%, transparent)', borderTopColor: 'currentColor', width: 22, height: 22 }} /> : stale ? <RefreshCw size={22} /> : <Play size={22} fill="currentColor" style={{ marginLeft: 3 }} />}
      </button>
      </span>
      <div style={{ minWidth: 0 }}>
        <div className="run-label">{busy ? 'Running…' : label}</div>
        {sub && <div className="run-sub">{sub}</div>}
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ Tooltip */
export function Tip({ anchor, text }: { anchor: React.RefObject<HTMLElement | null>; text: ReactNode }) {
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null)
  useEffect(() => {
    const el = anchor.current
    if (!el) return
    let t: any
    const enter = () => {
      t = setTimeout(() => {
        const r = el.getBoundingClientRect()
        setPos({ x: r.left + r.width / 2, y: r.bottom + 8 })
      }, 350)
    }
    const leave = () => {
      clearTimeout(t)
      setPos(null)
    }
    el.addEventListener('mouseenter', enter)
    el.addEventListener('mouseleave', leave)
    el.addEventListener('mousedown', leave)
    return () => {
      clearTimeout(t)
      el.removeEventListener('mouseenter', enter)
      el.removeEventListener('mouseleave', leave)
      el.removeEventListener('mousedown', leave)
    }
  }, [anchor])
  if (!pos) return null
  return createPortal(<TipBox x={pos.x} y={pos.y} text={text} />, document.body)
}

function TipBox({ x, y, text }: { x: number; y: number; text: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)
  const [style, setStyle] = useState<React.CSSProperties>({ left: x, top: y, opacity: 0 })
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const w = el.offsetWidth
    const h = el.offsetHeight
    let left = Math.min(Math.max(8, x - w / 2), window.innerWidth - w - 8)
    let top = y + h > window.innerHeight - 8 ? y - h - 44 : y
    setStyle({ left, top })
  }, [x, y])
  return (
    <div ref={ref} className="tip" style={style}>
      {text}
    </div>
  )
}

export function HelpTip({ text }: { text: ReactNode }) {
  const ref = useRef<HTMLSpanElement>(null)
  return (
    <>
      <span ref={ref} style={{ display: 'inline-flex', color: 'var(--text-4)', cursor: 'help' }}>
        <Info size={12} />
      </span>
      <Tip anchor={ref} text={text} />
    </>
  )
}

/* ------------------------------------------------------------------ Segmented */
export interface SegOption<T extends string> {
  value: T
  label?: ReactNode
  icon?: ReactNode
  title?: string
}
export function Segmented<T extends string>({ options, value, onChange, size }: { options: SegOption<T>[]; value: T; onChange: (v: T) => void; size?: 'sm' }) {
  return (
    <div className={['seg', size].filter(Boolean).join(' ')} role="tablist">
      {options.map((o) => (
        <button key={o.value} className={o.value === value ? 'on' : ''} onClick={() => onChange(o.value)} title={o.title} role="tab" aria-selected={o.value === value}>
          {o.icon}
          {o.label}
        </button>
      ))}
    </div>
  )
}

/* ------------------------------------------------------------------ Select */
export interface Opt {
  value: string
  label: string
  group?: string
  desc?: string
  icon?: ReactNode
  disabled?: boolean
}

function usePopover(open: boolean, trigger: React.RefObject<HTMLElement | null>, width?: number) {
  const [rect, setRect] = useState<DOMRect | null>(null)
  useLayoutEffect(() => {
    if (!open || !trigger.current) return
    const update = () => trigger.current && setRect(trigger.current.getBoundingClientRect())
    update()
    window.addEventListener('resize', update)
    window.addEventListener('scroll', update, true)
    return () => {
      window.removeEventListener('resize', update)
      window.removeEventListener('scroll', update, true)
    }
  }, [open, trigger])
  if (!rect) return null
  const w = Math.max(width ?? 0, rect.width, 200)
  const spaceBelow = window.innerHeight - rect.bottom
  const above = spaceBelow < 260 && rect.top > spaceBelow
  const left = Math.min(rect.left, window.innerWidth - w - 8)
  return above
    ? { left, bottom: window.innerHeight - rect.top + 6, width: w, maxHeight: Math.min(360, rect.top - 16) }
    : { left, top: rect.bottom + 6, width: w, maxHeight: Math.min(360, spaceBelow - 16) }
}

export function Select(props: {
  value: string | null | undefined
  options: Opt[]
  onChange: (v: string | null) => void
  placeholder?: string
  clearable?: boolean
  size?: 'sm'
  width?: number | string
  popWidth?: number
  disabled?: boolean
  icon?: ReactNode
  compact?: boolean
}) {
  const { value, options, onChange } = props
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const current = options.find((o) => o.value === value)
  return (
    <>
      <button
        ref={trigger}
        className={['select', props.size, open && 'open'].filter(Boolean).join(' ')}
        style={{ width: props.width }}
        onClick={() => !props.disabled && setOpen(!open)}
        disabled={props.disabled}
        type="button"
      >
        {props.icon}
        {props.compact ? <span className="val" /> : <span className={'val ' + (current ? '' : 'ph')}>{current ? current.label : props.placeholder ?? 'Select…'}</span>}
        {props.clearable && current && (
          <span
            className="clear"
            onClick={(e) => {
              e.stopPropagation()
              onChange(null)
            }}
          >
            <X size={12} />
          </span>
        )}
        <ChevronDown size={14} />
      </button>
      {open && (
        <OptionList
          trigger={trigger}
          options={options}
          selected={value ? [value] : []}
          onPick={(v) => {
            onChange(v)
            setOpen(false)
          }}
          onClose={() => setOpen(false)}
          width={props.popWidth}
        />
      )}
    </>
  )
}

export function MultiSelect(props: { values: string[]; options: Opt[]; onChange: (v: string[]) => void; placeholder?: string; max?: number; size?: 'sm'; width?: number | string; popWidth?: number }) {
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const label = props.values.length === 0 ? null : props.values.length <= 2 ? props.values.join(', ') : `${props.values.slice(0, 2).join(', ')} +${props.values.length - 2}`
  return (
    <>
      <button ref={trigger} className={['select', props.size, open && 'open'].filter(Boolean).join(' ')} style={{ width: props.width }} onClick={() => setOpen(!open)} type="button">
        <span className={'val ' + (label ? '' : 'ph')}>{label ?? props.placeholder ?? 'Select…'}</span>
        {props.values.length > 0 && <span className="chip accent" style={{ height: 18, padding: '0 6px' }}>{props.values.length}</span>}
        <ChevronDown size={14} />
      </button>
      {open && (
        <OptionList
          trigger={trigger}
          options={props.options}
          selected={props.values}
          multi
          width={props.popWidth}
          onPick={(v) => {
            const has = props.values.includes(v)
            if (!has && props.max && props.values.length >= props.max) return
            props.onChange(has ? props.values.filter((x) => x !== v) : [...props.values, v])
          }}
          onClose={() => setOpen(false)}
          footer={
            <div className="row" style={{ padding: '6px 4px 2px', borderTop: '1px solid var(--line)', marginTop: 4 }}>
              <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>
                {props.values.length} selected{props.max ? ` (max ${props.max})` : ''}
              </span>
              <div className="spacer" />
              <Button size="sm" variant="ghost" onClick={() => props.onChange([])}>
                Clear
              </Button>
              <Button size="sm" onClick={() => setOpen(false)}>
                Done
              </Button>
            </div>
          }
        />
      )}
    </>
  )
}

function OptionList(props: {
  trigger: React.RefObject<HTMLElement | null>
  options: Opt[]
  selected: string[]
  onPick: (v: string) => void
  onClose: () => void
  multi?: boolean
  width?: number
  footer?: ReactNode
}) {
  const pos = usePopover(true, props.trigger, props.width)
  const [q, setQ] = useState('')
  const [hl, setHl] = useState(0)
  const boxRef = useRef<HTMLDivElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase()
    return needle ? props.options.filter((o) => o.label.toLowerCase().includes(needle) || (o.group ?? '').toLowerCase().includes(needle)) : props.options
  }, [q, props.options])
  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (boxRef.current?.contains(e.target as Node) || props.trigger.current?.contains(e.target as Node)) return
      props.onClose()
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') props.onClose()
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [props])
  useEffect(() => setHl(0), [q])
  useEffect(() => {
    listRef.current?.querySelector('.hl')?.scrollIntoView({ block: 'nearest' })
  }, [hl])
  if (!pos) return null
  const showSearch = props.options.length > 7
  let lastGroup: string | undefined
  return createPortal(
    <div className="popover" ref={boxRef} style={pos}>
      {showSearch && (
        <div className="search">
          <div className="input-wrap">
            <Search size={13} />
            <input
              autoFocus
              className="input sm"
              placeholder="Search…"
              value={q}
              onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'ArrowDown') setHl((h) => Math.min(h + 1, filtered.length - 1))
                else if (e.key === 'ArrowUp') setHl((h) => Math.max(h - 1, 0))
                else if (e.key === 'Enter' && filtered[hl]) props.onPick(filtered[hl].value)
              }}
            />
          </div>
        </div>
      )}
      <div className="list" ref={listRef}>
        {filtered.length === 0 && <div className="empty">No matches</div>}
        {filtered.map((o, i) => {
          const header = o.group && o.group !== lastGroup ? <div className="grp">{o.group}</div> : null
          lastGroup = o.group
          const sel = props.selected.includes(o.value)
          return (
            <div key={o.value}>
              {header}
              <div
                className={['opt', i === hl && 'hl', sel && 'sel'].filter(Boolean).join(' ')}
                onMouseEnter={() => setHl(i)}
                onClick={() => !o.disabled && props.onPick(o.value)}
                style={o.disabled ? { opacity: 0.4, cursor: 'default' } : undefined}
              >
                {props.multi && (
                  <span className={'ms-check' + (sel ? ' on' : '')}>
                    {sel && <Check size={11} color="currentColor" strokeWidth={3} />}
                  </span>
                )}
                {o.icon}
                <span className="t">{o.label}</span>
                {o.desc && <span className="d">{o.desc}</span>}
                {!props.multi && sel && <Check size={13} />}
              </div>
            </div>
          )
        })}
      </div>
      {props.footer}
    </div>,
    document.body,
  )
}

/* ------------------------------------------------------------------ Toggle / Slider / Number */
export function Toggle({ checked, onChange, label, disabled, title }: { checked: boolean; onChange: (v: boolean) => void; label?: ReactNode; disabled?: boolean; title?: string }) {
  return (
    <label className={['toggle', checked && 'on', disabled && 'disabled'].filter(Boolean).join(' ')} title={title} onClick={(e) => { e.preventDefault(); !disabled && onChange(!checked) }}>
      <span className="track">
        <span className="knob" />
      </span>
      {label}
    </label>
  )
}

export function Slider({ label, value, min, max, step = 1, onChange, format, onCommit }: { label: ReactNode; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; format?: (v: number) => string; onCommit?: (v: number) => void }) {
  const p = ((value - min) / (max - min || 1)) * 100
  return (
    <div className="slider">
      <div className="top">
        <span>{label}</span>
        <span className="v">{format ? format(value) : value}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ ['--p' as any]: `${p}%` }}
        onChange={(e) => onChange(Number(e.target.value))}
        onMouseUp={(e) => onCommit?.(Number((e.target as HTMLInputElement).value))}
        onKeyUp={(e) => onCommit?.(Number((e.target as HTMLInputElement).value))}
      />
    </div>
  )
}

export function NumberInput({ value, onChange, min, max, step, width = 80, placeholder }: { value: number | null; onChange: (v: number | null) => void; min?: number; max?: number; step?: number; width?: number; placeholder?: string }) {
  const [txt, setTxt] = useState(value === null || value === undefined ? '' : String(value))
  useEffect(() => setTxt(value === null || value === undefined ? '' : String(value)), [value])
  const commit = () => {
    if (txt.trim() === '') return onChange(null)
    let v = Number(txt.replace(',', '.'))
    if (!Number.isFinite(v)) return setTxt(value === null ? '' : String(value))
    if (min !== undefined) v = Math.max(min, v)
    if (max !== undefined) v = Math.min(max, v)
    onChange(v)
    setTxt(String(v))
  }
  return <input className="input sm num" style={{ width }} value={txt} step={step} placeholder={placeholder} onChange={(e) => setTxt(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === 'Enter' && commit()} />
}

export function Field({ label, children, hint, help, style }: { label: ReactNode; children: ReactNode; hint?: ReactNode; help?: ReactNode; style?: React.CSSProperties }) {
  return (
    <div className="field" style={style}>
      <label>
        {label}
        {help && <HelpTip text={help} />}
      </label>
      {children}
      {hint && <div className="field-hint">{hint}</div>}
    </div>
  )
}

/* ------------------------------------------------------------------ Misc */
export function Notice({ kind = 'info', children, title }: { kind?: 'info' | 'warn' | 'good' | 'error'; children?: ReactNode; title?: ReactNode }) {
  const icon = kind === 'warn' ? <AlertTriangle size={15} /> : kind === 'good' ? <CheckCircle2 size={15} /> : kind === 'error' ? <XCircle size={15} /> : <Info size={15} />
  return (
    <div className={`notice ${kind}`}>
      {icon}
      <div style={{ minWidth: 0 }}>
        {title && <b>{title}</b>}
        {children && <div className={title ? 'sub' : ''}>{children}</div>}
      </div>
    </div>
  )
}

/** Result notes: the first one in full, the rest behind "Show N more notes". */
export function Notes({ items }: { items?: (string | null | undefined)[] }) {
  const [all, setAll] = useState(false)
  const list = (items || []).filter(Boolean) as string[]
  if (!list.length) return null
  const shown = all ? list : list.slice(0, 1)
  return (
    <div className="col" style={{ gap: 6 }}>
      {shown.map((n, i) => (
        <Notice key={i} kind="info">
          {n}
        </Notice>
      ))}
      {list.length > 1 && (
        <button className="linkish" style={{ alignSelf: 'flex-start', padding: '0 2px' }} onClick={() => setAll(!all)}>
          {all ? 'Show fewer notes' : `Show ${list.length - 1} more note${list.length > 2 ? 's' : ''}`}
        </button>
      )}
    </div>
  )
}

export function StaleBar({ onRun, text = 'Dataset settings changed since this result was computed.' }: { onRun: () => void; text?: string }) {
  return (
    <div className="stale">
      <RefreshCw size={15} />
      <span className="grow">{text}</span>
      <Button size="sm" variant="primary" onClick={onRun}>
        Re-run
      </Button>
    </div>
  )
}

export function Tile({ k, v, s, hero, accent, title }: { k: ReactNode; v: ReactNode; s?: ReactNode; hero?: boolean; accent?: boolean; title?: string }) {
  return (
    <div className={['tile', hero && 'hero', accent && 'accent'].filter(Boolean).join(' ')} title={title}>
      <div className="k">{k}</div>
      <div className="v">{v}</div>
      {s && <div className="s">{s}</div>}
    </div>
  )
}

export function Sparkline({ values, accent, height = 20, width }: { values?: number[]; accent?: boolean; height?: number; width?: number }) {
  if (!values || values.length === 0) return <span className="dim">–</span>
  const max = Math.max(...values, 1)
  const w = width ? Math.max(1, Math.floor(width / values.length) - 1) : 3
  return (
    <div className={['spark', accent && 'accent'].filter(Boolean).join(' ')} style={{ height }}>
      {values.map((v, i) => (
        <i key={i} style={{ height: `${Math.max(4, (v / max) * 100)}%`, width: w }} />
      ))}
    </div>
  )
}

export function EmptyState({ icon, title, children, action }: { icon: ReactNode; title: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty-state">
      <div className="ic">{icon}</div>
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action && <div style={{ marginTop: 8 }}>{action}</div>}
    </div>
  )
}

export function Modal({ title, sub, onClose, children, footer, width }: { title: ReactNode; sub?: ReactNode; onClose: () => void; children: ReactNode; footer?: ReactNode; width?: number }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    document.addEventListener('keydown', k)
    return () => document.removeEventListener('keydown', k)
  }, [onClose])
  return createPortal(
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" style={width ? { width: `min(${width}px, 100%)` } : undefined} role="dialog">
        <div className="modal-head">
          <div className="grow">
            <div className="modal-title">{title}</div>
            {sub && <div className="muted" style={{ fontSize: 'var(--fs-meta)' }}>{sub}</div>}
          </div>
          <IconButton icon={<X size={16} />} onClick={onClose} size="sm" title="Close (Esc)" />
        </div>
        <div className="modal-body">{children}</div>
        {footer && <div className="modal-foot">{footer}</div>}
      </div>
    </div>,
    document.body,
  )
}

export function Toasts() {
  const toasts = useApp((s) => s.toasts)
  const dismiss = useApp((s) => s.dismiss)
  return (
    <div className="toasts">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`} onMouseEnter={() => setHoveredToast(t.id)} onMouseLeave={() => setHoveredToast(null)}>
          <div className="ic">{t.kind === 'success' ? <CheckCircle2 size={16} /> : t.kind === 'error' ? <XCircle size={16} /> : t.kind === 'warn' ? <AlertTriangle size={16} /> : <Info size={16} />}</div>
          <div className="body">
            <div className="t">{t.title}</div>
            {t.detail && <div className="d">{t.detail}</div>}
            {t.action && (
              <Button
                size="sm"
                style={{ marginTop: 8 }}
                onClick={() => {
                  t.action!.run()
                  dismiss(t.id)
                }}
              >
                {t.action.label}
              </Button>
            )}
          </div>
          <IconButton icon={<X size={12} />} size="xs" onClick={() => dismiss(t.id)} />
        </div>
      ))}
    </div>
  )
}

export function KindBadge({ kind }: { kind: string }) {
  const short = { numeric: 'num', categorical: 'cat', datetime: 'time', text: 'text' }[kind] ?? kind
  return <span className={`badge kind-${kind}`}>{short}</span>
}

export interface Choice<T extends string> { value: T; title: ReactNode; desc?: ReactNode; badge?: string; icon?: ReactNode; disabled?: boolean }

/** A short list of options with a one-line explanation each (for choices that need explaining, e.g. which model to use). */
export function ChoiceCards<T extends string>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: Choice<T>[] }) {
  return (
    <div className="choices" role="radiogroup">
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={o.value === value} disabled={o.disabled}
          className={'choice' + (o.value === value ? ' on' : '')} onClick={() => !o.disabled && onChange(o.value)}>
          <span className="choice-dot" />
          <span className="choice-body">
            <span className="choice-title">
              {o.icon}
              {o.title}
              {o.badge && <span className="choice-badge">{o.badge}</span>}
            </span>
            {o.desc && <span className="choice-desc">{o.desc}</span>}
          </span>
        </button>
      ))}
    </div>
  )
}

/* ------------------------------------------------------------------ Menus and popovers */
function useDismiss(box: React.RefObject<HTMLElement | null>, trigger: React.RefObject<HTMLElement | null>, onClose: () => void) {
  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node
      if (box.current?.contains(t) || trigger.current?.contains(t)) return
      // clicks inside nested popovers (e.g. a Select inside an options panel) are portalled elsewhere
      if ((t as HTMLElement).closest?.('.popover')) return
      onClose()
    }
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [box, trigger, onClose])
}

export interface MenuItem { label: string; icon?: ReactNode; hint?: string; onClick: () => void; disabled?: boolean }

/** A secondary button that opens a short list of commands (e.g. the File menu). */
export function MenuButton({ label, icon, items, title, width = 300 }: { label: ReactNode; icon?: ReactNode; items: (MenuItem | null)[]; title?: string; width?: number }) {
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  return (
    <>
      <button ref={trigger} className={'btn' + (open ? ' open' : '')} onClick={() => setOpen(!open)} title={title} type="button" aria-haspopup="menu" aria-expanded={open}>
        {icon}
        {label}
        <ChevronDown size={13} />
      </button>
      {open && <MenuList trigger={trigger} items={items} width={width} onClose={() => setOpen(false)} />}
    </>
  )
}

function MenuList({ trigger, items, width, onClose }: { trigger: React.RefObject<HTMLElement | null>; items: (MenuItem | null)[]; width: number; onClose: () => void }) {
  const pos = usePopover(true, trigger, width)
  const box = useRef<HTMLDivElement>(null)
  useDismiss(box, trigger, onClose)
  if (!pos) return null
  return createPortal(
    <div className="popover ctx-menu" ref={box} style={{ ...pos, maxHeight: undefined }} role="menu">
      {items.map((it, i) =>
        it === null ? (
          <div key={i} className="ctx-sep" />
        ) : (
          <div
            key={i}
            role="menuitem"
            className="opt"
            style={it.disabled ? { opacity: 0.4, cursor: 'default' } : undefined}
            onClick={() => {
              if (it.disabled) return
              onClose()
              it.onClick()
            }}
          >
            {it.icon}
            <span className="t">{it.label}</span>
            {it.hint && <span className="d">{it.hint}</span>}
          </div>
        ),
      )}
    </div>,
    document.body,
  )
}

/** A small "Options" button holding secondary controls of a toolbar; shows how many differ from the defaults. */
export function OptionsPopover({ children, changed = 0, label = 'Options', width = 300 }: { children: ReactNode; changed?: number; label?: string; width?: number }) {
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  return (
    <>
      <button ref={trigger} className={'btn sm' + (open ? ' open' : '')} onClick={() => setOpen(!open)} type="button" aria-expanded={open}>
        <SlidersHorizontal size={13} />
        {label}
        {changed > 0 && <span className="opt-count num">{changed}</span>}
      </button>
      {open && <OptionsPanel trigger={trigger} width={width} onClose={() => setOpen(false)}>{children}</OptionsPanel>}
    </>
  )
}

function OptionsPanel({ trigger, width, onClose, children }: { trigger: React.RefObject<HTMLElement | null>; width: number; onClose: () => void; children: ReactNode }) {
  const pos = usePopover(true, trigger, width)
  const box = useRef<HTMLDivElement>(null)
  useDismiss(box, trigger, onClose)
  if (!pos) return null
  return createPortal(
    <div className="popover options-pop" ref={box} style={{ ...pos, maxHeight: undefined }}>
      {children}
    </div>,
    document.body,
  )
}

/**
 * Settings that fold into a one-line summary once a result exists, so the result is the first thing on the page.
 * `summary` is a short list of the chosen values; "Change" opens the full settings again.
 */
export function SettingsFold({ folded, summary, onUnfold, children, title = 'Settings' }: { folded: boolean; summary: ReactNode[]; onUnfold: () => void; children?: ReactNode; title?: string }) {
  if (!folded) return <>{children}</>
  return (
    <div className="settings-fold">
      <span className="settings-fold-k">{title}</span>
      <span className="settings-fold-v">
        {summary.filter((x) => x !== null && x !== undefined && x !== false && x !== '').map((x, i) => (
          <span key={i}>{x}</span>
        ))}
      </span>
      <button className="linkish" onClick={onUnfold}>
        Change
      </button>
    </div>
  )
}

/** A one-line message with its details behind a "Show" toggle. */
export function Expandable({ kind = 'info', title, children, count }: { kind?: 'info' | 'warn' | 'good' | 'error'; title: ReactNode; children?: ReactNode; count?: number }) {
  const [open, setOpen] = useState(false)
  const icon = kind === 'warn' ? <AlertTriangle size={15} /> : kind === 'good' ? <CheckCircle2 size={15} /> : kind === 'error' ? <XCircle size={15} /> : <Info size={15} />
  return (
    <div className={`notice ${kind}`}>
      {icon}
      <div style={{ minWidth: 0, flex: 1 }}>
        <div className="row" style={{ gap: 10, alignItems: 'baseline' }}>
          <b className="grow" style={{ minWidth: 0 }}>{title}</b>
          {children && (
            <button className="linkish" onClick={() => setOpen(!open)}>
              {open ? 'Hide' : count ? `Show ${count}` : 'Show'}
            </button>
          )}
        </div>
        {open && <div className="sub" style={{ marginTop: 6 }}>{children}</div>}
      </div>
    </div>
  )
}

/** Names as a short list: the first few, then "and N more". */
export function NameList({ names, max = 6 }: { names: string[]; max?: number }) {
  const [all, setAll] = useState(false)
  const shown = all ? names : names.slice(0, max)
  return (
    <>
      {shown.join(', ')}
      {names.length > max && !all && (
        <>
          {' '}
          <button className="linkish" onClick={() => setAll(true)}>
            and {names.length - max} more
          </button>
        </>
      )}
    </>
  )
}

/** Text tabs with an underline for switching views of one page; `more` items go into a "More" menu. */
export function PageTabs<T extends string>({ options, value, onChange, more }: { options: SegOption<T>[]; value: T; onChange: (v: T) => void; more?: SegOption<T>[] }) {
  const moreOn = more?.find((o) => o.value === value)
  return (
    <div className="page-tabs" role="tablist">
      {options.map((o) => (
        <button key={o.value} role="tab" aria-selected={o.value === value} className={o.value === value ? 'on' : ''} onClick={() => onChange(o.value)} title={o.title}>
          {o.icon}
          {o.label}
        </button>
      ))}
      {more && more.length > 0 && <MoreTab items={more} on={moreOn} onChange={onChange} />}
    </div>
  )
}

function MoreTab<T extends string>({ items, on, onChange }: { items: SegOption<T>[]; on?: SegOption<T>; onChange: (v: T) => void }) {
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  return (
    <>
      <button ref={trigger} role="tab" aria-selected={!!on} className={on ? 'on' : ''} onClick={() => setOpen(!open)}>
        {on ? on.label : 'More'}
        <ChevronDown size={13} />
      </button>
      {open && (
        <MenuList
          trigger={trigger}
          width={300}
          onClose={() => setOpen(false)}
          items={items.map((o) => ({ label: typeof o.label === 'string' ? o.label : o.value, icon: o.icon, onClick: () => onChange(o.value) }))}
        />
      )}
    </>
  )
}
