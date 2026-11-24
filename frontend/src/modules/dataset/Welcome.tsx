import { useEffect, useRef, useState } from 'react'
import { ArrowRight, FileSpreadsheet, Package, Play, Plus, Trash2 } from 'lucide-react'
import { api } from '../../lib/api'
import { beginImport, loadDemo, openData, openProject, openProjectPath } from '../../lib/actions'
import { useApp } from '../../lib/store'
import { timeAgo } from '../../lib/format'
import type { RecentItem } from '../../lib/types'
import { Button, IconButton } from '../../components/ui'
import { LicenseNotice } from '../../components/AboutDialog'
import SaifLogo from '../../components/SaifLogo'

export default function Welcome() {
  const recent = useApp((s) => s.recent)
  const summary = useApp((s) => s.summary)
  const go = useApp((s) => s.go)
  const [hover, setHover] = useState<number | null>(null)

  const openRecent = (r: RecentItem) => (r.kind === 'project' ? openProjectPath(r.path) : beginImport(r.path))
  const forget = async (r: RecentItem) => useApp.getState().setRecent(await api.del<RecentItem[]>(`/dataset/recent?path=${encodeURIComponent(r.path)}`))

  return (
    <div className="welcome">
      <div className="hero-disc-wrap">
        <div className="hero-disc" aria-hidden>
          <div className="ring">
            <ClusterScatter />
          </div>
        </div>
      </div>
      <div style={{ minWidth: 0 }}>
        <div className="eyebrow">Exploratory data analysis</div>
        <h2>What will your data tell you?</h2>
        <p className="lead">Pick a CSV or Excel table, choose the methods you need - EDA Studio builds the analysis for you.</p>
        <ol className="welcome-steps" aria-label="How it works">
          {['Choose data', 'Review roles', 'Pick methods', 'Explore results'].map((t, i) => (
            <li key={t} className={i === 0 ? 'on' : ''}>
              <b>{i + 1}</b> {t}
            </li>
          ))}
        </ol>
        <div className="actions">
          <Button variant="primary" icon={<Plus size={16} />} onClick={openData}>
            New project
          </Button>
          <Button icon={<Package size={16} />} onClick={openProject}>
            Open project
          </Button>
        </div>
        <div className="welcome-hint">
          or drop a file anywhere · no data at hand?{' '}
          <button className="linkish" onClick={() => loadDemo()}>
            Try the demo dataset
          </button>
        </div>
        {summary && (
          <button className="welcome-continue" onClick={() => go('overview')}>
            Continue with <b>{summary.title}</b>
            <span className="dim num">{summary.n_rows.toLocaleString()} rows · {summary.n_cols} columns</span>
            <ArrowRight size={14} />
          </button>
        )}
        <div className="eyebrow" style={{ marginBottom: 6 }}>Recent</div>
        {recent.length === 0 ? (
          <div className="muted" style={{ fontSize: 'var(--fs-body)', padding: '8px 0' }}>
            Files you open will show up here. Tip: press <span className="kbd">Ctrl + O</span> anytime.
          </div>
        ) : (
          <div className="plist">
            {recent.slice(0, 5).map((r, i) => (
              <div
                key={r.path}
                className={'plist-item' + (hover === i ? ' on' : '')}
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
                onClick={() => openRecent(r)}
                title={r.path}
              >
                {r.kind === 'project' ? <Package size={16} color="var(--text-3)" /> : <FileSpreadsheet size={16} color="var(--text-3)" />}
                <div className="txt">
                  <div className="nm">{r.kind === 'project' && r.title ? r.title : r.name}</div>
                  <div className="sub">
                    {r.kind === 'project' ? `Project${r.n_datasets ? ` · ${r.n_datasets} dataset${r.n_datasets === 1 ? '' : 's'}` : ''}` : 'Data file'}
                    {r.rows ? ` · ${r.rows.toLocaleString()} × ${r.cols}` : ''} · {timeAgo(r.opened)}
                  </div>
                </div>
                {hover === i && (
                  <IconButton
                    icon={<Trash2 size={13} />}
                    size="xs"
                    title="Remove from list"
                    onClick={(e) => {
                      e.stopPropagation()
                      forget(r)
                    }}
                  />
                )}
                <div className="pbtn">
                  <Play size={13} fill="currentColor" style={{ marginLeft: 2 }} />
                </div>
              </div>
            ))}
          </div>
        )}
        <div className="welcome-from">
          <SaifLogo height={26} />
        </div>
        <LicenseNotice compact onRead={() => useApp.getState().setAboutOpen(true)} />
      </div>
    </div>
  )
}

/** The first three chart colours of the theme as rgb triples. */
function dotColours(): number[][] {
  const cs = getComputedStyle(document.documentElement)
  return ['--c1', '--c2', '--c3'].map((n) => {
    const h = cs.getPropertyValue(n).trim().replace('#', '')
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) || 0)
  })
}

/** Three clusters of flat dots drifting around a principal axis - a score plot come alive. */
function ClusterScatter() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = ref.current
    if (!cv) return
    const ctx = cv.getContext('2d')!
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let raf = 0
    const rnd = (() => {
      let s = 7
      return () => ((s = (s * 16807) % 2147483647) / 2147483647)
    })()
    const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd())
    const centers = [
      [-0.32, 0.12, 0.16],
      [0.22, -0.2, 0.13],
      [0.18, 0.3, 0.1],
    ]
    const pts = Array.from({ length: 300 }, (_, i) => {
      const c = centers[i % 3]
      return { x: c[0] + gauss() * c[2], y: c[1] + gauss() * c[2] * 0.8, r: 0.6 + rnd() * 2.2, ph: rnd() * Math.PI * 2, heat: rnd() }
    })
    const draw = (t: number) => {
      const w = (cv.width = cv.clientWidth * devicePixelRatio)
      const h = (cv.height = cv.clientHeight * devicePixelRatio)
      ctx.clearRect(0, 0, w, h)
      const light = document.documentElement.dataset.theme === 'light'
      const dots = dotColours()
      const ang = t * 0.00004
      const ca = Math.cos(ang)
      const sa = Math.sin(ang)
      // principal axis
      ctx.strokeStyle = light ? 'rgba(34,34,34,0.28)' : 'rgba(236,239,239,0.3)'
      ctx.lineWidth = 1.2 * devicePixelRatio
      ctx.beginPath()
      ctx.moveTo(w / 2 - ca * w * 0.4, h / 2 - sa * w * 0.4 * 0.55)
      ctx.lineTo(w / 2 + ca * w * 0.4, h / 2 + sa * w * 0.4 * 0.55)
      ctx.stroke()
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i]
        const x = p.x * ca - p.y * sa
        const y = p.x * sa + p.y * ca
        const px = w / 2 + x * w * 0.9
        const py = h / 2 + y * h * 0.9
        const flick = 0.55 + 0.45 * Math.sin(t * 0.002 + p.ph)
        const hot = p.heat > 0.7
        const [cr, cg, cb] = dots[i % 3]
        ctx.fillStyle = `rgba(${cr},${cg},${cb},${0.45 + 0.55 * flick})`
        ctx.beginPath()
        ctx.arc(px, py, (0.9 + p.r * 0.7) * devicePixelRatio * (hot ? 1.5 : 1), 0, Math.PI * 2)
        ctx.fill()
      }
      if (!reduce) raf = requestAnimationFrame(draw)
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [])
  return <canvas ref={ref} />
}
