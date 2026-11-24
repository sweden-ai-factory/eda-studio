import { useEffect, useState } from 'react'
import { Check, ClipboardCopy, Scale } from 'lucide-react'
import { api } from '../lib/api'
import { notifyError, useApp } from '../lib/store'
import { AboutMark } from '@theme/Brand'
import SaifLogo from './SaifLogo'
import { Button, Modal, Segmented } from './ui'

interface About {
  name: string
  version: string
  copyright: string
  citation: string
  license: string
  third_party: { name: string; version: string; license: string; url: string }[]
}

/** The short license statement shown on the start page and at the top of the About dialog. */
export function LicenseNotice({ onRead, compact }: { onRead?: () => void; compact?: boolean }) {
  if (compact)
    return (
      <div className="license-note compact">
        <Scale size={13} />
        <span>
          Open source (Apache 2.0) by Benedikt Neyses, Sweden AI Factory.{' '}
          {onRead && <button className="linkish" onClick={onRead}>License and how to cite</button>}
        </span>
      </div>
    )
  return (
    <div className="license-note">
      <Scale size={15} />
      <div>
        <b>Open source under the Apache License 2.0: free to use, change and share, also commercially.</b>{' '}
        Created by Benedikt Neyses (Sweden AI Factory) with help from Claude (Anthropic). If you publish results obtained with EDA Studio, please cite it.
        <div className="dim" style={{ marginTop: 4 }}>
          Copyright 2026 Benedikt Neyses. Provided "as is", without warranty.
          {onRead && (
            <>
              {' '}
              <button className="linkish" onClick={onRead}>Read the license</button>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

/** About EDA Studio: license, how to cite, open-source components. */
export default function AboutDialog() {
  const setOpen = useApp((s) => s.setAboutOpen)
  const [about, setAbout] = useState<About | null>(null)
  const [tab, setTab] = useState<'license' | 'components'>('license')
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    api.get<About>('/about').then(setAbout).catch(notifyError)
  }, [])
  const copy = async () => {
    if (!about) return
    try {
      await navigator.clipboard.writeText(about.citation)
    } catch {
      const ta = document.createElement('textarea')
      ta.value = about.citation
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      ta.remove()
    }
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }
  return (
    <Modal
      title={
        <span className="row" style={{ gap: 12 }}>
          <AboutMark />
          <span>About EDA Studio {about ? <span className="dim" style={{ fontWeight: 700, fontSize: 'var(--fs-body)' }}>v{about.version}</span> : null}</span>
        </span>
      }
      onClose={() => setOpen(false)}
      width={760}
      footer={
        <>
          <SaifLogo height={26} />
          <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>{about?.copyright}</span>
          <div className="spacer" />
          <Button onClick={() => setOpen(false)}>Close</Button>
        </>
      }
    >
      <div className="about">
        <LicenseNotice />
        <div className="about-cite">
          <div className="grow">
            <div className="eyebrow" style={{ marginBottom: 4 }}>How to cite in publications</div>
            <div className="selectable" style={{ fontSize: 'var(--fs-body)', color: 'var(--text)' }}>{about?.citation ?? '…'}</div>
          </div>
          <Button size="sm" icon={copied ? <Check size={13} /> : <ClipboardCopy size={13} />} onClick={copy} disabled={!about}>{copied ? 'Copied' : 'Copy'}</Button>
        </div>
        <Segmented
          size="sm"
          value={tab}
          onChange={setTab}
          options={[
            { value: 'license', label: 'License' },
            { value: 'components', label: `Open-source components${about ? ` (${about.third_party.length})` : ''}` },
          ]}
        />
        {tab === 'license' ? (
          <pre className="about-text selectable">{about?.license ?? 'Loading…'}</pre>
        ) : (
          <div className="about-text" style={{ whiteSpace: 'normal' }}>
            <div className="muted" style={{ fontSize: 'var(--fs-meta)', marginBottom: 10 }}>
              EDA Studio bundles these components, each under its own license (full texts in THIRD-PARTY-NOTICES.txt in the program folder).
            </div>
            <table className="tbl">
              <thead><tr><th>Component</th><th>Version</th><th>License</th></tr></thead>
              <tbody>
                {(about?.third_party ?? []).map((c) => (
                  <tr key={c.name}><td>{c.name}</td><td className="num">{c.version}</td><td title={c.license}>{c.license}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </Modal>
  )
}
