/* Two plots side by side that can each be shown alone.
 *
 * Both panes stay mounted (zoom, lasso tools, 3-D rotation and the WebGL context survive), the grid columns
 * slide between 1fr/1fr and 1fr/0fr and the hidden pane fades out. Switch with the expand button in a plot's header.
 */
import type { ReactNode } from 'react'
import { Maximize2, Minimize2 } from 'lucide-react'
import { IconButton } from './ui'

export type PaneMode = 'both' | 'first' | 'second'

export function PanePair({ mode, first, second }: { mode: PaneMode; first: ReactNode; second: ReactNode }) {
  return (
    <div className={`pane-pair mode-${mode}`}>
      <div className="pane" aria-hidden={mode === 'second'}>{first}</div>
      <div className="pane" aria-hidden={mode === 'first'}>{second}</div>
    </div>
  )
}

/** Header button of one pane: show this plot alone, or go back to both. */
export function ExpandButton({ mode, which, onChange, name }: { mode: PaneMode; which: 'first' | 'second'; onChange: (m: PaneMode) => void; name: string }) {
  const solo = mode === which
  return (
    <IconButton
      size="sm"
      icon={solo ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
      title={solo ? 'Show both plots side by side' : `Show only the ${name}`}
      onClick={() => onChange(solo ? 'both' : which)}
    />
  )
}
