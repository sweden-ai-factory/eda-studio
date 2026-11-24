import { useRef } from 'react'
import { Activity, Clock3, EyeOff, Fingerprint, Tags, Target } from 'lucide-react'
import type { Role } from '../../lib/types'
import { Tip } from '../../components/ui'

export const ROLE_META: Record<Role, { label: string; color: string; icon: any; help: string }> = {
  feature: { label: 'Feature', color: 'var(--c1)', icon: Activity, help: 'Feature - a numeric input variable used by PCA, clustering, t-SNE and PLS.' },
  target: { label: 'Target', color: 'var(--c2)', icon: Target, help: 'Target (Y) - response variable. Predicted by PLS; shown in its own color in loading plots (passive by default).' },
  id: { label: 'ID', color: 'var(--text-2)', icon: Fingerprint, help: 'Identifier - labels observations in hover texts; usable for coloring and stratifying.' },
  group: { label: 'Group', color: 'var(--c4)', icon: Tags, help: 'Group - categorical variable for coloring and stratified plots. Enable one-hot to also use it as model input.' },
  time: { label: 'Time', color: 'var(--c7)', icon: Clock3, help: 'Time - x-axis for time series plots.' },
  excluded: { label: 'Excluded', color: 'var(--text-4)', icon: EyeOff, help: 'Excluded - ignored everywhere (still visible in the data table).' },
}

export const ROLE_ORDER: Role[] = ['feature', 'target', 'id', 'group', 'time', 'excluded']

export function RolePicker({ value, onChange, allowed }: { value: Role; onChange: (r: Role) => void; allowed?: Role[] }) {
  return (
    <div className="role-picker">
      {ROLE_ORDER.map((r) => (
        <RoleBtn key={r} role={r} on={value === r} disabled={allowed ? !allowed.includes(r) : false} onClick={() => onChange(r)} />
      ))}
    </div>
  )
}

function RoleBtn({ role, on, onClick, disabled }: { role: Role; on: boolean; onClick: () => void; disabled?: boolean }) {
  const ref = useRef<HTMLButtonElement>(null)
  const m = ROLE_META[role]
  const I = m.icon
  return (
    <>
      <button
        ref={ref}
        className={'rp' + (on ? ' on' : '')}
        style={on ? { color: m.color, ['--rc' as any]: m.color } : undefined}
        onClick={onClick}
        disabled={disabled}
        aria-label={m.label}
      >
        <I size={13} strokeWidth={2.3} />
      </button>
      <Tip anchor={ref} text={disabled ? `${m.label} - not available for this column type` : m.help} />
    </>
  )
}

export function RoleChip({ role }: { role: Role }) {
  const m = ROLE_META[role]
  const I = m.icon
  return (
    <span className="chip" style={{ color: m.color }}>
      <I size={11} strokeWidth={2.4} /> {m.label}
    </span>
  )
}
