/* Identity of the open theme: the EDA Studio app mark (a scatter with its principal axis) on the accent colour. */

export function BrandMark({ height = 28 }: { height?: number }) {
  return (
    <span className="brand-mark" style={{ height }} role="img" aria-label="EDA Studio">
      <svg viewBox="0 0 24 24" width={height} height={height} aria-hidden>
        <rect width="24" height="24" rx="5" fill="var(--brand)" />
        <path d="M5.5 18L18.5 6.3" stroke="var(--on-accent)" strokeWidth="1.5" strokeLinecap="round" opacity="0.6" />
        <circle cx="8" cy="14.5" r="1.8" fill="var(--on-accent)" />
        <circle cx="11.7" cy="12.4" r="1.45" fill="var(--on-accent)" />
        <circle cx="15" cy="8.6" r="2" fill="var(--on-accent)" />
        <circle cx="10.6" cy="16.6" r="1.1" fill="var(--on-accent)" />
        <circle cx="16.8" cy="12" r="1.1" fill="var(--on-accent)" />
      </svg>
    </span>
  )
}

/** The mark in the About dialog. */
export const AboutMark = () => <BrandMark height={34} />
