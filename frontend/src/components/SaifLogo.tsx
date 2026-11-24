import onLight from '../assets/sweden-ai-factory-on-light.webp'
import onDark from '../assets/sweden-ai-factory-on-dark.webp'

/** The Sweden AI Factory logo in the version for the current theme (dark lettering on light, white on dark). */
export default function SaifLogo({ height = 28 }: { height?: number }) {
  return (
    <span className="saif-logo" style={{ height }}>
      <img className="on-light" src={onLight} alt="Sweden AI Factory" style={{ height }} />
      <img className="on-dark" src={onDark} alt="Sweden AI Factory" style={{ height }} />
    </span>
  )
}
