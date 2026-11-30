import { useId } from 'react'

type ScanMode = 'original' | 'segmentation' | 'gradcam'

interface MRIScanImageProps {
  mode: ScanMode
  src?: string
  alt?: string
  className?: string
}

export default function MRIScanImage({ mode, src, alt, className = '' }: MRIScanImageProps) {
  const uid = useId().replace(/:/g, '')

  if (src) {
    return (
      <img
        src={src}
        alt={alt ?? mode}
        className={`h-full w-full object-contain ${className}`}
      />
    )
  }

  const ids = {
    skull: `skull-${uid}`,
    brain: `brain-${uid}`,
    tumor: `tumor-${uid}`,
    heat: `heat-${uid}`,
    noise: `noise-${uid}`,
  }

  return (
    <svg
      viewBox="0 0 400 400"
      className={`h-full w-full ${className}`}
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-label="Placeholder brain MRI illustration"
    >
      <defs>
        <radialGradient id={ids.skull} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#1a1a2e" />
          <stop offset="70%" stopColor="#0d0d18" />
          <stop offset="100%" stopColor="#050508" />
        </radialGradient>
        <radialGradient id={ids.brain} cx="45%" cy="48%" r="40%">
          <stop offset="0%" stopColor="#4a4a5a" />
          <stop offset="60%" stopColor="#2a2a3a" />
          <stop offset="100%" stopColor="#1a1a28" />
        </radialGradient>
        <radialGradient id={ids.tumor} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.9" />
          <stop offset="100%" stopColor="#0891b2" stopOpacity="0.4" />
        </radialGradient>
        <radialGradient id={ids.heat} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#ef4444" stopOpacity="0.95" />
          <stop offset="50%" stopColor="#f59e0b" stopOpacity="0.7" />
          <stop offset="100%" stopColor="#22c55e" stopOpacity="0.2" />
        </radialGradient>
        <filter id={ids.noise}>
          <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="4" stitchTiles="stitch" />
          <feColorMatrix type="saturate" values="0" />
          <feBlend in="SourceGraphic" mode="multiply" />
        </filter>
      </defs>

      <rect width="400" height="400" fill="#080810" />

      <ellipse cx="200" cy="200" rx="175" ry="185" fill={`url(#${ids.skull})`} />
      <ellipse
        cx="200"
        cy="200"
        rx="155"
        ry="165"
        fill={`url(#${ids.brain})`}
        filter={`url(#${ids.noise})`}
        opacity="0.85"
      />

      <path d="M120 180 Q160 160 200 175 Q240 160 280 180" stroke="#3a3a4a" strokeWidth="1" fill="none" opacity="0.5" />
      <path d="M110 210 Q150 195 200 205 Q250 195 290 210" stroke="#3a3a4a" strokeWidth="1" fill="none" opacity="0.4" />
      <path d="M115 240 Q160 225 200 235 Q240 225 285 240" stroke="#3a3a4a" strokeWidth="1" fill="none" opacity="0.35" />
      <path d="M130 160 Q200 140 270 160" stroke="#2a2a3a" strokeWidth="0.8" fill="none" opacity="0.3" />
      <path d="M125 270 Q200 255 275 270" stroke="#2a2a3a" strokeWidth="0.8" fill="none" opacity="0.3" />

      <ellipse cx="175" cy="195" rx="12" ry="18" fill="#0a0a12" opacity="0.7" />
      <ellipse cx="225" cy="195" rx="12" ry="18" fill="#0a0a12" opacity="0.7" />

      <ellipse cx="218" cy="188" rx="28" ry="32" fill="#2a2a35" opacity="0.6" />

      {mode === 'segmentation' && (
        <>
          <ellipse cx="218" cy="188" rx="32" ry="36" fill={`url(#${ids.tumor})`} opacity="0.75" />
          <ellipse cx="218" cy="188" rx="32" ry="36" fill="none" stroke="#22d3ee" strokeWidth="2" opacity="0.9" />
        </>
      )}

      {mode === 'gradcam' && (
        <>
          <ellipse cx="218" cy="188" rx="55" ry="60" fill={`url(#${ids.heat})`} opacity="0.65" />
          <ellipse cx="218" cy="188" rx="35" ry="40" fill="#ef4444" opacity="0.5" />
          <ellipse cx="218" cy="188" rx="20" ry="24" fill="#ef4444" opacity="0.8" />
        </>
      )}

      <rect width="400" height="400" fill={`url(#${ids.brain})`} opacity="0.05" filter={`url(#${ids.noise})`} />
    </svg>
  )
}
