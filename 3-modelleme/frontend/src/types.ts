export type ViewPresetKey = 'front' | 'right_45' | 'right_90' | 'left_45' | 'left_90' | 'bottom'

export type ComparisonMode = 'single' | 'side_by_side' | 'curtain'

export interface NoseToolSpec {
  key: string
  label: string
  description: string
  reference_view: ViewPresetKey
  reference_views_label: string
  unit: 'mm' | 'derece' | '%'
  min: number
  max: number
  step: number
  default: number
  tier: 'temel' | 'ek'
}

export interface PhotoValidation {
  slot: string
  valid: boolean
  usable: boolean
  width?: number
  height?: number
  yaw_deg?: number
  pitch_deg?: number
  roll_deg?: number
  sharpness?: number
  brightness?: number
  face_ratio?: number
  errors: string[]
  warnings: string[]
  source_type?: string
  preview_data_url?: string
}

export interface MorphMeta {
  render_vertex_count: number
  active_vertex_count: number
  channels: string[]
}

export type Landmarks3DMM = Record<string, [number, number, number]>

export interface SessionSummary {
  session_id: string
  person_label: string
  created_at: number
  elapsed_seconds: number
  device_used: string
  views_used: string[]
  video_frames_used: number
  detected_deviation_mm: number
  photo_validations: Record<string, PhotoValidation>
  global_warnings: string[]
  original_glb_url: string
  morph_bin_url: string
  morph_meta: MorphMeta
  landmarks_3d_mm: Landmarks3DMM
  tools: NoseToolSpec[]
}

export interface MetricPair {
  before: number
  after: number
  unit: string
  label: string
}

export interface ClinicalMeasurements {
  nasofrontalAngle: MetricPair
  nasolabialAngle: MetricPair
  tipProjection: MetricPair
  noseLength: MetricPair
  alarBaseWidth: MetricPair
  tipWidth: MetricPair
  bridgeWidth: MetricPair
  columellaShow: MetricPair
  midlineDeviation: MetricPair
}

export interface StandardViewPreset {
  key: ViewPresetKey
  label: string
  shortAngle: string
  yawDeg: number
  pitchDeg: number
  distance: number
  targetY: number
}

export const STANDARD_VIEWS: StandardViewPreset[] = [
  { key: 'front', label: 'Ön', shortAngle: '0°', yawDeg: 0, pitchDeg: 0, distance: 0.75, targetY: -0.012 },
  { key: 'right_45', label: 'Sağ Çapraz', shortAngle: '+45°', yawDeg: 45, pitchDeg: -2, distance: 0.75, targetY: -0.012 },
  { key: 'right_90', label: 'Sağ Profil', shortAngle: '+90°', yawDeg: 90, pitchDeg: 0, distance: 0.75, targetY: -0.010 },
  { key: 'left_45', label: 'Sol Çapraz', shortAngle: '−45°', yawDeg: -45, pitchDeg: -2, distance: 0.75, targetY: -0.012 },
  { key: 'left_90', label: 'Sol Profil', shortAngle: '−90°', yawDeg: -90, pitchDeg: 0, distance: 0.75, targetY: -0.010 },
  { key: 'bottom', label: 'Alt', shortAngle: 'Bazal', yawDeg: 0, pitchDeg: -50, distance: 0.56, targetY: -0.004 },
]
