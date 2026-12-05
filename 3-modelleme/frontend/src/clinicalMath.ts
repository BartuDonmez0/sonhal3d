import type { ClinicalMeasurements, Landmarks3DMM } from './types'

type Vec3 = [number, number, number]

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function norm(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2])
}

function angleDeg3Pt(a: Vec3, vertex: Vec3, c: Vec3): number {
  const u = sub(a, vertex)
  const v = sub(c, vertex)
  const nu = Math.max(norm(u), 1e-6)
  const nv = Math.max(norm(v), 1e-6)
  const dot = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (nu * nv)
  return (Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI
}

function angleSagittalYZ(a: Vec3, vertex: Vec3, c: Vec3): number {
  const u: Vec3 = [0, a[1] - vertex[1], a[2] - vertex[2]]
  const v: Vec3 = [0, c[1] - vertex[1], c[2] - vertex[2]]
  return angleDeg3Pt([vertex[0] + u[0], vertex[1] + u[1], vertex[2] + u[2]], vertex, [
    vertex[0] + v[0],
    vertex[1] + v[1],
    vertex[2] + v[2],
  ])
}

export function getTransformedLandmarksMM(
  base: Landmarks3DMM,
  sliders: Record<string, number>,
): Landmarks3DMM {
  const out: Landmarks3DMM = {}
  for (const [k, v] of Object.entries(base)) {
    out[k] = [v[0], v[1], v[2]]
  }

  const hump = sliders.dorsal_hump ?? 0
  const proj = sliders.tip_projection ?? 0
  const rotDeg = sliders.tip_rotation ?? 0
  const tipW = sliders.tip_width ?? 0
  const alarW = sliders.alar_base_width ?? 0
  const bridgeW = sliders.bridge_width ?? 0
  const radixH = sliders.radix_height ?? 0
  const noseLen = sliders.nose_length ?? 0
  const colShow = sliders.columella_show ?? 0
  const alarFlare = sliders.alar_flare ?? 0
  const devPct = sliders.deviation_fix ?? 0
  const supratip = sliders.supratip_break ?? 0

  // Radix height
  if (out.nasion) {
    out.nasion[1] += radixH * 0.18
    out.nasion[2] += radixH * 0.98
  }

  // Dorsal hump
  if (out.rhinion) {
    out.rhinion[1] += hump * 0.55
    out.rhinion[2] += hump * 0.83
  }
  if (out.lower_dorsum) {
    out.lower_dorsum[1] += hump * 0.45
    out.lower_dorsum[2] += hump * 0.72
  }
  if (out.supratip) {
    out.supratip[1] += supratip * 0.52
    out.supratip[2] += supratip * 0.85
  }

  // Tip projection + length + rotation around septal pivot
  const subnasale = out.subnasale ?? [0, -2, 81]
  const rhinion = out.rhinion ?? [0, 30, 83]
  const pivotY = 0.55 * subnasale[1] + 0.45 * rhinion[1]
  const pivotZ = subnasale[2] - 6.0
  const rad = (rotDeg * Math.PI) / 180.0
  const sa = Math.sin(rad)
  const cam1 = Math.cos(rad) - 1.0

  for (const tk of ['pronasale', 'infratip', 'columella_ant', 'columella_mid'] as const) {
    const p = out[tk]
    if (!p) continue
    const wRot = tk === 'columella_mid' ? 0.55 : 0.92
    const ay = p[1] - pivotY
    const az = p[2] - pivotZ
    p[1] += wRot * (az * sa + ay * cam1)
    p[2] += wRot * (-ay * sa + az * cam1)

    const wProj = tk === 'columella_mid' ? 0.4 : 1.0
    p[2] += proj * wProj
    p[1] += noseLen * -0.92 * wProj
    p[2] += noseLen * 0.39 * wProj
  }

  // Columella show
  if (out.columella_mid) {
    out.columella_mid[1] -= colShow * 0.94
    out.columella_mid[2] += colShow * 0.34
  }
  if (out.columella_ant) {
    out.columella_ant[1] -= colShow * 0.65
  }

  // Symmetrical widths
  if (out.alar_left && out.alar_right) {
    out.alar_left[0] -= alarW * 0.5 + alarFlare * 0.35
    out.alar_right[0] += alarW * 0.5 + alarFlare * 0.35
  }
  if (out.tip_dome_left && out.tip_dome_right) {
    out.tip_dome_left[0] -= tipW * 0.5
    out.tip_dome_right[0] += tipW * 0.5
  }
  if (out.bridge_side_left && out.bridge_side_right) {
    out.bridge_side_left[0] -= bridgeW * 0.5
    out.bridge_side_right[0] += bridgeW * 0.5
  }

  // Deviation correction toward facial midline
  if (devPct > 0 && out.eye_inner_left && out.eye_inner_right && out.labrale_superius) {
    const midX = 0.65 * 0.5 * (out.eye_inner_left[0] + out.eye_inner_right[0]) + 0.35 * out.labrale_superius[0]
    const factor = Math.min(1, Math.max(0, devPct / 100))
    for (const dk of ['nasion', 'upper_bridge', 'rhinion', 'lower_dorsum', 'supratip', 'pronasale', 'infratip']) {
      if (out[dk]) {
        out[dk][0] = out[dk][0] + factor * (midX - out[dk][0])
      }
    }
  }

  return out
}

function computeSingleMetrics(lm: Landmarks3DMM) {
  const glabella = lm.glabella ?? [0, 60, 70]
  const nasion = lm.nasion ?? [0, 42, 72]
  const pronasale = lm.pronasale ?? [0, 11, 95]
  const columella = lm.columella_ant ?? lm.infratip ?? [0, 4, 88]
  const subnasale = lm.subnasale ?? [0, -2, 81]
  const upperLip = lm.labrale_superius ?? [0, -16, 82]
  const alarL = lm.alar_left ?? [-20, 4, 68]
  const alarR = lm.alar_right ?? [20, 4, 68]
  const tipL = lm.tip_dome_left ?? [-9, 10, 88]
  const tipR = lm.tip_dome_right ?? [9, 10, 88]
  const brL = lm.bridge_side_left ?? [-8, 28, 78]
  const brR = lm.bridge_side_right ?? [8, 28, 78]
  const eyeIL = lm.eye_inner_left ?? [-18, 38, 55]
  const eyeIR = lm.eye_inner_right ?? [18, 38, 55]

  const nasofrontal = angleSagittalYZ(glabella, nasion, pronasale)
  const nasolabial = angleSagittalYZ(columella, subnasale, upperLip)
  const tipProj = Math.max(0, pronasale[2] - subnasale[2])
  const noseLen = norm(sub(pronasale, nasion))
  const alarW = Math.abs(alarR[0] - alarL[0])
  const tipW = Math.abs(tipR[0] - tipL[0])
  const bridgeW = Math.abs(brR[0] - brL[0])
  const colMid = lm.columella_mid ?? [0, 1, 84]
  const lineSubToTipY = subnasale[1] + 0.35 * (pronasale[1] - subnasale[1])
  const colShow = Math.max(0, lineSubToTipY - colMid[1] + 2.2)

  const midX = 0.65 * 0.5 * (eyeIL[0] + eyeIR[0]) + 0.35 * upperLip[0]
  const devPts = [lm.nasion, lm.rhinion, lm.supratip, lm.pronasale].filter(Boolean) as Vec3[]
  const maxDev = devPts.reduce((acc, p) => Math.max(acc, Math.abs(p[0] - midX)), 0)

  return {
    nasofrontal: Number(nasofrontal.toFixed(1)),
    nasolabial: Number(nasolabial.toFixed(1)),
    tipProj: Number(tipProj.toFixed(1)),
    noseLen: Number(noseLen.toFixed(1)),
    alarW: Number(alarW.toFixed(1)),
    tipW: Number(tipW.toFixed(1)),
    bridgeW: Number(bridgeW.toFixed(1)),
    colShow: Number(colShow.toFixed(1)),
    maxDev: Number(maxDev.toFixed(1)),
  }
}

export function computeClinicalMeasurements(
  baseLandmarks: Landmarks3DMM,
  sliders: Record<string, number>,
): ClinicalMeasurements {
  const b = computeSingleMetrics(baseLandmarks)
  const afterLm = getTransformedLandmarksMM(baseLandmarks, sliders)
  const a = computeSingleMetrics(afterLm)

  return {
    nasofrontalAngle: { label: 'Alın–Burun Açısı', before: b.nasofrontal, after: a.nasofrontal, unit: '°' },
    nasolabialAngle: { label: 'Burun–Dudak Açısı', before: b.nasolabial, after: a.nasolabial, unit: '°' },
    tipProjection: { label: 'Uç Çıkıklığı', before: b.tipProj, after: a.tipProj, unit: 'mm' },
    noseLength: { label: 'Burun Uzunluğu', before: b.noseLen, after: a.noseLen, unit: 'mm' },
    alarBaseWidth: { label: 'Kanat Tabanı', before: b.alarW, after: a.alarW, unit: 'mm' },
    tipWidth: { label: 'Burun Ucu Genişliği', before: b.tipW, after: a.tipW, unit: 'mm' },
    bridgeWidth: { label: 'Sırt Genişliği', before: b.bridgeW, after: a.bridgeW, unit: 'mm' },
    columellaShow: { label: 'Delikler Arası Köprü', before: b.colShow, after: a.colShow, unit: 'mm' },
    midlineDeviation: { label: 'Orta Çizgi Sapması', before: b.maxDev, after: a.maxDev, unit: 'mm' },
  }
}
