import React, {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { jsPDF } from 'jspdf'
import {
  computeClinicalMeasurements,
  getTransformedLandmarksMM,
} from '../clinicalMath'
import {
  STANDARD_VIEWS,
  type ClinicalMeasurements,
  type ComparisonMode,
  type Landmarks3DMM,
  type MorphMeta,
  type NoseToolSpec,
  type ViewPresetKey,
} from '../types'

export interface HeadViewportHandle {
  flyToPreset: (preset: ViewPresetKey) => void
  exportClinicalPafta: (format: 'png' | 'pdf') => Promise<void>
}

interface HeadViewport3DProps {
  personLabel: string
  elapsedSeconds: number
  glbUrl: string
  morphBinUrl: string
  morphMeta: MorphMeta
  baseLandmarksMM: Landmarks3DMM
  tools: NoseToolSpec[]
  sliderValues: Record<string, number>
  comparisonMode: ComparisonMode
  showHeatmap: boolean
  showMeasurements: boolean
  holdingBeforePeek: boolean
  activePreset: ViewPresetKey | null
  onPresetChangedByOrbit: () => void
}

interface UnpackedMorphData {
  activeIndices: Uint32Array
  channelArrays: Record<string, Float32Array> // each length = activeIndices.length * 3
}

interface OverlayLine {
  x1: number
  y1: number
  x2: number
  y2: number
  dashed?: boolean
  color: string
  label?: string
  lx?: number
  ly?: number
}

function heatmapColorRGB(mmVal: number): [number, number, number] {
  // Clamp [-4, +4] mm: -4 Blue -> -1.5 Cyan -> 0 Soft Neutral -> +1.5 Amber -> +4 Coral Red
  const v = Math.max(-4, Math.min(4, mmVal))
  const absV = Math.abs(v)
  if (absV < 0.08) {
    return [0.95, 0.96, 0.97]
  }
  if (v < 0) {
    const t = Math.min(1, -v / 3.5)
    if (t < 0.5) {
      const k = t * 2
      return [0.95 * (1 - k) + 0.08 * k, 0.96 * (1 - k) + 0.74 * k, 0.97 * (1 - k) + 0.88 * k]
    }
    const k = (t - 0.5) * 2
    return [0.08 * (1 - k) + 0.14 * k, 0.74 * (1 - k) + 0.36 * k, 0.88 * (1 - k) + 0.94 * k]
  } else {
    const t = Math.min(1, v / 3.5)
    if (t < 0.5) {
      const k = t * 2
      return [0.95 * (1 - k) + 0.98 * k, 0.96 * (1 - k) + 0.65 * k, 0.97 * (1 - k) + 0.14 * k]
    }
    const k = (t - 0.5) * 2
    return [0.98 * (1 - k) + 0.92 * k, 0.65 * (1 - k) + 0.22 * k, 0.14 * (1 - k) + 0.22 * k]
  }
}

function createStudioLights(scene: THREE.Scene) {
  const hemi = new THREE.HemisphereLight(0xffffff, 0xdbeafe, 1.82)
  hemi.position.set(0, 1, 0)
  scene.add(hemi)

  const keyLight = new THREE.DirectionalLight(0xfffaf5, 0.65)
  keyLight.position.set(0.35, 0.45, 0.95)
  scene.add(keyLight)

  const fillLight = new THREE.DirectionalLight(0xf1f5f9, 0.38)
  fillLight.position.set(-0.45, 0.15, 0.85)
  scene.add(fillLight)

  const bottomFill = new THREE.DirectionalLight(0xffffff, 0.28)
  bottomFill.position.set(0, -0.8, 0.5)
  scene.add(bottomFill)

  // Subtle studio rim/back lights so dark hair & cranial silhouette separate cleanly from the backdrop
  const backRim = new THREE.DirectionalLight(0xe2e8f0, 0.52)
  backRim.position.set(0, 0.42, -0.95)
  scene.add(backRim)

  const sideRimL = new THREE.DirectionalLight(0xcbd5e1, 0.24)
  sideRimL.position.set(-0.85, 0.25, -0.55)
  scene.add(sideRimL)

  const sideRimR = new THREE.DirectionalLight(0xcbd5e1, 0.24)
  sideRimR.position.set(0.85, 0.25, -0.55)
  scene.add(sideRimR)
}

export const HeadViewport3D = forwardRef<HeadViewportHandle, HeadViewport3DProps>(
  (
    {
      personLabel,
      elapsedSeconds,
      glbUrl,
      morphBinUrl,
      morphMeta,
      baseLandmarksMM,
      tools,
      sliderValues,
      comparisonMode,
      showHeatmap,
      showMeasurements,
      holdingBeforePeek,
      onPresetChangedByOrbit,
    },
    ref,
  ) => {
    const containerRef = useRef<HTMLDivElement | null>(null)
    const canvasRef = useRef<HTMLCanvasElement | null>(null)

    const [loading3D, setLoading3D] = useState(true)
    const [loadError, setLoadError] = useState<string | null>(null)
    const [curtainPct, setCurtainPct] = useState(50)
    const [overlayLines, setOverlayLines] = useState<OverlayLine[]>([])

    // Mutable Three.js state refs for 60 FPS loop without React re-renders
    const rendererRef = useRef<THREE.WebGLRenderer | null>(null)
    const sceneBeforeRef = useRef<THREE.Scene | null>(null)
    const sceneAfterRef = useRef<THREE.Scene | null>(null)
    const cameraRef = useRef<THREE.PerspectiveCamera | null>(null)

    const afterGeomRef = useRef<THREE.BufferGeometry | null>(null)
    const afterMatSkinRef = useRef<THREE.MeshStandardMaterial | null>(null)
    const afterMatHeatRef = useRef<THREE.MeshStandardMaterial | null>(null)
    const afterMeshRef = useRef<THREE.Mesh | null>(null)

    const basePosRef = useRef<Float32Array | null>(null)
    const baseNrmRef = useRef<Float32Array | null>(null)
    const morphDataRef = useRef<UnpackedMorphData | null>(null)

    // Per-person 3D bounding-box normalization so every head+neck model fits 100% inside the main screen
    const modelFitRef = useRef({ distScale: 1.0, midYShift: 0.0 })

    // Spherical camera orbit state (yaw=0 looks from +Z toward origin)
    const camStateRef = useRef({
      yawDeg: 0,
      pitchDeg: 0,
      distance: 0.75,
      targetY: -0.012,
      animating: false,
      fromYaw: 0,
      fromPitch: 0,
      fromDist: 0.75,
      fromTargetY: -0.012,
      toYaw: 0,
      toPitch: 0,
      toDist: 0.75,
      toTargetY: -0.012,
      animStart: 0,
      animDur: 320,
    })

    // Latest prop refs for render loop
    const modeRef = useRef(comparisonMode)
    modeRef.current = comparisonMode
    const curtainRef = useRef(curtainPct)
    curtainRef.current = curtainPct
    const peekRef = useRef(holdingBeforePeek)
    peekRef.current = holdingBeforePeek
    const showMeasRef = useRef(showMeasurements)
    showMeasRef.current = showMeasurements
    const slidersRef = useRef(sliderValues)
    slidersRef.current = sliderValues
    const baseLmRef = useRef(baseLandmarksMM)
    baseLmRef.current = baseLandmarksMM

    const applyCameraFromState = useCallback((cam: THREE.PerspectiveCamera, st: typeof camStateRef.current) => {
      const yawRad = (st.yawDeg * Math.PI) / 180
      const pitchRad = (st.pitchDeg * Math.PI) / 180
      const cosP = Math.cos(pitchRad)
      const sinP = Math.sin(pitchRad)
      // pitchDeg < 0 (e.g. -50 deg for Alt/Basal view) places camera BELOW chin (y < 0) looking UP at nostrils!
      const x = -st.distance * cosP * Math.sin(yawRad)
      const y = st.targetY + st.distance * sinP
      const z = st.distance * cosP * Math.cos(yawRad)
      const basalBlend = Math.max(0, Math.min(1, (-st.pitchDeg - 15) / 35))
      const tz = 0.015 + 0.038 * basalBlend
      cam.position.set(x, y, z)
      cam.up.set(0, 1, 0)
      cam.lookAt(0, st.targetY, tz)
      cam.updateMatrixWorld()
    }, [])

    const flyToPreset = useCallback((presetKey: ViewPresetKey) => {
      const preset = STANDARD_VIEWS.find((p) => p.key === presetKey)
      if (!preset) return
      const st = camStateRef.current
      const fit = modelFitRef.current
      st.fromYaw = st.yawDeg
      st.fromPitch = st.pitchDeg
      st.fromDist = st.distance
      st.fromTargetY = st.targetY
      st.toYaw = preset.yawDeg
      st.toPitch = preset.pitchDeg
      st.toDist = preset.distance * fit.distScale
      st.toTargetY = preset.targetY + fit.midYShift
      st.animStart = performance.now()
      st.animating = true
    }, [])

    // Compute 2D projected SVG measurement lines for current view
    const updateMeasurementOverlays = useCallback(() => {
      if (!showMeasRef.current || !cameraRef.current || !containerRef.current) {
        setOverlayLines([])
        return
      }
      const rect = containerRef.current.getBoundingClientRect()
      if (rect.width < 40 || rect.height < 40) return

      const isSideBySide = modeRef.current === 'side_by_side'
      // Project onto the right viewport in side-by-side (After model), or full viewport otherwise
      const vpX = isSideBySide ? rect.width * 0.5 : 0
      const vpW = isSideBySide ? rect.width * 0.5 : rect.width
      const vpH = rect.height

      const cam = cameraRef.current.clone()
      cam.aspect = vpW / vpH
      cam.updateProjectionMatrix()

      const afterLm = getTransformedLandmarksMM(baseLmRef.current, slidersRef.current)
      const metrics: ClinicalMeasurements = computeClinicalMeasurements(baseLmRef.current, slidersRef.current)

      const proj = (ptMM: [number, number, number] | undefined): [number, number] | null => {
        if (!ptMM) return null
        const v3 = new THREE.Vector3(ptMM[0] / 1000, ptMM[1] / 1000, ptMM[2] / 1000)
        v3.project(cam)
        if (v3.z < -1 || v3.z > 1) return null
        const sx = vpX + (v3.x * 0.5 + 0.5) * vpW
        const sy = (-v3.y * 0.5 + 0.5) * vpH
        return [sx, sy]
      }

      const st = camStateRef.current
      const absYaw = Math.abs(st.yawDeg)
      const lines: OverlayLine[] = []

      if (st.pitchDeg <= -32) {
        // Basal (Alt) view calipers: Alar Base Width & Columella Bridge (Section 6.2.4)
        const alL = proj(afterLm.alar_left)
        const alR = proj(afterLm.alar_right)
        const sub = proj(afterLm.subnasale)
        const tip = proj(afterLm.pronasale)
        if (alL && alR) {
          lines.push({
            x1: alL[0],
            y1: alL[1],
            x2: alR[0],
            y2: alR[1],
            color: '#14b8a6',
            label: `Kanat Tabanı: ${metrics.alarBaseWidth.before} → ${metrics.alarBaseWidth.after} mm`,
            lx: 0.5 * (alL[0] + alR[0]),
            ly: 0.5 * (alL[1] + alR[1]) + 26,
          })
        }
        if (sub && tip) {
          lines.push({
            x1: sub[0],
            y1: sub[1],
            x2: tip[0],
            y2: tip[1],
            dashed: true,
            color: '#fbbf24',
            label: `Köprü / Uç: ${metrics.tipProjection.before} → ${metrics.tipProjection.after} mm`,
            lx: tip[0] + 68,
            ly: 0.5 * (sub[1] + tip[1]) - 8,
          })
        }
      } else if (absYaw >= 48) {
        // Profile / Steep Oblique clinical angles & lengths
        const gla = proj(afterLm.glabella)
        const nas = proj(afterLm.nasion)
        const pro = proj(afterLm.pronasale)
        const col = proj(afterLm.columella_ant ?? afterLm.infratip)
        const sub = proj(afterLm.subnasale)
        const lip = proj(afterLm.labrale_superius)

        if (gla && nas && pro) {
          lines.push({ x1: gla[0], y1: gla[1], x2: nas[0], y2: nas[1], color: '#38bdf8' })
          lines.push({
            x1: nas[0],
            y1: nas[1],
            x2: pro[0],
            y2: pro[1],
            color: '#38bdf8',
            label: `Alın-Burun: ${metrics.nasofrontalAngle.before}° → ${metrics.nasofrontalAngle.after}°`,
            lx: nas[0] + (st.yawDeg > 0 ? -75 : 75),
            ly: nas[1] - 10,
          })
          lines.push({
            x1: nas[0],
            y1: nas[1],
            x2: pro[0],
            y2: pro[1],
            dashed: true,
            color: '#a78bfa',
            label: `Uzunluk: ${metrics.noseLength.before} → ${metrics.noseLength.after} mm`,
            lx: 0.5 * (nas[0] + pro[0]) + (st.yawDeg > 0 ? 68 : -68),
            ly: 0.5 * (nas[1] + pro[1]) - 8,
          })
        }
        if (col && sub && lip) {
          lines.push({ x1: col[0], y1: col[1], x2: sub[0], y2: sub[1], color: '#34d399' })
          lines.push({
            x1: sub[0],
            y1: sub[1],
            x2: lip[0],
            y2: lip[1],
            color: '#34d399',
            label: `Burun-Dudak: ${metrics.nasolabialAngle.before}° → ${metrics.nasolabialAngle.after}°`,
            lx: sub[0] + (st.yawDeg > 0 ? 78 : -78),
            ly: sub[1] + 16,
          })
        }
      } else {
        // Front / Mild Oblique midline & width calipers
        const fTop = proj(afterLm.forehead_top)
        const chin = proj(afterLm.chin_menton)
        const alL = proj(afterLm.alar_left)
        const alR = proj(afterLm.alar_right)
        const brL = proj(afterLm.bridge_side_left)
        const brR = proj(afterLm.bridge_side_right)

        if (fTop && chin) {
          lines.push({
            x1: fTop[0],
            y1: fTop[1],
            x2: chin[0],
            y2: chin[1],
            dashed: true,
            color: '#38bdf8',
            label: `Orta Çizgi Sapma: ${metrics.midlineDeviation.before} → ${metrics.midlineDeviation.after} mm`,
            lx: fTop[0],
            ly: fTop[1] - 14,
          })
        }
        if (brL && brR) {
          lines.push({
            x1: brL[0],
            y1: brL[1],
            x2: brR[0],
            y2: brR[1],
            color: '#fbbf24',
            label: `Sırt: ${metrics.bridgeWidth.after} mm`,
            lx: brR[0] + 48,
            ly: brR[1] - 4,
          })
        }
        if (alL && alR) {
          lines.push({
            x1: alL[0],
            y1: alL[1],
            x2: alR[0],
            y2: alR[1],
            color: '#34d399',
            label: `Kanat: ${metrics.alarBaseWidth.before} → ${metrics.alarBaseWidth.after} mm`,
            lx: alR[0] + 64,
            ly: alR[1] + 10,
          })
        }
      }

      setOverlayLines(lines)
    }, [])

    // Initialize WebGL scene & load GLB + sparse morphs
    useEffect(() => {
      const container = containerRef.current
      const canvas = canvasRef.current
      if (!container || !canvas) return

      setLoading3D(true)
      setLoadError(null)

      const renderer = new THREE.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        preserveDrawingBuffer: true,
        powerPreference: 'high-performance',
      })
      renderer.setClearColor(0x000000, 0)
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
      renderer.outputColorSpace = THREE.SRGBColorSpace
      renderer.toneMapping = THREE.ACESFilmicToneMapping
      renderer.toneMappingExposure = 1.03
      renderer.setScissorTest(true)
      rendererRef.current = renderer

      const sceneBefore = new THREE.Scene()
      sceneBefore.background = null
      createStudioLights(sceneBefore)
      sceneBeforeRef.current = sceneBefore

      const sceneAfter = new THREE.Scene()
      sceneAfter.background = null
      createStudioLights(sceneAfter)
      sceneAfterRef.current = sceneAfter

      const camera = new THREE.PerspectiveCamera(27, 1, 0.05, 5.0)
      cameraRef.current = camera
      applyCameraFromState(camera, camStateRef.current)

      let cancelled = false
      let rafId = 0

      const loadAll = async () => {
        try {
          const loader = new GLTFLoader()
          const [gltf, morphResp] = await Promise.all([
            loader.loadAsync(glbUrl),
            fetch(morphBinUrl),
          ])
          if (cancelled) return
          if (!morphResp.ok) throw new Error('Burun deformasyon verisi okunamadı.')
          const morphBuf = await morphResp.arrayBuffer()
          if (cancelled) return

          // Parse sparse binary morphs: [uint32 nActive, uint32 nCh, uint32 idx[nActive], float32 disp[...]]
          const dv = new DataView(morphBuf)
          const nActive = dv.getUint32(0, true)
          const nCh = dv.getUint32(4, true)
          const activeIndices = new Uint32Array(morphBuf, 8, nActive)
          const floatOffset = 8 + nActive * 4
          const allFloats = new Float32Array(morphBuf, floatOffset, nCh * nActive * 3)

          const channelArrays: Record<string, Float32Array> = {}
          morphMeta.channels.forEach((chName, cIdx) => {
            const start = cIdx * nActive * 3
            channelArrays[chName] = allFloats.subarray(start, start + nActive * 3)
          })
          morphDataRef.current = { activeIndices, channelArrays }

          // Extract loaded mesh from GLTF
          let foundMesh: THREE.Mesh | null = null
          gltf.scene.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh && !foundMesh) {
              foundMesh = obj as THREE.Mesh
            }
          })
          if (!foundMesh) throw new Error('GLB içinde 3D kafa ağı bulunamadı.')
          const srcMesh = foundMesh as THREE.Mesh
          const srcGeom = srcMesh.geometry
          srcGeom.computeBoundingBox()
          if (srcGeom.boundingBox) {
            const bb = srcGeom.boundingBox
            const spanY = Math.max(bb.max.y - bb.min.y, 0.22)
            const midY = 0.5 * (bb.max.y + bb.min.y)
            const distScale = Math.max(0.88, Math.min(1.3, spanY / 0.314))
            const midYShift = midY - -0.015
            modelFitRef.current = { distScale, midYShift }
            const frontPreset = STANDARD_VIEWS[0]
            camStateRef.current.yawDeg = frontPreset.yawDeg
            camStateRef.current.pitchDeg = frontPreset.pitchDeg
            camStateRef.current.distance = frontPreset.distance * distScale
            camStateRef.current.targetY = frontPreset.targetY + midYShift
            camStateRef.current.animating = false
            applyCameraFromState(camera, camStateRef.current)
          }
          const srcMat = srcMesh.material as THREE.MeshStandardMaterial
          if (srcMat.map) {
            srcMat.map.colorSpace = THREE.SRGBColorSpace
            srcMat.map.needsUpdate = true
          }
          srcMat.roughness = 0.74
          srcMat.metalness = 0.0

          // Before mesh (untouched original)
          const beforeGeom = srcGeom.clone()
          const beforeMesh = new THREE.Mesh(beforeGeom, srcMat.clone())
          sceneBefore.add(beforeMesh)

          // After mesh (editable + heatmap color attribute)
          const afterGeom = srcGeom.clone()
          const posAttr = afterGeom.getAttribute('position') as THREE.BufferAttribute
          const nrmAttr = afterGeom.getAttribute('normal') as THREE.BufferAttribute
          basePosRef.current = new Float32Array(posAttr.array as Float32Array)
          baseNrmRef.current = new Float32Array(nrmAttr.array as Float32Array)

          const vCount = posAttr.count
          const colorArr = new Float32Array(vCount * 3)
          colorArr.fill(0.96)
          afterGeom.setAttribute('color', new THREE.BufferAttribute(colorArr, 3))

          const afterMatSkin = srcMat.clone()
          const afterMatHeat = new THREE.MeshStandardMaterial({
            vertexColors: true,
            roughness: 0.55,
            metalness: 0.05,
          })

          const afterMesh = new THREE.Mesh(afterGeom, afterMatSkin)
          sceneAfter.add(afterMesh)

          afterGeomRef.current = afterGeom
          afterMatSkinRef.current = afterMatSkin
          afterMatHeatRef.current = afterMatHeat
          afterMeshRef.current = afterMesh

          setLoading3D(false)
          setTimeout(() => updateMeasurementOverlays(), 50)
        } catch (e) {
          if (!cancelled) {
            setLoadError(e instanceof Error ? e.message : '3D model yüklenemedi.')
            setLoading3D(false)
          }
        }
      }

      void loadAll()

      let frameCounter = 0
      const renderLoop = (now: number) => {
        rafId = requestAnimationFrame(renderLoop)
        const cw = container.clientWidth
        const ch = container.clientHeight
        if (cw < 10 || ch < 10) return

        if (canvas.width !== Math.floor(cw * renderer.getPixelRatio()) || canvas.height !== Math.floor(ch * renderer.getPixelRatio())) {
          renderer.setSize(cw, ch, false)
        }

        const st = camStateRef.current
        if (st.animating) {
          const t = Math.min(1, (now - st.animStart) / st.animDur)
          const ease = 1 - Math.pow(1 - t, 3)
          st.yawDeg = st.fromYaw + (st.toYaw - st.fromYaw) * ease
          st.pitchDeg = st.fromPitch + (st.toPitch - st.fromPitch) * ease
          st.distance = st.fromDist + (st.toDist - st.fromDist) * ease
          st.targetY = st.fromTargetY + (st.toTargetY - st.fromTargetY) * ease
          if (t >= 1) st.animating = false
          applyCameraFromState(camera, st)
          if (showMeasRef.current && frameCounter % 2 === 0) {
            updateMeasurementOverlays()
          }
        }
        frameCounter++

        const mode = modeRef.current
        if (mode === 'side_by_side') {
          const halfW = Math.floor(cw / 2)
          const rightW = cw - halfW
          camera.aspect = halfW / ch
          camera.updateProjectionMatrix()

          renderer.setViewport(0, 0, halfW, ch)
          renderer.setScissor(0, 0, halfW, ch)
          renderer.render(sceneBefore, camera)

          camera.aspect = rightW / ch
          camera.updateProjectionMatrix()
          renderer.setViewport(halfW, 0, rightW, ch)
          renderer.setScissor(halfW, 0, rightW, ch)
          renderer.render(sceneAfter, camera)
        } else if (mode === 'curtain') {
          camera.aspect = cw / ch
          camera.updateProjectionMatrix()
          renderer.setViewport(0, 0, cw, ch)

          const splitX = Math.round((curtainRef.current / 100) * cw)
          if (splitX > 0) {
            renderer.setScissor(0, 0, splitX, ch)
            renderer.render(sceneBefore, camera)
          }
          if (splitX < cw) {
            renderer.setScissor(splitX, 0, cw - splitX, ch)
            renderer.render(sceneAfter, camera)
          }
        } else {
          camera.aspect = cw / ch
          camera.updateProjectionMatrix()
          renderer.setViewport(0, 0, cw, ch)
          renderer.setScissor(0, 0, cw, ch)
          renderer.render(peekRef.current ? sceneBefore : sceneAfter, camera)
        }
      }

      rafId = requestAnimationFrame(renderLoop)

      return () => {
        cancelled = true
        cancelAnimationFrame(rafId)
        renderer.dispose()
      }
    }, [glbUrl, morphBinUrl, morphMeta, applyCameraFromState, updateMeasurementOverlays])

    // Live 120 FPS nose vertex morph evaluation + mm heatmap coloring
    useEffect(() => {
      const geom = afterGeomRef.current
      const basePos = basePosRef.current
      const baseNrm = baseNrmRef.current
      const morphData = morphDataRef.current
      if (!geom || !basePos || !baseNrm || !morphData) return

      const posAttr = geom.getAttribute('position') as THREE.BufferAttribute
      const colAttr = geom.getAttribute('color') as THREE.BufferAttribute
      const posArr = posAttr.array as Float32Array
      const colArr = colAttr.array as Float32Array

      const { activeIndices, channelArrays } = morphData
      const nActive = activeIndices.length

      // Reset active nose vertices to base person geometry
      for (let i = 0; i < nActive; i++) {
        const vi3 = activeIndices[i] * 3
        posArr[vi3] = basePos[vi3]
        posArr[vi3 + 1] = basePos[vi3 + 1]
        posArr[vi3 + 2] = basePos[vi3 + 2]
      }

      // Accumulate active sliders
      for (const spec of tools) {
        const raw = sliderValues[spec.key] ?? 0
        if (Math.abs(raw) < 1e-5) continue
        const val = Math.max(spec.min, Math.min(spec.max, raw))

        if (spec.key === 'tip_rotation') {
          const rad = (val * Math.PI) / 180
          const sa = Math.sin(rad)
          const cam1 = Math.cos(rad) - 1.0
          const tanCh = channelArrays.tip_rotation_tan
          const radCh = channelArrays.tip_rotation_rad
          if (tanCh && radCh) {
            for (let i = 0; i < nActive; i++) {
              const vi3 = activeIndices[i] * 3
              const ci3 = i * 3
              posArr[vi3] += sa * tanCh[ci3] + cam1 * radCh[ci3]
              posArr[vi3 + 1] += sa * tanCh[ci3 + 1] + cam1 * radCh[ci3 + 1]
              posArr[vi3 + 2] += sa * tanCh[ci3 + 2] + cam1 * radCh[ci3 + 2]
            }
          }
        } else {
          const ch = channelArrays[spec.key]
          if (ch) {
            for (let i = 0; i < nActive; i++) {
              const vi3 = activeIndices[i] * 3
              const ci3 = i * 3
              posArr[vi3] += val * ch[ci3]
              posArr[vi3 + 1] += val * ch[ci3 + 1]
              posArr[vi3 + 2] += val * ch[ci3 + 2]
            }
          }
        }
      }

      // Update mm displacement vertex colors for F16 Heatmap
      for (let i = 0; i < nActive; i++) {
        const vi3 = activeIndices[i] * 3
        const dx = posArr[vi3] - basePos[vi3]
        const dy = posArr[vi3 + 1] - basePos[vi3 + 1]
        const dz = posArr[vi3 + 2] - basePos[vi3 + 2]
        const magMm = Math.hypot(dx, dy, dz) * 1000
        const dotN = dx * baseNrm[vi3] + dy * baseNrm[vi3 + 1] + dz * baseNrm[vi3 + 2]
        const signedMm = (dotN >= 0 ? 1 : -1) * magMm
        const [r, g, b] = heatmapColorRGB(signedMm)
        colArr[vi3] = r
        colArr[vi3 + 1] = g
        colArr[vi3 + 2] = b
      }

      posAttr.needsUpdate = true
      colAttr.needsUpdate = true
      geom.computeVertexNormals()

      updateMeasurementOverlays()
    }, [sliderValues, tools, loading3D, updateMeasurementOverlays])

    // Toggle Heatmap vs Photorealistic Skin Material (F16)
    useEffect(() => {
      if (!afterMeshRef.current || !afterMatSkinRef.current || !afterMatHeatRef.current) return
      afterMeshRef.current.material = showHeatmap ? afterMatHeatRef.current : afterMatSkinRef.current
    }, [showHeatmap, loading3D])

    useEffect(() => {
      updateMeasurementOverlays()
    }, [comparisonMode, showMeasurements, updateMeasurementOverlays])

    // Automated 6-View Clinical Pafta PNG / PDF Sheet Exporter (F17)
    const exportClinicalPafta = useCallback(
      async (format: 'png' | 'pdf') => {
        const renderer = rendererRef.current
        const sceneBefore = sceneBeforeRef.current
        const sceneAfter = sceneAfterRef.current
        const camera = cameraRef.current
        if (!renderer || !sceneBefore || !sceneAfter || !camera) return

        // Save current viewport state
        const savedCam = { ...camStateRef.current }
        const prevW = renderer.domElement.width
        const prevH = renderer.domElement.height
        const prevPR = renderer.getPixelRatio()

        const tileW = 360
        const tileH = 420
        renderer.setPixelRatio(1)
        renderer.setSize(tileW, tileH, false)
        camera.aspect = tileW / tileH
        camera.updateProjectionMatrix()

        // Create high-res 2400x1680 clinical report sheet
        const sheet = document.createElement('canvas')
        sheet.width = 2400
        sheet.height = 1680
        const ctx = sheet.getContext('2d')!
        ctx.fillStyle = '#f8fafc'
        ctx.fillRect(0, 0, sheet.width, sheet.height)

        // Header bar
        ctx.fillStyle = '#0f172a'
        ctx.fillRect(0, 0, sheet.width, 118)
        ctx.fillStyle = '#14b8a6'
        ctx.fillRect(0, 114, sheet.width, 4)

        ctx.fillStyle = '#ffffff'
        ctx.font = 'bold 34px Inter, sans-serif'
        ctx.fillText('PRO SICHT — 3D Burun Estetiği Simülasyon Paftası (6 Standart Görünüm)', 48, 56)
        ctx.fillStyle = '#94a3b8'
        ctx.font = '20px Inter, sans-serif'
        const dateStr = new Date().toLocaleString('tr-TR')
        ctx.fillText(
          `Hasta / Gönüllü: ${personLabel}   •   Üretim Süresi: ${elapsedSeconds} sn   •   Tarih: ${dateStr}`,
          48,
          92,
        )

        // Render all 6 standard angles (Öncesi & Sonrası side by side inside 3x2 grid)
        for (let i = 0; i < STANDARD_VIEWS.length; i++) {
          const preset = STANDARD_VIEWS[i]
          const col = i % 3
          const row = Math.floor(i / 3)
          const cardX = 42 + col * 782
          const cardY = 148 + row * 525
          const cardW = 756
          const cardH = 500

          ctx.fillStyle = '#ffffff'
          ctx.strokeStyle = '#cbd5e1'
          ctx.lineWidth = 2
          ctx.fillRect(cardX, cardY, cardW, cardH)
          ctx.strokeRect(cardX, cardY, cardW, cardH)

          ctx.fillStyle = '#0f172a'
          ctx.font = 'bold 22px Inter, sans-serif'
          ctx.fillText(`${preset.label} (${preset.shortAngle})`, cardX + 20, cardY + 36)

          const fit = modelFitRef.current
          const tmpState = {
            ...savedCam,
            yawDeg: preset.yawDeg,
            pitchDeg: preset.pitchDeg,
            distance: preset.distance * fit.distScale,
            targetY: preset.targetY + fit.midYShift,
          }
          applyCameraFromState(camera, tmpState)

          renderer.setViewport(0, 0, tileW, tileH)
          renderer.setScissor(0, 0, tileW, tileH)

          const drawTileBackdrop = (tx: number, ty: number, tw: number, th: number) => {
            const grad = ctx.createRadialGradient(
              tx + tw * 0.5,
              ty + th * 0.44,
              tw * 0.06,
              tx + tw * 0.5,
              ty + th * 0.5,
              tw * 0.72,
            )
            grad.addColorStop(0, '#2a3447')
            grad.addColorStop(0.55, '#171e2b')
            grad.addColorStop(1, '#0d1117')
            ctx.fillStyle = grad
            ctx.fillRect(tx, ty, tw, th)
          }

          // Render Before
          drawTileBackdrop(cardX + 14, cardY + 52, 356, 430)
          renderer.render(sceneBefore, camera)
          ctx.drawImage(renderer.domElement, cardX + 14, cardY + 52, 356, 430)

          // Render After
          drawTileBackdrop(cardX + 386, cardY + 52, 356, 430)
          renderer.render(sceneAfter, camera)
          ctx.drawImage(renderer.domElement, cardX + 386, cardY + 52, 356, 430)

          // Badges
          ctx.fillStyle = 'rgba(15, 23, 42, 0.78)'
          ctx.fillRect(cardX + 24, cardY + 62, 96, 30)
          ctx.fillStyle = '#e2e8f0'
          ctx.font = 'bold 15px Inter, sans-serif'
          ctx.fillText('ÖNCESİ', cardX + 40, cardY + 83)

          ctx.fillStyle = 'rgba(13, 148, 136, 0.90)'
          ctx.fillRect(cardX + 396, cardY + 62, 108, 30)
          ctx.fillStyle = '#ffffff'
          ctx.fillText('SONRASI', cardX + 412, cardY + 83)
        }

        // Bottom Summary Strip: Applied Nose Tool Changes + Clinical Angles
        const footerY = 1215
        ctx.fillStyle = '#ffffff'
        ctx.strokeStyle = '#cbd5e1'
        ctx.fillRect(42, footerY, 2316, 425)
        ctx.strokeRect(42, footerY, 2316, 425)

        ctx.fillStyle = '#0f172a'
        ctx.font = 'bold 24px Inter, sans-serif'
        ctx.fillText('Uygulanan Burun Değişiklikleri', 72, footerY + 46)
        ctx.fillText('Klinik Açı ve Ölçüm Özeti (Öncesi → Sonrası)', 1260, footerY + 46)

        const activeEdits = tools.filter((t) => Math.abs(sliderValues[t.key] ?? 0) > 0.01)
        ctx.font = '20px Inter, sans-serif'
        if (activeEdits.length === 0) {
          ctx.fillStyle = '#64748b'
          ctx.fillText('Henüz burun düzenleme kaydırıcısı değiştirilmedi (0.0 mm).', 72, footerY + 95)
        } else {
          activeEdits.forEach((t, idx) => {
            const c = idx % 2
            const r = Math.floor(idx / 2)
            const val = sliderValues[t.key] ?? 0
            const sign = val > 0 ? '+' : ''
            ctx.fillStyle = '#334155'
            ctx.fillText(
              `• ${t.label}: ${sign}${val.toFixed(t.unit === '%' ? 0 : 1)} ${t.unit}`,
              72 + c * 560,
              footerY + 95 + r * 44,
            )
          })
        }

        const meas = computeClinicalMeasurements(baseLandmarksMM, sliderValues)
        const measItems = [
          meas.nasofrontalAngle,
          meas.nasolabialAngle,
          meas.tipProjection,
          meas.noseLength,
          meas.alarBaseWidth,
          meas.tipWidth,
          meas.bridgeWidth,
          meas.midlineDeviation,
        ]
        measItems.forEach((m, idx) => {
          const c = idx % 2
          const r = Math.floor(idx / 2)
          ctx.fillStyle = '#0f172a'
          ctx.fillText(
            `• ${m.label}: ${m.before}${m.unit} → ${m.after}${m.unit}`,
            1260 + c * 520,
            footerY + 95 + r * 52,
          )
        })

        // Restore live viewport
        renderer.setPixelRatio(prevPR)
        renderer.setSize(prevW / prevPR, prevH / prevPR, false)
        applyCameraFromState(camera, savedCam)

        const safeName = personLabel.toLowerCase().replace(/\s+/g, '_')
        if (format === 'png') {
          const dataUrl = sheet.toDataURL('image/png')
          const a = document.createElement('a')
          a.href = dataUrl
          a.download = `${safeName}_6_gorunum_pafta.png`
          a.click()
        } else {
          const jpgUrl = sheet.toDataURL('image/jpeg', 0.94)
          const pdf = new jsPDF({ orientation: 'landscape', unit: 'mm', format: 'a4' })
          pdf.addImage(jpgUrl, 'JPEG', 0, 0, 297, 210)
          pdf.save(`${safeName}_6_gorunum_pafta.pdf`)
        }
      },
      [applyCameraFromState, baseLandmarksMM, elapsedSeconds, personLabel, sliderValues, tools],
    )

    useImperativeHandle(
      ref,
      () => ({
        flyToPreset,
        exportClinicalPafta,
      }),
      [flyToPreset, exportClinicalPafta],
    )

    // Pointer Orbit, 2-Finger Touch Pinch-to-Zoom & Wheel Zoom handlers (F5 & F19)
    const activePointersRef = useRef<Map<number, { x: number; y: number }>>(new Map())
    const pinchDistRef = useRef<number | null>(null)
    const dragRef = useRef({
      active: false,
      curtainDrag: false,
      lastX: 0,
      lastY: 0,
    })

    const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
      if ((e.target as HTMLElement).dataset.curtainHandle === 'true') {
        dragRef.current.curtainDrag = true
        e.currentTarget.setPointerCapture(e.pointerId)
        return
      }
      activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
      e.currentTarget.setPointerCapture(e.pointerId)
      camStateRef.current.animating = false

      if (activePointersRef.current.size === 2) {
        const pts = Array.from(activePointersRef.current.values())
        pinchDistRef.current = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
        dragRef.current.active = false
      } else if (activePointersRef.current.size === 1) {
        dragRef.current.active = true
        dragRef.current.lastX = e.clientX
        dragRef.current.lastY = e.clientY
      }
    }

    const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
      if (dragRef.current.curtainDrag && containerRef.current) {
        const rect = containerRef.current.getBoundingClientRect()
        const pct = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 100
        setCurtainPct(Math.max(4, Math.min(96, pct)))
        return
      }

      if (activePointersRef.current.has(e.pointerId)) {
        activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
      }

      // 2-finger touch pinch zoom
      if (activePointersRef.current.size === 2 && cameraRef.current) {
        const pts = Array.from(activePointersRef.current.values())
        const curDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
        if (pinchDistRef.current !== null && curDist > 5) {
          const delta = pinchDistRef.current - curDist
          const st = camStateRef.current
          st.distance = Math.max(0.28, Math.min(1.35, st.distance + delta * 0.0016))
          applyCameraFromState(cameraRef.current, st)
          if (showMeasurements) updateMeasurementOverlays()
        }
        pinchDistRef.current = curDist
        return
      }

      if (!dragRef.current.active || !cameraRef.current) return
      const dx = e.clientX - dragRef.current.lastX
      const dy = e.clientY - dragRef.current.lastY
      dragRef.current.lastX = e.clientX
      dragRef.current.lastY = e.clientY

      const st = camStateRef.current
      st.yawDeg = Math.max(-165, Math.min(165, st.yawDeg + dx * 0.42))
      st.pitchDeg = Math.max(-68, Math.min(38, st.pitchDeg + dy * 0.35))
      applyCameraFromState(cameraRef.current, st)
      onPresetChangedByOrbit()
      if (showMeasurements) updateMeasurementOverlays()
    }

    const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
      activePointersRef.current.delete(e.pointerId)
      if (activePointersRef.current.size < 2) {
        pinchDistRef.current = null
      }
      if (activePointersRef.current.size === 0) {
        dragRef.current.active = false
      }
      dragRef.current.curtainDrag = false
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId)
      }
    }

    const onWheel = (e: React.WheelEvent<HTMLDivElement>) => {
      if (!cameraRef.current) return
      const st = camStateRef.current
      st.animating = false
      st.distance = Math.max(0.28, Math.min(1.35, st.distance + e.deltaY * 0.00045))
      applyCameraFromState(cameraRef.current, st)
      if (showMeasurements) updateMeasurementOverlays()
    }

    const backdropStyle: React.CSSProperties =
      comparisonMode === 'side_by_side'
        ? {
            background:
              'radial-gradient(circle at 25% 44%, #2b3548 0%, #171e2b 34%, transparent 62%), radial-gradient(circle at 75% 44%, #2b3548 0%, #171e2b 34%, #0d1117 75%), #0d1117',
          }
        : {
            background: 'radial-gradient(circle at 50% 44%, #2b3548 0%, #18202e 52%, #0d1117 100%)',
          }

    return (
      <div
        ref={containerRef}
        style={backdropStyle}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onWheel={onWheel}
        className="relative w-full h-full min-h-[380px] lg:min-h-0 rounded-2xl overflow-hidden select-none touch-none border border-slate-700/80 shadow-inner"
      >
        <canvas ref={canvasRef} className="absolute inset-0 block w-full h-full cursor-grab active:cursor-grabbing" />

        {/* Clear ÖNCESİ / SONRASI Labels (Section 7.4 Mandatory Design Rule) */}
        {comparisonMode === 'side_by_side' && (
          <>
            <div className="pointer-events-none absolute inset-y-0 left-1/2 w-[2px] bg-slate-700/80" />
            <div className="pointer-events-none absolute top-3 left-3 px-3 py-1 rounded-lg bg-slate-900/85 border border-slate-700 text-xs font-bold tracking-wider text-slate-200 uppercase">
              Öncesi (Orijinal)
            </div>
            <div className="pointer-events-none absolute top-3 left-1/2 ml-3 px-3 py-1 rounded-lg bg-teal-600/90 border border-teal-400/50 text-xs font-bold tracking-wider text-white uppercase">
              Sonrası (Simülasyon)
            </div>
          </>
        )}

        {comparisonMode === 'curtain' && (
          <>
            <div className="pointer-events-none absolute top-3 left-3 px-3 py-1 rounded-lg bg-slate-900/85 border border-slate-700 text-xs font-bold tracking-wider text-slate-200 uppercase">
              Öncesi
            </div>
            <div className="pointer-events-none absolute top-3 right-3 px-3 py-1 rounded-lg bg-teal-600/90 border border-teal-400/50 text-xs font-bold tracking-wider text-white uppercase">
              Sonrası
            </div>

            {/* Draggable Curtain Handle (F9) */}
            <div
              style={{ left: `${curtainPct}%` }}
              className="absolute inset-y-0 -translate-x-1/2 w-8 flex items-center justify-center cursor-ew-resize z-20"
              data-curtain-handle="true"
            >
              <div className="w-[2px] h-full bg-teal-400 shadow-[0_0_8px_rgba(45,212,191,0.8)] pointer-events-none" />
              <div
                data-curtain-handle="true"
                className="absolute w-9 h-9 rounded-full bg-teal-500 border-2 border-white shadow-lg flex items-center justify-center text-white font-bold text-xs"
              >
                ⇄
              </div>
            </div>
          </>
        )}

        {comparisonMode === 'single' && (
          <div
            className={`pointer-events-none absolute top-3 left-3 px-3 py-1 rounded-lg text-xs font-bold tracking-wider uppercase border ${
              holdingBeforePeek
                ? 'bg-amber-600/90 border-amber-400 text-white'
                : 'bg-teal-600/90 border-teal-400/50 text-white'
            }`}
          >
            {holdingBeforePeek ? 'Öncesi (Orijinal Görünüm)' : 'Sonrası (Düzenlenebilir 3D Model)'}
          </div>
        )}

        {/* Heatmap Legend Bar (F16) */}
        {showHeatmap && (
          <div className="pointer-events-none absolute bottom-3 left-3 bg-slate-900/90 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-200 space-y-1 z-10">
            <div className="font-semibold text-[11px] text-slate-300">
              Öncesi / Sonrası Fark Haritası (mm)
            </div>
            <div className="w-48 h-2.5 rounded-full bg-gradient-to-r from-blue-600 via-slate-100 to-red-500" />
            <div className="flex justify-between text-[10px] font-mono text-slate-400">
              <span>−4.0 mm (İncelme)</span>
              <span>0</span>
              <span>+4.0 mm (Artış)</span>
            </div>
          </div>
        )}

        {/* 2D Projected Clinical Measurement SVG Overlay (F15) */}
        {showMeasurements && overlayLines.length > 0 && (
          <svg className="pointer-events-none absolute inset-0 w-full h-full z-10">
            {overlayLines.map((ln, idx) => (
              <g key={idx}>
                <line
                  x1={ln.x1}
                  y1={ln.y1}
                  x2={ln.x2}
                  y2={ln.y2}
                  stroke={ln.color}
                  strokeWidth="2.2"
                  strokeDasharray={ln.dashed ? '5 4' : undefined}
                />
                <circle cx={ln.x1} cy={ln.y1} r="3.2" fill={ln.color} />
                <circle cx={ln.x2} cy={ln.y2} r="3.2" fill={ln.color} />
                {ln.label && ln.lx !== undefined && ln.ly !== undefined && (
                  <g transform={`translate(${ln.lx}, ${ln.ly})`}>
                    <rect
                      x={-88}
                      y={-13}
                      width={176}
                      height={22}
                      rx={6}
                      fill="rgba(15, 23, 42, 0.86)"
                      stroke={ln.color}
                      strokeWidth="1"
                    />
                    <text
                      x={0}
                      y={2}
                      textAnchor="middle"
                      fill="#f8fafc"
                      fontSize="11"
                      fontWeight="600"
                    >
                      {ln.label}
                    </text>
                  </g>
                )}
              </g>
            ))}
          </svg>
        )}

        {/* Orbit Hint */}
        <div className="pointer-events-none absolute bottom-3 right-3 px-2.5 py-1 rounded-lg bg-slate-900/75 text-[11px] text-slate-400 hidden sm:block">
          Sürükle: Döndür • Tekerlek: Yakınlaştır
        </div>

        {/* Loading / Error Overlays */}
        {loading3D && (
          <div className="absolute inset-0 bg-slate-900/90 flex flex-col items-center justify-center text-slate-200 gap-2 z-30">
            <div className="w-8 h-8 border-3 border-teal-400 border-t-transparent rounded-full animate-spin" />
            <span className="text-sm font-medium">Dokulu 3D kafa sahnesi hazırlanıyor...</span>
          </div>
        )}
        {loadError && (
          <div className="absolute inset-0 bg-slate-900/95 flex items-center justify-center p-6 text-rose-400 text-sm font-medium z-30">
            {loadError}
          </div>
        )}
      </div>
    )
  },
)

HeadViewport3D.displayName = 'HeadViewport3D'
