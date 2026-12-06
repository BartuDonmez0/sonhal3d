// Fotograf uzerinde 3D burun simulasyonu.
//
// Duzenlenmis model, kisinin KENDI fotografinin kamerasindan (meta.photos: R, t, f) cizilir. Her piksel,
// ayni yuzey noktasinin ORIJINAL konumunun fotograftaki izdusumunden orneklenir (geri esleme). Sonuc:
//  - degismeyen her piksel fotografin kendisidir (yeniden ornekleme yok, bulaniklik yok),
//  - burun gercek fotograf dokusuyla (gozenek, isik, ten) yer degistirir,
//  - burun kuculunce acilan pikseller (profilde burnun onu, onden yanak) doldurulmus arka plandan gelir,
//  - normal degisimine gore hafif golgeleme farki uygulanir (kemer alininca sirttaki parlama da kayar).
// Uc gecis: (1) orijinal yuzeyin "hareket eden" kapsamasi, (2) duzenlenmis yuzeyin geri orneklemesi,
// (3) foto + arka plan + (2) birlestirme; tek / yan yana / perde.
import * as THREE from "three";
import { sessionUrl } from "./api.js";

const NEAR = 0.02, FAR = 8.0;

const VERT_COMMON = /* glsl */ `
  uniform mat3 uR; uniform vec3 uT; uniform float uF; uniform vec2 uWH; uniform vec2 uOff;
  attribute vec3 orig; attribute vec3 normal0;
  varying vec2 vUV; varying float vMove; varying float vShade; varying vec2 vFlow; varying vec2 vN2;
  uniform float uShadeK;
  vec3 camOf(vec3 X) { return uR * X + uT; }
  vec2 pxOf(vec3 X) { vec3 c = camOf(X); return uF * c.xy / c.z + 0.5 * uWH + uOff; }
  vec4 clipOf(vec3 X) {
    vec3 c = camOf(X);
    vec2 px = uF * c.xy / c.z + 0.5 * uWH + uOff;   // uOff: fotograf basina 2B hizalama
    vec2 ndc = vec2(px.x / uWH.x * 2.0 - 1.0, 1.0 - px.y / uWH.y * 2.0);
    float zn = (c.z - ${NEAR.toFixed(3)}) / (${FAR.toFixed(3)} - ${NEAR.toFixed(3)}) * 2.0 - 1.0;
    return vec4(ndc * c.z, zn * c.z, c.z);
  }
  void common_(void) {
    vUV = pxOf(orig) / uWH;
    vFlow = pxOf(orig) - pxOf(position);           // cikti pikselinden fotograftaki kaynagina (piksel)
    vMove = length(vFlow);                         // ekranda kayma (piksel)
    vec3 n0c = uR * normal0;
    vN2 = n0c.xy;                                  // orijinal yuzeyin ekran duzlemindeki dis normali (y asagi)
    vec3 L = normalize(vec3(0.0, -0.35, -1.0));    // kamera yonunden, hafif yukaridan
    float s1 = 0.45 + 0.55 * max(dot(uR * normal, L), 0.0);
    float s0 = 0.45 + 0.55 * max(dot(uR * normal0, L), 0.0);
    vShade = clamp(mix(1.0, s1 / max(s0, 1e-3), uShadeK), 0.85, 1.18);
  }
`;

const VERT_ORIG = VERT_COMMON + /* glsl */ `
  void main() { common_(); gl_Position = clipOf(orig); }
`;
const VERT_DEF = VERT_COMMON + /* glsl */ `
  void main() { common_(); gl_Position = clipOf(position); }
`;
// hareket esigi: < 0.05 px dokunulmaz (fotograf aynen), > 0.6 px tamamen geri ornekleme; arasi yumusak
const FRAG_ORIG = /* glsl */ `
  varying vec2 vUV; varying float vMove; varying float vShade;
  void main() { float a = smoothstep(0.05, 0.6, vMove); gl_FragColor = vec4(a, 1.0, smoothstep(0.6, 2.0, vMove), 1.0); }
`;
const FRAG_DEF = /* glsl */ `
  uniform sampler2D uPhoto, uMask; uniform vec2 uWH;
  varying vec2 vUV; varying float vMove; varying float vShade; varying vec2 vN2;
  void main() {
    vec2 uv = vUV;
    // model silueti gercek burundan tasiyorsa kaynak piksel arka plan olur -> iceri dogru ilk ten pikseli
    if (texture2D(uMask, uv).r < 0.5) {
      vec2 dir = -normalize(vN2 + vec2(1e-6));
      for (int i = 1; i <= 16; i++) {
        vec2 c2 = vUV + dir * float(i) * 1.5 / uWH;
        if (texture2D(uMask, c2).r >= 0.5) { uv = c2 + dir * 1.5 / uWH; break; }
      }
    }
    vec3 c = texture2D(uPhoto, uv).rgb * vShade;
    gl_FragColor = vec4(c, 1.0);     // kapsama alfasi; fotograf/model karisimi birlestirmede (akis b kanali)
  }
`;
// Akis alani: kaplanan HER yuzey (hareketsizler 0 akisla) alfa 1; 8 bit on-carpilmis kodlama
// rg = (u / FLOW_RANGE + 0.5) * a. Mipmap'leri model disina yaymak icin kullanilir (push-pull).
const FLOW_RANGE = 128.0;
const FLOW_ZERO = (128 / 255).toFixed(8);   // 8 bitte 0 akis tam temsil edilsin (0.5 -> 127.5 yuvarlanirdi)
const FRAG_FLOW = /* glsl */ `
  varying vec2 vUV; varying float vMove; varying float vShade; varying vec2 vFlow;
  void main() {
    vec2 u = clamp(vFlow / ${FLOW_RANGE.toFixed(1)}, -0.5, 0.5);
    // golgelenmesi degisen ama kaymayan yuzey (orta cizgi) de modelden gelsin: dikis cizgisi olmasin
    float a = max(smoothstep(0.05, 0.6, vMove), smoothstep(0.004, 0.03, abs(vShade - 1.0)));
    gl_FragColor = vec4(u + ${FLOW_ZERO}, a, 1.0);
  }
`;
const COMP_VERT = /* glsl */ `
  varying vec2 vS;
  void main() { vS = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;
const COMP_FRAG = /* glsl */ `
  uniform sampler2D uPhoto, uBg, uO, uD, uFl;
  uniform vec4 uCrop; uniform float uAfter; uniform float uSplit; uniform vec2 uView;  // uView: (x0, w) ekran payi
  uniform vec2 uWH; uniform float uDbg;
  varying vec2 vS;
  vec2 flowAt(vec4 f) {
    vec2 u = (f.rg - ${FLOW_ZERO} * f.a) / max(f.a, 1e-4) * ${FLOW_RANGE.toFixed(1)};
    return length(u) < 0.05 ? vec2(0.0) : u;   // gurultu esigi
  }
  void main() {
    vec2 p = uCrop.xy + vec2(vS.x, 1.0 - vS.y) * uCrop.zw;   // fotograf uv (ust = 0)
    if (p.x < 0.0 || p.y < 0.0 || p.x > 1.0 || p.y > 1.0) { gl_FragColor = vec4(0.11, 0.12, 0.13, 1.0); return; }
    vec3 photo = texture2D(uPhoto, p).rgb;
    float sx = uView.x + vS.x * uView.y;                       // tum tuval icinde x (perde icin)
    bool after = uAfter > 0.5 && sx >= uSplit;
    if (!after) { gl_FragColor = vec4(photo, 1.0); return; }
    vec2 q = vec2(p.x, 1.0 - p.y);                             // render hedefi (alt = 0)
    float o = textureLod(uO, q, 0.0).r;
    vec4 d = texture2D(uD, q);
    vec4 f0 = textureLod(uFl, q, 0.0);
    float inMesh = f0.a;
    // Model disi: akis alanini kaba seviyelerden ince seviyeye yayarak doldur (push-pull). Modelin silueti
    // fotograftaki burundan biraz kucuk/buyuk olsa da kenardaki gercek burun pikselleri birlikte kayar.
    // gercek burun model siluetinden 10-20 px tasabilir (uc alti): 8 ve 16 px olcekte genislet
    float oD = max(smoothstep(0.02, 0.15, textureLod(uO, q, 3.0).r), smoothstep(0.03, 0.12, textureLod(uO, q, 4.0).r)) * (1.0 - inMesh);  // genisletilmis eski burun (yalniz model disi)
    vec2 u = vec2(0.0); float w = 0.0;
    for (int l = 6; l >= 1; l--) {
      vec4 f = textureLod(uFl, q, float(l));
      float a = smoothstep(0.04, 0.35, f.a);
      u = mix(u, flowAt(f), a);
      w = max(w, a * clamp(1.0 - float(l - 1) / 6.0, 0.0, 1.0));   // en yakin seviye tam agirlik (iz kalmasin)
    }
    vec2 ps = p + u / uWH;
    vec2 qs = vec2(ps.x, 1.0 - ps.y);
    vec3 warped = texture2D(uPhoto, ps).rgb;
    warped = mix(warped, texture2D(uBg, p).rgb, smoothstep(0.3, 0.7, max(textureLod(uO, qs, 0.0).r, smoothstep(0.02, 0.15, textureLod(uO, qs, 3.0).r))));  // hala eski burun -> dolgu
    // akis zayifladiginda (w<1) duz fotografa degil, bosalan alan icin dolguya dus: eski burun hayalet kalmasin
    vec3 outside = mix(mix(photo, texture2D(uBg, p).rgb, max(o, oD)), warped, w);
    // model ici bosalma (arkadaki yuzey acilir) ancak belirgin kaymada (> ~1 px); piksel alti kaymada surekli
    // yuzey gerilmesidir, dolgu sizmasin (sirt daraltmada gri cizgi)
    vec4 oo = textureLod(uO, q, 0.0);
    vec3 inside = mix(photo, texture2D(uBg, p).rgb, oo.b);       // model ici acilan alan (onden kanat) -> dolgu
    vec3 base = mix(outside, inside, inMesh);
    // model rengi: kayan yuzeyde tam; kaymayan yuzeyde fotograf aynen. Orijinal modelin kaplamadigi (yeni
    // kaplanan) pikselde fotograf arka plandir -> hareket kucuk olsa da tamamen model.
    vec3 dcol = d.rgb / max(d.a, 1e-4);
    float aEff = max(max(f0.b, 1.0 - oo.g), o * (1.0 - oo.b));
    gl_FragColor = vec4(mix(base, dcol, clamp(d.a * aEff, 0.0, 1.0)), 1.0);
    if (uDbg > 0.5) gl_FragColor = vec4(o, d.a, inMesh, 1.0);
    if (uDbg > 2.5) { gl_FragColor = vec4(texture2D(uBg, p).rgb, 1.0); return; }
    if (uDbg > 1.5) gl_FragColor = vec4(w, length(u) / 20.0, textureLod(uO, qs, 0.0).r, 1.0);
  }
`;

function mat3(R) {
  const m = new THREE.Matrix3();
  m.set(R[0][0], R[0][1], R[0][2], R[1][0], R[1][1], R[1][2], R[2][0], R[2][1], R[2][2]);
  return m;
}

export class PhotoSim {
  constructor(canvas, stage, viewer) {
    this.canvas = canvas;
    this.stage = stage;
    this.viewer = viewer;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;   // fotograf pikselleri aynen gecsin
    this.renderer.autoClear = false;   // yan yana: iki alt-pencere ayni karede
    this.cam = new THREE.Camera();   // kullanilmaz: projeksiyon golgelendiricide
    this.items = [];
    this.tex = {};
    this.active = false;
    this.dirty = true;
    this.shadeK = 0.4;
    this.view = { cx: 0, cy: 0, ch: 1 };
    this._initInput();
    new ResizeObserver(() => this.resize()).observe(stage);
    const loop = () => { if (this.active) this.draw(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  get available() { return this.items.length > 0; }

  resize() {
    const w = this.stage.clientWidth, h = this.stage.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.W = w; this.H = h;
  }

  async load(meta, session) {
    this.dispose();
    this.meta = meta;
    this.session = session;
    // tum ana acilar listelenir; hizasi kotu olanlar (align_px > esik) secilince once uyari gosterilir,
    // kullanici "yine de goster" derse acilir (model burnu gercek burnun biraz yaninda cizilebilir)
    this.items = (meta.photos && meta.photos.items) || [];
    this.accepted = new Set();
    if (!this.items.length) return false;
    const def = this.viewer.def;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(def.base), 3));
    g.setAttribute("orig", new THREE.BufferAttribute(new Float32Array(def.base), 3));
    const N0 = def.normals(def.base);
    g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(N0), 3));
    g.setAttribute("normal0", new THREE.BufferAttribute(N0, 3));
    g.setIndex(new THREE.BufferAttribute(def.faces, 1));
    this.geom = g;
    this.uniforms = {
      uR: { value: new THREE.Matrix3() }, uT: { value: new THREE.Vector3() }, uF: { value: 1 },
      uWH: { value: new THREE.Vector2(1, 1) }, uOff: { value: new THREE.Vector2(0, 0) },
      uPhoto: { value: null }, uShadeK: { value: this.shadeK },
      uMask: { value: null },
    };
    const mk = (vs, fs) => new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: vs, fragmentShader: fs,
      side: THREE.DoubleSide, depthTest: true, depthWrite: true });
    this.meshO = new THREE.Mesh(g, mk(VERT_ORIG, FRAG_ORIG));
    this.meshD = new THREE.Mesh(g, mk(VERT_DEF, FRAG_DEF));
    this.meshF = new THREE.Mesh(g, mk(VERT_DEF, FRAG_FLOW));
    for (const m of [this.meshO, this.meshD, this.meshF]) m.frustumCulled = false;
    this.sceneO = new THREE.Scene(); this.sceneO.add(this.meshO);
    this.sceneD = new THREE.Scene(); this.sceneD.add(this.meshD);
    this.sceneF = new THREE.Scene(); this.sceneF.add(this.meshF);
    this.comp = new THREE.ShaderMaterial({
      uniforms: { uPhoto: { value: null }, uBg: { value: null }, uO: { value: null }, uD: { value: null },
        uFl: { value: null }, uWH: { value: new THREE.Vector2(1, 1) },
        uCrop: { value: new THREE.Vector4(0, 0, 1, 1) }, uAfter: { value: 1 }, uSplit: { value: 0 }, uDbg: { value: 0 },
        uView: { value: new THREE.Vector2(0, 1) } },
      vertexShader: COMP_VERT, fragmentShader: COMP_FRAG, depthTest: false, depthWrite: false,
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.comp);
    this.quad.frustumCulled = false;
    this.sceneC = new THREE.Scene(); this.sceneC.add(this.quad);
    await this.setPhoto((this.items.find((i) => this.usable(i)) || this.items[0]).name, true);
    return true;
  }

  dispose() {
    this.geom?.dispose();
    for (const t of Object.values(this.tex)) { t.photo.dispose(); t.bg.dispose(); t.mask?.dispose(); }
    this.tex = {};
    this.rtO?.dispose(); this.rtD?.dispose(); this.rtF?.dispose();
    this.rtO = this.rtD = this.rtF = null;
    this.items = [];
    this.current = null;
  }

  async _texture(item) {
    if (this.tex[item.name]) return this.tex[item.name];
    const L = new THREE.TextureLoader();
    const ld = (u) => L.loadAsync(sessionUrl(this.session, u)).then((t) => {
      t.flipY = false; t.colorSpace = THREE.NoColorSpace;
      t.minFilter = THREE.LinearFilter; t.generateMipmaps = false;
      return t;
    });
    const [photo, bg, mask] = await Promise.all([ld(item.url), ld(item.bg_url),
      item.mask_url ? ld(item.mask_url) : Promise.resolve(null)]);
    return (this.tex[item.name] = { photo, bg, mask });
  }

  /** Hizasi esigi gecen ya da kullanicinin "yine de goster" dedigi aci */
  usable(item) { return item.reliable !== false || this.accepted.has(item.name); }

  /** Arac/gorunum dugmesi: 3D gorunum kimligine en yakin fotograf (oturmayan aciya kendiliginden gecmez) */
  photoForView(id) {
    const names = this.items.filter((i) => this.usable(i)).map((i) => i.name);
    const pref = { front: ["front"], bottom: ["front"], right45: ["right45", "right90", "front"],
      left45: ["left45", "left90", "front"], right90: ["right90", "right45", "left90", "left45"],
      left90: ["left90", "left45", "right90", "right45"] }[id] || [id];
    return pref.find((n) => names.includes(n)) || names[0];
  }

  async setPhoto(name, force = false) {
    const item = this.items.find((i) => i.name === name);
    if (!item || (this.current && this.current.name === name)) return;
    if (!force && !this.usable(item)) { this.onWarn?.(item); return; }
    if (force) this.accepted.add(item.name);
    const t = await this._texture(item);
    this.current = item;
    const U = this.uniforms;
    U.uR.value = mat3(item.R);
    U.uT.value.set(...item.t);
    U.uF.value = item.f;
    U.uOff.value.set(...(item.offset || [0, 0]));
    U.uWH.value.set(item.width, item.height);
    U.uPhoto.value = t.photo;
    U.uMask.value = t.mask || this._whiteTex();
    this.rtO?.dispose(); this.rtD?.dispose();
    const opt = { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: true,
      colorSpace: THREE.NoColorSpace };
    // O mipmap'li: model silueti disinda kalan gercek burun seridi (birkac px) de 'bosalan alan' sayilsin
    this.rtO = new THREE.WebGLRenderTarget(item.width, item.height,
      { ...opt, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.rtD = new THREE.WebGLRenderTarget(item.width, item.height, opt);
    this.rtF?.dispose();
    // akis: yarim-float (mip seviyelerinde dusuk kaplamada 8 bit yuvarlama hatasi buyuyordu)
    this.rtF = new THREE.WebGLRenderTarget(item.width, item.height, { ...opt, generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter, type: THREE.HalfFloatType });
    const C = this.comp.uniforms;
    C.uPhoto.value = t.photo; C.uBg.value = t.bg; C.uO.value = this.rtO.texture; C.uD.value = this.rtD.texture;
    C.uFl.value = this.rtF.texture; C.uWH.value.set(item.width, item.height);
    this.fitView();
    this.dirty = true;
    this.onPhoto?.(name);
  }

  _whiteTex() {
    if (!this._white) {
      this._white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
      this._white.needsUpdate = true;
    }
    return this._white;
  }

  /** Baslangic kadraji: burun bolgesi ortada, yuz ekrani doldurur */
  fitView() {
    const it = this.current, def = this.viewer.def;
    const idx = new Set();
    for (const t of Object.values(this.meta.tools)) for (const i of t.idx) idx.add(i);
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    const R = it.R, T = it.t;
    for (const i of idx) {
      const X = def.base[3 * i], Y = def.base[3 * i + 1], Z = def.base[3 * i + 2];
      const cx = R[0][0] * X + R[0][1] * Y + R[0][2] * Z + T[0];
      const cy = R[1][0] * X + R[1][1] * Y + R[1][2] * Z + T[1];
      const cz = R[2][0] * X + R[2][1] * Y + R[2][2] * Z + T[2];
      if (cz <= 0) continue;
      const u = (it.f * cx) / cz + it.width / 2, v = (it.f * cy) / cz + it.height / 2;
      x0 = Math.min(x0, u); x1 = Math.max(x1, u); y0 = Math.min(y0, v); y1 = Math.max(y1, v);
    }
    if (x0 > x1) { this.view = { cx: it.width / 2, cy: it.height / 2, ch: it.height }; return; }
    const A = this._aspect();
    const ch = Math.min(it.height, Math.max((y1 - y0) * 2.6, ((x1 - x0) * 2.6) / A));
    this.view = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 + 0.06 * ch, ch };
  }

  _aspect() {
    const side = this.viewer.mode === "side";
    return ((this.W || 1) / (side ? 2 : 1)) / (this.H || 1);
  }

  _initInput() {
    const c = this.canvas;
    c.addEventListener("wheel", (e) => {
      if (!this.current) return;
      e.preventDefault();
      this.view.ch = Math.min(this.current.height * 1.2, Math.max(40, this.view.ch * Math.exp(e.deltaY * 0.0015)));
    }, { passive: false });
    let drag = null;
    c.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const k = this.view.ch / (this.H || 1);
      this.view.cx -= (e.clientX - drag.x) * k;
      this.view.cy -= (e.clientY - drag.y) * k;
      drag = { x: e.clientX, y: e.clientY };
    });
    c.addEventListener("pointerup", () => { drag = null; });
    c.addEventListener("dblclick", () => this.current && this.fitView());
  }

  /** Arac degerleri degisti: deforme konumlar + normaller */
  update() {
    if (!this.geom || !this.viewer.P) return;
    this.geom.attributes.position.array.set(this.viewer.P);
    this.geom.attributes.normal.array.set(this.viewer.N);
    this.geom.attributes.position.needsUpdate = true;
    this.geom.attributes.normal.needsUpdate = true;
    this.dirty = true;
  }

  _simulate() {
    const r = this.renderer;
    r.setClearColor(0x000000, 0);
    r.setRenderTarget(this.rtO); r.clear(); r.render(this.sceneO, this.cam);
    r.setRenderTarget(this.rtD); r.clear(); r.render(this.sceneD, this.cam);
    r.setRenderTarget(this.rtF); r.clear(); r.render(this.sceneF, this.cam);   // mipmap'ler otomatik
    r.setRenderTarget(null);
    this.dirty = false;
  }

  _crop(aspect) {
    const it = this.current, v = this.view;
    const cw = v.ch * aspect;
    return new THREE.Vector4((v.cx - cw / 2) / it.width, (v.cy - v.ch / 2) / it.height, cw / it.width, v.ch / it.height);
  }

  /** Bir alt-pencereye ciz (CSS piksel) */
  _drawPane(x, w, after, split) {
    const r = this.renderer, C = this.comp.uniforms;
    C.uCrop.value.copy(this._crop(w / this.H));
    C.uAfter.value = after ? 1 : 0;
    C.uSplit.value = split;
    C.uView.value.set(x / this.W, w / this.W);
    r.setViewport(x, 0, w, this.H);
    r.render(this.sceneC, this.cam);
  }

  draw() {
    if (!this.current || !this.W) return;
    if (this.dirty) this._simulate();
    const r = this.renderer, mode = this.viewer.mode;
    r.setScissorTest(false);
    r.setViewport(0, 0, this.W, this.H);
    r.setClearColor(0x1c1e21, 1);
    r.clear();
    if (mode === "side") {
      const hw = Math.floor(this.W / 2);
      this._drawPane(0, hw, false, 0);
      this._drawPane(hw, this.W - hw, true, 0);
    } else if (mode === "curtain") {
      this._drawPane(0, this.W, true, this.viewer.curtain);
    } else {
      this._drawPane(0, this.W, true, 0);
    }
  }

  /** Pafta / disa aktarma: tam fotograf cozunurlugunde sonrasi (canvas) */
  snapshot(after = true) {
    if (!this.current) return null;
    if (this.dirty) this._simulate();
    const it = this.current, r = this.renderer;
    const keep = { ...this.view }, W = this.W, H = this.H;
    const rt = new THREE.WebGLRenderTarget(it.width, it.height, { colorSpace: THREE.NoColorSpace });
    this.view = { cx: it.width / 2, cy: it.height / 2, ch: it.height };
    const C = this.comp.uniforms;
    C.uCrop.value.set(0, 0, 1, 1); C.uAfter.value = after ? 1 : 0; C.uSplit.value = 0; C.uView.value.set(0, 1);
    r.setRenderTarget(rt);
    r.setViewport(0, 0, it.width, it.height);
    r.clear();
    r.render(this.sceneC, this.cam);
    const px = new Uint8Array(it.width * it.height * 4);
    r.readRenderTargetPixels(rt, 0, 0, it.width, it.height, px);
    r.setRenderTarget(null);
    rt.dispose();
    this.view = keep; this.W = W; this.H = H;
    const c = document.createElement("canvas");
    c.width = it.width; c.height = it.height;
    const img = c.getContext("2d").createImageData(it.width, it.height);
    for (let y = 0; y < it.height; y++) {   // GL alt satirdan baslar
      img.data.set(px.subarray((it.height - 1 - y) * it.width * 4, (it.height - y) * it.width * 4), y * it.width * 4);
    }
    c.getContext("2d").putImageData(img, 0, 0);
    return c;
  }
}
