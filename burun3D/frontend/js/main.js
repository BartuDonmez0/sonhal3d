// Uygulama: Kisi 1-2-3 kuyrugu, yukleme -> is -> goruntuleyici, araclar, karsilastirma, disa aktarma.
import * as api from "./api.js";
import { renderZones, escapeHtml } from "./upload.js";
import { Viewer, STD_VIEWS } from "./viewer.js";
import { PhotoSim } from "./photosim.js";
import { fmtValue, stepFor, MEASURES } from "./tools.js";
import { buildPafta, canvasToPdf, download } from "./pafta.js";
import { makeZip } from "./zip.js";

const $ = (id) => document.getElementById(id);
const IMG_RE = /\.(jpe?g|png|webp|heic|heif)$/i;
const VID_RE = /\.(mp4|mov|m4v|webm)$/i;

const STORE_KEY = "burun3d.persons";

/** 'Kişi 1' -> 'kisi1', 'Ayşe Yılmaz' -> 'ayseyilmaz' (sunucudaki safe_person ile ayni kural) */
function slugify(name) {
  const tr = { ç: "c", ğ: "g", ı: "i", ö: "o", ş: "s", ü: "u", Ç: "c", Ğ: "g", İ: "i", Ö: "o", Ş: "s", Ü: "u" };
  const s = name.replace(/[çğıöşüÇĞİÖŞÜ]/g, (c) => tr[c]).normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
    .toLowerCase().replace(/[^a-z0-9_-]+/g, "");
  return s.slice(0, 28) || "kisi";
}

function makePerson(label, key = null, session = null) {
  let base = key || slugify(label), k = base, i = 2;
  while (persons.some((q) => q.key === k)) k = `${base}-${i++}`;
  return {
    key: k, label,
    files: {}, photos: [], video: null, urls: {}, check: null, assignNotes: {},
    job: null, status: session ? "done" : "empty", queuePos: null, session, result: null,
    t0: null, t1: null, values: null, history: [],
  };
}

/** Kisi listesi (ad + kayitli model) tarayicida saklanir; fotograflar saklanmaz. */
function savePersons() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(persons.map((p) => ({ key: p.key, label: p.label, session: p.session })))); } catch { /* yok say */ }
}

const persons = [];
try {
  for (const q of JSON.parse(localStorage.getItem(STORE_KEY) || "[]")) {
    if (q && typeof q.label === "string" && q.label.trim()) persons.push(makePerson(q.label, q.key, q.session || null));
  }
} catch { /* bozuk kayit */ }
if (!persons.length) persons.push(makePerson("Kişi 1"));
let active = persons[0];
let viewer = null;
let photoSim = null;
let renderMode = "3d";
let checkTimer = null;
let checkSeq = 0;

// ------------------------------------------------------------------ yardimcilar
function toast(msg, ms = 3200) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), ms);
}
const secs = (s) => `${s.toFixed(1).replace(".", ",")} sn`;
const isImg = (f) => f.type.startsWith("image/") || IMG_RE.test(f.name);
const isVid = (f) => f.type.startsWith("video/") || VID_RE.test(f.name);

function setUrl(p, slot, file) {
  if (p.urls[slot]) URL.revokeObjectURL(p.urls[slot]);
  p.urls[slot] = file ? URL.createObjectURL(file) : null;
}

// ------------------------------------------------------------------ sekmeler + sure
const BADGE = { empty: "", ready: "Yüklendi", queued: "Sırada", running: "Çalışıyor", done: "Model hazır", failed: "Hata" };

function renderTabs() {
  const nav = $("personTabs");
  nav.innerHTML = "";
  for (const p of persons) {
    const tab = document.createElement("div");
    tab.className = "tab" + (p === active ? " on" : "");
    let badge = BADGE[p.status] || "";
    if (p.status === "queued" && p.queuePos) badge = `Sırada ${p.queuePos}.`;
    const cls = p.status === "done" ? "done" : p.status === "failed" ? "fail" : ["queued", "running"].includes(p.status) ? "run" : "";
    const b = document.createElement("button");
    b.className = "tab-main"; b.type = "button";
    b.innerHTML = `<span class="tab-name">${escapeHtml(p.label)}</span>${badge ? ` <span class="badge ${cls}">${badge}</span>` : ""}`;
    b.title = p.label;
    b.addEventListener("click", () => switchPerson(p));
    const x = document.createElement("button");
    x.className = "tab-x"; x.type = "button"; x.textContent = "×";
    x.title = `${p.label} sil`; x.setAttribute("aria-label", `${p.label} sil`);
    x.addEventListener("click", (e) => { e.stopPropagation(); removePerson(p); });
    tab.append(b, x);
    nav.appendChild(tab);
  }
  const add = document.createElement("form");
  add.className = "tab-add";
  add.innerHTML = `<button type="button" class="tab-plus" title="Yeni kişi ekle" aria-label="Yeni kişi ekle">+</button>
    <input type="text" maxlength="40" placeholder="Kişi adı, Enter" aria-label="Yeni kişinin adı" hidden>`;
  const plus = add.querySelector("button"), input = add.querySelector("input");
  const close = () => { input.hidden = true; plus.hidden = false; input.value = ""; };
  plus.addEventListener("click", () => { plus.hidden = true; input.hidden = false; input.focus(); });
  input.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  input.addEventListener("blur", () => { if (!input.value.trim()) close(); });
  add.addEventListener("submit", (e) => {
    e.preventDefault();
    const name = input.value.trim().replace(/\s+/g, " ");
    if (!name) return close();
    addPerson(name);
  });
  nav.appendChild(add);
}

function addPerson(label) {
  const p = makePerson(label);
  persons.push(p);
  savePersons();
  switchPerson(p);
}

function removePerson(p) {
  if (["queued", "running"].includes(p.status)) return toast(`${p.label} için model hazırlanıyor; bitince silebilirsiniz.`);
  const msg = p.session
    ? `"${p.label}" listeden silinsin mi?\n\nKayıtlı model diskte kalır, "Kayıtlı modeller" listesinden yine açılabilir.`
    : `"${p.label}" silinsin mi? Yüklenen fotoğraflar kaldırılacak.`;
  if (!confirm(msg)) return;
  for (const u of Object.values(p.urls)) if (u) URL.revokeObjectURL(u);
  const i = persons.indexOf(p);
  persons.splice(i, 1);
  if (!persons.length) persons.push(makePerson("Kişi 1"));
  savePersons();
  if (p === active) switchPerson(persons[Math.min(i, persons.length - 1)]);
  else renderTabs();
}

function tickTimer() {
  const p = active;
  const el = $("timerValue");
  if (p.t0) {
    const end = p.t1 ?? performance.now();
    el.textContent = secs((end - p.t0) / 1000);
    $("timer").style.background = p.t1 ? "rgba(111,227,196,.25)" : "rgba(255,210,122,.25)";
  } else {
    el.textContent = "—";
    $("timer").style.background = "";
  }
  if (p.t0 && !p.t1 && !$("progressBox").hidden) $("progressTime").textContent = secs((performance.now() - p.t0) / 1000);
  requestAnimationFrame(tickTimer);
}

function switchPerson(p) {
  active = p;
  renderTabs();
  if (p.status === "done" && p.session) openViewer(p);
  else showUpload();
}

// ------------------------------------------------------------------ yukleme ekrani
function showUpload() {
  $("viewerScreen").hidden = true;
  $("uploadScreen").hidden = false;
  setViewerChrome(false);
  $("uploadTitle").textContent = `${active.label} — Fotoğrafları yükleyin`;
  renderUpload();
  renderProgress();
}

function renderUpload() {
  let batch = $("batchPhotos");
  if (!batch) {
    batch = document.createElement("div"); batch.id = "batchPhotos";
    $("zones").before(batch);
  }
  for (const img of batch.querySelectorAll("img")) URL.revokeObjectURL(img.src);
  batch.replaceChildren();
  active.photos.forEach((file, index) => {
    const card = document.createElement("div"); card.className = "thumb";
    const img = document.createElement("img"); img.src = URL.createObjectURL(file); img.alt = file.name;
    const name = document.createElement("span"); name.className = "thumb-name"; name.textContent = file.name; name.title = file.name;
    const remove = document.createElement("button"); remove.className = "thumb-x"; remove.type = "button"; remove.textContent = "×";
    remove.title = "Kaldır"; remove.setAttribute("aria-label", `${file.name} kaldır`); remove.disabled = ["queued", "running"].includes(active.status);
    remove.onclick = () => { active.photos.splice(index, 1); renderUpload(); };
    card.append(img, name, remove); batch.append(card);
  });
  renderZones($("zones"), active, {
    onFile: (slot, f) => setSlot(active, slot, f),
    onClear: (slot) => setSlot(active, slot, null),
  });
  const p = active;
  const hasInput = p.photos.length > 0 || Object.keys(p.files).length > 0 || !!p.video;
  const busy = ["queued", "running"].includes(p.status);
  $("btnGenerate").disabled = !hasInput || busy;
  $("btnGenerate").textContent = busy ? "Model hazırlanıyor…" : "3D modeli oluştur";
  const ready = readyPersons();
  $("btnGenerateAll").hidden = ready.length < 2;
  $("btnGenerateAll").textContent = `Tüm kişileri sırayla oluştur (${ready.map((q) => q.label).join(" → ")})`;
  const s = $("checkSummary");
  if (!hasInput) s.textContent = "Fotoğrafları ve varsa bir videoyu topluca yükleyin.";
  else if (p.photos.length || p.video) s.textContent = `${p.photos.length} fotoğraf${p.video ? " ve 1 video" : ""} hazır. Kullanılabilir açılar ve net kareler model oluşturulurken seçilecek.`;
  else if (p.check && p.check.ok) s.innerHTML = `<span style="color:var(--ok)">✔ Fotoğraflar uygun.</span>`;
  else if (p.check) s.innerHTML = `<span style="color:var(--warn)">Bazı fotoğraflarda uyarı var — yine de devam edebilirsiniz.</span>`;
  else s.innerHTML = `<span class="muted">Fotoğraflar kontrol ediliyor…</span>`;
}

function setSlot(p, slot, file) {
  if (["queued", "running"].includes(p.status)) return toast("Model hazırlanıyor; tamamlanmasını bekleyin.");
  if (slot === "video") {
    if (file && !isVid(file)) return toast("Bu alan video içindir.");
    p.video = file;
  } else {
    if (file && !isImg(file)) return toast("Bu alana fotoğraf bırakın.");
    if (file) p.files[slot] = file; else delete p.files[slot];
    delete p.assignNotes[slot];
  }
  setUrl(p, slot, file);
  if (p.status === "empty") p.status = "ready";
  if (p === active) renderUpload();
  scheduleCheck(p);
}

function scheduleCheck(p) {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(() => runCheck(p), 250);
}

async function runCheck(p) {
  if (!Object.keys(p.files).length) { p.check = null; if (p === active) renderUpload(); return; }
  const seq = ++checkSeq;
  try {
    const res = await api.check(p.files);
    if (seq !== checkSeq) return;
    p.check = res;
  } catch (e) {
    p.check = null;
    toast("Kontrol yapılamadı: " + e.message);
  }
  if (p === active && !$("uploadScreen").hidden) renderUpload();
}

/** Ham girdileri sakla; sunucu model olustururken uygun gorunumleri secer. */
async function dropAll(fileList) {
  const p = active;
  if (["queued", "running"].includes(p.status)) return toast("Model hazırlanıyor; tamamlanmasını bekleyin.");
  const files = [...fileList];
  const vids = files.filter(isVid), imgs = files.filter(isImg);
  if (vids.length) { p.video = vids[0]; setUrl(p, "video", vids[0]); }
  for (const file of imgs) {
    if (!p.photos.some((f) => f.name === file.name && f.size === file.size && f.lastModified === file.lastModified)) p.photos.push(file);
  }
  if (p.photos.length || p.video) p.status = "ready";
  if (p === active) { renderUpload(); renderTabs(); }
  toast(`${imgs.length} fotoğraf eklendi${vids.length ? ", 1 video seçildi" : ""}. Model oluşturulurken otomatik analiz edilecek.`, 4500);
}

// ------------------------------------------------------------------ is gonderme + ilerleme
function showModal(check, onForce) {
  const list = $("modalList");
  const msgs = check?.messages?.length ? check.messages : ["Fotoğraf kontrolünden geçmedi."];
  list.innerHTML = msgs.map((m) => `<li class="${/eksik/i.test(m) ? "error" : ""}">${escapeHtml(m)}</li>`).join("");
  $("modalTitle").textContent = check?.kind === "missing_views" ? "Bazı açılar eksik"
    : check?.can_force ? "Bazı fotoğraflarda sorun olabilir" : "Girdi kontrolü";
  $("modalForce").hidden = !check?.can_force;
  $("modal").hidden = false;
  $("modalCancel").onclick = () => ($("modal").hidden = true);
  $("modalForce").onclick = () => { $("modal").hidden = true; onForce(); };
}

/** Girdisi olan ve kuyrukta olmayan kisiler. */
function readyPersons() {
  return persons.filter((q) => (q.photos.length > 0 || Object.keys(q.files).length > 0 || !!q.video) && !["queued", "running"].includes(q.status));
}

/** Tek tik: hazir kisiler sirayla sunucu kuyruguna (GPU'da teker teker islenir). Uyarili kisi atlanir. */
async function submitAll() {
  const skipped = [];
  for (const q of readyPersons()) {
    if (!q.photos.length && !q.video && q.check && !q.check.ok) { skipped.push(q.label); continue; }
    await submit(q);
  }
  if (skipped.length) toast(`${skipped.join(", ")}: fotoğraflarda uyarı var — kişinin sekmesinden onaylayın.`);
  else toast("Kişiler sırayla kuyruğa alındı.");
}

async function submit(p, force = false) {
  if (!force && !p.photos.length && !p.video && p.check && !p.check.ok) {
    return showModal(p.check, () => submit(p, true));
  }
  p.t0 = performance.now();
  p.t1 = null;
  p.status = "queued";
  p.stage = "Fotoğraflar gönderiliyor…";
  p.progress = 0;
  renderTabs();
  renderUpload();
  renderProgress();
  try {
    const { status, body } = await api.createJob(p.key, p.files, p.video, force, p.photos);
    if (status === 422) {
      p.status = "ready"; p.t0 = null;
      p.check = body.check;
      renderTabs(); renderUpload(); renderProgress();
      return showModal(body.check, () => submit(p, true));
    }
    p.job = body.job.id;
    p.queuePos = body.queue_position;
    poll(p);
  } catch (e) {
    p.status = "failed"; p.error = e.message;
    renderTabs(); renderUpload(); renderProgress();
  }
}

async function poll(p) {
  try {
    const j = await api.getJob(p.job);
    p.status = j.status;
    p.stage = j.stage;
    p.progress = j.progress;
    p.queuePos = j.queue_position;
    p.serverElapsed = j.elapsed_s;
    p.result = j.result;
    if (j.status === "done") {
      p.session = j.session;
      p.values = null; p.history = [];
      savePersons();
      renderTabs();
      if (p === active) openViewer(p);
      else toast(`${p.label} modeli hazır.`);
      return;
    }
    if (j.status === "failed") {
      p.error = j.error;
      renderTabs();
      if (p === active) { renderUpload(); renderProgress(); }
      return;
    }
  } catch (e) {
    p.stage = "Sunucuya ulaşılamıyor, tekrar deneniyor…";
  }
  renderTabs();
  if (p === active && !$("uploadScreen").hidden) renderProgress();
  setTimeout(() => poll(p), 400);
}

function renderProgress() {
  const p = active, box = $("progressBox");
  if (!["queued", "running", "failed"].includes(p.status)) { box.hidden = true; return; }
  box.hidden = false;
  let stage = p.stage || "Sırada bekliyor…";
  if (p.status === "queued") stage = p.queuePos ? `Sırada bekliyor (${p.queuePos}. sıra — önceki kişiler GPU'da)` : "Sırada bekliyor…";
  if (p.status === "failed") stage = "Model üretilemedi";
  $("progressStage").textContent = stage;
  $("progressBar").style.width = `${Math.round((p.progress || 0) * 100)}%`;
  $("progressBar").style.background = p.status === "failed" ? "var(--err)" : "";
  const notes = [];
  if (p.result?.video_message) notes.push(p.result.video_message);
  if (p.result?.forced) notes.push("Uyarılara rağmen devam edildi.");
  if (p.status === "failed") notes.push(p.error || "Bilinmeyen hata");
  $("progressNote").textContent = notes.join(" · ");
}

// ------------------------------------------------------------------ goruntuleyici
async function openViewer(p) {
  $("uploadScreen").hidden = true;
  $("viewerScreen").hidden = false;
  setViewerChrome(true);
  if (!viewer) initViewer();
  if (viewer.session !== p.session) {
    $("stageInfo").textContent = "Model yükleniyor…";
    try {
      await viewer.load(p.session);
      markView("front");
    } catch (e) {
      $("stageInfo").textContent = "";
      toast("Model açılamadı: " + e.message, 6000);
      return showUpload();
    }
  }
  if (photoSim.session !== p.session) {
    const ok = await photoSim.load(viewer.meta, p.session).catch((e) => { console.error(e); return false; });
    $("renderButtons").querySelector('[data-r="photo"]').disabled = !ok;
    renderPhotoTabs();
    if (!ok && renderMode === "photo") setRenderMode("3d");
  }
  if (!p.values) p.values = viewer.def.zeroValues();
  if (p.t0 && !p.t1) p.t1 = performance.now();   // F18: yuklemeden duzenlenebilir modele
  buildToolPanel();
  viewer.setValues(p.values);
  const r = p.result || {};
  const info = [];
  if (r.video_used) info.push(`Videodan ${r.video_frames_used} net kare seçildi`);
  if (r.vggt_used !== undefined) info.push(r.vggt_used ? "VGGT derinliği kullanıldı" : "VGGT atlandı");
  if (viewer.meta?.scale?.ipd_mm) info.push(`Göz bebekleri arası ${String(viewer.meta.scale.ipd_mm).replace(".", ",")} mm`);
  if (p.t0 && p.t1) info.push(`Süre ${secs((p.t1 - p.t0) / 1000)}`);
  $("stageInfo").textContent = info.join(" · ");
  renderTabs();
}

function initViewer() {
  viewer = new Viewer($("glCanvas"), $("overlay"), $("stage"));
  photoSim = new PhotoSim($("photoCanvas"), $("stage"), viewer);
  window.burun3d = { viewer, persons, photoSim };  // konsoldan dogrulama icin
  // arac degerleri ve gorunum degisimi fotograf simulasyonuna da gider
  const setValues0 = viewer.setValues.bind(viewer);
  viewer.setValues = (v) => { setValues0(v); photoSim.update(); };
  const setView0 = viewer.setView.bind(viewer);
  viewer.setView = (id, anim) => {
    setView0(id, anim);
    if (photoSim.available) photoSim.setPhoto(photoSim.photoForView(id));
  };
  photoSim.onPhoto = () => renderPhotoTabs();
  photoSim.onWarn = (item) => warnPhoto(item);
  $("renderButtons").addEventListener("click", (e) => {
    const r = e.target.dataset?.r;
    if (r && !e.target.disabled) setRenderMode(r);
  });
  const vb = $("viewButtons");
  for (const v of STD_VIEWS) {
    const b = document.createElement("button");
    b.textContent = v.label;
    b.dataset.view = v.id;
    b.addEventListener("click", () => { viewer.setView(v.id); markView(v.id); });
    vb.appendChild(b);
  }
  $("modeButtons").addEventListener("click", (e) => {
    const m = e.target.dataset?.mode;
    if (!m) return;
    viewer.setMode(m);
    for (const b of $("modeButtons").children) b.classList.toggle("on", b.dataset.mode === m);
    updateStageLabels();
  });
  $("btnMeasure").addEventListener("click", () => {
    viewer.showMeasure = !viewer.showMeasure;
    $("btnMeasure").setAttribute("aria-pressed", viewer.showMeasure);
  });
  $("btnHeat").addEventListener("click", () => {
    viewer.setHeat(!viewer.showHeat);
    $("btnHeat").setAttribute("aria-pressed", viewer.showHeat);
    updateHeatLegend();
  });
  // perde
  const handle = $("curtainHandle");
  let drag = false;
  const moveTo = (x) => {
    const r = $("stage").getBoundingClientRect();
    viewer.curtain = Math.min(0.97, Math.max(0.03, (x - r.left) / r.width));
    handle.style.left = `${viewer.curtain * 100}%`;
  };
  handle.addEventListener("pointerdown", (e) => { drag = true; handle.setPointerCapture(e.pointerId); e.stopPropagation(); });
  handle.addEventListener("pointermove", (e) => drag && moveTo(e.clientX));
  handle.addEventListener("pointerup", () => (drag = false));
  handle.style.left = "50%";

  $("btnUndo").addEventListener("click", undo);
  $("btnReset").addEventListener("click", resetTools);
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !$("viewerScreen").hidden) { e.preventDefault(); undo(); }
  });
  initExportMenu();
  $("btnBundle").addEventListener("click", () => exportBundle());
  $("btnGlbOrig").addEventListener("click", () => exportOriginal());
  $("btnGlbEdit").addEventListener("click", () => exportEdited());
  $("btnChanges").addEventListener("click", () => { const b = changesBlob(); saveExport("changes.json", b); download(b, `${active.key}_changes.json`); });
  $("btnPaftaPng").addEventListener("click", () => exportPafta("png"));
  $("btnPaftaPdf").addEventListener("click", () => exportPafta("pdf"));
  viewer.onMeasure = () => updateHeatLegend();
  updateStageLabels();
}

const PHOTO_LABEL = { front: "Ön", right45: "Sağ 45°", left45: "Sol 45°", right90: "Sağ profil", left90: "Sol profil" };

function setRenderMode(r) {
  renderMode = r;
  const photo = r === "photo";
  photoSim.active = photo;
  $("photoCanvas").hidden = !photo;
  $("glCanvas").style.visibility = photo ? "hidden" : "";
  $("overlay").style.visibility = photo ? "hidden" : "";
  $("photoTabs").hidden = !photo;
  if (!photo) { $("photoWarn").hidden = true; $("photoBadge").hidden = true; }
  else $("photoBadge").hidden = !(photoSim.current && photoSim.current.reliable === false);
  $("stage").classList.toggle("photo-mode", photo);
  $("viewGroup").hidden = photo;
  for (const b of $("renderButtons").children) b.classList.toggle("on", b.dataset.r === r);
  if (photo) { photoSim.resize(); if (photoSim.current) photoSim.fitView(); photoSim.dirty = true; }
  updateStageLabels();
}

function renderPhotoTabs() {
  const el = $("photoTabs");
  el.innerHTML = "";
  for (const it of photoSim.items) {
    const b = document.createElement("button");
    const bad = it.reliable === false;
    b.textContent = (PHOTO_LABEL[it.name] || it.name) + (bad ? " ⚠" : "");
    if (bad) { b.classList.add("warn"); b.title = "Bu açıda model fotoğrafa tam oturmuyor"; }
    b.classList.toggle("on", photoSim.current?.name === it.name);
    b.addEventListener("click", () => photoSim.setPhoto(it.name));
    el.appendChild(b);
  }
  const cur = photoSim.current;
  $("photoBadge").hidden = !(cur && cur.reliable === false);
  $("photoWarn").hidden = true;
}

/** Oturmayan aci secilince: uyari + "yine de goster" */
function warnPhoto(item) {
  const box = $("photoWarn");
  const name = PHOTO_LABEL[item.name] || item.name;
  const px = item.align_px != null ? ` (kayma ~${String(item.align_px).replace(".", ",")} px)` : "";
  box.querySelector(".pw-text").textContent =
    `${name}: model bu fotoğrafa tam oturmuyor${px}. Burnun kenarında hafif kayma görülebilir.`;
  box.querySelector(".pw-go").onclick = () => { box.hidden = true; photoSim.setPhoto(item.name, true); };
  box.querySelector(".pw-cancel").onclick = () => { box.hidden = true; };
  box.hidden = false;
}

function markView(id) {
  for (const b of $("viewButtons").children) b.classList.toggle("on", b.dataset.view === id);
}

function updateStageLabels() {
  const m = viewer.mode;
  $("labelLeft").hidden = m === "single";
  $("labelLeft").textContent = renderMode === "photo" ? "Öncesi (fotoğraf)" : "Öncesi";
  $("labelRight").textContent = m === "single" ? (toolsChanged() ? "Sonrası" : "Model") : "Sonrası";
  $("curtainHandle").hidden = m !== "curtain";
}

function updateHeatLegend() {
  $("heatLegend").hidden = !viewer?.showHeat;
  if (viewer?.showHeat) $("heatMax").textContent = `${viewer.heatMax} mm`;
}

const toolsChanged = () => active.values && Object.values(active.values).some((v) => Math.abs(v) > 1e-9);

// ------------------------------------------------------------------ araclar
function buildToolPanel() {
  const meta = viewer.meta;
  const basic = $("toolsBasic"), extra = $("toolsExtra");
  basic.innerHTML = ""; extra.innerHTML = "";
  for (const t of Object.values(meta.tools)) {
    const el = document.createElement("div");
    el.className = "tool";
    el.dataset.tool = t.id;
    const step = stepFor(t.unit);
    el.innerHTML = `
      <div class="row"><span class="name">${escapeHtml(t.name)}</span><span class="val"></span></div>
      <div class="range-row"><span>${fmtValue(t.min, t.unit)}</span>
        <input type="range" min="${t.min}" max="${t.max}" step="${step}" value="${active.values[t.id] || 0}" aria-label="${escapeHtml(t.name)}">
        <span>${fmtValue(t.max, t.unit)}</span></div>`;
    const input = el.querySelector("input");
    let before = null;
    const focus = () => {
      for (const o of document.querySelectorAll(".tool")) o.classList.toggle("active", o === el);
      if (viewer.currentView !== t.view) { viewer.setView(t.view); markView(t.view); }
    };
    input.addEventListener("pointerdown", () => { before = { ...active.values }; focus(); });
    input.addEventListener("focus", focus);
    input.addEventListener("keydown", () => { if (!before) before = { ...active.values }; });
    input.addEventListener("input", () => {
      if (!before) before = { ...active.values };
      active.values[t.id] = parseFloat(input.value);
      viewer.setValues(active.values);
      refreshToolValues();
    });
    input.addEventListener("change", () => {
      if (before && before[t.id] !== active.values[t.id]) active.history.push({ values: before, tool: t.id, to: active.values[t.id] });
      before = null;
      refreshToolValues();
    });
    el.addEventListener("click", (e) => { if (e.target !== input) focus(); });
    (t.basic ? basic : extra).appendChild(el);
  }
  refreshToolValues();
}

function refreshToolValues() {
  for (const el of document.querySelectorAll(".tool")) {
    const t = viewer.meta.tools[el.dataset.tool];
    const v = active.values[t.id] || 0;
    const val = el.querySelector(".val");
    val.textContent = fmtValue(v, t.unit);
    val.classList.toggle("zero", Math.abs(v) < 1e-9);
    const input = el.querySelector("input");
    if (parseFloat(input.value) !== v) input.value = v;
  }
  $("btnUndo").disabled = !active.history.length;
  $("btnReset").disabled = !toolsChanged();
  updateStageLabels();
  scheduleChangesSave();
}

/** Degisiklik listesi her duzenlemeden kisa sure sonra oturum klasorune yazilir (changes.json hep guncel). */
let changesSaveTimer = null, lastSavedChanges = null;
function scheduleChangesSave() {
  clearTimeout(changesSaveTimer);
  const session = active.session;
  changesSaveTimer = setTimeout(() => {
    if (!viewer || active.session !== session || viewer.session !== session) return;
    const sig = session + JSON.stringify(active.values);
    if (sig === lastSavedChanges) return;
    lastSavedChanges = sig;
    saveExport("changes.json", changesBlob());
  }, 1000);
}

function undo() {
  const h = active.history.pop();
  if (!h) return;
  active.values = { ...h.values };
  viewer.setValues(active.values);
  refreshToolValues();
}

function resetTools() {
  if (!toolsChanged()) return;
  active.history.push({ values: { ...active.values }, tool: "reset", to: 0 });
  active.values = viewer.def.zeroValues();
  viewer.setValues(active.values);
  refreshToolValues();
}

// ------------------------------------------------------------------ disa aktarma
function changesBlob() {
  const meta = viewer.meta;
  const tools = Object.values(meta.tools);
  const data = {
    person: active.key,
    person_label: active.label,
    session: active.session,
    created: new Date().toISOString(),
    model: `${active.key}_model.glb (düzenlenmemiş, dokulu)`,
    model_edited: `${active.key}_model_duzenlenmis.glb`,
    model_in_session_folder: "model.glb",
    units: { mm: "milimetre", "°": "derece", "%": "yüzde" },
    video_used: !!(active.result?.video_used ?? meta.video_used),
    video_frames_used: active.result?.video_frames_used ?? meta.video_frames_used ?? 0,
    values: Object.fromEntries(tools.map((t) => [t.id, active.values[t.id] || 0])),
    changes: tools.filter((t) => Math.abs(active.values[t.id] || 0) > 1e-9)
      .map((t) => ({ tool: t.id, name: t.name, value: active.values[t.id], unit: t.unit, view: t.view })),
    history: active.history.map((h) => ({ tool: h.tool, to: h.to })),
    measurements: Object.fromEntries(MEASURES.filter((m) => viewer.measureBefore[m.id] !== undefined).map((m) => [m.id, {
      name: m.name, unit: m.kind === "angle" ? "°" : "mm",
      before: +viewer.measureBefore[m.id].toFixed(2), after: +viewer.measureAfter[m.id].toFixed(2),
    }])),
    note: "Değerler modelde birebir mm/derece değişimdir; mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla kalibre edilmiştir.",
  };
  return new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
}

async function originalBlob() {
  const r = await fetch(api.sessionUrl(active.session, "model.glb"));
  if (!r.ok) throw new Error("model.glb okunamadı");
  return r.blob();
}

async function exportOriginal() {
  try { download(await originalBlob(), `${active.key}_model.glb`); }
  catch { toast("Model indirilemedi."); }
}

/** Teslim paketi: dokulu modeller + degisiklik JSON + pafta, tek ZIP (kisi adiyla). */
async function exportBundle() {
  const p = active;
  toast("Teslim paketi hazırlanıyor…", 8000);
  try {
    const k = p.key;
    const changes = changesBlob();
    const original = await originalBlob();
    const edited = await viewer.exportEditedGlb();
    await new Promise((r) => setTimeout(r, 30));
    const canvas = buildPafta(viewer, {
      personLabel: p.label, session: p.session, date: new Date().toLocaleString("tr-TR"),
      tools: Object.values(viewer.meta.tools), values: p.values,
      measureBefore: viewer.measureBefore, measureAfter: viewer.measureAfter,
    });
    const png = await new Promise((r) => canvas.toBlob(r, "image/png"));
    const pdf = await canvasToPdf(canvas);
    const zip = await makeZip([
      { name: `${k}_model.glb`, blob: original },
      { name: `${k}_changes.json`, blob: changes },
      { name: `${k}_model_duzenlenmis.glb`, blob: edited },
      { name: `${k}_pafta.pdf`, blob: pdf },
      { name: `${k}_pafta.png`, blob: png },
    ]);
    saveExport("changes.json", changes);
    saveExport("model_duzenlenmis.glb", edited);
    saveExport("pafta.png", png);
    saveExport("pafta.pdf", pdf);
    download(zip, `${k}_teslim.zip`);
    toast(`${p.label}: teslim paketi indirildi.`);
  } catch (e) {
    console.error(e);
    toast("Teslim paketi hazırlanamadı: " + e.message, 6000);
  }
}

async function exportEdited() {
  toast("Düzenlenmiş model hazırlanıyor…");
  try { const b = await viewer.exportEditedGlb(); saveExport("model_duzenlenmis.glb", b); download(b, `${active.key}_model_duzenlenmis.glb`); }
  catch (e) { toast("Dışa aktarılamadı: " + e.message); }
}

async function exportPafta(kind) {
  toast("Pafta hazırlanıyor…");
  await new Promise((r) => setTimeout(r, 30));
  const canvas = buildPafta(viewer, {
    personLabel: active.label, session: active.session, date: new Date().toLocaleString("tr-TR"),
    tools: Object.values(viewer.meta.tools), values: active.values,
    measureBefore: viewer.measureBefore, measureAfter: viewer.measureAfter,
  });
  if (kind === "png") {
    const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
    saveExport("pafta.png", blob);
    download(blob, `${active.key}_pafta.png`);
  } else {
    const pdf = await canvasToPdf(canvas);
    saveExport("pafta.pdf", pdf);
    download(pdf, `${active.key}_pafta.pdf`);
  }
  saveExport("changes.json", changesBlob());
}

/** Disa aktarilan dosyanin bir kopyasi oturum klasorune (sessions/<kisi>/<zaman>/exports/) */
async function saveExport(name, blob) {
  if (!active.session) return;
  try {
    const fd = new FormData();
    fd.append("name", name);
    fd.append("file", blob, name);
    const r = await fetch(`/api/sessions/${active.session}/exports`, { method: "POST", body: fd });
    if (!r.ok) console.warn("oturuma kaydedilemedi", name, r.status);
  } catch (e) { console.warn("oturuma kaydedilemedi", name, e); }
}

// ------------------------------------------------------------------ kayitli modeller
async function loadSaved() {
  try {
    const list = await api.listModels();
    const ul = $("savedList");
    ul.innerHTML = list.length ? "" : "<li class='muted'>Henüz model yok.</li>";
    for (const m of list) {
      const li = document.createElement("li");
      li.innerHTML = `<a>${escapeHtml(m.person)} · ${escapeHtml(m.created)}</a> <span class="muted small">(${(m.bytes / 1e6).toFixed(1).replace(".", ",")} MB)</span>`;
      li.querySelector("a").addEventListener("click", () => openSession(m.session));
      ul.appendChild(li);
    }
  } catch { /* sunucu yoksa sessiz */ }
}

function openSession(session) {
  const p = active;
  p.session = session; p.status = "done"; p.values = null; p.history = []; p.t0 = null; p.t1 = null; p.result = null;
  savePersons();
  renderTabs();
  openViewer(p);
}

// ------------------------------------------------------------------ baslat
function init() {
  const drop = $("dropAll");
  $("fileAll").addEventListener("change", (e) => { dropAll(e.target.files); e.target.value = ""; });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); dropAll(e.dataTransfer.files); });
  $("btnGenerate").addEventListener("click", () => submit(active));
  $("btnGenerateAll").addEventListener("click", () => submitAll());
  $("savedBox").addEventListener("toggle", () => $("savedBox").open && loadSaved());
  switchPerson(active);
  requestAnimationFrame(tickTimer);
  const q = new URLSearchParams(location.search);
  if (q.get("session")) openSession(q.get("session"));
  api.health().then((h) => {
    if (h?.errors?.pipeline) toast(/flame/i.test(h.errors.pipeline) ? "3D kafa şablonu (FLAME) dosyaları eksik: yeni model üretilemez, kayıtlı modeller açılabilir." : "3D akış hazır değil: " + h.errors.pipeline, 7000);
  }).catch(() => toast("Sunucuya ulaşılamıyor. Önce sunucuyu başlatın.", 6000));
}
init();

// ------------------------------------------------------------------ ust bar: indir menusu
function setViewerChrome(on) {
  $("exportWrap").hidden = !on;
  if (!on) closeExportMenu();
}

function closeExportMenu() {
  $("exportMenu").hidden = true;
  $("btnExport").setAttribute("aria-expanded", "false");
}

function initExportMenu() {
  const btn = $("btnExport"), menu = $("exportMenu");
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = menu.hidden;
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
  });
  menu.addEventListener("click", (e) => { if (e.target.closest("button")) closeExportMenu(); });
  document.addEventListener("click", (e) => { if (!$("exportWrap").contains(e.target)) closeExportMenu(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeExportMenu(); });
}
