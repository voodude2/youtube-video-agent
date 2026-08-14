/* Shorts Agent — plain ES modules-free JS. No build step, no framework. */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const api = async (path, options = {}) => {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `${res.status} ${res.statusText}`);
  return data;
};

const clock = (s) => {
  s = Math.round(s || 0);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

const state = { view: "new", jobs: [], job: null, stream: null, options: null,
                projects: [], project: null, cutPick: [] };

/* Anything that calls a paid API goes through here. The server refuses a job
   without `confirm`, so a stray click cannot spend credits — and a render,
   once started, cannot be stopped safely. */
async function spend(question, body) {
  if (!window.confirm(`${question}\n\nThis calls the Gemini and ElevenLabs APIs and cannot be stopped once it starts.`))
    return null;
  const job = await api("/api/jobs", { method: "POST", body: { ...body, confirm: true } });
  show("queue");
  await refreshJobs();
  openJob(job.id);
  return job;
}

/* ── Navigation ────────────────────────────────────────────────────── */
function show(view) {
  state.view = view;
  $$(".tab").forEach((t) => t.classList.toggle("on", t.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("on", v.id === `view-${view}`));
  if (view === "projects") loadProjects();
  if (view === "cut") loadCutSources();
  if (view === "settings") loadSettings();
  if (view === "queue") refreshJobs();
  if (view === "upscale") loadVideos();
}
$$(".tab").forEach((t) => t.addEventListener("click", () => show(t.dataset.view)));

/* ── New video ─────────────────────────────────────────────────────── */
state.format = "short";
state.style = "comic_noir";
state.free = false;

/* Free stock and generated pictures are different products, not a toggle on
   one. Picking stock retires the whole look system — there is nothing to
   choose a style for — so the style grid goes away rather than sitting there
   doing nothing. */
function setSource(free) {
  state.free = free;
  $$("#f-source button").forEach((b) =>
    b.classList.toggle("on", (b.dataset.free === "1") === free));
  $("#f-style").closest(".field").hidden = free;
  $("#f-image-model").closest(".field").hidden = free;
  $("#f-source-note").textContent = free
    ? "Every beat is a real licensed clip or photo. Nothing is drawn, so no style is applied — the pictures look like what they are of."
    : "Every beat is drawn to one visual grammar, in whichever look you pick.";
}
$$("#f-source button").forEach((b) =>
  b.addEventListener("click", () => setSource(b.dataset.free === "1")));

const seconds = $("#f-seconds");
const minutes = $("#f-minutes");

/* Both formats share one slider position and one estimate; only the units and
   the pacing table behind them differ. */
function lengthHint() {
  const o = state.options;
  if (!o) return;
  const short = state.format === "short";
  const total = short ? +seconds.value : +minutes.value * 60;
  const p = o.pacing[short ? "short" : "long"];

  $("#f-length-out").textContent = short
    ? `${total}s`
    : `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  $("#f-length-hint").textContent =
    `≈ ${Math.round(total / p.seconds_per_scene)} shots · ` +
    `≈ ${Math.round((total * p.speaking_fraction) / 60 * p.wpm)} words`;
}
seconds.addEventListener("input", lengthHint);
minutes.addEventListener("input", lengthHint);

function setFormat(format) {
  state.format = format;
  $$("#f-format button").forEach((b) => b.classList.toggle("on", b.dataset.format === format));
  const short = format === "short";
  seconds.hidden = !short;
  minutes.hidden = short;
  $("#f-vertical-wrap").hidden = short;
  $("#format-sub").textContent = short
    ? "One claim, told straight. Hook first, loop at the end."
    : "Acts, locked characters, a shot list. The armchair documentary.";
  lengthHint();
}
$$("#f-format button").forEach((b) =>
  b.addEventListener("click", () => setFormat(b.dataset.format)));

function paintStyles() {
  $("#f-style").innerHTML = state.options.styles.map((s) => `
    <button type="button" class="style ${s.name === state.style ? "on" : ""}"
            data-style="${s.name}" title="${esc(s.blurb)}">
      <b>${esc(s.label)}</b><small>${esc(s.blurb)}</small>
    </button>`).join("");
  $$("#f-style .style").forEach((b) => b.addEventListener("click", () => {
    state.style = b.dataset.style;
    // A flat style may switch depth off, but choosing a rich style must never
    // silently switch it on. Depth is deliberately opt-in because a bad map can
    // tear a character apart during an otherwise clean camera move.
    const picked = state.options.styles.find((s) => s.name === state.style);
    if (picked && picked.name !== "random" && picked.flat) {
      $("#f-parallax").checked = false;
    }
    paintStyles();
  }));
}

$("#f-voice-pick").addEventListener("click", (e) => {
  e.preventDefault();
  show("settings");
});

$("#btn-create").addEventListener("click", async () => {
  const topic = $("#f-topic").value.trim();
  if (!topic) { $("#create-hint").textContent = "It needs a topic."; return; }

  const short = state.format === "short";
  const payload = {
    kind: "short",                 // the job kind; `format` is what it makes
    format: state.format,
    topic,
    brief: $("#f-brief").value.trim(),
    seconds: +seconds.value,
    minutes: +minutes.value,
    vertical: !short && $("#f-vertical").checked,
    language: $("#f-language").value.trim(),
    style_preset: state.style,
    voice_id: $("#f-voice").value.trim(),
    tts_backend: $("#f-tts").value,
    image_model: $("#f-image-model").value,
    motion_intensity: $("#f-motion").value,
    draft: $("#f-draft").checked,
    parallax: $("#f-parallax").checked,
    micro_animation: $("#f-micro").checked,
    blinks: $("#f-micro").checked,
    sfx: $("#f-sfx").checked,
    loudness: $("#f-loudness").checked,
    // Each format wants a different caption style, so the checkbox says which
    // rather than merely that — an empty string here would mean "leave it".
    caption_style: $("#f-captions").checked
      ? (short ? "shorts" : "documentary")
      : "none",
    free_media: state.free,
    fact_check: $("#f-factcheck").checked,
    research: $("#f-research").checked,
    review: $("#f-review").checked,
  };

  const p = state.options.pacing[short ? "short" : "long"];
  const total = short ? payload.seconds : payload.minutes * 60;
  const shots = Math.round(total / p.seconds_per_scene);
  const what = short ? `${payload.seconds}s Short` : `${payload.minutes}-minute documentary`;

  $("#btn-create").disabled = true;
  try {
    const question = payload.review
      ? `Write the script for a ${what}?\nNothing is drawn or recorded until you approve it.`
      : payload.free_media
        ? `Write AND produce a ${what} in free mode?\nPictures come from stock at no cost — you still pay for ${shots} voice lines.`
        : `Write AND fully produce a ${what}?\nAbout ${shots} images and ${shots} voice lines.`;
    const job = await spend(question, payload);
    $("#create-hint").textContent = job ? "" : "Cancelled.";
  } catch (err) {
    $("#create-hint").textContent = err.message;
  } finally {
    $("#btn-create").disabled = false;
  }
});

/* ── Queue ─────────────────────────────────────────────────────────── */
async function refreshJobs() {
  state.jobs = await api("/api/jobs");
  const running = state.jobs.filter((j) => j.status === "running" || j.status === "queued");
  $("#queue-badge").textContent = running.length || "";
  $("#rail-status").textContent = running.length
    ? `${running[0].status} · ${running[0].stage_label || running[0].kind}` : "idle";

  $("#job-list").innerHTML = state.jobs.map((j) => `
    <div class="job ${j.status} ${state.job === j.id ? "on" : ""}" data-id="${j.id}">
      <div class="t">${esc(j.title)}</div>
      <div class="m">${j.status} · ${clock(j.elapsed)}${j.stage_label ? " · " + esc(j.stage_label) : ""}</div>
    </div>`).join("") || `<p class="empty">Nothing yet.</p>`;

  $$("#job-list .job").forEach((el) =>
    el.addEventListener("click", () => openJob(el.dataset.id)));
}

function stageChips(job) {
  const stages = state.options?.stages || [];
  return stages.map((s, i) => {
    const cls = job.stage === s.name ? "active"
      : (job.stage_index > i + 1 || job.status === "done") ? "done" : "";
    return `<span class="stage ${cls}">${esc(s.label)}</span>`;
  }).join("");
}

function renderJob(job, logLines) {
  const pct = Math.round((job.status === "done" ? 1 : job.progress) * 100);
  $("#job-detail").innerHTML = `
    <h2 style="margin-top:0">${esc(job.title)}</h2>
    <div class="m" style="color:var(--dim);font-size:13px">
      ${job.status} · ${clock(job.elapsed)}${job.project ? " · " + esc(job.project) : ""}
    </div>
    <div class="bar" style="margin-top:14px"><i style="width:${pct}%"></i></div>
    <div class="stages">${stageChips(job)}</div>
    ${job.error ? `<p style="color:var(--bad)">${esc(job.error)}</p>` : ""}
    <div class="actions" style="margin-bottom:14px">
      ${job.project ? `<button class="small" id="job-open">Open project</button>` : ""}
      ${job.status === "queued" ? `<button class="small danger" id="job-cancel">Cancel</button>` : ""}
    </div>
    <div class="log" id="job-log">${logLines.map(esc).join("\n")}</div>`;

  const log = $("#job-log");
  log.scrollTop = log.scrollHeight;

  $("#job-open")?.addEventListener("click", () => { show("projects"); openProject(job.project); });
  $("#job-cancel")?.addEventListener("click", async () => {
    try { await api(`/api/jobs/${job.id}/cancel`, { method: "POST" }); refreshJobs(); }
    catch (e) { alert(e.message); }
  });
}

async function openJob(id) {
  state.job = id;
  state.stream?.close();
  refreshJobs();

  const job = await api(`/api/jobs/${id}`);
  const lines = job.log || [];
  renderJob(job, lines);

  if (["done", "failed", "cancelled"].includes(job.status)) return;

  const stream = new EventSource(`/api/jobs/${id}/stream`);
  state.stream = stream;
  let current = job;

  stream.addEventListener("log", (e) => {
    lines.push(...JSON.parse(e.data));
    const log = $("#job-log");
    if (log) {
      const stuck = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
      log.textContent = lines.join("\n");
      if (stuck) log.scrollTop = log.scrollHeight;
    }
  });
  stream.addEventListener("state", (e) => {
    current = JSON.parse(e.data);
    renderJob(current, lines);
    refreshJobs();
  });
  stream.addEventListener("end", () => { stream.close(); refreshJobs(); });
  stream.onerror = () => stream.close();
}

/* ── Projects ──────────────────────────────────────────────────────── */
async function loadProjects() {
  state.projects = await api("/api/projects");
  $("#project-grid").innerHTML = state.projects.map((p) => `
    <div class="pcard ${state.project === p.slug ? "on" : ""}" data-slug="${p.slug}">
      <span class="pill ${p.mode}">${p.mode === "short" ? "Short" : "Documentary"}</span>
      <div class="t">${esc(p.title)}</div>
      <div class="m">${p.shots} shots · ${p.seconds ? clock(p.seconds) : "—"}
        ${p.has_video || p.has_short ? " · 🎬" : ""}</div>
    </div>`).join("") || `<p class="empty">No projects yet.</p>`;

  $$("#project-grid .pcard").forEach((el) =>
    el.addEventListener("click", () => openProject(el.dataset.slug)));
}

async function openProject(slug) {
  state.project = slug;
  await loadProjects();
  const p = await api(`/api/projects/${slug}`);
  const file = (name) => `/api/projects/${slug}/file/${name}`;
  const thumb = (n) => `/api/projects/${slug}/thumb/images/scene_${String(n).padStart(2, "0")}.png`;
  const video = p.has_short ? "short.mp4" : p.has_video ? "video.mp4" : null;
  const vertical = p.orientation === "vertical";

  $("#project-detail").innerHTML = `
    <div class="detail-head">
      ${video ? `<video src="${file(video)}" controls playsinline
                   style="width:${p.orientation === "vertical" ? 250 : 420}px"></video>` : ""}
      <div style="flex:1;min-width:280px">
        <h2 style="margin-top:0">${esc(p.title)}</h2>
        ${p.hook_text ? `<p style="margin:0 0 8px"><b style="color:var(--accent)">Hook:</b> ${esc(p.hook_text)}</p>` : ""}
        <p class="sub" style="margin-bottom:12px">${esc(p.logline || "")}</p>
        <div class="checks-list">${(p.checks || []).map((c) => `
          <div class="${c.status}"><span class="n">${esc(c.name)}</span><span>${esc(c.detail)}</span></div>
        `).join("") || `<span class="hint">No checks yet — they run after a render.</span>`}</div>
      </div>
    </div>

    <div class="actions" style="margin:18px 0">
      <button class="primary" id="p-render">${video ? "Re-render" : "Render it"}</button>
      <button id="p-save">Save script</button>
      ${video ? `<a href="${file(video)}" download><button class="ghost">Download</button></a>` : ""}
      <button class="ghost danger" id="p-delete">Delete</button>
      <span class="hint" id="p-hint">${p.words} words · ${p.shots.length} shots</span>
    </div>

    <h2>Shots</h2>
    <div class="shots ${vertical ? "tall" : "wide"}"></div>

    ${p.youtube_txt ? `<h2>Upload package</h2><pre class="txt">${esc(p.youtube_txt)}</pre>` : ""}`;

  // Built separately: the template above is long enough without it inline.
  $("#project-detail .shots").innerHTML = p.shots.map((s) => `
    <div class="shot" data-index="${s.index}">
      ${s.has_image
        ? `<img src="${thumb(s.index)}" loading="lazy" alt="shot ${s.index}">`
        : `<div class="noimg">no still</div>`}
      <div>
        <textarea data-narration="${s.index}">${esc(s.narration)}</textarea>
        <div class="meta">#${s.index} ${esc(s.role || s.beat)} · ${esc(s.motion)} · ${esc(s.transition)}
          ${s.duration ? ` · ${s.duration.toFixed(1)}s` : ""}${s.has_audio ? " · 🎙" : ""}</div>
      </div>
      <div class="side">
        <button class="small" data-redo="${s.index}">Redraw</button>
        <button class="small ghost" data-redo-motion="${s.index}">Motion</button>
      </div>
    </div>`).join("");

  $("#p-save").addEventListener("click", async () => {
    const shots = $$("[data-narration]").map((t) => ({
      index: +t.dataset.narration, narration: t.value,
    }));
    const res = await api(`/api/projects/${slug}/script`, { method: "PUT", body: { shots } });
    $("#p-hint").textContent = res.changed
      ? `${res.changed} line(s) changed — they will be re-recorded, the rest is reused.`
      : "Nothing changed.";
  });

  $("#p-render").addEventListener("click", () =>
    spend(`Render “${p.title}”?\n${p.shots.length} shots. Anything already on disk is reused.`,
          { kind: "produce", slug }));

  $("#p-delete").addEventListener("click", async () => {
    if (!confirm(`Delete “${p.title}” and every asset in it?`)) return;
    await api(`/api/projects/${slug}`, { method: "DELETE" });
    state.project = null;
    $("#project-detail").innerHTML = "";
    loadProjects();
  });

  $$("[data-redo]").forEach((b) => b.addEventListener("click", () =>
    spend(`Redraw shot ${b.dataset.redo} and re-render?\nIts still, depth map and animations are discarded and remade.`,
          { kind: "produce", slug, redo: [+b.dataset.redo] })));

  $$("[data-redo-motion]").forEach((b) => b.addEventListener("click", () =>
    spend(`Rebuild the animation on shot ${b.dataset.redoMotion} and re-render?\nThe still is kept — far cheaper than a redraw.`,
          { kind: "produce", slug, redo_motion: [+b.dataset.redoMotion] })));
}

/* ── Long → Short ──────────────────────────────────────────────────── */
async function loadCutSources() {
  const all = await api("/api/projects");
  const longs = all.filter((p) => p.mode !== "short" && p.images > 0);
  $("#cut-project").innerHTML = longs.map((p) =>
    `<option value="${p.slug}">${esc(p.title)} — ${p.shots} shots</option>`).join("")
    || `<option value="">No finished documentaries yet</option>`;
  if (longs.length) loadCutStrip(longs[0].slug);
  else { $("#cut-strip").innerHTML = ""; cutSummary(); }
}

$("#cut-project").addEventListener("change", (e) => loadCutStrip(e.target.value));

async function loadCutStrip(slug) {
  state.cutPick = [];
  if (!slug) return;
  const p = await api(`/api/projects/${slug}`);
  $("#cut-strip").innerHTML = p.shots.filter((s) => s.has_image).map((s) => `
    <figure data-index="${s.index}" title="${esc(s.narration)}">
      <img src="/api/projects/${slug}/thumb/images/scene_${String(s.index).padStart(2, "0")}.png" loading="lazy">
      <figcaption>${s.index}${s.duration ? ` · ${s.duration.toFixed(0)}s` : ""}</figcaption>
    </figure>`).join("");

  $$("#cut-strip figure").forEach((fig) => fig.addEventListener("click", () => {
    const i = +fig.dataset.index;
    const at = state.cutPick.indexOf(i);
    if (at >= 0) state.cutPick.splice(at, 1); else state.cutPick.push(i);
    paintCut(p);
  }));
  paintCut(p);
}

function paintCut(p) {
  const byIndex = Object.fromEntries(p.shots.map((s) => [s.index, s]));
  $$("#cut-strip figure").forEach((fig) => {
    const i = +fig.dataset.index;
    const at = state.cutPick.indexOf(i);
    fig.classList.toggle("on", at >= 0);
    fig.querySelector(".ord")?.remove();
    if (at >= 0) fig.insertAdjacentHTML("afterbegin", `<span class="ord">${at + 1}</span>`);
  });
  cutSummary(state.cutPick.reduce((t, i) => t + (byIndex[i]?.duration || 0), 0));
}

function cutSummary(total = 0) {
  const n = state.cutPick.length;
  const el = $("#cut-summary");
  // The narration was recorded for a documentary, so the estimate uses those
  // durations minus the pauses a Short strips out.
  const estimate = Math.max(0, total - n * 0.25);
  el.textContent = n
    ? `${n} shot(s) · ≈ ${estimate.toFixed(0)}s once the pauses are stripped`
    : "Nothing selected.";
  el.style.color = estimate > 59 ? "var(--bad)" : "";
  $("#btn-cut").disabled = n === 0;
}

$("#btn-cut").addEventListener("click", async () => {
  // The only job that spends nothing: every asset it uses is already on disk.
  const job = await api("/api/jobs", {
    method: "POST",
    body: { kind: "cut", slug: $("#cut-project").value, indices: state.cutPick },
  });
  show("queue"); await refreshJobs(); openJob(job.id);
});

/* ── Narrator picker ───────────────────────────────────────────────── */
/* One <audio> for the lot: a page full of players all playing at once is
   worse than useless when the whole point is comparing them. */
const player = new Audio();

async function loadVoices(target = "#voice-list", onPick = null) {
  const box = $(target);
  if (!box) return;
  box.innerHTML = `<p class="hint">Loading voices…</p>`;

  const data = await api("/api/voices");
  if (data.error) { box.innerHTML = `<p class="hint">${esc(data.error)}</p>`; return; }
  state.voices = data.voices;

  box.innerHTML = data.voices.map((v) => `
    <div class="voice ${v.id === (state.voice || data.current) ? "on" : ""}" data-id="${v.id}">
      <button class="play" data-preview="${esc(v.preview)}" title="Preview">▶</button>
      <div class="who">
        <b>${esc(v.name)}</b>
        <small>${esc(v.blurb)}</small>
      </div>
      <button class="small use" data-use="${v.id}">Use</button>
    </div>`).join("");

  $$(`${target} .play`).forEach((b) => b.addEventListener("click", () => {
    const url = b.dataset.preview;
    if (!url) return;
    const playing = !player.paused && player.src === url;
    $$(`${target} .play`).forEach((x) => (x.textContent = "▶"));
    if (playing) { player.pause(); return; }
    player.src = url;
    player.play().then(() => (b.textContent = "❚❚")).catch(() => {});
    player.onended = () => (b.textContent = "▶");
  }));

  $$(`${target} .use`).forEach((b) => b.addEventListener("click", () => {
    state.voice = b.dataset.use;
    loadVoices(target, onPick);
    onPick?.(b.dataset.use);
  }));
}

/* ── Settings ──────────────────────────────────────────────────────── */
async function loadSettings() {
  loadVoices("#voice-list", async (id) => {
    await api("/api/settings", { method: "PUT", body: { values: { ELEVENLABS_VOICE_ID: id } } });
    $("#settings-hint").textContent = `Narrator set. It applies to the next run — lines already recorded keep the old voice until they are re-recorded.`;
  });
  const data = await api("/api/settings");
  $("#settings-path").textContent = data.path;

  const groups = {};
  data.fields.forEach((f) => (groups[f.group] ||= []).push(f));

  $("#settings-form").innerHTML = Object.entries(groups).map(([name, fields]) => `
    <div class="card sgroup">
      <h2>${esc(name)}</h2>
      <div class="row">${fields.map((f) => `
        <label class="field grow">
          <span>${esc(f.label)} ${f.secret && f.set ? `<span class="set-set">· set</span>` : ""}</span>
          ${f.options
            ? `<select data-key="${f.key}">
                 <option value="">${esc(f.default || "default")}</option>
                 ${f.options.map((o) => `<option ${o === f.value ? "selected" : ""}>${esc(o)}</option>`).join("")}
               </select>`
            : `<input data-key="${f.key}" value="${esc(f.value)}"
                 placeholder="${f.secret ? (f.set ? "unchanged" : "not set") : esc(f.default)}">`}
        </label>`).join("")}
      </div>
    </div>`).join("");
}

$("#btn-settings").addEventListener("click", async () => {
  const values = {};
  $$("[data-key]").forEach((el) => { if (el.value.trim()) values[el.dataset.key] = el.value.trim(); });
  const res = await api("/api/settings", { method: "PUT", body: { values } });
  $("#settings-hint").textContent = `${res.written} setting(s) written. ${res.note || ""}`;
});

/* ── Boot ──────────────────────────────────────────────────────────── */
(async function boot() {
  state.options = await api("/api/options");
  const d = state.options.defaults;

  state.style = d.style_preset;
  paintStyles();

  const models = state.options.image_models;
  $("#f-image-model").innerHTML = models
    .map((m) => `<option value="${m.value}" ${m.id === d.image_model ? "selected" : ""}>${esc(m.label)}</option>`)
    .join("");
  const modelHint = () => {
    const m = models.find((x) => x.value === $("#f-image-model").value);
    $("#f-image-model-hint").textContent = m ? m.blurb : "";
  };
  $("#f-image-model").addEventListener("change", modelHint);
  modelHint();

  $("#f-language").value = d.language;
  seconds.value = state.options.seconds.default;
  seconds.max = state.options.seconds.max;
  minutes.value = state.options.minutes.default;
  minutes.max = state.options.minutes.max;
  setFormat("short");
  setSource(false);

  show("new");
  refreshJobs();
  setInterval(() => { if (!state.stream || state.stream.readyState === 2) refreshJobs(); }, 4000);
})();


/* ── Upscale ───────────────────────────────────────────────────────── */
const UP_HINTS = {
  animevideo: "Small network trained on cartoons and vector art. Fast — a few " +
              "minutes for a Short — and by far the best choice for anything drawn.",
  general:    "Photographic network, 27x larger. Right for filmed footage, but " +
              "roughly 25x slower: budget hours, not minutes.",
  lanczos:    "Classical resampling. Instant, and it never invents detail — it " +
              "cannot add what the source did not record.",
  "":         "The file keeps its resolution. Useful when you only want 60fps " +
              "or a 9:16 crop.",
};

async function loadVideos() {
  const list = await api("/api/videos");
  $("#up-source").innerHTML = list.map((v) =>
    `<option value="${v.path}">${v.label} — ${v.width}x${v.height} · ${v.fps}fps · ${v.seconds}s</option>`
  ).join("") || `<option value="">Nothing in output/ yet</option>`;
  upHint();
}

function upHint() {
  $("#up-model-hint").textContent = UP_HINTS[$("#up-model").value] ?? "";
}
$("#up-model")?.addEventListener("change", upHint);

$("#btn-upscale")?.addEventListener("click", async () => {
  const source = $("#up-source").value;
  if (!source) { $("#up-hint").textContent = "Pick a video first."; return; }

  const payload = {
    kind: "upscale",
    source,
    model: $("#up-model").value,
    scale: +$("#up-scale").value,
    fps60: $("#up-60fps").checked,
    vertical: $("#up-vertical").checked,
    title: source.split("/").pop(),
  };
  if (!payload.model && !payload.fps60 && !payload.vertical) {
    $("#up-hint").textContent = "Nothing to do — pick at least one option.";
    return;
  }

  $("#btn-upscale").disabled = true;
  try {
    // No confirmation dialog: this one runs locally and costs nothing.
    await api("/api/jobs", { method: "POST", body: payload });
    $("#up-hint").textContent = "Queued.";
    show("queue");
  } catch (err) {
    $("#up-hint").textContent = err.message;
  } finally {
    $("#btn-upscale").disabled = false;
  }
});


/* ── Upload ────────────────────────────────────────────────────────── */
/* Sent as multipart and streamed to disk server-side. XHR rather than fetch
   purely for `upload.onprogress`: these files are large by definition, and a
   two-gigabyte POST with no feedback looks identical to a hung page. */
function uploadVideo(file) {
  if (!file) return;
  const bar = $("#up-bar");
  const fill = bar.querySelector("i");
  bar.hidden = false;
  fill.style.width = "0%";
  $("#up-hint").textContent = `Uploading ${file.name}…`;

  const body = new FormData();
  body.append("file", file);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/videos");
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) fill.style.width = `${(e.loaded / e.total) * 100}%`;
  };
  xhr.onload = async () => {
    bar.hidden = true;
    if (xhr.status >= 400) {
      let detail = `${xhr.status}`;
      try { detail = JSON.parse(xhr.responseText).detail || detail; } catch {}
      $("#up-hint").textContent = detail;
      return;
    }
    const v = JSON.parse(xhr.responseText);
    await loadVideos();
    $("#up-source").value = v.path;
    $("#up-hint").textContent =
      `${v.label} — ${v.width}x${v.height} · ${v.fps}fps · ${v.seconds}s · ${v.mb} MB`;
  };
  xhr.onerror = () => { bar.hidden = true; $("#up-hint").textContent = "Upload failed."; };
  xhr.send(body);
}

$("#up-browse")?.addEventListener("click", () => $("#up-file").click());
$("#up-file")?.addEventListener("change", (e) => uploadVideo(e.target.files[0]));

const drop = $("#up-drop");
if (drop) {
  ["dragenter", "dragover"].forEach((type) =>
    drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((type) =>
    drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => uploadVideo(e.dataTransfer.files[0]));
}
