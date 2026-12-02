// Interactive lab: runs emergence/qs_emergence in a Pyodide worker (sim/worker.js), draws each
// frame live on a canvas, then replays the stored frames into a MediaRecorder to make a video.

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const LABELS = {
  neither: "Control (no sharing, no pause)",
  share: "(a) Food sharing along the network",
  pause: "(b) Starvation signal + relay",
  both: "(a) + (b)",
};
const FPS = 24;

let worker = null;
let meta = null;
let frames = [];          // stored frame data for the video
let cfg = null;
let videoUrl = null;
let running = false;

// ---------- colour helpers ----------
const lerp = (a, b, t) => a + (b - a) * t;
function ramp(stops, t) {
  t = Math.min(1, Math.max(0, t));
  const k = Math.min(stops.length - 2, Math.floor(t * (stops.length - 1)));
  const f = t * (stops.length - 1) - k;
  const a = stops[k], b = stops[k + 1];
  return [lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)];
}
const FOOD = [[215, 48, 39], [254, 224, 139], [26, 152, 80]];
const GREEN = [[255, 255, 255], [0, 90, 50]];
const BLUE = [[255, 255, 255], [8, 48, 107]];
const PURPLE = [[255, 255, 255], [63, 0, 125]];

// ---------- drawing ----------
const off = document.createElement("canvas");
const offCtx = off.getContext("2d");

function drawField(bytes, n, stops, x0, y0, size, highlight) {
  off.width = n; off.height = n;
  const img = offCtx.createImageData(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = bytes[i * n + j] / 255;          // field[i, j]: i = x, j = y
      let c = ramp(stops, v);
      if (highlight && highlight[i * n + j] > 0) c = [240, 140, 0];
      const p = ((n - 1 - j) * n + i) * 4;       // y axis points up
      img.data[p] = c[0]; img.data[p + 1] = c[1]; img.data[p + 2] = c[2]; img.data[p + 3] = 255;
    }
  }
  offCtx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, x0, y0, size, size);
  ctx.strokeStyle = "#999"; ctx.strokeRect(x0, y0, size, size);
}

function drawCells(f, x0, y0, size) {
  ctx.fillStyle = "#f3f3f0"; ctx.fillRect(x0, y0, size, size);
  const L = meta.length;
  for (let k = 0; k < f.x.length; k++) {
    const c = ramp(FOOD, f.food[k] / meta.food_divide);
    ctx.fillStyle = `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
    ctx.fillRect(x0 + (f.x[k] / L) * size - 1, y0 + size - (f.y[k] / L) * size - 1, 2, 2);
  }
  ctx.strokeStyle = "#999"; ctx.strokeRect(x0, y0, size, size);
}

function drawPlot(x0, y0, w, h, upto, lines, yMax, title) {
  ctx.strokeStyle = "#444"; ctx.lineWidth = 1;
  ctx.strokeRect(x0, y0, w, h);
  ctx.fillStyle = "#222"; ctx.font = "15px system-ui, sans-serif";
  ctx.fillText(title, x0, y0 - 8);
  ctx.font = "12px system-ui, sans-serif"; ctx.fillStyle = "#555";
  ctx.fillText("0", x0 - 14, y0 + h + 4);
  ctx.fillText(String(+yMax.toPrecision(2)), x0 - 46, y0 + 10);
  ctx.fillText(`${meta.t_obs} h`, x0 + w - 24, y0 + h + 16);
  ctx.fillText("t", x0 + w / 2, y0 + h + 16);
  let ly = y0 + 18;
  for (const ln of lines) {
    ctx.strokeStyle = ln.color; ctx.lineWidth = 2; ctx.beginPath();
    for (let k = 0; k <= upto; k++) {
      const px = x0 + (frames[k].t / meta.t_obs) * w;
      const py = y0 + h - Math.min(1, frames[k][ln.key] / yMax) * h;
      k ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.stroke();
    ctx.fillStyle = ln.color; ctx.fillRect(x0 + 10, ly - 9, 14, 3);
    ctx.fillStyle = "#222"; ctx.fillText(ln.label, x0 + 30, ly - 4); ly += 16;
  }
  ctx.lineWidth = 1;
}

function draw(idx) {
  const f = frames[idx];
  const n = meta.n;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#111"; ctx.font = "bold 19px system-ui, sans-serif";
  const qs = (cfg.lactonase_div > 1 ? "  ·  quorum-capable lactonase" : "") + (cfg.qs_gate ? "  ·  QS-gated" : "");
  ctx.fillText(`${LABELS[cfg.exp]}${qs}  ·  seed ${cfg.seed}`, 20, 30);
  ctx.font = "16px system-ui, sans-serif";
  ctx.fillText(`t = ${f.t.toFixed(1)} h   cells = ${f.n_agents}   starving = ${f.n_starving}   ` +
               `islands = ${f.n_contact}   mean QS activation = ${f.activation_mean.toFixed(2)}`, 20, 52);

  const S = 290, xs = [20, 336, 652, 968], y0 = 90;
  const titles = ["Cells (colour = food reserve)", "Nutrient", "AHL (orange = QS ON)", "Starvation signal"];
  ctx.font = "15px system-ui, sans-serif"; ctx.fillStyle = "#222";
  titles.forEach((t, k) => ctx.fillText(t, xs[k], y0 - 8));
  drawCells(f, xs[0], y0, S);
  drawField(f.S, n, GREEN, xs[1], y0, S);
  drawField(f.U, n, BLUE, xs[2], y0, S, f.qs_on);
  drawField(f.G, n, PURPLE, xs[3], y0, S);

  const maxCells = Math.max(10, ...frames.slice(0, idx + 1).map((g) => g.n_agents)) * 1.1;
  drawPlot(70, 430, 520, 250, idx, [
    { key: "n_agents", label: "cells", color: "#333" },
    { key: "n_starving", label: "starving cells", color: "#d62728" },
  ], maxCells, "Colony over time");
  drawPlot(720, 430, 520, 250, idx, [
    { key: "food_centre", label: "centre food reserve", color: "#2f8f4e" },
    { key: "S_centre", label: "centre nutrient", color: "#1f77b4" },
  ], 1.2, "The centre");
}

// ---------- run ----------
const f32 = (u8) => new Float32Array(u8.slice().buffer);   // bytes from Python -> float32 values

function readCfg() {
  const exp = document.querySelector('input[name="exp"]:checked').value;
  return {
    exp, share: exp === "share" || exp === "both", pause: exp === "pause" || exp === "both",
    hours: +$("hours").value, stride: +$("stride").value, seed: +$("seed").value | 0,
    lactonase_div: $("qs_capable").checked ? 1000 : 1, qs_motility: $("qs_motility").checked,
    qs_gate: $("qs_gate").checked,
  };
}

function setLink(a, href, name) {
  if (href) { a.href = href; a.download = name; a.classList.remove("disabled"); a.removeAttribute("aria-disabled"); }
  else { a.removeAttribute("href"); a.classList.add("disabled"); a.setAttribute("aria-disabled", "true"); }
}

function setStatus(text, frac) {
  $("status").textContent = text;
  if (frac !== undefined) $("bar").style.width = `${Math.round(frac * 100)}%`;
}

function finished(text) {
  running = false;
  $("run").disabled = false; $("stop").disabled = true;
  $("render").disabled = frames.length < 2;
  if (frames.length) setLink($("dl_csv"), URL.createObjectURL(new Blob([toCsv()], { type: "text/csv" })), baseName() + ".csv");
  setStatus(text);
}

function baseName() {
  const qs = (cfg.lactonase_div > 1 ? "_qscapable" : "") + (cfg.qs_gate ? "_gated" : "");
  return `qs_${cfg.exp}${qs}_${cfg.hours}h_seed${cfg.seed}`;
}

$("run").onclick = () => {
  cfg = readCfg();
  frames = []; meta = null; running = true;
  if (videoUrl) { URL.revokeObjectURL(videoUrl); videoUrl = null; }
  setLink($("dl_video"), null); setLink($("dl_csv"), null);
  $("run").disabled = true; $("stop").disabled = false; $("render").disabled = true;
  if (!worker) worker = new Worker("sim/worker.js");
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === "status") setStatus(m.text, 0);
    else if (m.type === "meta") meta = m;
    else if (m.type === "frame") {
      frames.push({
        t: m.t, S: m.S, U: m.U, G: m.G, qs_on: m.qs_on,
        x: f32(m.x), y: f32(m.y), food: f32(m.food),
        n_agents: m.n_agents, n_starving: m.n_starving, food_centre: m.food_centre, S_centre: m.S_centre,
        n_contact: m.n_contact, n_transport: m.n_transport, U_max: m.U_max, activation_mean: m.activation_mean,
      });
      draw(frames.length - 1);
      setStatus(`Running ... t = ${m.t.toFixed(1)} of ${meta.t_obs} h (${frames.length} frames)`, m.t / meta.t_obs);
    } else if (m.type === "done") finished(`Done in ${Math.round(m.seconds)} s. ${frames.length} frames. Press "Make video".`);
    else if (m.type === "error") { finished("Error: " + m.text); console.error(m.text); }
  };
  worker.postMessage({ type: "run", cfg });
};

$("stop").onclick = () => {
  if (worker) { worker.terminate(); worker = null; }   // Python can't be interrupted; restart it next run
  finished(`Stopped at t = ${frames.length ? frames[frames.length - 1].t.toFixed(1) : 0} h. You can still make a video of what ran.`);
};

// ---------- video ----------
function pickMime() {
  const opts = ["video/mp4;codecs=avc1.42E01E", "video/mp4", "video/webm;codecs=vp9", "video/webm"];
  return opts.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
}

$("render").onclick = async () => {
  const mime = pickMime();
  if (!mime) { setStatus("This browser cannot record video (no MediaRecorder). Try Chrome, Edge or Firefox."); return; }
  $("render").disabled = true; $("run").disabled = true;
  const stream = canvas.captureStream(FPS);
  const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 6_000_000 });
  const chunks = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  const stopped = new Promise((r) => (rec.onstop = r));
  rec.start();
  for (let k = 0; k < frames.length; k++) {
    draw(k);
    setStatus(`Recording video ... frame ${k + 1} of ${frames.length} (keep this tab visible)`, (k + 1) / frames.length);
    await new Promise((r) => setTimeout(r, 1000 / FPS));
  }
  await new Promise((r) => setTimeout(r, 300));
  rec.stop();
  await stopped;
  const ext = mime.startsWith("video/mp4") ? "mp4" : "webm";
  videoUrl = URL.createObjectURL(new Blob(chunks, { type: mime.split(";")[0] }));
  setLink($("dl_video"), videoUrl, `${baseName()}.${ext}`);
  $("render").disabled = false; $("run").disabled = false;
  setStatus(`Video ready (${ext.toUpperCase()}, ${(frames.length / FPS).toFixed(1)} s). Click "Download video".`);
};

// ---------- data ----------
function toCsv() {
  const keys = ["t", "n_agents", "n_starving", "food_centre", "S_centre", "n_contact", "n_transport", "U_max", "activation_mean"];
  const head = `# ${LABELS[cfg.exp]}; seed ${cfg.seed}; lactonase divided by ${cfg.lactonase_div}; qs_motility ${cfg.qs_motility}; qs_gate ${cfg.qs_gate}\n`;
  return head + keys.join(",") + "\n" + frames.map((f) => keys.map((k) => f[k]).join(",")).join("\n") + "\n";
}

// placeholder frame before any run
ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.fillStyle = "#666"; ctx.font = "22px system-ui, sans-serif";
ctx.fillText("Choose an experiment and press Run.", 440, 360);
