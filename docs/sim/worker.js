// Runs the real emergence/qs_emergence Python package in the browser (Pyodide), off the main
// thread so the page stays responsive. Messages to the page:
//   {type:"status", text}          loading progress
//   {type:"frame", ...}            one video frame of data (every frame_stride PDE steps)
//   {type:"done", seconds}         run finished
//   {type:"error", text}
// The page sends {type:"run", cfg} to start; stopping is done by terminating this worker.

importScripts("https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js");

const MODULES = ["__init__", "params", "grid", "solver", "fields", "agents", "network", "engine"];

// Python glue: build Params from the page's choices, run run_emergence, and send each frame
// as compact bytes (fields quantized to 0-255, agents as float32).
const GLUE = `
import sys, numpy as np
sys.path.insert(0, "/sim")
from qs_emergence.params import DEFAULT
from qs_emergence.engine import run_emergence
from pyodide.ffi import to_js
import js

def _u8(a):
    return to_js(np.clip(a, 0, 255).astype(np.uint8).tobytes())

def _f32(a):
    return to_js(np.ascontiguousarray(a, dtype=np.float32).tobytes())

def run(cfg):
    cfg = cfg.to_py()
    p = DEFAULT.with_changes(
        share_on=cfg["share"], pause_on=cfg["pause"], t_obs=float(cfg["hours"]),
        seed=int(cfg["seed"]), frame_stride=int(cfg["stride"]),
        gamma_LU=DEFAULT.gamma_LU / float(cfg["lactonase_div"]),
        qs_motility_on=cfg["qs_motility"],
        qs_gate_share=cfg["qs_gate"], qs_gate_relay=cfg["qs_gate"])
    js.postMessage(to_js({"type": "meta", "n": int(round(p.length / p.h)) + 1,
                          "length": p.length, "U_th": p.U_th, "food_divide": p.food_divide,
                          "t_obs": p.t_obs}, dict_converter=js.Object.fromEntries))

    def on_frame(s):
        h = s.history
        a = s.agents
        logU = (np.log10(np.maximum(s.U, 1e-11)) + 11.0) / 4.0 * 255.0   # 1e-11 .. 1e-7
        msg = {"type": "frame", "t": float(s.t),
               "S": _u8(s.S * 255.0), "U": _u8(logU), "G": _u8(s.G / 2.0 * 255.0),
               "qs_on": _u8((s.U >= p.U_th) * 255.0),
               "x": _f32(a.x), "y": _f32(a.y), "food": _f32(a.food),
               "n_agents": int(h["n_agents"][-1]), "n_starving": int(h["n_starving"][-1]),
               "food_centre": float(h["food_centre"][-1]), "S_centre": float(h["S_centre"][-1]),
               "n_contact": int(h["n_contact"][-1]), "n_transport": int(h["n_transport"][-1]),
               "U_max": float(h["U_max"][-1]), "activation_mean": float(h["activation_mean"][-1])}
        js.postMessage(to_js(msg, dict_converter=js.Object.fromEntries))

    run_emergence(p, on_frame=on_frame)
`;

let pyReady = null;

async function boot() {
  postMessage({ type: "status", text: "Loading Python (Pyodide) ..." });
  const py = await loadPyodide();
  postMessage({ type: "status", text: "Loading NumPy ..." });
  await py.loadPackage("numpy");
  postMessage({ type: "status", text: "Loading the model code ..." });
  py.FS.mkdirTree("/sim/qs_emergence");
  for (const m of MODULES) {
    const res = await fetch(`qs_emergence/${m}.py`);
    if (!res.ok) throw new Error(`could not load ${m}.py (${res.status})`);
    py.FS.writeFile(`/sim/qs_emergence/${m}.py`, await res.text());
  }
  await py.runPythonAsync(GLUE);
  return py;
}

onmessage = async (ev) => {
  if (ev.data.type !== "run") return;
  try {
    if (!pyReady) pyReady = boot();
    const py = await pyReady;
    postMessage({ type: "status", text: "Running the simulation ..." });
    const t0 = performance.now();
    py.globals.get("run")(ev.data.cfg);
    postMessage({ type: "done", seconds: (performance.now() - t0) / 1000 });
  } catch (err) {
    postMessage({ type: "error", text: String(err) });
  }
};
