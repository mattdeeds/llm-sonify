// Render a trace with the JS sound engines (web/js/sound/), for the checks
// in sonify/sound_check.py.
//   node web/test/render.mjs --bundle web/model/sound.json --trace t.json --style ambient \
//        [--noise noise.f64] [--mode clock] --out out.f64 --info info.json
// out.f64: float64, the left channel then the right.
import { readFileSync, writeFileSync } from "node:fs";
import { renderTrace } from "../js/sound/player.js";
import { ArrayNoise } from "../js/sound/dsp.js";

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
const f64 = (path) => {
  const b = readFileSync(path);
  return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const bundle = JSON.parse(readFileSync(args.bundle, "utf8"));
const trace = JSON.parse(readFileSync(args.trace, "utf8"));
const cfg = bundle.styles[args.style];
const noise = args.noise ? new ArrayNoise(f64(args.noise)) : null;
const t0 = performance.now();
const r = renderTrace(trace, cfg, bundle, { mode: args.mode ?? "clock", noise });
const ms = performance.now() - t0;
const out = new Float64Array(2 * r.left.length);
out.set(r.left);
out.set(r.right, r.left.length);
writeFileSync(args.out, Buffer.from(out.buffer));
writeFileSync(args.info, JSON.stringify({ ms, seconds: r.left.length / r.sr, played: r.played, controls: r.controls,
  onsets: r.onsets, limiter: r.limiter }));
