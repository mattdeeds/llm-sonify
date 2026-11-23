"""A PNG per render: control signals aligned with the token text, the bus
levels, and a spectrogram of the audio, all on the playback time axis."""
from __future__ import annotations

import numpy as np

from .synth import METER_NAMES


def plot_render(trace: dict, audio: np.ndarray, info: dict, path, title: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram

    recs, norm, on = trace["records"], info["norm"], info["onsets"]
    tb, C, sr = info["block_t"], info["controls"], info["sr"]
    gen = np.array([r["phase"] == "gen" for r in recs])
    n_bands = sum(k.startswith("band") for k in C)

    fig, ax = plt.subplots(6, 1, figsize=(16, 15), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1.0, 1.6, 1.6, 1.3, 2.4]})

    # 1. confidence: entropy control, top-1 probability, accents; token labels on top
    a = ax[0]
    a.plot(tb, C["entropy"], color="C3", lw=1.6, label="entropy (smoothed control)")
    a.plot(on, norm["entropy"], ".", color="C3", ms=4, alpha=0.6)
    p_top = np.array([r["topk"]["p"][0] for r in recs])
    a.step(on, p_top, where="post", color="C0", lw=0.9, alpha=0.7, label="top-1 probability")
    acc = norm["accent"].copy()
    if not info.get("prompt_accents", False):
        acc[~gen] = 0.0  # not played unless [playback].prompt_accents
    if acc.max() > 0:
        m = acc > 0
        a.vlines(on[m], 0, acc[m], color="k", lw=2, label="surprisal accent")
    a.set_ylim(0, 1.05)
    a.legend(loc="upper right", fontsize=8, ncol=3)
    a.set_ylabel("confidence")
    sec = a.secondary_xaxis("top")
    gi = np.flatnonzero(gen & np.isfinite(on))
    step = max(1, len(gi) // 90)
    sec.set_xticks(on[gi[::step]])
    sec.set_xticklabels([repr(recs[i]["text"])[1:-1][:12] for i in gi[::step]], rotation=90, fontsize=7)
    if (~gen).any() and np.isfinite(on[~gen]).any():
        a.axvspan(np.nanmin(on[~gen]), np.nanmax(on[~gen]), color="0.9", zorder=-1)
        a.text(np.nanmin(on[~gen]), 1.0, " prompt sweep", fontsize=8, va="top", color="0.4")

    # 2. layer bands
    a = ax[1]
    B = np.stack([C[f"band{b}"] for b in range(n_bands)])
    a.imshow(B, aspect="auto", origin="lower", extent=(tb[0], tb[-1], -0.5, n_bands - 0.5),
             cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    a.set_yticks(range(n_bands), [f"band{b}" + (" early" if b == 0 else " late" if b == n_bands - 1 else "")
                                  for b in range(n_bands)], fontsize=8)
    a.set_ylabel("layer activity\n(drones)")

    # 3. reach and drift
    a = ax[2]
    ambient = "halo" in info.get("meter_names", ())
    labels = (("reach", "C2", "reach (recall, detrended) -> echo send"),
              ("reach_abs", "C8", "reach_abs (context length)" + ("" if ambient else " -> delay time")),
              ("drift", "C4", "drift (vs recent context) -> " + ("chord / key changes" if ambient
                                                                  else "stereo jump / drone beating")))
    for k, col, lab in labels:
        if k in C:
            a.plot(tb, C[k], color=col, lw=1.4, label=lab)
    a.set_ylim(0, 1.05)
    a.legend(loc="upper right", fontsize=8, ncol=3)
    a.set_ylabel("controls")

    # 4. notes: what each token played (dot size = level); the melody line if the engine has one
    a = ax[3]
    pts = [(on[i], note, amp) for i, pl in info.get("played", []) for note, amp, _ in pl["notes"]]
    if pts:
        x, y, s = np.array(pts).T
        a.scatter(x, y, s=4 + 60 * s / s.max(), color="C0", alpha=0.55, lw=0)
    mel = [(on[i], pl["melody"]) for i, pl in info.get("played", []) if pl.get("melody") is not None]
    if mel:
        a.plot(*np.array(mel).T, color="C3", lw=0.9, alpha=0.8, label="melody")
        # ambient: held word notes as dots on the line (light notes are the bare corners)
        words = [(on[i], pl["melody"]) for i, pl in info.get("played", [])
                 if pl.get("melody") is not None and pl.get("weight") == "word"]
        if words and any("weight" in pl for _, pl in info.get("played", [])):
            a.plot(*np.array(words).T, "o", color="C3", ms=3.5, label="word notes")
        rec = [(on[i], pl["recall"][0]) for i, pl in info.get("played", []) if pl.get("recall")]
        if rec:
            a.plot(*np.array(rec).T, "o", mfc="none", mec="C2", ms=6, mew=1.2, label="recall (quote)")
        a.legend(loc="upper right", fontsize=8, ncol=3)
    accs = [(on[i], pl["accent"][0]) for i, pl in info.get("played", []) if pl.get("accent")]
    if accs:
        a.plot(*np.array(accs).T, "k^", ms=5)
    # chords (ambient): a label where each starts, a solid line at a key change
    played = info.get("played", [])
    if played and "chord" in played[0][1]:
        top = max(n for _, pl in played for n, _, _ in pl["notes"]) + 2 if pts else 90
        starts = [(on[played[0][0]], played[0][1]["chord"], None)]
        starts += [(on[i], pl["chord"], pl["change"]) for i, pl in played if pl.get("change")]
        for x, name, kind in starts:
            if kind:
                a.axvline(x, color={"key": "k", "cadence": "C2"}.get(kind, "0.6"), lw=1.2 if kind == "key" else 0.8,
                          ls={"key": "-", "cadence": ":"}.get(kind, "--"))
            a.text(x, top, " " + name, fontsize=8, va="bottom", fontweight="bold" if kind == "key" else "normal")
        a.set_ylim(top=top + 6)
    a.set_ylabel("notes (MIDI)")

    # 5. bus levels
    a = ax[4]
    if info.get("meters") is not None:
        M = info["meters"]
        tm = tb[:len(M)]
        names = info.get("meter_names", METER_NAMES)[:-2]
        for j, name in enumerate(names):
            a.plot(tm, 20 * np.log10(np.maximum(M[:, j], 1e-5)), lw=1, label=name)
        a.set_ylim(-70, 0)
        a.legend(loc="upper right", fontsize=8, ncol=len(names))
    a.set_ylabel("bus RMS (dBFS)")

    # 6. spectrogram
    a = ax[5]
    mono = audio.mean(1)
    f, t, S = spectrogram(mono, fs=sr, nperseg=2048, noverlap=1536, scaling="spectrum")
    S = 10 * np.log10(S + 1e-12)
    vmax = S.max()
    a.pcolormesh(t, f, S, shading="auto", cmap="viridis", vmin=vmax - 80, vmax=vmax, rasterized=True)
    a.set_yscale("log")
    a.set_ylim(40, 12000)
    a.set_ylabel("Hz")
    a.set_xlabel("playback time (s)")

    text = trace["header"]["prompt"].replace("\n", " ")
    gen_text = (trace["end"] or {}).get("text", "").replace("\n", "↵")
    fig.suptitle(title or f"{text[:90]} │ {gen_text[:110]}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
