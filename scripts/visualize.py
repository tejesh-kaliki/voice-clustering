"""Project a Qdrant collection to 2-D and write a self-contained HTML scatter.

Unlike Qdrant's own Visualize tab this has no 10-colour limit, accepts your own
palette, and can colour by voice actor instead of character.

    uv run python scripts/visualize.py --out plot.html
    uv run python scripts/visualize.py --collections voices voices_resnet \
        --colors /path/to/colors.json --actors data/bookworm_voice_actors.json

Passing several collections renders them as side-by-side panels, each labelled
with its own leave-one-out accuracy, so approaches can be compared directly.

The output is one HTML file with the data inlined — no server, no CDN.
"""

from __future__ import annotations

import argparse
import colorsys
import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_id.store import QdrantUnavailable, VoiceStore  # noqa: E402


def fetch(store: VoiceStore) -> tuple[np.ndarray, list[dict]]:
    vectors, payloads, offset = [], [], None
    while True:
        points, offset = store.client.scroll(
            store.collection, limit=256, offset=offset,
            with_vectors=True, with_payload=True,
        )
        for point in points:
            vectors.append(point.vector)
            payloads.append(point.payload or {})
        if offset is None:
            break
    return np.asarray(vectors), payloads


def project(X: np.ndarray, method: str, seed: int) -> np.ndarray:
    """Reduce to 2-D. UMAP if available and asked for, else t-SNE, else PCA."""
    if method == "umap":
        try:
            from umap import UMAP

            return UMAP(n_components=2, metric="cosine", random_state=seed).fit_transform(X)
        except ImportError:
            print("umap-learn not installed; falling back to t-SNE", file=sys.stderr)
            method = "tsne"
    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = min(30, max(5, len(X) // 4))
        return TSNE(n_components=2, metric="cosine", init="pca",
                    perplexity=perplexity, random_state=seed).fit_transform(X)
    from sklearn.decomposition import PCA

    return PCA(n_components=2, random_state=seed).fit_transform(X)


def loo_accuracy(X: np.ndarray, labels: list[str], actors: list[str]) -> tuple[float, float]:
    """Leave-one-out nearest-centroid accuracy, scored per character and per actor."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    y = np.array(labels)
    names = sorted(set(y))
    sums = {n: X[y == n].sum(0) for n in names}
    counts = {n: int((y == n).sum()) for n in names}
    actor_of = dict(zip(labels, actors))

    char_hits = actor_hits = 0
    for i in range(len(X)):
        true = y[i]
        centroids, labs = [], []
        for n in names:
            total = sums[n] - X[i] if n == true else sums[n]
            count = counts[n] - 1 if n == true else counts[n]
            if count <= 0:
                continue
            v = total / count
            centroids.append(v / np.linalg.norm(v))
            labs.append(n)
        pred = labs[int(np.argmax(np.stack(centroids) @ X[i]))]
        char_hits += pred == true
        actor_hits += actor_of.get(pred, pred) == actor_of.get(true, true)
    return char_hits / len(X), actor_hits / len(X)


def palette(names: list[str], supplied: dict[str, str]) -> dict[str, str]:
    """Use supplied colours where given, generate distinct ones for the rest."""
    out: dict[str, str] = {}
    missing = []
    for name in names:
        hexval = supplied.get(name.lower())
        if hexval:
            out[name] = "#" + hexval.lstrip("#")
        else:
            missing.append(name)
    # Spread the leftovers around the hue circle so neighbours stay distinct.
    for i, name in enumerate(missing):
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hls_to_rgb(h, 0.58, 0.62)
        out[name] = "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))
    return out


def stamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s"


TEMPLATE = """<!doctype html>
<meta charset="utf-8"><title>{title}</title>
<style>
  :root {{ color-scheme: dark; --bg:#0f1117; --fg:#e6e8ee; --muted:#8b93a7; --line:#252a37; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }}
  header {{ padding:12px 18px; border-bottom:1px solid var(--line); display:flex;
            gap:14px; align-items:baseline; flex-wrap:wrap; }}
  h1 {{ font-size:15px; margin:0; font-weight:600; }}
  .meta {{ color:var(--muted); font-size:12px; }}
  button {{ background:#1a1e2a; color:var(--fg); border:1px solid var(--line);
            border-radius:6px; padding:5px 11px; cursor:pointer; font-size:12px; }}
  button.on {{ background:#2b3350; border-color:#3d4870; }}
  main {{ display:grid; grid-template-columns:1fr 220px; height:calc(100vh - 51px); }}
  @media (max-width:900px) {{ main {{ grid-template-columns:1fr; }} aside {{ display:none; }} }}
  #panels {{ display:grid; gap:1px; background:var(--line); overflow:hidden; }}
  .panel {{ background:var(--bg); position:relative; overflow:hidden; }}
  .cap {{ position:absolute; top:0; left:0; right:0; padding:7px 10px; z-index:2;
          pointer-events:none; background:linear-gradient(#0f1117ee,#0f111700); }}
  .cap b {{ font-size:13px; }}
  .cap .s {{ color:var(--muted); font-size:11px; margin-left:8px; }}
  .best {{ color:#7ee08a; }}
  .panel svg {{ width:100%; height:100%; display:block; cursor:grab; }}
  aside {{ border-left:1px solid var(--line); overflow-y:auto; padding:10px 12px; }}
  .item {{ display:flex; align-items:center; gap:8px; padding:3px 4px; border-radius:5px;
           cursor:pointer; font-size:12px; }}
  .item:hover {{ background:#181c27; }}
  .item.off {{ opacity:.3; }}
  .dot {{ width:10px; height:10px; border-radius:50%; flex:none; }}
  .count {{ margin-left:auto; color:var(--muted); font-size:11px; }}
  #tip {{ position:fixed; pointer-events:none; background:#11141d; border:1px solid var(--line);
          border-radius:7px; padding:7px 9px; font-size:12px; max-width:330px; opacity:0;
          transition:opacity .1s; box-shadow:0 6px 20px #0008; z-index:9; }}
  #tip b {{ color:#9fb4ff; }} #tip .t {{ color:var(--muted); font-size:11px; }}
</style>
<header>
  <h1>{title}</h1>
  <span class="meta">{n} clips · {k} characters · {method} · accuracy = leave-one-out nearest centroid</span>
  <span style="flex:1"></span>
  <button id="byChar" class="on">colour by character</button>
  <button id="byActor">colour by voice actor</button>
</header>
<main>
  <div id="panels"></div>
  <aside id="legend"></aside>
</main>
<div id="tip"></div>
<script>
const DATA = {data};
const panels = document.getElementById('panels');
const tip = document.getElementById('tip'), legend = document.getElementById('legend');
let mode = 'label', hidden = new Set();

const cols = Math.min(2, DATA.panels.length);
panels.style.gridTemplateColumns = `repeat(${{cols}},1fr)`;
panels.style.gridTemplateRows = `repeat(${{Math.ceil(DATA.panels.length/cols)}},1fr)`;

const colorOf = key => (mode === 'label' ? DATA.colors : DATA.actorColors)[key] || '#888';
const keyOf = p => mode === 'label' ? p.l : p.a;

panels.innerHTML = DATA.panels.map((p, i) => `
  <div class="panel">
    <div class="cap"><b>${{p.name}}</b>
      <span class="s">${{p.modelKey}} · ${{p.dim}}-dim · character <span class="${{p.bestChar?'best':''}}">${{(p.acc*100).toFixed(1)}}%</span>
      · actor <span class="${{p.bestActor?'best':''}}">${{(p.accActor*100).toFixed(1)}}%</span></span></div>
    <svg data-p="${{i}}"><g></g></svg>
  </div>`).join('');

function draw() {{
  DATA.panels.forEach((panel, pi) => {{
    const svg = panels.querySelector(`svg[data-p="${{pi}}"]`);
    const g = svg.firstElementChild;
    const w = svg.clientWidth, h = svg.clientHeight, pad = 30;
    const xs = panel.xy.map(d=>d[0]), ys = panel.xy.map(d=>d[1]);
    const x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...ys), y1=Math.max(...ys);
    const sx = v => pad + (v-x0)/((x1-x0)||1)*(w-2*pad);
    const sy = v => pad + 8 + (v-y0)/((y1-y0)||1)*(h-2*pad-8);
    g.innerHTML = DATA.points.map((p,i) => {{
      const k = keyOf(p);
      if (hidden.has(k)) return '';
      return `<circle cx="${{sx(panel.xy[i][0]).toFixed(1)}}" cy="${{sy(panel.xy[i][1]).toFixed(1)}}"
               r="3.2" fill="${{colorOf(k)}}" fill-opacity=".85" data-i="${{i}}"/>`;
    }}).join('');
  }});
}}

function drawLegend() {{
  const g = new Map();
  DATA.points.forEach(p => {{
    const k = keyOf(p);
    if (!g.has(k)) g.set(k, 0);
    g.set(k, g.get(k)+1);
  }});
  legend.innerHTML = [...g.entries()].sort((a,b)=>b[1]-a[1]).map(([k,n]) =>
    `<div class="item ${{hidden.has(k)?'off':''}}" data-k="${{k}}">
       <span class="dot" style="background:${{colorOf(k)}}"></span>
       <span>${{k}}</span><span class="count">${{n}}</span></div>`).join('');
}}

legend.onclick = e => {{
  const item = e.target.closest('.item'); if (!item) return;
  const k = item.dataset.k;
  hidden.has(k) ? hidden.delete(k) : hidden.add(k);
  draw(); drawLegend();
}};

addEventListener('mousemove', e => {{
  const el = document.elementFromPoint(e.clientX, e.clientY);
  if (el && el.tagName === 'circle') {{
    const p = DATA.points[+el.dataset.i];
    tip.innerHTML = `<b>${{p.l}}</b> <span class="t">${{p.a||''}}</span><br>
                     <span class="t">${{p.at}}</span><br>${{p.t||''}}`;
    tip.style.opacity = 1;
    tip.style.left = Math.min(e.clientX+14, innerWidth-345) + 'px';
    tip.style.top = Math.min(e.clientY+14, innerHeight-90) + 'px';
  }} else tip.style.opacity = 0;
}});

const setMode = m => {{
  mode = m; hidden.clear();
  byChar.classList.toggle('on', m === 'label');
  byActor.classList.toggle('on', m === 'actor');
  draw(); drawLegend();
}};
byChar.onclick = () => setMode('label');
byActor.onclick = () => setMode('actor');
addEventListener('resize', draw);
setMode('label');
</script>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collections", nargs="+", default=None,
                        help="One or more Qdrant collections. Several render as compared panels.")
    parser.add_argument("--collection", default=None, help="Single collection (alias).")
    parser.add_argument("--names", nargs="*", default=None,
                        help="Display names for the panels (defaults to collection names).")
    parser.add_argument("--model", default=None, help="Model whose collection to plot.")
    parser.add_argument("--out", type=Path, default=Path("plot.html"))
    parser.add_argument("--method", choices=["tsne", "umap", "pca"], default="tsne")
    parser.add_argument("--colors", type=Path, default=None,
                        help="JSON of {label: hex} — e.g. your subtitle colours.")
    parser.add_argument("--actors", type=Path, default=Path("data/bookworm_voice_actors.json"),
                        help="JSON of {character: voice actor} for the actor colouring.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    collections = args.collections or ([args.collection] if args.collection else [None])
    names = args.names or []

    supplied = {}
    if args.colors and args.colors.exists():
        supplied = {k.lower(): v for k, v in json.loads(args.colors.read_text()).items()
                    if isinstance(v, str)}
    actors = {}
    if args.actors and args.actors.exists():
        actors = {k.lower(): v for k, v in json.loads(args.actors.read_text()).items()
                  if not k.startswith("_")}

    reference: list[str] | None = None
    panels, points = [], []
    for index, name in enumerate(collections):
        try:
            store = VoiceStore(model=args.model, collection=name)
            vectors, payloads = fetch(store)
        except (QdrantUnavailable, RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if not len(vectors):
            print(f"error: collection {store.collection!r} is empty", file=sys.stderr)
            return 1

        labels = [str(p.get("label", "?")) for p in payloads]
        keys = [f"{l}@{p.get('start')}" for l, p in zip(labels, payloads)]
        actor_of = [actors.get(l, "unknown") for l in labels]

        if reference is None:
            reference = keys
            points = [
                {"x": 0, "y": 0, "l": labels[i], "a": actor_of[i],
                 "at": stamp(float(payloads[i].get("start", 0))),
                 "t": html.escape(str(payloads[i].get("text", ""))[:140])}
                for i in range(len(labels))
            ]
        elif keys != reference:
            # Panels share one point list, so every collection must hold the
            # same clips in the same order — otherwise colours would mismatch.
            order = {k: i for i, k in enumerate(keys)}
            if set(keys) != set(reference):
                print(f"error: {store.collection!r} holds different clips than "
                      f"{collections[0]!r}; cannot compare directly", file=sys.stderr)
                return 1
            index_map = [order[k] for k in reference]
            vectors = vectors[index_map]
            labels = [labels[i] for i in index_map]
            actor_of = [actor_of[i] for i in index_map]

        print(f"projecting {store.collection} ({len(vectors)} vectors, {store.spec.dim}-dim)...")
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        xy = project(unit, args.method, args.seed)
        acc, acc_actor = loo_accuracy(vectors, labels, actor_of)
        # Take the dimension from the data, not the default model spec — each
        # collection may have been written by a different model.
        panels.append({
            "name": names[index] if index < len(names) else store.collection,
            "dim": int(vectors.shape[1]),
            "modelKey": str(payloads[0].get("model", "?")),
            "acc": round(acc, 4),
            "accActor": round(acc_actor, 4),
            "xy": [[round(float(a), 3), round(float(b), 3)] for a, b in xy],
        })
        print(f"   character {acc:.1%} · actor {acc_actor:.1%}")

    best_char = max(p["acc"] for p in panels)
    best_actor = max(p["accActor"] for p in panels)
    for panel in panels:
        panel["bestChar"] = panel["acc"] == best_char
        panel["bestActor"] = panel["accActor"] == best_actor

    data = {
        "points": points,
        "panels": panels,
        "colors": palette(sorted({p["l"] for p in points}), supplied),
        "actorColors": palette(sorted({p["a"] for p in points}), {}),
    }
    title = " vs ".join(p["name"] for p in panels) if len(panels) > 1 else panels[0]["name"]
    args.out.write_text(TEMPLATE.format(
        title=title, n=len(points), k=len({p["l"] for p in points}),
        method=args.method, data=json.dumps(data, separators=(",", ":")),
    ))
    print(f"\nwrote {args.out}  ({args.out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
