"""Read-only diversity audit for the independent 6k and official G3 12k replays.

The script never imports training entry points, writes replay files, or updates aliases.
It emits compact hash indexes, JSON/CSV tables, Markdown, and plots beneath an
explicit output directory.  A state means the exact network input tensor; a
symmetry-equivalent state is the lexicographically smallest D4 transform.
"""
from __future__ import annotations

import argparse, csv, gc, hashlib, json, math, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def h64(data: bytes) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little"))


def transforms(a: np.ndarray):
    for k in range(4):
        r = np.rot90(a, k, axes=(-2, -1))
        yield r
        yield np.flip(r, axis=-1)


def canonical_hash(a: np.ndarray) -> np.uint64:
    # Hash only the canonical byte representation, not all eight candidates.
    # The network encoding is quantised in quarter-orb increments, so uint8
    # preserves it exactly while making this multi-million-state pass practical.
    q = np.rint(a * 4).astype(np.uint8, copy=False)
    canonical = min(np.ascontiguousarray(x).tobytes() for x in transforms(q))
    return h64(canonical)


def structural(a: np.ndarray) -> np.ndarray:
    # Ownership plus global metadata, deliberately omitting orb count magnitude.
    return np.concatenate(((a[:4] > 0).astype(np.uint8), (a[5:] > 0).astype(np.uint8)))


def load_and_index(path: Path, label: str, out: Path, split_at: int | None = None):
    started = time.time()
    bundle = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    games = bundle["games"]
    n = sum(map(len, games))
    exact = np.empty(n, dtype=np.uint64)
    sym = np.empty(n, dtype=np.uint64)
    shape = np.empty(n, dtype=np.uint64)
    depths = np.empty(n, dtype=np.uint16)
    game_ids = np.empty(n, dtype=np.uint16)
    mover_results = np.empty(n, dtype=np.int8)
    lengths = np.asarray([len(g) for g in games], dtype=np.uint16)
    winners = np.empty(len(games), dtype=np.int8)
    trajectory = np.empty(len(games), dtype=np.uint64)
    prefixes = {k: np.empty(len(games), dtype=np.uint64) for k in (4, 8, 10, 20)}
    cursor = 0
    for gi, game in enumerate(games):
        seq = []
        first_value = np.asarray(game[0].value[:2])
        winners[gi] = -1 if np.all(first_value == 0) else int(np.argmax(first_value))
        prefix_digests = {k: hashlib.blake2b(digest_size=8) for k in prefixes}
        trajectory_digest = hashlib.blake2b(digest_size=8)
        for depth, ex in enumerate(game):
            state = np.asarray(ex.state)
            raw = h64(np.ascontiguousarray(state).tobytes())
            exact[cursor] = raw
            sym[cursor] = canonical_hash(state)
            shape[cursor] = canonical_hash(structural(state))
            depths[cursor] = depth
            game_ids[cursor] = gi
            mover_results[cursor] = int(round(float(ex.value[0])))
            b = int(raw).to_bytes(8, "little")
            trajectory_digest.update(b)
            for k, digest in prefix_digests.items():
                if depth < k: digest.update(b)
            seq.append(raw); cursor += 1
        trajectory[gi] = h64(trajectory_digest.digest())
        for k, digest in prefix_digests.items(): prefixes[k][gi] = h64(digest.digest())
        if (gi + 1) % 500 == 0:
            print(f"{label}: indexed {gi + 1}/{len(games)} games", flush=True)
    metadata = {
        "label": label, "source": str(path.resolve()), "source_bytes": path.stat().st_size,
        "bundle_schema": bundle.get("schema_version"), "source_model_id": bundle.get("source_model_id"),
        "seed": bundle.get("seed", bundle.get("selfplay_summary", {}).get("generation_seed")),
        "games": len(games), "positions": int(n), "split_at": split_at,
        "definition": {"exact": "identical float32 network input tensor",
            "symmetry": "identical after canonical D4 rotation/reflection",
            "structural": "D4-canonical ownership and metadata planes, ignoring orb counts"},
        "runtime_seconds": time.time() - started,
    }
    target = out / f"index-{label}.npz"
    np.savez_compressed(target, exact=exact, symmetry=sym, structural=shape, depths=depths,
                        game_ids=game_ids, mover_results=mover_results, lengths=lengths,
                        winners=winners, trajectory=trajectory,
                        **{f"prefix_{k}": v for k, v in prefixes.items()})
    (out / f"index-{label}.json").write_text(json.dumps(metadata, indent=2))
    del bundle, games; gc.collect()
    return target, metadata


def distribution(values: np.ndarray):
    _, counts = np.unique(values, return_counts=True)
    n = len(values); unique = len(counts); repeated_positions = int(n - unique)
    p = counts.astype(np.float64) / n
    entropy = float(-(p * np.log2(p)).sum())
    repeat_hist = Counter(counts.tolist())
    return {"positions": n, "unique": unique, "unique_pct": 100 * unique / n,
            "duplicate_excess": repeated_positions, "duplicate_excess_pct": 100 * repeated_positions / n,
            "states_seen_more_than_once": int((counts > 1).sum()), "max_frequency": int(counts.max()),
            "shannon_bits": entropy, "perplexity": float(2 ** entropy),
            "inverse_simpson_effective_n": float(1 / np.square(p).sum()),
            "repeat_frequency_histogram": {str(k): int(v) for k, v in sorted(repeat_hist.items())}}


def subset(data, game_lo: int, game_hi: int):
    mask = (data["game_ids"] >= game_lo) & (data["game_ids"] < game_hi)
    return {k: (v[mask] if k in {"exact", "symmetry", "structural", "depths", "game_ids", "mover_results"} else v[game_lo:game_hi])
            for k, v in data.items()}


def summarize(label: str, data: dict):
    lengths = data["lengths"].astype(np.int64); winners = data["winners"]
    depth = data["depths"].astype(np.int64); result = data["mover_results"]
    capped = winners < 0
    summary = {"label": label, "games": len(lengths), "positions": len(data["exact"]),
        "exact": distribution(data["exact"]), "d4_equivalent": distribution(data["symmetry"]),
        "structural_near_duplicate": distribution(data["structural"]),
        "game_length": {"mean": float(lengths.mean()), "median": float(np.median(lengths)),
            "p10": float(np.percentile(lengths, 10)), "p25": float(np.percentile(lengths, 25)),
            "p75": float(np.percentile(lengths, 75)), "p90": float(np.percentile(lengths, 90)),
            "p95": float(np.percentile(lengths, 95)), "max": int(lengths.max()),
            "capped_1200": int(capped.sum()), "capped_pct": 100 * float(capped.mean())},
        "outcomes": {"player_1_wins": int((winners == 0).sum()), "player_2_wins": int((winners == 1).sum()),
            "draws_or_caps": int(capped.sum()), "player_1_win_pct_all": 100 * float((winners == 0).mean()),
            "player_2_win_pct_all": 100 * float((winners == 1).mean())},
        "trajectory": distribution(data["trajectory"]), "opening_prefixes": {}, "depth_bands": {}}
    for k in (4, 8, 10, 20): summary["opening_prefixes"][str(k)] = distribution(data[f"prefix_{k}"])
    bands = [(0,10),(10,25),(25,50),(50,100),(100,200),(200,400),(400,800),(800,1201)]
    for lo, hi in bands:
        m = (depth >= lo) & (depth < hi); r = result[m]
        summary["depth_bands"][f"{lo}-{hi-1}"] = {"positions": int(m.sum()),
            "share_pct": 100 * float(m.mean()), "mover_win_pct": 100 * float((r == 1).mean()) if len(r) else None,
            "mover_loss_pct": 100 * float((r == -1).mean()) if len(r) else None,
            "draw_pct": 100 * float((r == 0).mean()) if len(r) else None}
    return summary


def overlap(a: np.ndarray, b: np.ndarray):
    au = np.unique(a); bu = np.unique(b); common = np.intersect1d(au, bu, assume_unique=True)
    return {"a_unique": len(au), "b_unique": len(bu), "shared_unique": len(common),
        "b_unique_novel": int(len(bu) - len(common)), "b_novel_pct": 100 * (len(bu)-len(common))/max(len(bu),1),
        "jaccard_pct": 100 * len(common)/max(len(np.union1d(au,bu)),1)}


def plots(groups: dict, out: Path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#e85d75", "#4fa3ff", "#62c370"]
    fig, ax = plt.subplots(figsize=(9,5))
    for (label,d), c in zip(groups.items(), colors):
        ax.hist(d["lengths"], bins=np.arange(0,1225,25), density=True, histtype="step", lw=2, label=label, color=c)
    ax.set(xlabel="Game length (plies)", ylabel="Density", title="Game-length distribution"); ax.legend(); fig.tight_layout(); fig.savefig(out/"game-length-distribution.png",dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    for (label,d), c in zip(groups.items(), colors):
        counts=np.bincount(d["depths"].astype(int),minlength=1200); ax.plot(counts/counts.sum(),label=label,color=c,lw=1.8)
    ax.set(xlabel="Position depth / ply",ylabel="Share of dataset",title="Position-depth distribution",xlim=(0,1200)); ax.legend(); fig.tight_layout(); fig.savefig(out/"position-depth-distribution.png",dpi=160); plt.close(fig)
    labels=list(groups); x=np.arange(len(labels)); width=.25
    fig,ax=plt.subplots(figsize=(9,5))
    for j,(key,title) in enumerate((("exact","Exact"),("symmetry","D4-canonical"),("structural","Structural"))):
        vals=[100*len(np.unique(d[key]))/len(d[key]) for d in groups.values()]
        ax.bar(x+(j-1)*width,vals,width,label=title)
    ax.set_xticks(x,labels);ax.set_ylabel("Unique states (%)");ax.set_title("Effective state diversity");ax.legend();fig.tight_layout();fig.savefig(out/"unique-state-rates.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for (label,d),c in zip(groups.items(),colors):
        vals=[]
        for k in (4,8,10,20): vals.append(100*len(np.unique(d[f"prefix_{k}"]))/len(d[f"prefix_{k}"]))
        ax.plot((4,8,10,20),vals,marker="o",label=label,color=c)
    ax.set(xlabel="Opening prefix length",ylabel="Unique trajectories (%)",title="Opening-line diversity");ax.legend();fig.tight_layout();fig.savefig(out/"opening-diversity.png",dpi=160);plt.close(fig)


def write_report(results, out: Path):
    rows=[]
    for s in results["groups"].values():
        rows.append({"group":s["label"],"games":s["games"],"positions":s["positions"],
            "exact_unique":s["exact"]["unique"],"exact_unique_pct":s["exact"]["unique_pct"],
            "d4_unique":s["d4_equivalent"]["unique"],"d4_unique_pct":s["d4_equivalent"]["unique_pct"],
            "structural_unique_pct":s["structural_near_duplicate"]["unique_pct"],
            "effective_n":s["exact"]["inverse_simpson_effective_n"],"mean_length":s["game_length"]["mean"],
            "capped_pct":s["game_length"]["capped_pct"],"p1_win_pct":s["outcomes"]["player_1_win_pct_all"]})
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    lines=["# 6k vs 12k self-play dataset audit","",results["method_note"],"",
           "| Group | Games | Positions | Exact unique | D4 unique | Effective N | Mean length | Capped |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows: lines.append(f"| {r['group']} | {r['games']:,} | {r['positions']:,} | {r['exact_unique_pct']:.2f}% | {r['d4_unique_pct']:.2f}% | {r['effective_n']:,.0f} | {r['mean_length']:.1f} | {r['capped_pct']:.2f}% |")
    lines += ["","## Incremental novelty",""]
    for name,o in results["overlap"].items(): lines.append(f"- **{name}:** {o['b_novel_pct']:.2f}% of B's unique states are new; {o['shared_unique']:,} shared; Jaccard {o['jaccard_pct']:.2f}%.")
    lines += ["","See `audit-results.json` for complete repeat-frequency, depth/outcome, trajectory, and opening-prefix tables."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--six",type=Path,required=True);p.add_argument("--twelve",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--reuse-index",action="store_true");a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    indexes={}
    for label,path,split in (("original-6k",a.six,None),("full-12k",a.twelve,6000)):
        ip=a.out/f"index-{label}.npz"
        if not (a.reuse_index and ip.exists()): load_and_index(path,label,a.out,split)
        indexes[label]={k:v for k,v in np.load(ip).items()}
    twelve=indexes["full-12k"]
    first=subset(twelve,0,6000); second=subset(twelve,6000,12000)
    groups={"Original 6k":indexes["original-6k"],"12k first 6k":first,"12k second 6k":second}
    full_summary=summarize("Full 12k",twelve)
    summaries={label:summarize(label,d) for label,d in groups.items()};summaries["Full 12k"]=full_summary
    comparisons={}
    pairs=(("12k second vs first",first,second),("12k full vs original",indexes["original-6k"],twelve),("12k first vs original",indexes["original-6k"],first),("12k second vs original",indexes["original-6k"],second))
    for name,x,y in pairs:
        comparisons[name]={kind:overlap(x[kind],y[kind]) for kind in ("exact","symmetry","structural")}
    results={"schema_version":1,"created_at":time.time(),"read_only":True,
        "method_note":"Exact duplicates hash identical network-input tensors; near duplicates use D4 equivalence and an explicitly looser ownership-layout signature. Hashes are 64-bit BLAKE2b (collision probability negligible at this scale).",
        "groups":summaries,"overlap":{f"{name} — {kind}":v for name,c in comparisons.items() for kind,v in c.items()}}
    (a.out/"audit-results.json").write_text(json.dumps(results,indent=2))
    write_report(results,a.out);plots(groups,a.out)
    print(json.dumps({"output":str(a.out.resolve()),"summary":summaries,"overlap":results["overlap"]},indent=2))

if __name__=="__main__": main()
