#!/usr/bin/env python3
"""LLM plan items (a) and (c): KV-cache decode and the cost of the weight swap on the attention path.

    python3 scripts/llm_kv.py [--bin build/roofline]        (or: make llm)

Every cycle count here is a simulated run of `roofline --m M --k K --n N`, which compiles an
[M x K] x [K x N] int8 matmul whose weight tiles stream from MEM by LW and are installed by IW,
exactly as a K or V^T cache tile would be. Each shape runs twice: with the table's swap model
(IW = 1 cycle plus a 20-cycle drain before a plane may swap, both [A], not fitted) and with a free
swap (IW = 1, no drain); the difference is the swap cost that reaches the critical path. Every run must be bit-exact with 0 violations, or the script fails.

Layout (planning/llm-plan-kv-and-swap.md): the MXM computes y[f] = W[f] . x, contracting across
lanes, so
  scores  s = K q      K tile = 320 cached keys, one word per token (natural layout); x = q masked
                       to one head; M = q heads, K = 320, N = context
  out     o = V^T p    V^T tile = one word per head dim, lanes = 320 tokens; x = p of one head;
                       M = q heads, K = context, N = 320
  append  V^T tail     staging tile S (one word per token) installed as weights, x = unit vector e_j
                       gives row j of the transposed tail: M = kv dims, K = 320, N = 320
Prefill makes V^T with the prompt X installed as weights (x = a column of Wv): M = kv dims,
K = d_model, N = prompt length. No SXM op is used anywhere.

Writes results/llm_kv_runs.csv (every run) and results/llm_kv.md (the tables the plan quotes).
Not modeled: RMSNorm, RoPE, SiLU, softmax and the residual adds (VXM work), and overlap between
consecutive matmuls (each shape is a separate program, so totals are upper bounds).
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANES = 320
TILE_BYTES = LANES * LANES
MEM_BYTES = 88 * 8192 * LANES          # 88 slices x 8,192 words x 320 B [P] = 230.7 MB
PLACE = "w:28:43:0:27"
LM_CHUNK = 40                           # output tiles per lm_head program                  # weights next to the MXM, as in the roofline default


def pad(x):
    return LANES * math.ceil(x / LANES)


def shapes(name, c):
    """[(phase, op, T, M, K, N)] for one model."""
    d, dkv = pad(c["d_model"]), c["kv_heads"] * c["head_dim"]
    if dkv > LANES:
        sys.exit(f"{name}: kv_heads x head_dim = {dkv} > 320; more than one KV group is not handled yet")
    hq = c["q_heads"]
    dq = hq * c["head_dim"]
    # QKV with RoPE folded in: q, rotate_half(q), k, rotate_half(k), v, each segment padded to whole
    # words so q and its rotated copy share lanes (RoPE is then lane-wise VXM work, no SXM).
    qkv_n = 2 * pad(dq) + 3 * pad(dkv)
    # O projection: the q heads that share a kv head land on the same lanes, so their outputs stay in
    # separate vectors (one per q head within a group) and Wo is split into that many K chunks offline.
    o_k = LANES * (hq // c["kv_heads"])
    out = [
        ("decode", "QKV projection (+RoPE copies)", None, 1, d, qkv_n),
        ("decode", "O projection", None, 1, o_k, d),
        ("decode", "gate+up projection", None, 1, d, pad(2 * c["ffn"])),
        ("decode", "down projection", None, 1, pad(c["ffn"]), d),
    ]
    # lm_head: in chunks of at most 40 output tiles (one program's weight slices hold no more); the
    # chunks run back to back, so their sum is an upper bound like every other total here
    nv = pad(c["vocab"]) // LANES
    out += [("decode", f"lm_head part {i + 1}", None, 1, d, LANES * min(LM_CHUNK, nv - LM_CHUNK * i))
            for i in range(math.ceil(nv / LM_CHUNK))]
    out += [
        ("decode", "V^T append (transpose tail)", None, dkv, LANES, LANES),
    ]
    for T in c["decode_contexts"]:
        out += [("decode", "scores K q", T, hq, LANES, pad(T)),
                ("decode", "output V^T p", T, hq, pad(T), LANES)]
    for T in c["prefill_lengths"]:
        out += [("prefill", "V^T from X as weights", T, dkv, d, pad(T)),
                ("prefill", "scores K q", T, min(hq * T, 2048), LANES, pad(T)),
                ("prefill", "output V^T p", T, min(hq * T, 2048), pad(T), LANES)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "roofline"))
    ap.add_argument("--configs", default=os.path.join(ROOT, "planning", "llm_configs.json"))
    ap.add_argument("--latency", default=os.path.join(ROOT, "planning", "instruction-timing-table.csv"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    with open(a.configs) as f:
        cfgs = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    iw = drain = None
    with open(a.latency, newline="") as f:
        for r in csv.DictReader(f):
            if r["unit"] == "MXM" and r["instruction"] == "IW (from LW buffer)":
                iw = int(r["d_func"])
            if r["unit"] == "MXM" and r["instruction"] == "IW wait after last ABC (drain)":
                drain = int(r["d_func"])
    if iw is None or drain is None:
        sys.exit("the latency table needs the MXM IW (from LW buffer) and drain rows")
    if iw == 1 and drain == 0:
        sys.exit("the table's swap model is already free (IW = 1, drain 0): nothing to measure")
    model = f"IW = {iw}, drain {drain}"
    FREE = ["--lat", "mxm_iw=1", "--lat", "mxm_drain=0"]

    todo = sorted({(M, K, N) for c in cfgs.values() for (_, _, _, M, K, N) in shapes("", c)})
    with tempfile.TemporaryDirectory() as tmp:
        def run(M, K, N, w):
            name = f"m{M}_k{K}_n{N}_{w}.csv"
            p = subprocess.run([a.bin, "--latency", a.latency, "--out", tmp, "--csv", name, "--m", str(M),
                                "--k", str(K), "--n", str(N), *(FREE if w == "free" else []), "--place", PLACE],
                               cwd=os.path.join(ROOT, "src"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True)
            if p.returncode != 0:
                sys.exit(f"error: roofline M={M} K={K} N={N} ({w} swap) failed:\n" + p.stdout[-800:])
            with open(os.path.join(tmp, name), newline="") as f:
                r = next(csv.DictReader(f))
            assert r["bit_exact"] == "1" and r["violations"] == "0" and r["iq_underflows"] == "0"
            return int(r["cycles"])
        with ThreadPoolExecutor(a.jobs) as ex:
            jobs = {(s, w): ex.submit(run, *s, w) for s in todo for w in ("free", "model")}
        cyc = {k: j.result() for k, j in jobs.items()}

    os.makedirs(a.results, exist_ok=True)
    rows = []
    for name, c in cfgs.items():
        for phase, op, T, M, K, N in shapes(name, c):
            c1, cw = cyc[(M, K, N), "free"], cyc[(M, K, N), "model"]
            rows.append(dict(model=name, phase=phase, op=op, context=T or "", M=M, K=K, N=N,
                             tiles=(K // LANES) * (N // LANES), cycles_free_swap=c1, cycles=cw, swap_cycles=cw - c1))
    with open(os.path.join(a.results, "llm_kv_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # ------------------------------------------------------------------ markdown tables
    L = []
    w = L.append
    w("# LLM KV cache and weight-swap cost (generated by scripts/llm_kv.py; do not edit)")
    w("")
    w(f"Weight swap model [A, not fitted]: IW = {iw} cycle, and a plane may not swap until {drain} cycles after its "
      f"last ABC (the vector has left the array). \"swap\" = cycles with this model minus cycles with a free swap "
      "(IW = 1, no drain) for the same program, i.e. the part of the swap the schedule cannot "
      "hide. Every run is bit-exact with 0 violations. Clock 1 GHz unless noted. Each matmul is simulated as its "
      "own program (lead-in and tail included, no overlap with its neighbours), so sums are upper bounds.")
    w("")
    for name, c in cfgs.items():
        R = [r for r in rows if r["model"] == name]
        get = lambda op, T=None: next(r for r in R if r["op"] == op and r["phase"] == "decode"  # noqa: E731
                                      and (T is None or r["context"] == T))
        d, dkv, Lyr = pad(c["d_model"]), c["kv_heads"] * c["head_dim"], c["layers"]
        w(f"## {name}: d_model {c['d_model']} (padded {d}), {Lyr} layers, {c['q_heads']} q heads / "
          f"{c['kv_heads']} kv heads x {c['head_dim']}, ffn {c['ffn']}, vocab {c['vocab']}")
        w("")
        w("### Decode, one layer, one token")
        w("")
        w("| op | context | shape [M x K] x [K x N] | tiles swapped | cycles, free swap | cycles, "
          f"{model} | swap |")
        w("|---|---:|---|---:|---:|---:|---:|")
        for r in R:
            if r["phase"] == "decode" and not r["op"].startswith("lm_head"):
                w(f"| {r['op']} | {r['context'] or '-'} | [{r['M']} x {r['K']}] x [{r['K']} x {r['N']}] | "
                  f"{r['tiles']} | {r['cycles_free_swap']:,} | {r['cycles']:,} | {r['swap_cycles']:+,} |")
        parts = [r for r in R if r["op"].startswith("lm_head part")]
        lm = {k: sum(r[k] for r in parts) for k in ("tiles", "cycles_free_swap", "cycles", "swap_cycles")}
        lm.update(K=parts[0]["K"], N=sum(r["N"] for r in parts))
        w(f"| lm_head (once per token, {len(parts)} programs) | - | [1 x {lm['K']}] x [{lm['K']} x {lm['N']}] | {lm['tiles']} | "
          f"{lm['cycles_free_swap']:,} | {lm['cycles']:,} | {lm['swap_cycles']:+,} |")
        w("")
        proj = [get(o) for o in ("QKV projection (+RoPE copies)", "O projection", "gate+up projection", "down projection")]
        app = get("V^T append (transpose tail)")
        w("### Decode per token: where the cycles go, and how much is the swap")
        w("")
        w("| context | weights (proj x layers + lm_head) | attention: scores + output + append | "
          "attention share | swap on attention path | tokens/s @ 1 GHz | @ 0.9 GHz | tokens/s if the swap were free |")
        w("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for T in c["decode_contexts"]:
            att = [get("scores K q", T), get("output V^T p", T), app]
            wt = Lyr * sum(p["cycles"] for p in proj) + lm["cycles"]
            wt1 = Lyr * sum(p["cycles_free_swap"] for p in proj) + lm["cycles_free_swap"]
            at = Lyr * sum(x["cycles"] for x in att)
            at1 = Lyr * sum(x["cycles_free_swap"] for x in att)
            tot, tot1 = wt + at, wt1 + at1
            w(f"| {T:,} | {wt:,} | {at:,} | {100 * at / tot:.0f}% | {at - at1:+,} ({100 * (at - at1) / tot:.1f}% "
              f"of the token) | {1e9 / tot:,.0f} | {0.9e9 / tot:,.0f} | {1e9 / tot1:,.0f} |")
        w("")
        w("### Prefill attention, one layer (K and V written into the MXM as weights at run time)")
        w("")
        w(f"| prompt | op | shape | tiles swapped | cycles, free swap | cycles, {model} | swap |")
        w("|---:|---|---|---:|---:|---:|---:|")
        for r in R:
            if r["phase"] == "prefill":
                capped = " (M capped at 2,048)" if r["op"] != "V^T from X as weights" and \
                    r["M"] < c["q_heads"] * r["context"] else ""
                w(f"| {r['context']} | {r['op']}{capped} | [{r['M']} x {r['K']}] x [{r['K']} x {r['N']}] | "
                  f"{r['tiles']} | {r['cycles_free_swap']:,} | {r['cycles']:,} | {r['swap_cycles']:+,} |")
        w("")
        w("### KV cache in MEM")
        w("")
        wbytes = (Lyr * sum(p["tiles"] for p in proj) + lm["tiles"]) * TILE_BYTES
        w(f"Weights (padded to 320 x 320 tiles, tied embedding counted once as lm_head): {wbytes / 1e6:.1f} MB of "
          f"{MEM_BYTES / 1e6:.1f} MB.")
        w("")
        w("| context | K words / layer | V^T words / layer | KV cache, all layers | weights + KV | "
          "fits on-chip |")
        w("|---:|---:|---:|---:|---:|---|")
        for T in sorted(set(c["decode_contexts"]) | {2048}):
            kw = vw = pad(T)
            kv = Lyr * (kw + vw) * LANES
            w(f"| {T:,} | {kw:,} | {vw:,} | {kv / 1e6:.1f} MB | {(wbytes + kv) / 1e6:.1f} MB | "
              f"{'yes' if wbytes + kv <= MEM_BYTES else 'NO'} |")
        used = dkv / LANES
        w("")
        if dkv < LANES:
            w(f"K words carry {dkv} of 320 lanes ({100 * used:.0f}% used). V^T tiles use {dkv} + 1 of 320 rows: "
              "the extra row is all ones, so the same ABC also returns the softmax denominator.")
        else:
            w("K words carry all 320 lanes. V^T tiles use all 320 rows, so there is no spare row for the all-ones "
              "denominator row: the denominator needs one more ABC per head against a constant ones tile (one more "
              "swap), or a smaller head group (e.g. 4 heads x 64 = 256 lanes).")
        w("")
    out = os.path.join(a.results, "llm_kv.md")
    with open(out, "w") as f:
        f.write("\n".join(L))
    print(f"wrote {os.path.relpath(out, ROOT)} and results/llm_kv_runs.csv ({len(cyc)} runs, all bit-exact)")


if __name__ == "__main__":
    main()
