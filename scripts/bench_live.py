#!/usr/bin/env python3
"""Live OpenAI API benchmark for Mistral 5 Nano on Olares One (RTX 5090M 24 GB):
- Python LRU + Pytest (t=0.0 and t=1.0 min_p=0.005)
- German Technical Prose (t=0.0 and t=1.0)
- Structured 12-item JSON (t=0.0 and t=1.0)
- 4-stream and 8-stream parallel throughput
Reports exact TTFT (streaming), decode tok/s, wall tok/s, GPU power/VRAM/temp.
"""
import argparse, concurrent.futures, json, subprocess, sys, time, urllib.request

PROMPTS = {
    "python": "Write a concise, thread-safe Python LRU cache class with TTL support, O(1) get/put, and 4 pytest unit tests. Output clean code only.",
    "german": "Erklaere praezise auf Deutsch die technischen Unterschiede zwischen Glasfaser (FTTH), VDSL-Supervectoring und DOCSIS 3.1 fuer einen technisch versierten Leser, inklusive Latenz, Upload-Symmetrie und Stoeranfaelligkeit. Nutze klare Abschnitte ohne Anglizismen-Ueberladung.",
    "json": "Return ONLY a valid JSON array of exactly 12 objects describing European capital cities. Each object must have keys: id (int 1..12), city, country, population_millions (float), river, founded_century (int). No markdown fences or prose.",
}

def gpu_snap():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,power.draw,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=3
        ).strip().split(",")
        return {"vram_mib": float(out[0]), "power_w": float(out[1]), "temp_c": float(out[2]), "util_pct": float(out[3])}
    except Exception:
        return {}

def stream_req(base, api_key, model, prompt, max_tokens=700, temp=0.0, effort="low"):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temp > 0:
        payload["top_p"] = 1.0
        payload["min_p"] = 0.005
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(payload).encode(), headers=headers)
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            try:
                ev = json.loads(s)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            ch = ev.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                rc = d.get("reasoning_content") or d.get("reasoning") or ""
                cc = d.get("content") or ""
                if (rc or cc) and ttft is None:
                    ttft = time.perf_counter() - t0
                if rc: reasoning.append(rc)
                if cc: content.append(cc)
    dt = time.perf_counter() - t0
    ct = int(usage.get("completion_tokens", 0))
    pt = int(usage.get("prompt_tokens", 0))
    ttft = ttft if ttft is not None else dt
    gen_dt = max(1e-4, dt - ttft)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_ms": round(ttft * 1000, 1),
        "wall_s": round(dt, 3),
        "wall_tps": round(ct / max(1e-4, dt), 2),
        "decode_tps": round(max(0, ct - 1) / gen_dt, 2),
        "reasoning_chars": len("".join(reasoning)),
        "content_chars": len("".join(content)),
        "gpu": gpu_snap(),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="mistral-5-nano")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--streams", default="4,8")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Warmup
    _ = stream_req(args.base, args.api_key, args.model, "Reply with the single word READY.", max_tokens=64, temp=0.0, effort="low")

    results = {"single": {}, "parallel": {}}
    for temp in (0.0, 1.0):
        tkey = f"t{temp}"
        results["single"][tkey] = {}
        wall_list, dec_list = [], []
        for name, prompt in PROMPTS.items():
            r = stream_req(args.base, args.api_key, args.model, prompt, max_tokens=args.max_tokens, temp=temp, effort=args.effort)
            results["single"][tkey][name] = r
            wall_list.append(r["wall_tps"])
            dec_list.append(r["decode_tps"])
            print(f"[{tkey}] {name:7s}: dec={r['decode_tps']:6.1f} tok/s | wall={r['wall_tps']:6.1f} tok/s | ttft={r['ttft_ms']:6.1f}ms | tok={r['completion_tokens']} | r_ch={r['reasoning_chars']} c_ch={r['content_chars']} | {r['gpu']}", flush=True)
        mean_w = round(sum(wall_list) / len(wall_list), 2)
        mean_d = round(sum(dec_list) / len(dec_list), 2)
        results["single"][tkey]["mean_wall_tps"] = mean_w
        results["single"][tkey]["mean_decode_tps"] = mean_d
        print(f"[{tkey}] 3-PROMPT MEAN: dec={mean_d:.1f} tok/s | wall={mean_w:.1f} tok/s\n", flush=True)

    for c in [int(x) for x in args.streams.split(",") if x.strip()]:
        t0 = time.perf_counter()
        def _one(i):
            return stream_req(args.base, args.api_key, args.model,
                f"Write a clean Python function # {i} implementing binary search and merge sort with docstrings. Code only.",
                max_tokens=320, temp=0.0, effort=args.effort)
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(_one, range(c)))
        dt = time.perf_counter() - t0
        tot_tok = sum(o["completion_tokens"] for o in outs)
        agg = round(tot_tok / max(1e-4, dt), 2)
        per = round(agg / c, 2)
        g = gpu_snap()
        results["parallel"][f"c{c}"] = {"streams": c, "total_tokens": tot_tok, "wall_s": round(dt, 3), "agg_tps": agg, "per_stream_tps": per, "gpu": g}
        print(f"[parallel c={c}] agg={agg:.1f} tok/s ({per:.1f} / stream) | tot_tok={tot_tok} in {dt:.2f}s | {g}", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
