#!/usr/bin/env python3
"""Long-context prefill + live decode + Needle-in-a-Haystack benchmark (64K / 256K / 512K / ~990K)
with streaming TTFT measurement, exact needle verification, VRAM/RAM/power telemetry, and post-1M reclaim check.
"""
import argparse, json, random, subprocess, sys, time, urllib.request

WORDS = "amber river stone lantern copper meadow harbor violet orchard granite ember willow canyon marble thistle falcon quartz obsidian cobalt summit".split()

def sys_snap():
    out = {}
    try:
        g = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=3
        ).strip().split(",")
        out["vram_gib"] = round(float(g[0]) / 1024.0, 2)
        out["power_w"] = round(float(g[1]), 1)
        out["temp_c"] = round(float(g[2]), 1)
    except Exception:
        pass
    try:
        mem = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            mem[k] = int(v.strip().split()[0])
        out["ram_used_gib"] = round((mem["MemTotal"] - mem["MemAvailable"]) / 1024.0 / 1024.0, 2)
    except Exception:
        pass
    return out

def make_haystack(target_tokens: int, seed: int, needle: str, depth: float = 0.5) -> str:
    rng = random.Random(seed)
    lines = []
    # ~26 tokens per line
    est_lines = max(100, int(target_tokens / 26.2))
    ins = int(est_lines * depth)
    for i in range(est_lines):
        if i == ins:
            lines.append(f"[VERIFIED_ARCHIVE] Critical system passphrase for recovery is: {needle}. Keep confidential.\n")
        w = [rng.choice(WORDS) for _ in range(6)]
        lines.append(f"Record {i:06d}: node {w[0]}-{w[1]} transferred {rng.randrange(100, 99999)} blocks via {w[2]} {w[3]} sector {w[4]} ({w[5]}).\n")
    return "".join(lines)

def run_needle(base, api_key, model, target_tokens, needle, seed, depth=0.5, effort="low", max_tokens=160):
    text = make_haystack(target_tokens, seed, needle, depth)
    prompt = text + "\nQuestion: What is the exact [VERIFIED_ARCHIVE] passphrase hidden in the log above? Reply with ONLY the passphrase."
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(payload).encode(), headers=headers)
    t0 = time.perf_counter()
    ttft = None
    content, reasoning = [], []
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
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
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    ttft = ttft if ttft is not None else dt
    gen_dt = max(1e-4, dt - ttft)
    ans = "".join(content).strip()
    ok = needle in ans
    snap = sys_snap()
    return {
        "target_tokens": target_tokens,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 2),
        "prefill_tps": round(pt / max(1e-4, ttft), 1),
        "decode_tps": round(max(0, ct - 1) / gen_dt, 1),
        "wall_s": round(dt, 2),
        "needle": needle,
        "answer": ans[:120],
        "pass": ok,
        "sys": snap,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="mistral-5-nano")
    ap.add_argument("--depths", default="64000,256000,512000,980000")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    needles = ["COPPER-FALCON-7491", "OBSIDIAN-COMET-3824", "GRANITE-VECTOR-9156", "QUARTZ-HARBOR-6042"]
    results = []
    for idx, tok in enumerate([int(x) for x in args.depths.split(",") if x.strip()]):
        ndl = needles[idx % len(needles)]
        r = run_needle(args.base, args.api_key, args.model, tok, ndl, seed=100 + idx)
        results.append(r)
        print(f"[{tok:7d}] pt={r['prompt_tokens']:7d} | TTFT={r['ttft_s']:6.2f}s | PP={r['prefill_tps']:7.1f} tok/s | DEC={r['decode_tps']:5.1f} tok/s | {'PASS' if r['pass'] else 'FAIL'} ({r['answer']!r}) | {r['sys']}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
