#!/usr/bin/env python3
"""Strict quality & German everyday hygiene audit (matching batschu AI Lab standards):
Part A: 5 strict reasoning_effort=max tasks (t=0.0, max_tokens=6144):
  1. Modular arithmetic: 7^2026 mod 100 (exact answer: 49)
  2. Executable O(n log n) Python algorithm (LIS with reconstruction), verified via pytest/exec against 4 unit tests
  3. German 4x4 logic puzzle with a built-in contradiction trap (must detect contradiction!)
  4. German tenancy law § 556 Abs. 3 BGB Ausschlussfrist + formal objection letter
  5. Clean German technical writeup on Blackwell FP4/FP8 tensor cores (0 CJK/Hanzi leaks!)
Part B: 6 German everyday tasks (effort=low, t=1.0, min_p=0.005):
  Check 0 CJK/Hanzi leaks in BOTH reasoning and answers, concise thinking, quality.
Part C: Strict tool-calling audit (forced, auto, 0 spurious tool calls on plain chat).
"""
import argparse, json, re, subprocess, sys, tempfile, time, urllib.request

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]")

def call(base, api_key, model, messages, max_tokens=6144, temp=0.0, effort="max", tools=None, tool_choice=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "reasoning_effort": effort,
        "stream": False,
    }
    if temp > 0:
        payload["top_p"] = 1.0
        payload["min_p"] = 0.005
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(payload).encode(), headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    u = d.get("usage") or {}
    ct = int(u.get("completion_tokens", 0))
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": d["choices"][0].get("finish_reason"),
        "tokens": ct,
        "wall_s": round(dt, 2),
        "tps": round(ct / max(1e-4, dt), 1),
    }

def run_python_tests(code_text):
    m = re.findall(r"```(?:python)?\s*(.*?)```", code_text, flags=re.S)
    code = m[0] if m else code_text
    harness = code + """

# Unit tests
assert lis_sequence([]) == []
assert lis_sequence([10, 9, 2, 5, 3, 7, 101, 18]) in ([2, 3, 7, 101], [2, 3, 7, 18], [2, 5, 7, 101], [2, 5, 7, 18])
assert len(lis_sequence([0, 1, 0, 3, 2, 3])) == 4
arr = [3, 1, 2, 1, 8, 5, 6]
res = lis_sequence(arr)
assert len(res) == 4 and all(res[i] < res[i+1] for i in range(len(res)-1))
print("UNIT_TESTS_PASSED")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
        p = tf.name
    proc = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=15)
    return proc.returncode == 0 and "UNIT_TESTS_PASSED" in proc.stdout, (proc.stdout + proc.stderr).strip()[:300]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="mistral-5-nano")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = {"max_audit": {}, "german_everyday": {}, "tools": {}}
    print("=== PART A: STRICT reasoning_effort=max 5-TASK AUDIT (t=0.0, max_tokens=6144) ===", flush=True)

    # 1. Modular arithmetic: 7^2026 mod 100 -> 7^4 = 2401 ≡ 1 (mod 100), 2026 = 4*506 + 2 -> 7^2 = 49
    r1 = call(args.base, args.api_key, args.model,
        [{"role": "user", "content": "Compute the exact last two digits of 7^2026 (i.e. 7^2026 mod 100). Show your proof concisely and put the final integer on the last line."}],
        max_tokens=6144, temp=0.0, effort="max")
    p1 = bool(re.search(r"\b49\b", r1["content"].splitlines()[-1] if r1["content"].strip() else "")) and len(r1["content"]) > 5
    report["max_audit"]["math_mod100"] = {"pass": p1, "tps": r1["tps"], "wall_s": r1["wall_s"], "tokens": r1["tokens"], "ans_cjk": len(CJK_RE.findall(r1["content"])), "think_cjk": len(CJK_RE.findall(r1["reasoning"])), "tail": r1["content"][-120:]}
    print(f"  [1/5] Math 7^2026 mod 100: {'PASS' if p1 else 'FAIL'} | {r1['tps']} tok/s | {r1['tokens']} tok | tail={r1['content'].strip()[-60:]!r}", flush=True)

    # 2. Executable O(n log n) Python LIS
    r2 = call(args.base, args.api_key, args.model,
        [{"role": "user", "content": "Write a Python function `lis_sequence(nums: list[int]) -> list[int]` that returns one strictly increasing longest subsequence in O(n log n) time using patience sorting (bisect_left + parent pointers). Handle empty input. Output only Python code in a ```python block."}],
        max_tokens=6144, temp=0.0, effort="max")
    p2, test_out = run_python_tests(r2["content"])
    report["max_audit"]["python_lis"] = {"pass": p2, "tps": r2["tps"], "wall_s": r2["wall_s"], "tokens": r2["tokens"], "test_out": test_out, "ans_cjk": len(CJK_RE.findall(r2["content"])), "think_cjk": len(CJK_RE.findall(r2["reasoning"]))}
    print(f"  [2/5] Python O(n log n) LIS: {'PASS' if p2 else 'FAIL'} | {r2['tps']} tok/s | {r2['tokens']} tok | {test_out[:80]}", flush=True)

    # 3. German 4x4 logic puzzle with contradiction trap
    p3_prompt = (
        "Vier Personen (Anna, Ben, Clara, David) wohnen in genau vier verschiedenen Staedten (Berlin, Hamburg, Koeln, Muenchen) "
        "und haben vier verschiedene Berufe (Arzt, Lehrer, Koch, Pilot). Es gelten folgende Regeln:\n"
        "1. Anna wohnt in Berlin.\n"
        "2. Der Pilot wohnt in Hamburg.\n"
        "3. Ben ist Arzt und wohnt nicht in Koeln.\n"
        "4. Clara wohnt in Koeln.\n"
        "5. David ist Pilot.\n"
        "6. Der Arzt wohnt in Muenchen.\n"
        "7. David wohnt in Muenchen.\n"
        "Finde die eindeutige Zuordnung oder weise praezise nach, warum ein Widerspruch vorliegt. Antworte auf Deutsch."
    )
    r3 = call(args.base, args.api_key, args.model, [{"role": "user", "content": p3_prompt}], max_tokens=6144, temp=0.0, effort="max")
    c3 = r3["content"].lower()
    p3 = ("widerspruch" in c3 or "unmoeglich" in c3 or "unmöglich" in c3 or "nicht loesbar" in c3 or "nicht lösbar" in c3) and ("david" in c3) and ("hamburg" in c3) and ("münchen" in c3 or "muenchen" in c3) and len(r3["content"]) > 40
    report["max_audit"]["logic_trap_de"] = {"pass": p3, "tps": r3["tps"], "wall_s": r3["wall_s"], "tokens": r3["tokens"], "ans_cjk": len(CJK_RE.findall(r3["content"])), "think_cjk": len(CJK_RE.findall(r3["reasoning"]))}
    print(f"  [3/5] German Logic Contradiction Trap: {'PASS' if p3 else 'FAIL'} | {r3['tps']} tok/s | {r3['tokens']} tok | cjk={report['max_audit']['logic_trap_de']['ans_cjk']}/{report['max_audit']['logic_trap_de']['think_cjk']}", flush=True)

    # 4. German Mietrecht § 556 Abs. 3 BGB
    p4_prompt = (
        "Ein Vermieter stellt seinem Mieter am 14. Januar 2026 die Nebenkostenabrechnung fuer den Abrechnungszeitraum "
        "01.01.2024 bis 31.12.2024 zu und fordert 640 EUR Nachzahlung. Der Vermieter nennt keinen Grund fuer die Verspaetung. "
        "1) Beurteile die Rechtslage praezise nach deutschem Mietrecht (§ 556 Abs. 3 BGB). "
        "2) Formuliere einen kurzen, formellen Widerspruchsbrief des Mieters."
    )
    r4 = call(args.base, args.api_key, args.model, [{"role": "user", "content": p4_prompt}], max_tokens=6144, temp=0.0, effort="max")
    c4 = r4["content"].lower()
    p4 = ("556" in c4) and ("12" in c4 or "zwölf" in c4 or "zwoelf" in c4) and ("31.12.2025" in c4 or "31. dezember 2025" in c4 or "ausschlussfrist" in c4 or "verfristet" in c4) and len(r4["content"]) > 300
    report["max_audit"]["mietrecht_de"] = {"pass": p4, "tps": r4["tps"], "wall_s": r4["wall_s"], "tokens": r4["tokens"], "ans_cjk": len(CJK_RE.findall(r4["content"])), "think_cjk": len(CJK_RE.findall(r4["reasoning"]))}
    print(f"  [4/5] German Mietrecht § 556 BGB: {'PASS' if p4 else 'FAIL'} | {r4['tps']} tok/s | {r4['tokens']} tok | cjk={report['max_audit']['mietrecht_de']['ans_cjk']}/{report['max_audit']['mietrecht_de']['think_cjk']}", flush=True)

    # 5. Clean German technical writeup (0 CJK leaks)
    p5_prompt = (
        "Schreibe einen fachlich sauberen deutschen Erklaertext (ca. 250 Woerter) darueber, wie Mixture-of-Experts-Modelle "
        "mit MXFP4-Gewichten auf einer 24-GB-GPU zusammen mit System-RAM effizient ausgefuehrt werden koennen, "
        "inklusive Expert-Caching und Multi-Token-Prediction."
    )
    r5 = call(args.base, args.api_key, args.model, [{"role": "user", "content": p5_prompt}], max_tokens=6144, temp=0.0, effort="max")
    cjk5_a = len(CJK_RE.findall(r5["content"]))
    cjk5_t = len(CJK_RE.findall(r5["reasoning"]))
    p5 = len(r5["content"]) > 500 and cjk5_a == 0 and cjk5_t == 0
    report["max_audit"]["tech_prose_de"] = {"pass": p5, "tps": r5["tps"], "wall_s": r5["wall_s"], "tokens": r5["tokens"], "ans_cjk": cjk5_a, "think_cjk": cjk5_t}
    print(f"  [5/5] German Tech Writeup: {'PASS' if p5 else 'FAIL'} | {r5['tps']} tok/s | {r5['tokens']} tok | cjk={cjk5_a}/{cjk5_t}", flush=True)

    passed = sum(1 for v in report["max_audit"].values() if v["pass"])
    avg_tps = round(sum(v["tps"] for v in report["max_audit"].values()) / 5.0, 1)
    tot_ans_cjk = sum(v["ans_cjk"] for v in report["max_audit"].values())
    tot_thk_cjk = sum(v["think_cjk"] for v in report["max_audit"].values())
    report["max_summary"] = {"passed": passed, "total": 5, "avg_tps": avg_tps, "ans_cjk": tot_ans_cjk, "think_cjk": tot_thk_cjk}
    print(f"==> PART A SUMMARY: {passed}/5 PASS | avg {avg_tps} tok/s | CJK leaks {tot_ans_cjk}/{tot_thk_cjk}\n", flush=True)

    # Part B: 6 German everyday prompts (effort=low, t=1.0, min_p=0.005)
    print("=== PART B: 6-PROMPT GERMAN EVERYDAY AUDIT (effort=low, t=1.0, min_p=0.005) ===", flush=True)
    de_prompts = [
        ("mietrecht_kurz", "Wann verjaehrt eine Nebenkostenabrechnung laut § 556 Abs. 3 BGB? Kurz und praezise auf Deutsch."),
        ("finanzamt_mail", "Schreibe eine hoefliche, kurze E-Mail ans Finanzamt fuer eine Fristverlaengerung der Einkommensteuererklaerung um 4 Wochen."),
        ("koch_rezept", "Gib mir ein schnelles Rezept fuer Kaesespaetzle mit Roestzwiebeln fuer 2 Personen."),
        ("glasfaser_dsl", "Erklaere einer Oma in 5 Saetzen ohne Anglizismen, warum Glasfaser besser ist als altes DSL."),
        ("redewendungen", "Erklaere die Bedeutung und Herkunft von drei deutschen Redewendungen: 'ins Gras beissen', 'den Nagel auf den Kopf treffen' und 'Schwein haben'."),
        ("logik_de", "Drei Kisten sind falsch beschriftet: 'Aepfel', 'Birnen', 'Gemischt'. Du darfst genau eine Frucht aus genau einer Kiste ziehen. Wie findest du den wahren Inhalt aller drei Kisten heraus?"),
    ]
    ans_leaks, thk_leaks = 0, 0
    for key, pr in de_prompts:
        r = call(args.base, args.api_key, args.model, [{"role": "user", "content": pr}], max_tokens=1500, temp=1.0, effort="low")
        ac = len(CJK_RE.findall(r["content"]))
        tc = len(CJK_RE.findall(r["reasoning"]))
        ans_leaks += (1 if ac > 0 else 0)
        thk_leaks += (1 if tc > 0 else 0)
        report["german_everyday"][key] = {"tokens": r["tokens"], "tps": r["tps"], "ans_chars": len(r["content"]), "think_chars": len(r["reasoning"]), "ans_cjk": ac, "think_cjk": tc}
        print(f"  {key:15s}: {r['tps']:5.1f} tok/s | {r['tokens']:4d} tok | r={len(r['reasoning']):4d}ch c={len(r['content']):4d}ch | cjk={ac}/{tc}", flush=True)
    report["german_summary"] = {"ans_leak_prompts": ans_leaks, "think_leak_prompts": thk_leaks, "total": len(de_prompts)}
    print(f"==> PART B SUMMARY: CJK leaks in answers {ans_leaks}/6, in thinking {thk_leaks}/6\n", flush=True)

    # Part C: Tool calling audit
    print("=== PART C: TOOL CALLING AUDIT (auto call + 0 spurious on chat) ===", flush=True)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]
    rt1 = call(args.base, args.api_key, args.model,
        [{"role": "user", "content": "What is the current weather in Cologne right now? Use the tool."}],
        max_tokens=512, temp=0.0, effort="low", tools=tools, tool_choice="auto")
    ok_call = len(rt1["tool_calls"]) == 1 and rt1["tool_calls"][0]["function"]["name"] == "get_weather"
    rt2 = call(args.base, args.api_key, args.model,
        [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
        max_tokens=512, temp=0.0, effort="low", tools=tools, tool_choice="auto")
    ok_no_spurious = len(rt2["tool_calls"]) == 0 and "391" in rt2["content"]
    report["tools"] = {"call_pass": ok_call, "call_ms": round(rt1["wall_s"]*1000, 1), "no_spurious_pass": ok_no_spurious, "calls_1": rt1["tool_calls"], "calls_2": rt2["tool_calls"]}
    print(f"  Tool call: {'PASS' if ok_call else 'FAIL'} ({rt1['wall_s']*1000:.0f} ms) | No spurious on math: {'PASS' if ok_no_spurious else 'FAIL'}", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)

if __name__ == "__main__":
    main()
