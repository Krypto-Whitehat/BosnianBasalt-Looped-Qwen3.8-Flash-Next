#!/usr/bin/env python3
# hard-probe.py — harte reasoning-probleme: hier muss das modell WIRKLICH denken.
# misst tokens-bis-lösung (die kernbehauptung des looped-adapters: -33% thinking tokens).
import json, sys, time, urllib.request, io
PORT = sys.argv[1] if len(sys.argv) > 1 else "8093"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "arm"
BASE = "http://127.0.0.1:%s" % PORT

HARD = [
    ("Wie viele ganze Zahlen x mit 1 <= x <= 1000 sind weder durch 2, noch durch 3, noch durch 5 teilbar? Die Antwort ist eine Zahl.",
     ["266"], "inklusion-exklusion", 4096),
    ("How many solutions does the 8-queens puzzle have? Think carefully and give the exact number.",
     ["92"], "n-queens", 4096),
    ("Ein Zug faehrt um 8:00 von A nach B (120 km entfernt) mit 80 km/h. Ein zweiter Zug faehrt um 8:30 von B nach A mit 100 km/h. Um wie viel Uhr treffen sie sich? Antworte im Format HH:MM.",
     ["08:56", "8:56", "08:57", "8:57"], "zugtreffen", 4096),
    ("Let x and y be positive integers with x^2 - y^2 = 45. How many ordered pairs (x,y) satisfy this? Give just the number.",
     ["3"], "diophant", 4096),
]

def chat(prompt, max_tokens):
    model = json.loads(urllib.request.urlopen(BASE + "/v1/models", timeout=5).read())["data"][0]["id"]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.0, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        out = json.loads(r.read())
    wall = time.time() - t0
    ch = out["choices"][0]["message"]["content"]
    use = out.get("usage", {})
    return ch, wall, use.get("completion_tokens", 0), use

rep = {"label": LABEL, "tests": []}
print("== hard-probe %s ==" % LABEL, flush=True)
tot_tok = 0
npass = 0
for prompt, keys, name, mt in HARD:
    try:
        out, wall, ct, use = chat(prompt, mt)
    except Exception as e:
        out, wall, ct = "FEHLER: %s" % e, 0, 0
    low = out.lower()
    ok = any(k.lower() in low for k in keys) and not out.startswith("FEHLER")
    npass += ok
    tot_tok += ct
    tps = ct / wall if wall > 0 and ct else 0
    rep["tests"].append({"test": name, "pass": ok, "tokens": ct, "wall": round(wall, 1), "tps": round(tps, 1), "ende": out[-90:]})
    print("  [%s] %s: %d tokens, %.1fs wall, %.1f t/s | ende: %s" % ("PASS" if ok else "FAIL", name, ct, wall, tps, out[-60:].replace("\n", " ")), flush=True)
rep["score"] = "%d/%d" % (npass, len(HARD))
rep["total_tokens"] = tot_tok
rep["total_wall"] = round(sum(t["wall"] for t in rep["tests"]), 1)
print("  GESAMT: %s | %d tokens | %.1fs wall" % (rep["score"], tot_tok, rep["total_wall"]), flush=True)
io.open("hard-%s.json" % LABEL.replace(" ", "_"), "w", encoding="utf-8").write(json.dumps(rep, indent=1, ensure_ascii=False))
