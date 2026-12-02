#!/usr/bin/env python3
# quicktest.py — ein schneller loopdiag-zyklus: server frisch, ein kurzer prompt, sonden auslesen.
# voraussetzung: port 8096 frei, gpu frei. beendet den server danach NICHT (manuell killen).
import json, subprocess, sys, time, os, urllib.request

ROOT = r"C:\Users\corov\Desktop\basalt-src"
LT = os.path.join(ROOT, "looptest")

def log(*a):
    print(" ".join(str(x) for x in a), flush=True)

# frische sondendatei
try:
    os.remove(os.path.join(LT, "loopdiag.txt"))
except OSError:
    pass

srv = subprocess.Popen(
    [os.path.join(ROOT, "bin", "basalt.exe"), "serve", "--config", os.path.join(LT, "t0spec-looped.json"),
     "--python", r"C:\Users\corov\Desktop\Basalt Edition\.venv\Scripts\python.exe", "--temperature", "0"],
    cwd=ROOT, stdout=open(os.path.join(LT, "quick-serve.log"), "w"), stderr=subprocess.STDOUT)

t0 = time.time()
ready = False
while time.time() - t0 < 600:
    try:
        r = json.loads(urllib.request.urlopen("http://127.0.0.1:8096/v1/models", timeout=4).read())
        st = r["data"][0].get("status", {}).get("value", "")
        if st == "loaded":
            ready = True
            break
    except Exception:
        pass
    time.sleep(5)
if not ready:
    log("FEHLER: server nicht loaded")
    sys.exit(1)
log("server loaded nach %.0fs" % (time.time() - t0))

body = json.dumps({"model": "looptest", "messages": [{"role": "user", "content":
    "What is 17 plus 25? Answer with just the number."}], "max_tokens": 60, "temperature": 0}).encode()
req = urllib.request.Request("http://127.0.0.1:8096/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
try:
    out = json.loads(urllib.request.urlopen(req, timeout=300).read())
    txt = out["choices"][0]["message"]["content"]
    log("output: %s" % repr(txt[:80]))
except Exception as e:
    log("request-fehler: %s" % e)

time.sleep(2)
try:
    with open(os.path.join(LT, "loopdiag.txt"), encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    interessant = [l for l in lines if any(k in l for k in
        ("probe ", "p1layer", "p1bo", "p1mix", "router-slot", "p1gdn", "p1winstart", "verify-window: q=0 "))]
    log("--- sonden (%d zeilen) ---" % len(interessant))
    for l in interessant[:70]:
        log(l)
except OSError:
    log("keine loopdiag.txt")

# server-baum beenden damit die exe fuer den naechsten build frei ist
import subprocess as sp
try:
    srv.terminate()
except Exception:
    pass
sp.run(["powershell", "-NoProfile", "-Command",
        "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'basalt.exe' -or ($_.Name -eq 'python.exe' -and $_.CommandLine -match 'serve') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"],
       capture_output=True, timeout=30)
log("server beendet")
