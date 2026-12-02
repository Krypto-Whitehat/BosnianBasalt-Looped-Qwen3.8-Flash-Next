#!/usr/bin/env python3
# santest.py — quicktest unter compute-sanitizer memcheck (findet OOB-writes direkt).
import json, subprocess, sys, time, os, urllib.request

ROOT = r"C:\Users\corov\Desktop\basalt-src"
LT = os.path.join(ROOT, "looptest")
SAN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\compute-sanitizer.bat"

def log(*a):
    print(" ".join(str(x) for x in a), flush=True)

try:
    os.remove(os.path.join(LT, "loopdiag.txt"))
except OSError:
    pass
try:
    os.remove(os.path.join(LT, "sanitizer.log"))
except OSError:
    pass

srv = subprocess.Popen(
    [SAN, "--tool", "memcheck", "--target-processes", "all",
     "--log-file", os.path.join(LT, "sanitizer.log"),
     os.path.join(ROOT, "bin", "basalt.exe"), "serve", "--config", os.path.join(LT, "t2-looped.json"),
     "--python", r"C:\Users\corov\Desktop\Basalt Edition\.venv\Scripts\python.exe", "--temperature", "0"],
    cwd=ROOT, stdout=open(os.path.join(LT, "san-serve.log"), "w"), stderr=subprocess.STDOUT)

t0 = time.time()
ready = False
while time.time() - t0 < 2400:
    try:
        r = json.loads(urllib.request.urlopen("http://127.0.0.1:8096/v1/models", timeout=4).read())
        st = r["data"][0].get("status", {}).get("value", "")
        if st == "loaded":
            ready = True
            break
    except Exception:
        pass
    time.sleep(10)
if not ready:
    log("FEHLER: server nicht loaded nach %.0fs" % (time.time() - t0))
    sys.exit(1)
log("server loaded nach %.0fs" % (time.time() - t0))

body = json.dumps({"model": "looptest", "messages": [{"role": "user", "content":
    "What is 17 plus 25? Answer with just the number."}], "max_tokens": 60, "temperature": 0}).encode()
req = urllib.request.Request("http://127.0.0.1:8096/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
try:
    out = json.loads(urllib.request.urlopen(req, timeout=900).read())
    txt = out["choices"][0]["message"]["content"]
    log("output: %s" % repr(txt[:80]))
except Exception as e:
    log("request-fehler: %s" % e)
log("fertig nach %.0fs" % (time.time() - t0))
