import json, subprocess, sys, time, os, urllib.request

ROOT = r"C:\Users\corov\Desktop\basalt-src"
LT = os.path.join(ROOT, "looptest")

def log(*a): print(" ".join(str(x) for x in a), flush=True)

srv = subprocess.Popen(
    [os.path.join(ROOT, "bin", "basalt.exe"), "serve", "--config", os.path.join(LT, "t2-looped.json"),
     "--python", r"C:\Users\corov\Desktop\Basalt Edition\.venv\Scripts\python.exe", "--temperature", "0"],
    cwd=ROOT, stdout=open(os.path.join(LT, "mp-serve.log"), "w"), stderr=subprocess.STDOUT)

t0 = time.time()
ready = False
while time.time() - t0 < 600:
    try:
        r = json.loads(urllib.request.urlopen("http://127.0.0.1:8096/v1/models", timeout=4).read())
        if r["data"][0].get("status", {}).get("value", "") == "loaded":
            ready = True; break
    except Exception: pass
    time.sleep(5)
if not ready:
    log("FEHLER: server nicht loaded"); sys.exit(1)
log("loaded nach %.0fs" % (time.time() - t0))

prompts = [
    "What is 17 plus 25? Answer with just the number.",
    "Write one word about cats.",
    "The capital of France is",
    "Say the word banana.",
]
for p in prompts:
    body = json.dumps({"model": "looptest", "messages": [{"role": "user", "content": p}],
                       "max_tokens": 16, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:8096/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=120).read())
        log("%s => %s" % (p[:35], repr(out["choices"][0]["message"]["content"][:50])))
    except Exception as e:
        log("%s => FEHLER %s" % (p[:35], e))
