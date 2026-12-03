# validate-fix.py — verifiziert der streaming-fix: schwellen-bracketing um 6144 mit loop on.
import json, subprocess, time, os, sys, urllib.request

SRC = r"C:\Users\corov\Desktop\basalt-src"
LOOPT = os.path.join(SRC, "looptest")
PY = r"C:\Users\corov\Desktop\Basalt Edition\.venv\Scripts\python.exe"

def kill8096():
    out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout
    pids = set()
    for ln in out.splitlines():
        if ":8096" in ln and ("LISTEN" in ln or "ABH" in ln):
            parts = ln.split()
            if parts: pids.add(parts[-1])
    for p in pids:
        subprocess.run(["taskkill", "//F", "//PID", p], capture_output=True)
    for img in ("basalt.exe",):
        subprocess.run(["taskkill", "//F", "//IM", img], capture_output=True)
    time.sleep(3)

def start(cfg, tag):
    kill8096()
    log = open(os.path.join(LOOPT, f"vf-{tag}.log"), "w")
    subprocess.Popen([os.path.join(SRC, "bin", "basalt.exe"), "serve", "--config", cfg, "--python", PY, "--temperature", "0"],
                     stdout=log, stderr=subprocess.STDOUT, cwd=SRC,
                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    for _ in range(60):
        time.sleep(3)
        try:
            urllib.request.urlopen("http://127.0.0.1:8096/v1/models", timeout=3)
            return True
        except Exception:
            pass
    return False

def ask(nrep, tag):
    filler = 'The quick brown fox jumps over the lazy dog. ' * nrep
    q = filler + ' What is 17 plus 25? Just the number.'
    body = json.dumps({'model':'looptest','messages':[{'role':'user','content':q}],'max_tokens':150,'temperature':0}).encode()
    req = urllib.request.Request('http://127.0.0.1:8096/v1/chat/completions', data=body, headers={'Content-Type':'application/json'})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=600).read())
        m = out['choices'][0]['message']
        u = out.get('usage',{})
        txt = (m.get('content') or '')[:30].replace('\n',' ')
        ok = '42' in txt and '!'*20 not in txt
        print(f"{tag} ptok={u.get('prompt_tokens')} -> {'SAUBER' if ok else 'KORRUPT'} | {txt!r}", flush=True)
        return ok
    except Exception as e:
        print(tag, 'FEHLER', str(e)[:60], flush=True)
        return None

cfg = os.path.join(LOOPT, "t2-looped.json")
print("starte loop-on server...", flush=True)
if not start(cfg, "loopon"):
    print("SERVER START FEHLGESCHLAGEN", flush=True); sys.exit(1)
print("server bereit, verifiziere prozess...", flush=True)
# prozess-verifikation: die antwortende instanz muss das frische binary mit loop-config sein
out = subprocess.run(["powershell", "-c", "Get-CimInstance Win32_Process -Filter \"name='basalt.exe'\" | Select-Object -ExpandProperty CommandLine"], capture_output=True, text=True).stdout
print("prozess:", out.strip()[:160], flush=True)
if "t2-looped" not in out:
    print("WARNUNG: prozess-verifikation unklar!", flush=True)

# schwellen-bracketing: 6144 ist der stream_all-einsatzpunkt
ask(95,  "t1k   :")   # ~1000 tok, weit unter schwelle
ask(200, "t2100 :")   # ~2100 tok
ask(560, "t6000 :")   # ~6000 tok, knapp unter 6144
ask(600, "t6400 :")   # ~6400 tok, knapp ueber 6144 — BISHER KORRUPT
ask(730, "t7800 :")   # ~7800 tok, tief in streaming — BISHER KORRUPT
