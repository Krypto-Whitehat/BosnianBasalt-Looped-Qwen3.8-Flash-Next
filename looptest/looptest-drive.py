# looptest-drive.py — messfenster: produktion parken, T1/T2 bench, produktion restaurieren
import json, subprocess, sys, time, os, urllib.request, io

ROOT = r"C:\Users\corov\Desktop\basalt-src"
PROD_PS1 = r"C:\Users\corov\Desktop\Basalt Edition\start-prod.ps1"
PYEXE = sys.executable
logf = io.open("looptest-drive.log", "w", encoding="utf-8", buffering=1)
def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    logf.write(msg + "\n")

def serve_start(cfg):
    cfg = os.path.abspath(cfg)
    cmd = [os.path.join(ROOT, "bin", "basalt.exe"), "serve", "--config", cfg,
           "--python", r"C:\Users\corov\Desktop\Basalt Edition\.venv\Scripts\python.exe", "--temperature", "0"]
    out = io.open(os.path.basename(cfg).replace(".json", "") + "-serve.log", "w", encoding="utf-8", buffering=1)
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    return p

def wait_ready(port, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=4)
            if r.status == 200:
                return True
        except Exception:
            pass
        time.sleep(4)
    return False

def kill_basalt():
    subprocess.run(["powershell", "-NoProfile", "-Command",
        "Get-CimInstance Win32_Process -Filter \"name='basalt.exe'\" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"],
        capture_output=True, timeout=60)
    # python-server der serve-kette ebenfalls
    subprocess.run(["powershell", "-NoProfile", "-Command",
        "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'server.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"],
        capture_output=True, timeout=60)
    time.sleep(6)

def bench(arm):
    r = subprocess.run([PYEXE, "hard-probe.py", "8096", arm], capture_output=True, text=True, timeout=3600)
    log(r.stdout[-1500:] if r.stdout else "(kein output)")
    if r.stderr:
        log("stderr:", r.stderr[-400:])

mode = sys.argv[1] if len(sys.argv) > 1 else "all"
if mode == "park":
    log("== produktion parken ==")
    kill_basalt()
    log("geparkt")
elif mode == "restore":
    log("== produktion restaurieren ==")
    kill_basalt()
    subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", PROD_PS1],
                     cwd=r"C:\Users\corov\Desktop\Basalt Edition")
    log("restauriert (start laeuft)")
elif mode == "arm":
    armcfg = sys.argv[2]; label = sys.argv[3]
    log("== arm %s (%s) ==" % (label, armcfg))
    p = serve_start(armcfg)
    if not wait_ready(8096):
        log("FEHLER: server nicht ready — serve-log pruefen")
        p.kill()
        sys.exit(1)
    log("ready — bench")
    bench(label)
    log("bench fertig — server stoppen")
    kill_basalt()
    time.sleep(4)
