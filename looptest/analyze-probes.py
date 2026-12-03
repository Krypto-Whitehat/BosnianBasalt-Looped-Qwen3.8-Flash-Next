#!/usr/bin/env python3
# analyze-probes.py — saubere interpretation der kollisionsfreien sonden.
import sys

lines = open(r'C:\Users\corov\Desktop\basalt-src\looptest\loopdiag.txt', encoding='utf-8', errors='replace').readlines()

# nur der letzte lauf: ab der letzten "verify-window: q=0" zeile
start = 0
for i, ln in enumerate(lines):
    if 'verify-window: q=0' in ln:
        start = i
tail = lines[start:]

def grab(tag):
    out = {}
    for ln in tail:
        if tag in ln:
            parts = ln.split()
            # format: loopdiag <tag> <id>: norm X max Y bad Z (oder ohne max)
            try:
                key = parts[2].rstrip(':')
                d = {}
                for j, p in enumerate(parts):
                    if p == 'norm': d['norm'] = float(parts[j+1])
                    if p == 'max': d['max'] = float(parts[j+1])
                    if p == 'bad': d['bad'] = int(parts[j+1])
                out[key] = d
            except Exception:
                pass
    return out

def fmt(v):
    if v['bad'] > 0:
        return "BAD(%d) norm %.3g max %.3g" % (v['bad'], v.get('norm', 0), v.get('max', 0))
    return "ok norm %.3g max %.3g" % (v.get('norm', 0), v.get('max', 0))

print("=== qkv per-token cs0 (slots 128-133 pre, 134-139 post) ===")
qk = {}
for ln in tail:
    if 'qkv-slot' in ln:
        parts = ln.split()
        try:
            sl = int(parts[2].rstrip(':'))
            d = {}
            for j, p in enumerate(parts):
                if p == 'norm': d['norm'] = float(parts[j+1])
                if p == 'max': d['max'] = float(parts[j+1])
                if p == 'bad': d['bad'] = int(parts[j+1])
            qk[sl] = d
        except Exception:
            pass
for t in range(6):
    pre = qk.get(128 + t)
    post = qk.get(134 + t)
    print("  token %d: pre  %s" % (t, fmt(pre) if pre else "—"))
    print("          post %s" % (fmt(post) if post else "—"))

print("\n=== p1layer (R nach jedem pass-1-layer, cs) ===")
pl = grab('p1layer')
for k in sorted(pl, key=lambda x: int(x)):
    print("  cs%s: %s" % (k, fmt(pl[k])))

print("\n=== pass-eintritt tokens (slots 105-107) ===")
au = grab('aux-slot')
for s in (105, 106, 107):
    if str(s) in au:
        print("  slot %d: %s" % (s, fmt(au[str(s)])))
