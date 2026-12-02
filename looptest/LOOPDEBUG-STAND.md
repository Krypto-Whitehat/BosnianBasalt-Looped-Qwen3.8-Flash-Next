# Loop-Adapter-Debug: Erkenntnisstand (02.12.2026, 19:45)

## Lokalisation mit sauberen kollisionsfreien Sonden (exe 19:38)

Erstes Fenster (q=0, T=6), Pass 1 (core_steps 0-14 = Layer 16-30, cs3/7/11 = QSA 19/23/27):

| Messpunkt | Befund |
|---|---|
| qkv pre/post-hook cs0, alle Tokens 0-5 | GESUND (norm ~1) — Hook mathematisch exonariert |
| p1layer cs0-cs3 (R nach L16-L19) | GESUND (0.72) — QSA L19 gesund! |
| p1layer cs4 (L20 GDN) | EXPLODIERT 8.6e10 bad 9276 |
| cs4 hb (conv-out) | gesund 0.056 |
| cs4 gate | norm 0.56 max 5.9 **bad 48** (teilweise nonfinite!) |
| cs4 y (recurrence-out) | endlich, max 10.5 (ungewoehnlich gross) |
| xm-input / mixer cs2 | gesund |
| bo pre-hook cs2 (slot 141) | gesund 0.005 |
| Fensterende R | komplett korrupt (bad 61440) |

## Das Migrations-Muster (Kernbeobachtung)

Der Explosionspunkt wandert zwischen Builds/Configs:
- exe 19:19, hooks on: cs2 (L18)
- exe 19:19, hooks off: cs3 (QSA L19)
- exe 19:38, hooks on: cs4 (L20)

=> KEINE layer-spezifische Logik. Signatur von Speicherkorruption oder Race.
Gemeinsam: immer Pass-1, immer multi-token (T=1 bleiben Layer gesund,
Output trotzdem garbage — ZWEI unabhaengige Probleme!).

## Ausgeschlossen (sauber belegt)

- LoRA-Hook-Mathematik (Gewichte absmax 0.0165 koennen kein NaN erzeugen)
- loop_adapter.cu algorithmisch identisch zur Referenz
- Conv-Kernel-Mathe, Arena-Carve, Capture-pro-T, Zeroing der Pass-States
  (winstart-Sonden: perfekt genullt), Commit-Pfad (per-pass-slot gefixt),
  PDL-Race der Loop-Kernel (plain launches wie Referenz)
- qkv-Hook direkt: alle Tokens pre/post gesund

## Heisse Hypothesen (Rangfolge)

1. **OOB-Write in geteilte Scratch-Buffer** (qkv_L_/gate_L_/z_/y_/bo_/xq_)
   bei multi-token Pass-1: die Korruption schreibt in Nachbarzeilen/
   Nachbarbuffer; der sichtbare Explosionspunkt haengt vom Layout ab
   => Migration. Gate teilweise korrupt bei gesundem hb passt:
   gate/beta-Slices des qkv-Buffers werden von einem fremden Write
   getroffen, q/k/v-Slices nicht (oder conv las vor dem Write).
2. **Race intra-window**: Programmatic Dependent Launch ohne pdl_wait
   in einem der nichttrivialen Pfade (372-411 PDL-Launches pro Capture!).
   Ein dense_proj staged weights vor pdl_wait — wenn ein pass-1-spezifischer
   Kernel dazwischen ohne korrekte Abhaengigkeit laueft...
3. Probe-Width-Falle beachten: Sonden lesen immer 10240 floats, auch wenn
   der Buffer kleiner ist — bad/max hinter dem Bufferende ist Muell.
   ZV/C/HV/N/ID-Geometrie gegen die Sondenbreiten verifizieren!

## Naechste Schritte

1. gate/beta per-token Sonden an cs4 + qkv-Slice-Offsets verifizieren:
   welche qkv-Region genau korrupt ist (Offset-Analyse => Wer schreibt dahin?)
2. Sondenbreiten an echte Buffergeometrie anpassen
3. spec=1-Output-Problem separat angehen (Coda/Head-Pfad, slots 0-7)
4. compute-sanitizer mit deaktiviertem Stall-Watchdog nochmal versuchen —
   die Migration ist genau das Muster, das memcheck in einem Lauf findet
5. Decode-Crash (EXCEPTION_ACCESS_VIOLATION read 0x500000) reproduzieren —
   vermutlich null+offset-Indizierung im host-seitigen Decode-Setup

## Konventionen

- Build: `cmd //c inc-build.bat` (Doppel-Slash!), Log ins Repo-Root, NICHT looptest
- exe liegt in `bin/basalt.exe` — Zeitstempel VOR jedem Test pruefen!
- Zombie-Server vor Link killen; Ports per PID killen
- loopdiag.on aktiviert Sondenpuffer; readout in prompt_windows.cpp


## UPDATE 02.12. 19:55 — PDL exonariert, Korruption BIT-DETERMINISTISCH

Test mit hart deaktiviertem PDL (`pdl_try = false` in capture.cpp/batch_capture.cpp,
Patch-Marker `PDLOFF-TEST` — rueckgaengig machen!): Korruption IDENTISCH,
bit-exakt dieselben Werte (cs4: 8.62187e+10 bad 9276) wie mit PDL.

Daraus folgt zwingend:
1. **KEINE Race** — Races sind nicht-deterministisch, diese Werte reproduzieren
   sich bit-exakt ueber Serverstarts hinweg.
2. **Deterministischer OOB-Write oder systematisch falsche Indizierung.**
   Das Migrations-Muster (cs2/cs3/cs4 ueber Builds) bedeutet dann: der Write
   trifft eine feste absolute Speicherregion; welcher Pass-1-Scratch dort liegt,
   haengt vom Layout ab. Die Sonden selbst verschieben das Layout!
3. gate bad 48 = exakt HV (v_heads) — die Korruption trifft genau eine
   Tokenzeile des gate-Buffers oder genau einen Head-Satz.

NAECHSTER SCHRITT (hoechste Prioritaet): die qkv/gate/hb/beta/z/y/bo/xq-Scratch-
Indizierung in Pass-1 multi-token auf Zeilenstride-Fehler pruefen — ein Kernel,
der mit physischem statt Slot-Ordinal (oder umgekehrt) oder mit T statt MT
indiziert, schreibt deterministisch in fremde Regionen. Kandidaten abgleichen:
alle Zugriffe auf qkv_L_/h_L_/gate_L_/beta_L_ in record_gdn.cpp UND in den
dec_gdn_rec-Kernels selbst (die Kernel bekommen die Slot-Zeiger — aber indizieren
sie intern korrekt zeilenweise?). Ausserdem: die Commit-Kernel schreiben
conv-back in die States — conv_offsets/tail pro Slot pruefen.

HINWEIS: bin/basalt.exe enthaelt noch den PDL-off-Teststand — vor weiteren Tests neu bauen (cmd //c inc-build.bat), der Patch ist im Source revertiert.
