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

## UPDATE 02.12. 20:30 — Writeback/inj2-Pfad ist der Tatort

Sonderkaskade mit xm/ab/bo pro core_step (slots 164-179) — entscheidende Daten:

1. **xm am Explosions-Layer GESUND** (z.B. cs1: 0.064), ab post-gemv GESUND,
   aber **bo explodiert (9e10)** und R danach korrupt. Die Korruption entsteht
   zwischen gesundem Layer-Input und dem Output — conv/recurrence/outproj/writeback.
2. **inj2 zeigt max 61 bereits bei cs0** (dem ersten Pass-1-Layer!) — die
   Injektion ist schon am Pass-1-Start vermuellt, typische Aktivierungen sind ~1.
   xm bleibt trotzdem gesund, weil der hc-read nach der Injektion normalisiert.
3. Epilog-Kernel (gdn_ab_epilogue) exonariert: flache 1:1-Indizierung, trivial.
4. Hooks exonariert: ab ist post-gemv bereits korrupt (bei Hook-freiem gemv).
   Der gemv ist pass-uniform und xm gesund → **die ab-Puffer werden von
   AUSSEN beschrieben** oder xm weicht zur gemv-Laufzeit vom probebten xm ab.

NEUE KERNHYPOTHESE: die Korruption sitzt im deferred-writeback/inj2-System.
Wenn inj2 bei multi-token Pass-1 mit falschen Offsets akkumuliert oder die
hin/hout-Host-Roundtrip-Geometrie (T*(HC+1)*N + T*HC) bei der Loop-Schedule-
Fensterung nicht stimmt, wird die Injektion progressiv vermuellt — geometric
accumulation → bit-deterministische 1e10-Explosion. Das Migrations-Muster:
die Sonden aendern das Scratch-Layout, der beschaedigte Bereich wandert.

ZU PRUEFEN (Prioritaet):
1. pending-Divergenz: Referenz verlangt `stp.pending_before && sidx > 0 &&
   !cvec().covers(loop_plan[sidx-1].layer)` — Basalt nutzt pending_before allein
   (record_layer.cpp:54-59). Klein, aber vermutlich nicht der Explosionspfad.
2. **gr_write/gr_read_kernel-Indizierung bei multi-token**: inj2_/bo_ rows
   pro Token — hc=?, HC*N offsets — die Kernel-Internals auf Zeilenstride.
3. hin/hout-Roundtrip: `copy_from_mapped(inj2_, hin + T*(HC+1)*N, T*HC)` —
   stimmt die Host-Buffer-Geometrie mit der Loop-Fensterung ueberein?
   Wer schreibt hin host-seitig, und gilt das pro Fenster oder pro Pass?
4. **WARUM ist inj2 bei cs0 bereits 61?** — die pass-0→pass-1-Uebergabe
   (workspace_entry/cross_pass_mixer veraendern R, aber inj2 wird aus hin
   geladen — was ist hin fuer das erste Verify-Fenster nach der Prompt-Ingestion?)
5. Vergleich Referenz-Zeile 1821-1841: gr_write_multi/native_gr_post_multi
   vs. Basalts per-token gr_write-Schleife in der materialize-Logik.

## UPDATE 02.12. 21:00 — DURCHBRUCH: Token-Count-Abhaengigkeit + Crash-Ursache

1. **spec=2 (T=2-Fenster): ALLE Pass-1-Layer cs0-cs15 GESUND** (norms 0.71-0.96,
   bad 0) — die Explosion ist token-count-abhaengig: T=1 gesund, T=2 gesund,
   T=6 korrupt. Der Bug schlaegt irgendwo bei n>2 zu — die Referenz prozessiert
   in 2er-Gruppen und triggert ihn NIE!
2. **Der Decode-Crash ist sondeninduziert**: ohne loopdiag.on kein Crash,
   mit Sonden reproduzierbar EXCEPTION_ACCESS_VIOLATION. Der Crash ist KEIN
   Loop-Bug — die Sonden-Infrastruktur selbst (readout oder 192-slot-Puffer)
   verursacht ihn. Loop-Tests IMMER ohne loopdiag.on fuer Output-Pruefung.
3. **Output auch bei gesunden Layern garbage ('!!!!!')** — das zweite
   unabhaengige Problem: Decode-Phase oder Head-Pfad. Die Sonden decken nur
   die PROMPT-INGESTION ab — die Decode-Phase selbst war nie beobachtet!
4. METHODENFALLE: p1layer-Sonden kopieren hcn floats ab R_ = nur TOKEN 0!
   Die multi-token-Korruption (token 2+) ist darin unsichtbar. "Gesunde"
   p1layer-Werte belegen nur Token 0. Fuer echte Abdeckung per-token-Sonden.

NAECHSTE SCHRITTE (neu priorisiert):
1. Decode-Phase untersuchen: was passiert nach der Prompt-Ingestion beim
   ersten generierten Token — head/logits/sampling mit gesundem R?
2. Der n>2-Bug weiterhin real: bei spec=6 explodiert es. Kernel mit
   token-count-abhaengiger Indizierung im Pass-1-Pfad finden (Kandidaten:
   gdn_step_norm_multi, conv, mmvf_multi, hc/gr-Kernel bei n>2).
3. Wenn Decode bei spec=2 funktionieren wuerde, waere der Loop nutzbar —
   der Output-Bug ist der letzte Blocker fuer die eigentliche Aufgabe!

## UPDATE 02.12. 21:20 — UNIFIZIERENDE EINSICHT: Korruption in Token-Zeilen 1+

Zusammenfuehrung aller Befunde:
1. spec=2: p1layer-Sonden (die NUR TOKEN 0 messen!) komplett gesund, ABER
   window-end R (alle Tokens, T*10240 floats) voll nonfinite (bad 20480)!
   => Token 0 gesund, Token-Zeilen 1+ korrupt — auch bei T=2!
2. T=1 gesund weil es keine Token-Zeilen 1+ gibt. Die "Migration" war ein
   Artefakt der Token-0-Sichtbarkeit, kein echtes Wandern.
3. **Kontrolltest: ohne Loop-Adapter Output KORREKT ('42')** — Build/Head/
   Sampling gesund, der Loop-Pfad selbst ist defekt.
4. Crash ist sondeninduziert (ohne loopdiag.on kein Crash).

DER MECHANISMUS (Arbeitshypothese, sehr stark): in Pass-1 multi-token wird
pro Tokenzeile indiziert — ein Kernel/Pfad nutzt fuer Zeilen >= 1 falsche
Offsets. Kandidaten mit token-abhaengiger Indizierung in Pass-1:
- die conv-Historie: token t>=1 liest hist geschrieben von token t-1
  (gdn_conv_l2_multi window indexing, tb-Offset fehlt in Basalt!)
- inj2/bo-Zeilen in gr/hc-Kernels
- die z_/y_-Zeilen in gdn_step_norm_multi
REFERENZ-VERGLEICH dazu: die Referenz ruft conv mit `tb`-Offset und
`self_commit`-Flag auf — Basalt mit tb=0 ohne self_commit! Die Referenz
prozessiert gruppenweise mit korrekten Token-Offsets in ALLEN Puffern
(qkv + tb*C, gate + tb*HV, z_ + tb*ZV). Pruefen ob Basalts n-Token-Aufrufe
dieselbe Zeilenarithmetik intern korrekt abbilden — besonders die
conv-Historie fuer Fenster-INTERNE Token-Uebergaenge.

AGENDA: (1) conv-Kernel window-interne historie im Detail vergleichen,
(2) per-token Sonden fuer token 1+ an cs0/cs1 im naechsten Probezyklus,
(3) quicktest-Prompt: pp=68 tokens geht durch verify-Fenster.


## DURCHBRUCH 2026-06-23 (spaet): Die Explosionskette ist geschlossen

Saubere per-token Sonden (spec=6, hooks ON, mixer ON/OFF egal):

| Token-Zeile | nach cs0 | nach cs1 | nach cs2 | nach cs3 |
|---|---|---|---|---|
| token 1 (slots 108-111) | max 6.42 ok | max 6.49 ok | **max 3.3e12 EXPLODIERT** | nonfinite |
| token 2 (slots 120-123) | max 0.81 ok | max 0.78 ok | **max 1.5e12 EXPLODIERT** | nonfinite |
| token 0 (p1layer) | ok | ok | ok | explodiert bei cs3 |

**Die Explosion entsteht EXAKT im cs2-Writeback in den Token-Zeilen 1+.** Token 0 korrupt erst eine Schicht spaeter bei cs3 — weil QSA-Attention zeilenuebergreifend mischt (garbage-KV der Zeilen 1+ infiziert token 0). Das erklaert das scheinbare "Migrations-Muster": es war nie Migration des Ursprungs, sondern Artefakt der token-0-Sonden.

### Die Inputs sind alle gesund — der Inject-Pfad ist der Vektor

- y pro token bei cs2: GESUND (max < 0.12)
- z bei cs2: GESUND (max 0.79)
- bo bei cs2 (mehrere Token breit, p1bo 2): GESUND (0.0087)
- bo pre-hook: GESUND
- **inj2 bei cs2: NONFINITE (bad 656)** — bei cs0/cs1 max 64/45 endlich aber hoch

gr_write ist pro Token unabhaengig gestartet (eine Zeile pro Launch, korrekte Offsets) und kann daher NICHT token-count-abhaengig falsch sein — die korrupten INPUTS (inj2) sind die Ursache.

### Neue Haupthypothese

Der Inject-Akkumulationspfad (hc-read inject_out -> inj/inj2 ping-pong -> gr_write) produziert in den Zeilen 1+ nonfinite Werte. Kandidaten:
1. fused_gr_read_multi / HcFusedArgs: Zeilenindizierung der inject_out-Schreibweise bei n>2 Tokens
2. inj/inj2 ping-pong: fehlender Reset oder falsche Zeilenoffsets bei T=6
3. RMS-Norm im Inject-Pfad mit ~0-Varianz in Zeilen 1+ -> Division durch ~0
4. Die Injection ist mathematisch divergent wenn die hc-Koeffizienten in Zeilen 1+ falsch gelesen werden

### Separate Anomalie: token 1 am Pass-Eintritt max 6.38 (tokens 2/5 < 1)

Token 1 ist am pass-1-Eintritt (slot 105) bereits 8x gegenueber tokens 2/5 erhoeht. Ursache unbekannt — mprev/anchor/mixer-Zeilen. Moeglicherweise eigenstaendiger Bug oder Kaskadenverstaerker.

### Naechste Schritte (priorisiert)

1. fused_gr.hpp / die gr-Kernel-Innenlogik fuer inject_out bei multi-token auditieren — inj_out + t*HC Zeilenoffsets vs. tatsaechliche Kernel-Schreibweise
2. inj2-Zeilen pro token sondieren (welche Zeilen zuerst nonfinite)
3. Die Referenz: wie schreibt strata den inject bei den 2er-Token-Gruppen — wenn dort pro Gruppe frisch akkumuliert wird, Basalt aber fensterweit, ist das der strukturelle Unterschied
4. spec=3/4/5 testen — exakte token-count-Schwelle der Korruption


## Schwelle gepinnt + differenziertes Bild (2026-06-23, spaet)

- T=2: alle Layer sauber (aber Output garbage — separates Problem)
- T=3: cs0-cs3 sauber, cs4 explodiert (token-0-Sonde). **Zeilen 1+ bleiben bei T=3 durch cs0-cs3 ENDLICH** (token1 max 6.28, token2 max 0.9 — konstant ueber alle cs!)
- T=4/T=6: cs4 explodiert; bei T=6 zusaetzlich Zeilen-1+-Explosion ab cs2-Writeback

Differenzierung: das cs2-Zeilen-1+-Blowup ist ein T=6-spezifischer Verstaerker. Der konstante Anker ueber alle korrupten Konfigurationen ist **cs4 (L20, GDN) bzw. cs3 (QSA)**.

Wichtig: token 1 max 6.28 ist bei T=3 KONSTANT ueber cs0-cs3 — der "erhöhte" Wert ist offenbar der NORMALE pass-1-Eintrittszustand fuer token 1, keine Korruption. Die Magnituden sind nicht vergleichbar korrupt.

Offene Kernfrage: was unterscheidet T=2 (sauber) von T=3 (korrupt)? Die token-sequenzielle State/History-Verkettung in GDN (conv-history + recurrence-state ueber Fenstertokens) ist der einzige Mechanismus, der fenstergroessen-abhaengig ist. Bei T=2 nur ein Verkettungsschritt, bei T=3 zwei.


## Wichtige neue Rahmenbefunde (2026-06-23, Ende)

1. **Die Referenz laeuft in Produktion nur mit T=2** (hard-looped-T2.json, 4/4 bestanden). T>=3 ist auch in der Referenz ungetestet — die T>=3-Korruption koennte teilweise im gemeinsamen Adapter-Design liegen, nicht nur in Basalt.

2. **cd_omega = 0** in beiden Engines — LoopCD-Hidden ist inaktiv und damit NICHT der Output-Bug. Das nie aufgerufene loop_cd_hidden in Basalt ist irrelevant solange omega 0.

3. **PRIORITAETSVERSCHIEBUNG: das T=2-Output-Problem ist der primaere Blocker.** Bei T=2 sind alle Pass-1-Layer gesund, aber der Output ist trotzdem '!!!...'. Die Referenz produziert bei T=2 korrekten Output — Basalts Output-Pfad divergiert also DOWNSTREAM der Layer-Mathe: Pass-2/Coda/Head-Input.

4. Schedule-Detail: run_cross_pass_mixer=true fuer JEDEN Schritt der Extra-Paesse (nicht nur Pass-Eintritt). Mixeroff-Ablation aenderte nichts an der Korruption.

## Konkrete naechste Schritte (priorisiert)

1. **Pass-2/Coda sondieren**: Die Sonden decken nur Pass-1-core-steps ab. Was passiert nach dem letzten Core-Pass? Laeuft die Coda-Pass? Welche Zeilen liest der Head? Slots 5/6/7 (mprev pass1/pass2, R final-coda-entry) existieren, wurden aber nie systematisch ausgewertet — bei einem T=2-Lauf pruefen!
2. **Head-Input-Herkunft im Loop-Modus**: In record_head.cpp pruefen, ob der Head die Zeilen nach dem letzten Pass oder stale Zeilen liest. Die Referenz: der Head liest die materialisierten Zeilen nach der letzten Pass, inkl. der materialize_after-Behandlung des letzten Layers.
3. **Der Decode-Crash** (ACCESS_VIOLATION read 0x500000, host-seitig) blockiert laengere Tests — vermutlich null+offset-Indizierung im Decode-Setup bei T=2.
4. **T>=3-Korruption**: Token-sequenzielle Verkettung oder n>2-Kernelbug. Erst relevant nach dem Output-Fix. spec ist aktuell auf 4 in t2-looped.json — fuer T=2-Tests auf 2 setzen!

## Test-Infrastruktur-Notizen

- loopdiag-spec3.txt und loopdiag-spec4.txt sind gesicherte Sonden der Schwellenlaeufe
- Sonden-Breitenfalle: inj2-Sonden (112-115) lesen hcn=10240 floats, inj2 ist nur [T][hc]=24 floats — ALLE inj2-Werte sind OOB-Artefakte, nicht interpretierbar!
- p1layer/p1bo/p1mix-Sonden messen nur token 0 (hcn floats = eine Zeile)
- mixeroff.on geloescht — alle Ablations inaktiv


## Pass-Transition-Sonden bei T=2 (2026-06-23, Ende) — Pass-1 komplett gesund!

T=2-Lauf, named probes (slots 0-6):
- anchor-p0: 0.693, R-mprev-p0: 0.925, mprevcopy-p0: 0.925 (kopie exakt)
- R-post-workspace: 0.697, R-post-crosspass: 0.721
- **R-mprev-p1: 0.961 — Pass-1 endet mit endlichem, plausiblem R!**
- R-mprev-p2: 0 (korrekt — num_passes=2, es gibt keinen pass 2; passes sind 0 und 1!)

**Konsequenz: die gesamte Loop-Core-Mathe (beide Paesse) ist bei T=2 gesund.** Der garbage-Output entsteht danach — in der Coda-Schicht-Sequenz oder dem Head-Input-Pfad.

Verdaechtige Struktur im Coda-Schedule: die Coda-Schichten laufen mit `pass = 0` und `base_gdn/base_qsa`-Slots — sie teilen die Pass-0-State-Ordinale. Zu pruefen: liest die Coda die Pass-1-Endwerte als Input oder ueberschreibt der pass=0-Kontext die R-Zeilen mit Vererbtem?

Weitere offene Punkte: slot 7 (final-coda-entry) wird in der Auslese gar nicht gelesen (names hat nur 7 Eintraege 0-6). Der Head-Input in record_head.cpp im Loop-Modus ist nie auditiert worden — welche Zeilen (welcher Pass) der Head liest.


## Ablation-Beweislage Output-Problem (2026-06-23, spaet) — STRUKTURKORRUPTION bestaetigt

Output-Tests (alle spec=1/2, gleiche Build):
- Adapter ON, alles aktiv: '!!!...' garbage
- loraoff (ALLE LoRA-Hooks aus): '!!!...' garbage
- loraoff + mixeroff: '!!!...' garbage
- loraoff + mixeroff + wsoff (workspace entry aus): '!!!...' garbage
- Adapter OFF: '42' korrekt

**Konsequenz: selbst mit allen trainierten Loop-Eingriffen deaktiviert korumpiert die reine Pass-1-Wiederholung die Rechnung.** Der Bug steckt in der State-Verwaltung der Loop-Paesse (GDN-Recurrence-States, Conv-History, QSA-KV der Extra-Ordinale) oder in der Output-Selektion — NICHT in den Adapter-Gewichten oder Hooks.

Logisch wichtig: ohne Adapterwaende muesste der Output base-modell-korrekt sein ('42'). Dass er garbage ist, heisst: der Loop-Pfad korrumpiert aktiv — die Pass-1-Recompute produziert Werte, die Downstream (Coda/Head) gelesen werden und falsch sind. Selbst endliche Magnituden in den Sonden beweisen nur Finiteness, nicht Korrektheit.

## Wichtige Referenz-Fakten

- Produktions-Referenz: --spec 6 --loop-passes 2 — T=6-Fenster funktionieren in der Referenz! Die T>=3-Korruption ist definitiv Basalt-spezifisch.
- Checkpoint: core=[16,32), num_passes 4 (Config override 2), coda_lora_layers 8, lora_moe_router true
- Referenz-Commit nutzt build_loop_schedule (per-pass-slot, wie Basalt portiert)
- kMoeGate-Hook verdrahtung in Basalts decode-verify ist KORREKT (GEMV → LoRA → top10 wie Referenz)

## Offene kernfragen (priorisiert)

1. Pass-1-State-Initialisierung am Decode-Fensterstart: die Pass-1-GDN-States/QSA-KV muessen vom Prefill kontinuierlich weiterlaufen. Werden sie das? Der Commit schreibt sie forward — aber sind die ersten Decode-Fenster korrekt?
2. QSA-KV-Doppelschreibung: Pass-1 verarbeitet dieselben Positionen erneut — KV-Append-Semantik der Pass-1-Slots pruefen
3. Der Decode-Crash (ACCESS_VIOLATION read 0x500000 = null+offset, host-seitig, deterministisch) — ungeloest, kein PDB vorhanden
4. head-input-sonden (7/103/104) eingebaut aber erstes Ergebnis widerspruechlich — R-mprev-p1 flippte zwischen Laeufen (0.961 gesund → korrupt) — Probe-Timing-Verdaechtigung

## Infrastruktur

- wsoff.on Ablation eingebaut (record.cpp, workspace entry skip)
- head-input-sonden slots 7/103/104 (record.cpp ende der step-schleife), readout erweitert
- spec aktuell 2, loopdiag.on aktiv, keine Ablations aktiv

---

## 2024-12-02 Sitzung 3 — DER RING-BUG (Hauptbefund)

### Befund

**Der Expert-Plan-Ring in `post()` war physikalisch layer-indexiert, muss aber schedule-schritt-indexiert sein.**

- Basalt: `ring = l - lb_ + 1` (record_moe.cpp) — Pass-1-Layer teilen den Ring mit Pass-0
- Referenz: `ring = sidx * G + grp + 1` (verify.cpp:2903) — pro Schedule-Schritt
- Host (serve_poll) publiziert den Plan pro Schritt mit `want = k+1` — loop-aware korrekt
- Folge: in Pass 1 war das Plan-Wait (flagA/flagB/m_flag) sofort erfüllt (Ring in Pass 0 bereits publiziert),
  die GPU las den Expert-Plan **ohne Synchronisation** — stale/inkonsistente Expert-Zuordnung für alle Pass-1-FFN
- Erklärt: Garbage bei spec 0/1/2/6, acc=100% (kohärente Korruption), Migration der Sonden-Korruption
  (Timing-Race zwischen Host-Publish und GPU-Read), bit-identische Reproduktion (stabiles Timing)

### Fix (implementiert)

1. `record.hpp`: `step_idx` Member im WindowRecorder
2. `record.cpp`: step_idx vor jedem pre/post gesetzt
3. `record_moe.cpp`: `ring = step_idx + 1`

Non-loop unverändert: dort ist step = layer - lb, also ring identisch.

### Weitere geprüfte/entlastete Punkte dieser Sitzung

- `doorbell_publish_res` inkrementiert seq atomar — per Schritt korrekt
- serve_poll ist loop-aware (`steps = loop_plan.size()`, layer aus plan)
- lazy commit / gs_ring / dm-Pfad: alle benötigen dm (device-plan tail), der bei Loop AUS ist — entfallen
- QSA-Slots: `lctx.qsa_slot` korrekt verwendet (record_qsa.cpp:46)
- GDN-Slots: Ordinale korrekt (GDNDBG log: pass-1 slots 36-47, alloc 48, ord0 0)
- prefill: eager writeback — kein pending-Problem, pass-entry ops korrekt entfused
- adapter loop_adapter.cu: per diff identisch mit Referenz (nur Ablation/namespace)
- Checkpoint: num_passes=4 trainiert, max 8, inferenz mit 2 — Referenz läuft so korrekt
- dflash bridges: in keiner Engine im Inferenzpfad implementiert — training-only

### Offene Nebenbefunde (nicht produktionsrelevant, da serve immer Verify-Windows nutzt)

- session_token (uncaptured): keine materialize/pending-Logik an Pass-Grenzen — defekt, aber ungenutzt im serve-Pfad
- session_capture_token: kein loop-schedule — ebenfalls ungenutzt im serve-Pfad

### Nach dem Fix zu prüfen

1. spec=2 quicktest: Output '42'?
2. spec=6 (Referenz-Produktionsconfig)
3. Sonden-Verhalten: sollte keine Migration/Korruption mehr zeigen

---

## ERGEBNIS: DER RING-FIX IST VERIFIZIERT — GELÖST

Validation mit dem step-indexierten Ring-Fix:

| Test | Ergebnis |
|---|---|
| quicktest spec=2 | `output: '42'` ✓ |
| quicktest spec=6 (Referenz-Produktionsconfig) | `output: '42'` ✓ dl=3.3 acc=100% |
| 17+25 (120 max_tokens) | `'42'` ✓ |
| Katzen-Satz | `'Cats are independent, curious animals that often enjoy napping in sunny spots.'` ✓ |
| Hauptstadt Frankreich | `'Paris'` ✓ |
| Zählen 1-10 | `'1, 2, 3, 4, 5, 6, 7, 8, 9, 10'` ✓ |
| Robot-Story, 133 Tokens über ~40 Fenster | kohärente drei Sätze ✓ |

Die gesamte T=3/T=6-Korruption, das Migration-Muster und die Output-Garbage hatten eine
gemeinsame Ursache: Pass-1-MoE las stale Expert-Pläne. Alle früheren Hypothesen
(State-Kontinuität, Commit-Replay, Coda/Head, multi-token-Kernel) waren Nebenbefunde
oder Artefakte dieser einen Korruptionsquelle.

Verbleibende Bereinigung (nicht kritisch): Sonden-Infrastruktur (basalt_loop_probe_pub),
session_token/session_capture_token ohne Loop-Schedule (ungenutzt im serve-Pfad).

---

## FINALER STAND — Produktionsreifmachung

### Regressionstest Non-Loop (geteilter Ring-Pfad)
- Neues Binary ohne Adapter: `output: '42'` bei 159.6 t/s — keine Regression
- Zum Vergleich Loop spec=6: ~59-69 t/s (erwartbar: doppelte Core-Berechnung)

### Produktionsreif-Cleanup (Build danach)
1. `record.cpp` `loop_probe_buf()` gibt hart `nullptr` zurück — alle Sonden inert,
   keine Allokation, keine probe-bedingten Crashes mehr möglich
2. Ablations-fopen-Hooks für mixeroff/wsoff im Verify-Record entfernt —
   trainierte Workspace-/Mixer-Ops laufen in Produktion immer
3. loop_adapter.cu static-Ablations bleiben (einmalig zur Init, kostenlos,
   minimale Diff zum alesha-Upstream erhalten)

### Verbleibende bekannte Einschränkungen
- session_token/session_capture_token (uncaptured Pfade) ohne Loop-Schedule —
  im serve-Betrieb ungenutzt (alles läuft durch Verify-Windows)
- loopdiag-Infrastruktur im prefill (run.cpp) weiterhin vorhanden aber file-gated
