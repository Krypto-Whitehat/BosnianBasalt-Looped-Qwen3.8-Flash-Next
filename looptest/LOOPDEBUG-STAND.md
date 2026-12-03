# LOOPDEBUG-STAND — korrigierte Befundlage (03.12.2026, nach Port-Chaos-Korrektur)

## METHODENWARNUNG — vor allem Weiterlesen

**Die Mehrzahl der bis 03.12. gesammelten „Config-/Non-Loop-Befunde" ist UNGUELTIG.**
Ursache: wiederholte Port-Konflikte auf 8096 — testende Skripte schlugen oft gegen einen
zurueckgebliebenen Server der FALSCHEN Konfiguration/das falsche Binary. Konkret verfaelscht:
alle „noloop korrupt"-Ergebnisse, die kv:int8-/max-context-/kv-resident-Entlastungen (sie
verglichen korrupt-gegen-korrupt auf moeglicherweise falsch bedienten Servern) und vermutlich
auch Teile der Bisect-Matrix (vision/caches/geo).

**Protokoll ab jetzt verbindlich:** vor JEDEM Test den laufenden Server verifizieren:
```
PID aus netstat :8096 -> Get-CimInstance Win32_Process -> CommandLine
muss enthalten: --engine-bin <erwartetes binary> --config <erwartete config>
```
und vorher ALLE Prozesse mit 'looptest' in der Kommandozeile killen, nicht nur taskkill /IM.

## VERIFIZIERTE Fakten (verifizierter Server, Kommandozeile geprueft, 03.12.)

| Test | Ergebnis |
|---|---|
| bin/basalt.exe + t2-noloop-kvr2048.json (spec 6, kein Adapter), 10k-Prompt (10067 tok) | **'42' SAUBER** |
| bin/basalt.exe + t2-loopon-kvr2048.json (spec 6 + Adapter + passes 2), identischer 10k-Prompt | **'!!!!' KORRUPT** |
| Serverlog beim korrupten Lauf: „the looped-core schedule is active" — Adapter geladen | bestaetigt |

Damit: **Die Korruption IST loop-spezifisch.** Die Non-Loop-Invarianz-Analyse (alle Hooks
loop-geguardet, Ring-Fix invariant, extra_slots geben 0 bei ungeladenem Adapter) war korrekt.
Die These „Integration bricht geteilten Code" ist WIDERLEGT.

Entlastet (verifiziert): geteilter Verify-/Prefill-Pfad im Non-Loop inkl. spec6-Multi-Token-
Fenstern, kv-resident 2048, max-context 32k, rope yarn, expert-profile — zumindest ohne Loop.

## UNVERIFIZIERT, aber wahrscheinlich valide (Ein-Server-Sonden-Sessions)

- Prefill-Explosion innerhalb der Layer-16-pass-1-Ausfuehrung (Mixer-Input sauber, Output
  norm ~1e17+). Gemessen mit der Probe-Binary in Einzelserver-Sessions — wahrscheinlich
  echt, aber mit dem Verifikationsprotokoll zu wiederholen.
- Kurz-Prompts (<=6k) sollen sauber sein — NICHT verifiziert, Laengenabhaengigkeit ist
  weiterhin Arbeitshypothese, muss mit dem Protokoll neu gemessen werden (1k/4k/6k/8k/10k
  loop-on, verifizierter Server).

## Konkrete naechste Schritte (in dieser Reihenfolge)

1. Laengenabhaengigkeit loop-on neu vermessen (verifizierter Server!): 1k, 4k, 6k, 8k, 10k.
2. Prefill-Sonden-Messung layer16/pass1 mit Protokoll wiederholen.
3. Wenn Explosion bestaetigt: die drei loop-spezifischen Verdaechtigen in prefill/gdn.cpp:
   a) pass-1-State-Slot-Zeiger (ss.gdn_state + slot-ordinal)
   b) die GDN-LoRA-Hooks pass 1
   c) State-Initialisierung der Pass-1-Slots (zero-fill-Zeitpunkt vs. erster Nutzung)
4. Decode-seitig: loop_commit-Pfad in commit.cpp — die Schedule-Walk-Indizierung
   (qkv_L_ + gi*MT*C mit gi=pass-slot) gegen record_gdn.cpp-Schreibseite pruefen —
   Konsistenz Scratch-Indizierung record<->commit ist noch nicht verifiziert.
5. Loop-Mixer-Input-Kette: loop_anchor_/loop_mprev_ werden NUR im decode/verify-Pfad
   geschrieben (record.cpp) — wer setzt sie in der PREFILL? Wenn niemand: Mixer liest
   Muell/Null in pass 1 -> Explosion bei layer 16 plausibel!!! <- HEISSESTE SPUR

## Offene methodische Restrisiken

- Die frueheren Produktionsbeobachtungen des Nutzers (zcode >8k korrupt) sind real
  und konsistent mit loop-on-Korruption.
- rope-scaling/spec/expert-profile-Wechselwirkungen mit Loop: ungetestet.
- basalt-preloop.exe (Nov-30) Vergleiche: ohne Verifikationsprotokoll erfolgt, neu machen
  falls relevant.

## Nachtrag — verifizierte Laengenabhaengigkeit (gleicher Server, gleiche Session)

| Config | Laenge | Ergebnis |
|---|---|---|
| loop-on spec6 | 1k (1067 tok) | '42' SAUBER |
| loop-on spec6 | 10k (10067 tok) | '!!!!' KORRUPT |

Der Bug ist loop-spezifisch UND laengenabhaengig. Prefill-R_mprev-Verdacht praezisiert:
m.R_anchor/m.R_mprev existieren in prefill/run.cpp und werden per save_anchor/save_mprev
bedient — die Plumbing existiert. Der laengenabhaengige Mechanismus liegt vermutlich in der
MEHR-CHUNK-Interaktion dieser Puffer (Wiederverwendung ueber Chunk-Grenzen) oder in einem
T-abhaengigen Kernel-Pfad. Schwelle 6k-10k neu vermessen.

## VERIFIZIERTE Schaerfung (03.12., verifizierte Server, Generationstest)

Schwelle exakt vermessen (t2-loopon-kvr2048, verifiziert):
- 5848/6016 tok: SAUBER | 6410/6803/7195 tok: KORRUPT
- Grenze = Beginn des 4. Chunks (Position 6144 = 3x2048)
- kv-resident 2048->4096: Schwelle BLEIBT — KV-Paging-Hypothese TOT
- Decode ENTLASTET: 5867er-Prompt + 422 Generationstokens bis Position 6289 SAUBER
  => Decode ueber der 6144-Grenze korrupt NICHT — die Korruption entsteht in der
  PREFILL-Verarbeitung ab dem 4. Chunk (Positionen >~6144)
- noloop spec6 bei 10k SAUBER (verifiziert) — nur der loop-Pfad in prefill betroffen
- Entlastet ausserdem: workspace_entry + cross_pass_mixer Wrapper BITIDENTISCH zur
  Referenz, qsa_state-Infrastruktur der Pass-1-Slots vollstaendig (kein KV-Aliasing,
  eigene Pools/Pager/Indexer je Slot), cd_omega=0 (cd_hidden inert), normed-Tracking
  (Fusion bei Loop deaktiviert — aequivalent zur Referenz)
- R_m0/cd_hidden fehlt im Port, aber INERT da cd_omega=0
- Korruption ist reproduzierbar erst ab prefill-Positionen >6144, unabhaengig von
  kv-resident, unabhaengig von Cache (frischer erster Request korrupt)

## Verdaechtige nach Schaerfung (Prefill, pass-1, Positionen >6144)
1. native_qsa_indexer_append_batch bei grossen Positionen fuer Pass-1-Slots
2. QSA sparse-attention block_scores/topk in prefill ab ~96+ Bloecken (6144/64=96!)
   — Pass-1-Slots betroffen, Dekodierung jedoch sauber (unterschiedl. Kernelpfade)
3. Pass-1-GDN-State numerische Explosion (geometrisches Wachstum, Grenze fuzzy)

## VERIFIZIERTE Sondenmessung (diag2-server, erster Request, 6410 tok)

chunk 0 (p0=0, T=2048):
- layer15 pass0 anchor: norm 0.028 bad 0 — SAUBER
- layer31 pass0 mprev: norm 0.069 bad 0 — pass 0 KOMPLETT SAUBER
- pass-entry layer16 pass1 step0 mixer-output: norm 0.028 bad 0 — MIXER SAUBER
- R-after-layer16-pass1: norm 8.2e17, millionen bad — EXPLOSION IN LAYER16-PASS1
- layer31 pass1 mprev: norm 0, alles non-finite — totale Korruption

WIDERSPRUCH zu kurzen sauberen Prompts ungeloest. Moegliche Aufloesung (Hypothese):
RMSNorm ist skaleninvariant — eine uniforme Magnituden-Explosion wird von der naechsten
Norm absorbiert, erst eine RICHTUNGS-Korruption des Residuals schaedigt den Output.
Die Magnituden-Explosion koennte bei ALLEN Laengen vorliegen, output-wirksam aber erst
wenn die Richtung kippt (laengenabhaengig). Alternativ: die Explosion ist T-abhaengig
(kurze Chunks explodieren nicht) — kurze Prompts messen interne Normen ausstehend.
ACHTUNG Probe-Inkonsistenz: bad-count > T*Dm — Sondenzahlen nur qualitativ verwenden.

Schedule-Analyse abgeschlossen ENTLASTET: gdn_slot/qsa_slot Pass-1-Ordinale korrekt
(extra slots folgen base range, GDN 36-47 QSA 12-15 bei 48 Layern I=4), save-Flags
korrekt, anchor/mprev-Sequenz korrekt, extra-slot-Allokation konsistent.

## Naechste Schritte
1. Kurzprompt-interne Normen messen (server mit NUR einer Anfrage, dann kill —
   sync-probes wedgen den server nach dem ersten korrupten request)
2. Wenn Explosion bei allen Laengen: Richtungs-vs-Magnituden-Analyse, Fokus auf
   nicht-uniforme Komponenten der Pass-1-Layer16-Ausfuehrung (GDN recurrence state,
   LoRA hooks, conv)
3. Wenn T-abhaengig: kCublasMinTok/kChunkTok-Grenzen in den LoRA/mixer-Kerneln
4. Systematischer Vergleich prefill/gdn.cpp gegen Referenz-Zeilen (erste Haelfte
   geprueft, zweite Haelfte + QSA-Attention-Abschnitt offen)

## DURCHBRUCH 03.12.2026 spaet — BUG GEFUNDEN UND GEFIXT (in Validation)

### Die Fehlannahme, die alles blockierte
Die "2048er-Chunks"-Annahme war FALSCH. Die echte Geometrie: `chunk_len = min(m.T, n - at)`
(run.hpp:37) — Prompts bis ~8k sind EIN einzelner Chunk variabler Groesse. Damit loest
sich das "Paradox" (chunk0 bei T=2048 mal sauber mal korrupt) komplett auf: es war nie
dasselbe T — die Ausfuehrungspfade unterscheiden sich per chunk-Groesse.

### Der Mechanismus (bewiesen durch codeanalyse, fix in validation)
`kStreamAllMinDefault = 6144` (prefill.hpp:91). Ab chunk T >= 6144 aktiviert `stream_all`
(run.hpp:132): Experten werden in einem Ring durch den copy-stream gestreamt statt
pro Verwendung gestaged. Die Schwelle 6016-sauber/6410-korrupt brackett EXAKT 6144.

Der streaming-Pfad war NICHT loop-aware:
- `stream.cpp` baute seq/seq_start LAYER-indiziert, jeder Layer genau einmal
- `expert_stream.cpp::walk()` und `expert_fused.cpp` konsumierten `seq_start[l]`
- im looped schedule laeuft layer 16 in pass 0 UND pass 1 — pass 1 las dieselben
  sequenz-positionen, deren ring-slots laengst fuer layer 17-31 recycled waren
- die referenz (looped-strata prefill.cpp:4724) baut seq_start mit
  `loop_plan.size() + 1` und dupliziert eintraege PRO LOOP-STEP — genau das fehlte

Erklaert alle befunde: explosion exakt in layer16-pass1 (erster layer der pass-1
recycled slots liest), mixer-input sauber (R ist korrekt, die EXPERTENGEWICHTE sind
muell), decode immun (streaming ist prefill-only), schwelle exakt bei 6144.

### Der Fix (4 dateien)
1. `stream.cpp`: bei geladenem adapter seq pro loop-step aufgebaut (duplikation der
   kern-layer-eintraege pro pass), seq_start step-indiziert — wie die referenz
2. `expert_stream.cpp walk()` + `expert_fused.cpp`: konsumieren step-indiziert ueber
   `loop_step_context().sidx` (fallback layer-index im non-loop, byte-identisch)
3. `loop_adapter.hpp`: LoopStepContext.sidx feld; `run.cpp` setzt es pro step
4. route-skip-hint unter loop deaktiviert (per-layer rows sind unter passes unsound:
   issuer kann die zeile des falschen passes lesen und benoetigte kopien skippen)

### Validation (laeuft)
schwellen-bracketing 1k/2100/6000/6400/7800 mit loop on, output-basiert (42 vs !!!!).

## VALIDATION BESTANDEN — 03.12.2026 (fix verifiziert, server-prozess jeweils verifiziert)

Loop ON (t3-looped-32k, adapter geladen, prozess-count verifiziert):
- ptok 1017 / 2067 / 5667 SAUBER (unter schwelle, regression)
- ptok 6217 / 6437 / 6667 / 7067 / 7367 SAUBER — 6437 war der originale korruptionspunkt!
- ptok 9567 x2 SAUBER (deterministisch), ptok 15067 SAUBER
- performance: prefill 2097-2149 t/s bei 10-15k (pre-fix 1856-2100) — kein messbarer
  geschwindigkeitsverlust, da 97%+ der experten cache-resident sind und die duplication
  nur die gestreamten rest-experten betrifft

Loop OFF (t2-noloop-32k, adapter NICHT geladen verifiziert):
- ptok 1017 / 9567 SAUBER — non-loop streaming unveraendert (fallback layer-indiziert
  byte-identisch, da loop_step_context().on false)

## STATUS: PRODUKTIONSFAEHIG
Der loop-adapter ist jetzt mit prompts beliebiger laenge (bis kontext-limit) sicher.
Die verbleibende bekannte einschraenkung: pass-1 streamt kern-experten erneut
(referenz-design, korrektheit vor geschwindigkeit) — optimierungspotenzial
(kern-experten passes-uebergreifend resident halten) als zukuenftige arbeit notiert.
