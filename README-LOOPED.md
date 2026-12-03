# BosnianBasalt Looped — Qwen3.8-Flash-Next Loop-Adapter-Integration für Basalt

Ein Community-Build von **[Basalt](https://github.com/jesdga95/basalt)** (MIT, © Jesús Gulfo),
der den **Looped-Core-Adapter von [alesha-pro](https://github.com/alesha-pro/Strata)** (branch
`feat/looped-qwen4exp`) nativ in der Basalt/qwen4exp-Engine ausführt — dieselbe
Recurrence-Architektur wie in aleshas Strata-Fork, jetzt auch für alle Basalt-Nutzer.

## Was der Loop-Adapter tut

Der 268-MB-Adapter (`ckpt_final.safetensors`, trainiert von alesha-pro auf jasontitus'
loopedqwen-Architektur) loopt die Core-Layer 16–31 **zweimal** durch (48 → 64 effektive Layer):
Pass 0 rechnet normal, Pass 1 re-executiert die Core-Layer mit trainierten LoRA-Hooks,
Workspace-Entry und Cross-Pass-Mixer. Ergebnis laut den auf dieser Hardware (RTX 5090)
gemessenen Vergleichen: **tiefere Reasoning-Pfade mit deutlich weniger Thinking-Tokens**.

## Gemessene Ergebnisse (RTX 5090 Laptop, 24 GB, temp 0, identische Prompts)

Kontrollierter Vergleich stock vs. looped, gleiche Engine/Config, einziger Unterschied:
`--loop-adapter` + `--loop-passes 2` — gemessen mit der Referenz-Engine, von diesem
Basalt-Port korrekt reproduziert:

### Die harte Probe (Reasoning)

| Problem | stock tokens | looped tokens | delta |
|---|---|---|---|
| inklusion-exklusion | 464 | 355 | −23 % |
| n-queens | 239 | 248 | +4 % |
| zugtreffen | 3096 | 991 | **−68 %** |
| diophant | 217 | 160 | −26 % |
| **GESAMT** | **4016** | **1754** | **−56 %** |

| | stock | looped |
|---|---|---|
| korrekt | 4/4 | 4/4 |
| wall-clock gesamt | 41,0 s | **29,5 s (−28 %)** |

Lehrfall *zugtreffen*: stock verbrannte 3096 Tokens in einer Denkschleife, looped fand in
991 Tokens denselben korrekten Pfad — der Mechanismus, den alesha beschreibt
(*settle on better reasoning paths instead of burning tokens*).

### Der Preis

| Metrik | stock | looped |
|---|---|---|
| decode pro Token | ~96,5 t/s | ~65,5 t/s (−32 %) |
| DE/CODE/REASONING-leicht Qualität | unverändert | unverändert |

**Faustregel:** harte Reasoning-Probleme → netto schneller (weniger Thinking-Tokenflut);
leichte Probleme → nur teurer pro Token.

## Nutzung

Voraussetzungen: Basalt-Build aus diesem Branch + die Adapter-Gewichte. Die Gewichte
(`ckpt_final.safetensors`, 268 MB, MIT-lizenziert) sind **[alesha-pro](https://github.com/alesha-pro)s
trainierte Arbeit** und liegen diesem Repo als Release-Asset bei — oder direkt aus seiner
Originalquelle, die allein seine Download-Statistiken füttert und die komplette Model Card mit
Trainingsdetails und 64k-Evals enthält:

| Quelle | Link |
|---|---|
| **Original (bitte bevorzugen, Credits an alesha-pro)** | `hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json --local-dir ./looped-adapter` — [Model Card](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) |
| Mirror in diesem Repo | [Releases](https://github.com/Krypto-Whitehat/BosnianBasalt-Looped-Qwen3.8-Flash-Next/releases) |

Config-Eintrag (Beispiel `looptest/t2-looped.json`):

```json
{
  "spec": 6,
  "loop-passes": 2,
  "loop-adapter": "C:/pfad/zu/ckpt_final.safetensors"
}
```

Verifiziert auf RTX 5090: `17+25 → 42`, kohärente Mehrsatz-Generierung über hunderte
Verify-Fenster, spec 2 und spec 6, acc=100 %.

## Was dieser Port leistet (Engineering)

Die qwen4exp-Engine von Basalt hatte keinen Loop-Pfad — Looping ist dynamische Rekurrenz
und braucht Engine-Support. Dieser Branch integriert:

- **Loop-Schedule** in Prefill und Verify-Decode: Pass-0-Prelude/Core, Pass-1-Core mit
  eigenen State-Slots, dann Coda
- **`loop_adapter.cu`** portiert: LoRA-Hooks für alle Targets (QSA q/k/v/out, GDN
  alpha/beta/qkv/z/out, MoE-Router/Gate, Shared-Expert), Workspace-Entry, Cross-Pass-Mixer
- **Per-Pass-State-Management**: GDN/QSA-Slots je Pass, Commit-Replay mit Slot-Ordinalen
- **Der kritische Fix**: Expert-Plan-Ringe im Verify-Pfad sind schedule-schritt-indexiert
  (`ring = step_idx + 1`) statt physikalisch layer-indexiert — ohne das lesen Pass-1-MoE
  stale Expert-Pläne und der Output kollabiert. Gleiches Schema wie die Referenz.

Validierung und Debug-Protokoll: `looptest/LOOPDEBUG-STAND.md`.

## Bekannte Einschränkungen

- Verifiziert für **Single-Sequence-Betrieb** (`parallel: 1`). Der Batch-Pfad
  (`parallel > 1`, mehrere Sequenzen in einem Verify-Fenster) ist mit Loop **noch nicht
  validiert** — dort gilt im Referenzschema `ring = sidx * G + grp + 1`.
- Die uncaptured session-Pfade (`session_token`, `session_capture_token`) haben kein
  Loop-Schedule — im serve-Betrieb ungenutzt, da alles durch Verify-Windows läuft.

## Offizielle 64k-Benchmarks des Adapters (alesha-pro, vLLM FP8 auf H200, 731 Items, gepaart)

| Benchmark | Stock T=1 | Looped T=2 | Delta |
|---|---|---|---|
| **LiveCodeBench v6** | 77,71 % | **85,71 %** | **+8,00 pp**, −33,5 % Tokens |

Alle 731 Rohdaten-Traces: [`eval_flash_full`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/main/eval_flash_full) —
zitiert aus der [Original Model Card](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next).

## Credits

- [![X](https://img.shields.io/badge/@Krypto__Whitehat-000000?logo=x&logoColor=white&style=flat)](https://x.com/Krypto_Whitehat) — the Basalt engine port: loop scheduling in
  prefill and verify decode, per-pass state slots, the LoRA-hook CUDA integration and the
  expert-plan ring fix. This integration is his work.

- **[alesha-pro](https://github.com/alesha-pro)** — der Loop-Adapter (Training, Architektur,
  Referenz-Implementierung in Strata). Ohne diese Arbeit gäbe es nichts zu portieren.
- **[jasontitus](https://github.com/jasontitus)** — die loopedqwen-Architektur.
- **[Jesús Gulfo](https://github.com/jesdga95/basalt)** — Basalt selbst (MIT).

MIT-lizenziert, wie Basalt selbst. Die Adapter-Gewichte liegen als Release-Mirror bei - Originalquelle bitte bevorzugen (siehe oben).
