# Pipeline — from microphone to caption

How one second of audio becomes a caption on screen. Every number here is the shipped default
from `config/config.default.json`.

> **Dashed nodes are off unless you turn them on.** Each names the setting that enables it, so a
> box can be checked against your own config without leaving the diagram. A new install has no
> model and translation off. Once a Whisper model is chosen the solid path is the whole system:
> microphone → Whisper → SQLite → browser, and with translation on, the NMT model on the same
> machine. No second machine, no LLM, no speech output, no file move.

- [Several processes, not one](#several-processes-not-one)
- [Live audio to a saved row](#live-audio-to-a-saved-row)
- [A streaming speech model instead of Whisper](#a-streaming-speech-model-instead-of-whisper)
- [When the microphone is missing or unplugged](#when-the-microphone-is-missing-or-unplugged)
- [Three ways a row gets written](#three-ways-a-row-gets-written)
- [Why a row was hidden](#why-a-row-was-hidden)
- [Calibration — the other thing that stops transcription](#calibration--the-other-thing-that-stops-transcription)
- [Where the models actually run](#where-the-models-actually-run)
- [Delivery](#delivery)
- [Who can reach what](#who-can-reach-what)
- [Translation](#translation)
- [Two machines](#two-machines)
- [What flows back](#what-flows-back)
- [What produced a caption](#what-produced-a-caption)
- [Three timestamps](#three-timestamps)
- [What is being measured](#what-is-being-measured)
- [Batch file transcription is a different pipeline](#batch-file-transcription-is-a-different-pipeline)
- [On stop](#on-stop)
- [Where each stage lives](#where-each-stage-lives)

---

## Several processes, not one

The most misleading thing about reading the source top to bottom: capture and transcription do
not run in the web server. They run in a separate spawned process, and the two communicate only
through a `multiprocessing.Manager` dict and the session database. A streaming speech model and a
local LLM each get a process of their own on top of that, so a crash in one costs a restart and
not the captions.

```mermaid
flowchart TD
    WD["<b>Watchdog</b> — supervisor process<br/>crash recovery · auto-update · headless<br/><i>optional: start_server.sh runs P1 directly</i>"]
    WEB["<b>P1</b> — Flask + Socket.IO<br/>web pages · translation · TTS<br/><i>never touches audio</i>"]
    WK["<b>P2</b> — Transcription worker<br/>capture · VAD · PANNs · Whisper<br/><i>spawned, not forked</i>"]
    MG[/"<b>P3</b> — Manager dict<br/>26 declared keys, a few more added at runtime"/]
    DB[("Session database<br/>SQLite, WAL")]
    SE["<b>Streaming speech model</b><br/><i>model.engine — default whisper</i>"]
    LP["<b>Local LLM</b><br/><i>translation_method: llm, provider: local</i>"]

    WD -->|spawns / restarts| WEB
    WEB -.->|control_queue: start / stop<br/>config_queue: hot reload| WK
    WK -->|writes every row| DB
    DB -->|read back, cached 1 s| WEB
    WK --> MG
    MG --> WEB
    WK <-->|audio in, words out| SE
    WEB <-->|caption in, translation out| LP

    classDef optin stroke-dasharray:5 4;
    class WD,SE,LP optin;
```

**The watchdog is a deployment choice, not a requirement.** `start_server.sh` launches the
server directly; the watchdog exists for unattended installs that need crash recovery and
auto-update. Everything below happens either way.

**Why spawn, not fork.** A forked child inherits the parent's CUDA context and dies on
`Cannot re-initialize CUDA in forked subprocess`, so the start method is forced to `spawn` and
shared objects are passed as pickled arguments instead of inherited.

---

## Live audio to a saved row

All inside the worker process, with Whisper doing the recognising. Dotted arrows are influences rather than data hand-offs.

```mermaid
flowchart TD
    MIC(["🎙 Microphone"])
    FF["<b>ffmpeg capture</b><br/>16 kHz mono · 1.0 s chunk = 32000 B<br/>10 s stall → restart"]
    PAN["<b>PANNs tagger</b> — own thread<br/>every 0.4 s · smoothing window 4<br/>Speaking / Music / Quiet"]
    BUF["<b>Rolling buffer</b><br/>never drained on a timer<br/>clip 45 s → drop oldest 30 s"]
    VAD{"<b>Speech present?</b><br/>energy 100, then Silero 0.5<br/>exception → fails open"}
    HOLD["Hold the audio<br/>force finalise at 2 s silence"]
    WSP["<b>Whisper</b> — faster-whisper CT2<br/>beam 3 · temp 0.0 forced<br/>no prompt from earlier captions"]
    P2["<b>Whisper pass 2</b><br/><i>whisper_translate modes only</i><br/>decodes straight to the target language"]
    FIN{"<b>Last segment stopped changing?</b><br/>7 repeats at a hardcoded 0.85<br/><i>earlier segments commit at once</i>"}
    LIVE["<b>Live line → screen</b><br/>LocalAgreement-2<br/><i>never saved as a row</i>"]
    SPL["<b>Split into sentences</b><br/>fragment held back<br/>release at 30 words or 10 s"]
    FLT{"<b>Six filters</b><br/>CJK → hallucination → music<br/>→ profanity → short → duplicate"}
    REJ["<b>Rejected row</b><br/>denied = 1, kept with a reason"]
    DB[("<b>Session database</b><br/>final rows + partials every 1000 ms")]

    MIC --> FF
    FF --> BUF
    FF --> PAN
    FF --> AUD["<b>Raw audio passthrough</b><br/>own queue, max 10, drops when full<br/><i>never enters transcription</i>"]
    AUD --> SIO(["Socket.IO — room audio_stream"])
    PAN -.->|music_prob &gt; 0.5<br/>overrides the gate| VAD
    BUF --> VAD
    VAD -->|no| HOLD
    HOLD -.-> BUF
    VAD -->|yes| WSP
    WSP --> FIN
    WSP --> P2
    FIN --> LIVE
    FIN --> SPL
    SPL --> FLT
    FLT -->|pass| DB
    FLT -->|fail| REJ
    REJ --> DB
    P2 --> DB
```

**Music overrides the gate — once the model is present.** The CNN14 checkpoint is a separate
~327 MB download, not shipped with the source. Until it is downloaded `music_prob` stays `None`,
nothing overrides VAD, and singing that fails energy + Silero is dropped rather than
transcribed. With it, a confident reading forces the gate to accept, and
`transcribe_detected_music` then decides only whether the row is *shown*.

When the two disagree: the gate override tests the **raw** probability, while the `Music` label —
and therefore the `music:` deny — uses the **smoothed** average over the window.

**Both detectors can be switched off**, and PANNs degrades quietly. With `vad.enabled` false the
energy gate alone decides. If the PANNs checkpoint is missing the detector falls back to an
energy heuristic that reports only `Speaking` or `Quiet` — it **never claims `Music`** without
the real model, which is the answer to "why is nothing being tagged as music".

**Loudness normalisation** (off by default) boosts quiet audio toward `-20 dBFS`, capped so it
can never clip, and only on the copy handed to Whisper — the buffer, the energy gate and
calibration all still see raw levels. **Overlap de-duplication** runs before the sentence split,
trimming any prefix the new text shares with the last saved row or the held fragment.

---

## A streaming speech model instead of Whisper

`model.engine` (default `whisper`) can name GigaAM v4 or Nemotron 3.5 instead. Whisper decodes the
same rolling audio again and again and commits a line once it stops changing. These hear the audio
once and give each word once, about a second after it was said, so several stages above change:

| Stage | Whisper | Streaming model |
|-------|---------|-----------------|
| Audio chunk | 1.0 s | 0.25 s; the speech and music gates still judge a full second |
| Where it runs | inside the worker | its own process, `stt/speech_sidecar.py` |
| A line is finished | 7 repeats, or `phrase_timeout` of silence | the sentence ends, or a long one reaches a comma or a pause (from 18 words or 10 s), at most 28 words; or no new word comes for 5 s, which music would otherwise hide |
| Shortest pause that closes a line | `phrase_timeout` (2 s) | the same, but never under 2 s |
| Overlap de-duplication, live-line stabiliser | yes | no — nothing is heard twice, so a repeat is what the speaker said |

The filters, the database, delivery and translation are the same for both.

**No other model stands in.** One that cannot start ends the session with the reason. One that keeps
stopping is tried again every 30 seconds, with the reason on Live Settings. The model of a running
session never changes with the setting; a new choice applies at the next Start.

---

## When the microphone is missing or unplugged

**At Start** the chosen microphone is waited for until it is there or Stop is pressed, with the
reason on the page. The system default, then the first hardware device, are only used when nobody
chose an input.

**During a session** the capture thread ends when its device disappears. `stt/mic_watch.py` notices, warns on the page
and looks for the **same** microphone by name once a second for 60 seconds. Silence is fed for the
time in between, so the open sentence closes and later times stay right. When it is back the same
session carries on; when it is not, the session ends with the reason. Another input is never opened
in its place.

---

## Three ways a row gets written

The chart above shows one finalisation node for clarity. There are actually three writers, each
running the full filter chain independently:

| Path | Fires when | Notes |
|------|-----------|-------|
| Segment batch | Whisper finalises one or more segments | The normal case; carries `words_json` |
| Phrase timeout | `phrase_timeout` (2 s) of silence | Recomputes its own confidence, speech type and word data |
| Stop flush | Session ends | Drains the held fragment; `words_json` is `NULL` |

---

## Why a row was hidden

A rejected row is written with a reason so the corrections page can restore it. `denied_reason`
is the complete vocabulary.

**Evaluation order and reason precedence are not the same.** CJK, hallucination and music are all
evaluated, then a fixed precedence decides which reason is recorded: **hallucination beats CJK
beats music**. A line that is both CJK-only and a known artefact stem is filed as
`hallucination`. `short` and `dup` are only reachable for a row that survived all three.

| Order | `denied_reason` | Fires when |
|-------|-----------------|------------|
| 1 | `cjk` | Any CJK characters, in **any** session — the language is never consulted. Transcribing Chinese, Japanese or Korean means turning `cjk_filter_enabled` off, or every row is stripped empty and denied |
| 1b | `cjk_shadow` | Partial strip: the cleaned text is saved *and* the original kept beside it |
| 2 | `hallucination` | Substring match against known artefact stems (subtitle credits, "thank you for watching") |
| 3 | `music:0.5` | Tagged Music while `transcribe_detected_music` is off. The threshold is baked into the reason so the corrections page can compare against the row's own value |
| 4 | *(none)* | Profanity filter — rewrites the text in place and keeps the verbatim original. Not a rejection |
| 5 | `short` | Fewer words than `min_words`. Off by default |
| 6 | `dup` | Fuzzy match ≥ 0.85 against anything already saved this session |

---

## Calibration — the other thing that stops transcription

Besides `stop`, calibration is the only thing that silently halts the transcription path. It
measures the room in two steps — noise floor, then speech — and while it runs **every chunk is
diverted before it reaches the rolling buffer**. Whisper sees nothing for the duration.

```mermaid
flowchart LR
    ST["Operator starts calibration<br/><i>auto-starts transcription if idle</i>"]
    S1["Step 1 — noise floor<br/>15 s default, 3–120 s"]
    S2["Step 2 — speech<br/>same duration"]
    AN["Analyse<br/>→ suggested energy + VAD thresholds"]
    BYP["Audio diverted<br/><i>skip_transcription = true</i>"]
    PASS(["Raw audio passthrough<br/>keeps running"])

    ST --> S1
    S1 -->|operator starts step 2| S2
    S2 --> AN
    S1 -.-> BYP
    S2 -.-> BYP
    BYP -.-> PASS
```

Raw audio passthrough is unaffected, so an operator monitoring the feed still hears the room.

---

## Where the models actually run

`use_gpu` is a **request, not a guarantee**. Each model walks the same ladder and silently takes
the first rung available, so the same config runs on three different devices depending on the
machine — and on a CPU-only box the whole contention story below simply does not apply.

```mermaid
flowchart TD
    REQ{"use_gpu<br/><i>default true — a request</i>"}
    CU{"CUDA available?"}
    MP{"MPS available?<br/><i>Apple Silicon</i>"}
    GPU[/"<b>CUDA</b> — discrete VRAM<br/>where contention actually bites"/]
    MPS[/"<b>MPS</b> — unified memory<br/>shared with the system"/]
    CPUD[/"<b>CPU</b><br/>Whisper falls back to int8"/]

    REQ -->|true| CU
    REQ -->|false| CPUD
    CU -->|yes| GPU
    CU -->|no| MP
    MP -->|yes| MPS
    MP -->|no| CPUD
```

**The default Whisper backend has no MPS rung.** faster-whisper (CTranslate2) picks CUDA or CPU
only, so on Apple Silicon it runs int8 on CPU and never touches the GPU. The three-rung ladder
above applies to the NMT model and to the HuggingFace / openai-whisper backends.

PANNs is pinned to CPU by its own `device` setting regardless, and TTS defaults to cloud
Edge-TTS, so neither ever competes for the accelerator.

Precision follows the same pattern — asked for, not assumed. Whisper picks its own compute type
(`float16` on modern CUDA, `int8` on CPU), while the translation model ships at full precision:
`use_fp16` is `false` and `use_ctranslate2` is `false`, so both the half-precision and the CT2
backend are opt-in.

### What contends, when there is a CUDA card

```mermaid
flowchart TD
    WSPM["<b>Speech model</b><br/>loaded at session start, before capture"]
    NMT["<b>NMT</b> — NLLB / MADLAD<br/>warmed at start when it is the chosen translator"]
    LLM["<b>LLM</b> — GGUF, own process<br/><i>only under translation_method: llm</i>"]
    VRAM[/"<b>VRAM</b>"/]

    WSPM --> VRAM
    NMT --> VRAM
    LLM --> VRAM

    classDef optin stroke-dasharray:5 4;
    class LLM optin;
```

**Only one translator is ever loaded.** NMT and the LLM never share the card, because with
`translation_method: llm` no NMT model is loaded at all. Measured on a 10 GB CUDA card, Whisper took
4202 MiB and NMT 3558 MiB, which left too little for a 12B LLM. The streaming models are smaller:
about 2 GB for GigaAM v4 and 4.5 GB for Nemotron 3.5. Under MPS the models share system memory and
the arithmetic is different, and on CPU nothing contends at all.

**A local LLM is refused before it loads** when the card has too little free memory, and the reason
is on the status page. If its process stops, it is started again with the same model: at once if it
had run for a minute, otherwise 30 seconds later.

Unloading is triggered by a session stop, an explicit unload command, disabling translation,
switching method or model, or the last paired machine unpairing.

---

## Delivery

Text is only one of three things leaving the worker. Raw audio is forwarded on its own bounded
queue, and levels and status travel through the shared-state proxy without touching the database.

```mermaid
flowchart TD
    subgraph WORKER["P2 · worker outputs"]
        R1["Transcript rows<br/><i>via the database</i>"]
        R2["Raw audio<br/><i>queue max 10, drops when full</i>"]
        R3["Levels &amp; status<br/><i>shared-state proxy</i>"]
    end

    subgraph WEBP["P1 · emit loops, every 0.5 s"]
        L1["Transcript loop"]
        L2["Translation loop<br/>max 3 fresh / cycle<br/>newest 2 + oldest 1"]
        TC[/"Translation cache<br/>keyed by segment id"/]
        L4["TTS loop<br/>buffers to a sentence end,<br/>or flushes after 4.0 s<br/><i>tts.enabled — default off</i>"]
        SYN["Edge-TTS or Piper<br/>→ mp3 / wav, base64"]
        L3["Audio loop<br/>PCM passthrough"]
        SP["Service phase<br/>runs inside the transcript loop,<br/>self-throttled to 20 s"]
        DLY{"Output delay?<br/><i>output_delay.enabled — default off</i><br/>when on: 2–30 s, default 7 s"}
        SIO["Socket.IO broadcast"]
    end

    subgraph CLIENT["Browser / OBS"]
        C1["Caption screen<br/>transcribe · translate · both"]
        C2["OBS browser source<br/>the same page, as a URL"]
        C3["🔊 Audio monitor<br/><i>room audio_stream, opt-in</i>"]
        C4["🗣 Spoken translation<br/><i>room tts_audio, opt-in</i><br/>queue &gt; 5 → keep newest 3"]
        C5["Corrections page<br/>review queue + live edit"]
    end

    R1 --> L1
    R1 --> L2
    R3 --> L1
    R1 --> SP
    L2 --> TC
    TC --> L4
    L4 --> SYN
    R2 --> L3
    L1 --> DLY
    TC --> DLY
    DLY --> SIO
    SP --> SIO
    L3 -->|raw PCM| SIO
    SYN -->|synthesised speech| SIO
    SIO --> C1
    SIO --> C2
    SIO --> C3
    SIO --> C4
    R1 -->|rows flagged needs_review| C5

    classDef optin stroke-dasharray:5 4;
    class L4,SYN,C4,C3 optin;
```

**The loops do not all tick at the same rate.** The transcript loop runs at
`web_server.update_interval` (0.5 s) and its database read is cached for 1 s, so it queries at
most once a second. The translation loop halves to 1 s when translation is disabled and bypasses
that cache, so it really does read every 0.5 s. The TTS loop uses a fixed 0.5 s, 1 s when idle.
The audio loop is not timed at all — it blocks on the queue and emits as chunks arrive.

**Speech output and the output delay are both off by default.** With stock settings this
diagram is just: rows → transcript loop → broadcast → caption screen.

**TTS is fed by the translation cache, not by rows** — it waits for translated text, buffers it
until the joined string ends on sentence punctuation, and only then synthesises, so the voice
does not stutter one fragment at a time. Enabling it mid-session skips history rather than
replaying it.

**Raw audio never enters transcription**, and is not even enqueued until a client asks for it —
the first `join_audio_stream` latches it on, and the latch is never cleared on leave, so once
anyone has listened the worker keeps filling the queue for the life of the process. A slow
browser drops frames rather than delaying a caption.

**Clearing the screens** (`POST /api/transcription/clear-display`) hides what is showing on every
display and changes nothing in the recording. It writes a marker row to the session database, and
the screens show only captions after it.

**Rooms** mean audio and speech only reach clients that explicitly joined — a caption screen is
never sent audio it will not play.

**Output delay** holds captions so an operator can correct a row before the audience ever sees
it. A row that simply ages out of the window keeps its original timestamp; only a row the
operator *approves* is rewritten — to `now − (delay + 1) s`, a synthetic time chosen to clear the
window, not the moment it was actually spoken.

**The bare host is not neutral.** Opening `/` with no query parameters redirects to whichever
display profile is marked active, and `/profile/<name>` expands a saved profile into URL
parameters. Both are unauthenticated by design — a projector should not need a login.

---

## Who can reach what

One function gates almost everything, and it tries three things in order. An empty IP whitelist
means *no other device*; localhost is always allowed. A remote-support session the operator has
accepted is checked before all three, and reaches only what its level allows.

```mermaid
flowchart TD
    REQ(["Incoming request"])
    K{"?key= access token<br/><i>web_server.access_token — blank, so off</i>"}
    S{"Session cookie<br/><i>bound to the issuing IP</i>"}
    W{"IP whitelist<br/><i>exact or CIDR</i>"}
    OK(["Allowed"])
    NO(["403 — auth-required page"])
    MINT["Mint an IP-bound session cookie<br/><i>so an OBS source keeps working</i>"]

    REQ --> K
    K -->|match| MINT --> OK
    K -->|no| S
    S -->|valid| OK
    S -->|no| W
    W -->|listed| OK
    W -->|not listed| NO

    classDef optin stroke-dasharray:5 4;
    class K,MINT optin;
```

The access token ships blank, so by default the first gate is skipped and access is decided by
a password session or the IP whitelist.

Display surfaces are intentionally open — `/`, `/profile/<name>`, and the live status endpoint.
Everything that changes state is gated, including every mutating Socket.IO handler, which fails
closed. A **paired machine bypasses the whitelist entirely** for `/api/translate/*` and health,
authenticated instead by being in the trusted-client list.

**The tunnel gets only the middle gate.** A request through the public Cloudflare link never passes on
its address or on `?key=`, only with a password login (or an accepted support session). The caption
screen stays open to anyone with the link, on purpose, so people can follow along.

**The default password opens nothing.** The first login with it has to choose a new one.

Login is throttled at 5 failures per IP with a 30-second lockout, and if password auth is on
with a blank password, one is generated at boot and printed to the console.

---

## Translation

Four paths, one dispatcher, and **only the chosen one runs**. Declining is an ordinary outcome, not
an error: during a session the caption is left off the translated screen, because a wrong caption in
front of a congregation is worse than a missing one. The original is kept, and the gap in the
recording is filled later.

```mermaid
flowchart TD
    IN(["A finalised row"])
    G1{"Offload configured?<br/><i>remote.enabled AND remote.endpoint</i><br/><b>default: no</b>"}
    RM["<b>Remote</b> — paired machine over HTTP<br/>timeout 15 s · B rejects over 8000 chars"]
    G2{"translation_method<br/><b>default: nllb</b>"}
    LM["<b>LLM</b> — local GGUF or OpenAI-compatible<br/>temp 0.0 · n_ctx 2048"]
    NM["<b>NMT</b> — NLLB or MADLAD<br/>truncates at 1024 tokens · beams 2"]
    OUT(["Caption"])
    SRC(["Source text, untranslated"])

    IN --> G1
    G1 -->|no — the default| G2
    G1 -->|yes| RM
    RM -->|success| OUT
    RM -->|unreachable or failed| SRC
    G2 -->|llm| LM
    G2 -->|nllb / madlad — the default| NM
    LM -->|accepted| OUT
    LM -->|declined, after one retry| SRC
    NM --> OUT
    NM -->|no model, or it failed| SRC

    classDef optin stroke-dasharray:5 4;
    class RM,LM optin;
```

**Text still being spoken** is translated too when `live_translation.translate_in_progress` is on
(default off), by the same dispatcher. The translation then appears before the sentence is over, and
changes as the sentence grows. Finished captions are translated either way.

**On shipped defaults a caption never leaves the machine and never meets an LLM.** Offload is
opt-in and requires pairing; the LLM is opt-in and requires changing `translation_method`. Both
gates fail closed, so the everyday path is `row → NMT → caption`.

A machine that is *serving* a paired machine's request forces local translation, so a box acting
as both client and server cannot chain an offload onward.

**The fourth path skips all three.** In `whisper_translate` modes the translation is produced in
the worker by decoding the audio a second time, so it never reaches this dispatcher — the web
process only reads the result.

**The LLM's answer is rejected when:**

| Rejected when | Rule | Because |
|---------------|------|---------|
| It refuses — *"I can't assist…"*, *"As an AI…"* | `refusal` | A refusal is not a translation |
| It narrates — *"Okay, let's…"*, *"Here's the translation:"* | `reasoning` | Reasoning models ignore instructions to stop |
| Cyrillic survives into a Latin-script target | `wrong_script` | The source leaked through untranslated |
| Under half the letters are Cyrillic in a `ru`/`uk`/`be`/`bg`/`mk` target | `wrong_script` | The same failure captioning *into* Cyrillic, which had no screen at all before 2026-08-12. Not the mirror of the rule above: one Latin character in a Russian caption is a name or an acronym, so the rule is a share. Measured over 1210 real Russian captions the Cyrillic share is 1.000 at p1, and the only caption it rejects is one that really is English. Bi-script targets (`sr`, `kk`, `mn`) are excluded — a correct Latin-script translation into one of them is not an echo |
| The output is multi-paragraph | `paragraphs` | A caption is one utterance; a document is a recitation |
| Three or more lines of ≤2 words | `list` | A counted-out verse range arrives on single newlines and slips past the paragraph check |
| A figure the speaker gave has vanished, or a crowd of figures appears that the source never had | `numbers` | The two scripture failure modes move numbers in opposite directions: a reference answered with a remembered passage loses them, a range counted out invents them |
| It runs past `min(max(8, 3 × source words), source + 24)` | `too_long` | Commentary and recited scripture present as length. The floor of 8 stops a two-word caption getting a two-word budget |
| It falls under `0.45 × source words` (sources of 8+ words only) | `too_short` | Dropped clauses present as brevity — a full sentence answered with *"Thank you."* is fluent, correctly scripted and wrong. Measured at 0.04–0.11% of 36,307 real aligned pairs, so it effectively never fires on a good translation. A Bible reference is the exception, because it is written much shorter than it is said: *"1 Peter 5:1-4"* is accepted when its figures are exactly the ones spoken (`stt/bible_reference.py`, spoken numbers in Russian only) |
| The input would not fit the context window | — | Checked *before* generating, so an overflow is a decline and never a crash — but **only on `provider: local`**. `n_ctx` sizes the GGUF model STT starts itself; an OpenAI-compatible endpoint, the shipped default, is not pre-checked |

**A rejection buys one retry before the caption goes untranslated.** The LLM usually had it nearly
right and broke one stated rule. So the caption is asked for again with that rule named, and only
after a second failure is it left untranslated. One kind is still shown then: an ordinary sentence whose
figure was said another way (*"2 раза"* as *"twice"*). Where a chapter, verse or psalm is given, more than
half of the figures must be there, which a recited passage never manages (`figure_loss_is_harmless`). `live_translation.llm.retry_on_reject` turns this off.

**Two prompt formats, and they are not interchangeable.** `live_translation.llm.prompt_style`
(default `auto`, which reads the model name) picks between them:

| Style | Sent | Trade |
|-------|------|-------|
| `chat` | System prompt + the caption | The prompt is the tuning surface — terminology, register, scripture rules — and a rejection can be retried with the broken rule named |
| `translategemma` | `type:text,source_lang_code:…,target_lang_code:…,text:…` and nothing else | Google's TranslateGemma translates better unprompted (the 12B beats the Gemma 3 27B baseline on WMT24++) but supports no system prompt or instruction at all, so the terminology prompt and the retry are both inert under it |

Under `translategemma` the source language must be a real code, so `auto` is resolved to
`audio.language` first and dropped if that is `auto` too — naming the wrong source tells the
model the caption is already translated, and it hands the source straight back. The local path
renders Gemma's turn markers itself and primes the model turn with the field header, so the
reply is the translation alone; an echoed header is stripped in any case.

Not retried: `empty` (the call itself failed) and `wrong_script` (the model is not translating
at all) — both spend a caption's budget to fail the same way. Nor is anything retried after a
timeout or a transport error, and on the endpoint path the retry is bounded by what remains of
the caption's budget rather than taking a fresh timeout.

Each caption is an independent two-message call by default. `live_translation.llm.context_window`
(default `1`, up to 5) puts the captions just before it in front as context, as many as fit the
model. Nothing else accumulates between sentences.

**The glossary only applies to the NMT leg.** Forced terminology is a post-processing replace on
decoded NMT output — the LLM path, the remote path and both whisper-translate passes never see
it. Switching translation method silently turns it off.

**Switching target language mid-session does not clear the cache.** Already-translated rows keep
their old-language text through a stale-language fallback, so a transcript can legitimately end
up mixed; the per-row `translation_language` column records which row went where. Changing the
*model* or *method*, by contrast, does clear it.

---

## Two machines

**Offload is off by default and this whole section is optional** — it exists for when the
transcribing box has no capacity to translate as well. Nothing here happens unless
`remote.enabled` is set and the two machines have been paired.

When it is on, offload is not a stateless HTTP call. Machine A transcribes; **Machine B owns
translation entirely** — its engine, its model, its precision, its prompt. A asks for a
translation and is told what produced it; it has no setting for any of that.

A does push two things, and only two, because both are decisions made where the operator sits
rather than properties of the translating box: the **target language** and the **glossary**.
Both are reported by `/api/translation/status` as `a_pushed`, which is what B's settings page
locks — being paired and being controlled are different things.

```mermaid
flowchart TD
    A["<b>Machine A</b> — transcribes"]
    B["<b>Machine B</b> — translates"]

    A -->|1 · pair request| B
    B -.->|6-digit code, shown to the operator<br/>expires in 300 s · 5 attempts| A
    A -->|2 · confirm the code| B
    A -->|3 · heartbeat every 20 s, while transcribing| B
    A -->|4 · translate · 15 s timeout · 8000 char cap| B
    A -->|5 · push target language and glossary| B
    A -->|6 · unload when finished| B
    B -.->|health, proxied on a 3 s timeout| A
```

A used to name B's model too, from a picker listing B's downloaded files, pushed over a route
that made B save and reload. It was deleted: two machines negotiating one choice, to arrive at a
setting B already had — and it could knock a box running an LLM back onto an NMT model it was
never meant to load.

Pairing is **persisted**, so it survives a restart on both sides. B can serve several A's at
once, which is why an unload request is refused if any *other* trusted client has been seen in
the last 60 seconds. The glossary A pushes is held in memory for the session only and never
written to B's own dictionary. A box can be both A and B simultaneously — serving someone else's
translation request always translates locally, even on a machine that offloads its own captions.

---

## What flows back

The diagrams above are one-way; the system is not. Three paths run in reverse.

```mermaid
flowchart TD
    OP1["Start / stop<br/>and device selection"]
    OP2["Settings change"]
    WEB["<b>P1</b> — queues<br/>posted for the worker to drain"]
    WK["<b>P2</b> — applies mid-session<br/><i>no restart, no dropped audio</i>"]

    OP1 -.-> WEB
    OP2 -.-> WEB
    WEB -.->|control_queue| WK
    WEB -.->|config_queue| WK
```

### Correcting a caption

Confidence is the **mean per-word probability** from Whisper's word timestamps — not
`avg_logprob`. A row below `corrections.confidence_threshold` (default `0.7`) is flagged
`needs_review` at insert time, in the worker, and surfaces in the corrections queue.

> **The queue is only populated if word timestamps are on.** They are requested only when
> `corrections.enabled` **and** `corrections.confidence_highlighting` are both true. Turn either
> off and every row stores `confidence = NULL`, nothing is ever flagged, and the review queue is
> permanently empty. The queue itself returns at most 50 rows, final and not denied.

Editing a row is not a cosmetic fix — the correction propagates.

```mermaid
flowchart TD
    Q["Review queue<br/>rows where needs_review = 1"]
    ED["Operator edits the text<br/>on /corrections"]
    DB[("Session database<br/>original_text preserved,<br/>corrected_by recorded")]
    INV["Translation cache entry dropped"]
    RT["Row is re-translated<br/>on the next cycle"]
    SCR["Re-broadcast to every screen"]
    DEN["Restore a hidden row<br/>denied → visible"]

    MRK["Bookmark a row<br/>marked = 1, independent of review"]
    DIS["Discard a staged row<br/><i>DELETE — the one destructive action</i>"]

    Q --> ED
    Q --> MR["Mark reviewed<br/><i>dismiss without editing</i>"]
    ED --> DB
    DB --> INV
    INV --> RT
    RT --> SCR
    ED --> DEN
    DEN --> SCR
    MR --> DB
    MRK --> SCR
    DIS --> SCR
```

Three independent flags, often confused: **`needs_review`** is set by the worker from
confidence, **`denied`** is set by a filter or an operator and hides the row, and **`marked`** is
a purely manual bookmark with no automatic source. Deny and mark changes are pushed to every open
page on their own broadcasts rather than riding the normal entries payload.

The verbatim text is never overwritten — `original_text` keeps what the model actually produced
and `corrected_by` records who changed it, so a corrected transcript stays auditable. The same
page is where a row hidden by a filter gets restored.

**One exception to "nothing is deleted".** With the output delay on, discarding a staged segment
runs a real `DELETE` — it is the only place in the system where a row is destroyed rather than
hidden, and it exists so a mis-heard caption never reaches the audience or the transcript.

---

## What produced a caption

Two layers answer this, and they are split by whether the answer changes between rows.

**`session_meta` — once per session, ~80 keys.** Every model and decode setting in
force at start: the ASR model and its decode parameters, the translation method and
model, and for an LLM session the generation settings and the *effective* system
prompt, built exactly as the caption path builds it. The live config is not the
shipped default, so this is recorded from what is actually running rather than
assumed. It is written once, so its size does not scale with the service — 82 keys
including two full prompts measured **8 KB**. Recording another setting is free;
record it.

When translation is offloaded these settings live on the *other* machine, so the
paired box is asked for them (`/api/translation/status`) and its answer is stored
under `mt.remote.effective.*`. Without that a transcript names the model that
translated every caption and says nothing about the configuration that shaped them.

**`transcriptions` — per row, only what the session cannot already tell you.**

| column | written | why |
|--------|---------|-----|
| `mt_engine` | always | It genuinely varies caption to caption: a declined caption is shown untranslated (`none`) beside ones the LLM translated (`llm`), and that is the distinction a later comparison depends on. Older recordings also have `nmt` rows from when NMT stood in for the LLM. Three characters, absorbed by existing page slack — **0 KB** measured |
| `mt_model` | only when it differs from the session's | The name is the same string on every row otherwise. Repeating it measured **160 KB on a 3,500-row service**, for something one `session_meta` key already holds |
| `asr_model` | only when it differs from the session's | Same rule, applied by a trigger rather than by the nineteen INSERT statements — an approach that has to touch all nineteen is one that misses the twentieth |

**NULL means "what the session says", not "unknown".** A value means *this row is not
that*, which is the case a reader needs pointed out. Resolve it with
`stt.translation_replay.resolve_model()`; reading the column alone reports a hot
reload as the only attributable caption in the service and the rest as unattributed,
which is exactly backwards.

**Hot reload is what the columns are for.** Change the transcribing model mid-service
and the worker reinstalls the stamp, so rows before the change stay NULL and rows
after carry the new model — the boundary is visible in the data instead of being
inferred from `session_meta`'s timestamps. Change it back and stamping stops again.
The replay harness warns when a service contains more than one model, because such a
service is two configurations being measured as one.

---

## Three timestamps

All three are written from the same instant, but they are not interchangeable.

| Column | Type | Mutable? | What it is for |
|--------|------|----------|----------------|
| `timestamp` | text, second resolution | **yes** — the output delay rewrites it | What exports and the UI display |
| `ts_ms` | epoch milliseconds | no | Arrival time. What makes replay faithful, and the only ordering key the service-phase detector uses |
| `translation_ts_ms` | epoch milliseconds | no | When the translation was written. Exists because translation arrives as a later async update, so the row's own `ts_ms` cannot show the lag a viewer actually experienced |

---

## What is being measured

Instrumentation runs in both processes and is wrapped so it can never break a caption.

| Metric | Where | Note |
|--------|-------|------|
| `infer_ms_ema`, `rtf_ema` | worker, after each decode | Pushed to shared state at most once a second, not per chunk |
| `segments_per_min`, `rows_saved` | worker | |
| `queue_depth` | worker | The **raw-audio passthrough** queue, max 10 — *not* a transcription backlog |
| local / remote translate ms | web | Comparing the two isolates network overhead from model time |
| TTS synthesis ms | web | |
| Access log | web | Every request except static assets, socket transport, and the dashboard polling endpoints (skipped by default); plus every Socket.IO action. Capped at 50,000 rows |

### From the spoken word to the screen

`stt/caption_latency.py` times every word, on the server's clock only: from the moment its sound
reached the server until text reaching that far was first on a screen. It does so for the
transcription and for the translation, and once more until the *finished* caption was there. The
Health page draws all four, and turns the figure into a warning above 8 seconds. The warning is only
a colour: nothing is skipped or dropped because of it.

The graph covers the last ten minutes and moves on when nobody speaks. Music is a band of its own
colour (`music_times`), because its captions are usually hidden and there is nothing to time. Ten seconds without speech is
a grey one (`quiet_times`), so a gap with no band can be speech that got no caption.

The times are kept in the session database (`caption_times` and `screen_times`). A caption no page
has drawn is left out rather than guessed. What happens before the sound reaches the machine, and in
a projector after it, is not seen.

Real-time factor above `1.0` reads as degraded and above `1.5` as an error. All live metrics are
nulled when transcription is not running, so an idle machine never shows stale green.

The access log **drops the query string on purpose**, because it can carry an access token;
routes add their own curated detail instead.

---

## Batch file transcription is a different pipeline

Uploading a file does not run the live path. Almost every stage differs, which matters when
comparing output between the two.

| | Live | File |
|---|---|---|
| Audio | 1 s chunks into a rolling buffer | whole file, one decode |
| Model | `model`, or the streaming model in `model.engine` | `file_transcription.model` — chosen separately, always a Whisper-type model |
| beam_size | 3 | 5 |
| temperature | forced to 0.0 | fallback ladder 0.0 → 0.8 |
| VAD · PANNs · energy gate | yes | none |
| Filters | six | profanity only |
| Confidence / review queue | yes | none |
| Session database | every row written | nothing written — segments go straight to the browser |
| Translation | dispatcher + cache | own chain, no cache |

The file path also unloads Whisper before loading a translator, making the VRAM hand-off
explicit, and always clears the model cache afterwards so a file job cannot poison the live one.

---

## On stop

```mermaid
flowchart LR
    S(["Session ends"])
    S --> A[".srt + .translated.srt<br/>both languages"]
    S --> B[".html transcript<br/>with word highlighting"]
    S --> C[".ts during · .wav at stop"]
    A --> W["Retire the write-ahead log"]
    B --> W
    C --> W
    W --> M["SMB / NAS move<br/>after a 10 s pause for handles<br/><i>move_on_transcription_stop — default off</i>"]

    classDef optin stroke-dasharray:5 4;
    class M optin;
```

The write-ahead log is retired *before* anything is moved, so what leaves the machine is a single
portable file rather than a database plus sidecars.

---

## Where each stage lives

<details>
<summary>Symbol reference — expand when you are in the code</summary>

The server's code is in `stt/server`, one module per subject; `speech_to_text.py` holds the shared
state and starts it. Symbols rather than line numbers: line numbers in a document go stale the first time
anyone edits the file, and these did. Search for the name.

| Stage | Where |
|-------|-------|
| Process split — why spawn, not fork | `thread1_function` · `thread2_function` |
| Shared state proxy | `transcription_state` |
| ffmpeg capture loop | `stt/audio_capture.py` — `FFmpegAudioCapture._capture_loop` |
| Rolling buffer / clip rule | `WhisperLiveTranscriber.add_frames` |
| VAD + music bypass | `has_speech` (nested in the transcribe loop) |
| PANNs detector thread | `MusicDetector` · `compute_music_prob` · `stt/segments.py` — `panns_label_from_prob` |
| Whisper decode params | `LIVE_TRANSCRIPTION_PARAMS` · `ModelFactory.transcribe` |
| Finalisation rule | `WhisperLiveTranscriber.update_segments` |
| Live-line stabiliser | `stt/hypothesis_buffer.py` — `LocalAgreementBuffer.stabilize` |
| Sentence split + pending buffer | `stt/text_utils.py` — `split_into_sentences`, `remove_overlapping_prefix` |
| Filters | `stt/text_utils.py` — `filter_hallucinated_text`, `is_whisper_hallucination`, `is_fuzzy_duplicate`, `apply_profanity_filter` |
| Live caption loop | `stt/server/live_worker.py` — `run_live_session` · the `live_*` modules beside it |
| Streaming speech model | `stt/server/live_engine.py` · `stt/streaming_engine.py` · `stt/speech_sidecar.py` · `stt/streaming_asr.py` · `stt/speech_engines.py` |
| Missing or unplugged microphone | `stt/mic_watch.py` — `inputs_to_try`, `MicWatch` · `open_live_audio` |
| Clearing the screens | `stt/display_clear.py` |
| Spoken word to screen | `stt/caption_latency.py` · `stt/latency_routes.py` |
| Local LLM process | `stt/llm_process.py` — `LlmProcess` · `stt/llm_sidecar.py` |
| Emit loops | `emit_new_entries` · `emit_translated_entries` · `emit_audio_stream` · `emit_tts_audio` |
| Translation dispatcher | `translate_live_text` |
| Remote / LLM / NMT legs | `_translate_via_remote` · `_translate_via_llm` · `translate_text` |
| LLM validation | `stt/llm_translate.py` — `validate_translation` · `check_translation` (same rules, names the one that fired) |
| LLM retry before giving up | `stt/llm_translate.py` — `retry_system_prompt` · `_translate_via_llm` |
| Offline replay / A-B a change | `stt/translation_replay.py` — `load_session_pairs` · `replay` · `compare` |
| Model load / unload | `ModelFactory.load_model` · `get_live_translation_model` · `get_local_llm` · `unload_local_llm` |
| Device ladder | `ModelFactory.load_model` (CUDA → MPS → CPU) · `_load_faster_whisper` (CUDA → CPU only) |
| Calibration | `/api/calibration/start` · `stt/calibration.py` — `analyze_calibration_data` |
| Auth gate | `check_ip_whitelist` · `_socket_auth_ok` |
| Output delay / staging | `_backdate_staged_rows` · `handle_approve_staged` · `handle_discard_staged` |
| Review queue · mark · deny | `get_review_queue` · `handle_set_segment_marked` · `handle_set_segment_denied` |
| Remote pairing + heartbeat | `/api/translate/pair/*` · `_remote_heartbeat_loop` |
| Session provenance | `stt/session_meta.py` · `_current_session_meta` |
| Per-row model, and the rule for when it is written | `stt/session_meta.py` — `asr_row_label`, `mt_row_label`, `row_label_if_changed` · `_set_asr_row_stamp` · `_record_mt_engine` |
| Service phase detector | `stt/service_phase.py` · `_service_phase_tick` |
| Metrics + access log | `stt/metrics.py` · `stt/request_log.py` · `_access_log_record` |
| Watchdog + self-update | `stt/watchdog.py` — `CrashRecoveryThread`, `AutoUpdater` · `stt/self_update.py` |
| Batch file path | `process_file_transcription` |
| Teardown / exports | `stt/formatting.py` — `convert_db_to_srt` · `stt/file_mover.py` |
| TTS | `synthesize_tts` · `emit_tts_audio` |
| Timezone resolution | `stt/config_utils.py` — `resolve_timezone` · `get_configured_timezone` |
| Overlap de-duplication | `stt/text_utils.py` — `remove_overlapping_prefix` |

</details>

---

Palette and typography for the UI these stages feed are documented in [DESIGN.md](DESIGN.md).
Installation and system requirements are in [INSTALL.md](INSTALL.md).
