# FOXO AI Intern — Video Guide (script, demo run-sheet, recording, delivery)

Target length: **about 4:15** (they asked for 3–5 minutes). Showcase project: **Paper2Code**.
Everything below is built from your CV and from what was actually tested on your machine on 2026-10-18.

> **Rule for the whole video:** every sentence must be something you can explain if asked. Edit any line that is not literally true for you. The interviewer's follow-up questions will be about *your* decisions.

---

## 0. The 60-second plan

| Part | Time | On screen | Goal |
|---|---|---|---|
| 1. Intro | 0:00–0:35 | Your face, full screen | Who you are, why AI, one thread connecting your work |
| 2. Problem + demo | 0:35–2:25 | Screen share + small face cam | Show it working on a real paper |
| 3. How it works | 2:25–3:05 | Architecture slide or README diagram | Technical decisions, stack |
| 4. Challenges | 3:05–3:50 | Same slide or code | Real problems, honest learnings |
| 5. Why FOXO + close | 3:50–4:20 | Your face, full screen | Specific, health-AI-aware, short |

Spoken words: about 540 (about 565 with your one FOXO sentence). At a calm 150 words per minute that is about 3:45, and the demo pauses (Run takes ~20 s) bring it to roughly 4:15.

---

## 1. Fix these before you record (CV vs. what is true)

Your CV makes claims the interviewer may test. These were checked against the code and against real runs.

| CV says | What I found | What to do |
|---|---|---|
| "processing papers in under 60 seconds" | Real runs took **2.5–3.5 min** (130 s best case on the Transformer, up to 8 min when Groq rate-limits). Only a tiny test PDF took 13 s. | In the video say **"a couple of minutes"**. Change the CV to "~2–4 minutes". |
| "Groq's Llama-3.3-70B at 500 tokens/sec" | The code comment says that model was **retired**; the app now defaults to `gpt-oss-120b` on Groq. | Say **"open models on Groq"**. It is a good story: the model was deprecated and a config change fixed it. |
| "~$0.02/paper", "98% paper compatibility" | I could not verify either. The only benchmark file I opened covered 4 papers with family accuracy 0.75. | Do not say these aloud unless you can show the measurement. Otherwise say what *was* tested: **5 of 6 test papers produced code that passed verification**. |
| "circuit breaker for LLM failover (Groq → Gemini)" | Real, but the Gemini fallback **always failed** (it rejected the `seed` parameter) until it was fixed today. | You can claim it. It is also your best "bug I found by testing" story. |
| "3-layer rate limiting", "JWT + Argon2", "Qdrant", "NetworkX KAG", "49-challenge Dojo", "R2 presigned uploads" | All present in the code. R2 is not configured locally, so uploads use the direct path. | Fine to claim. Do not demo R2. |
| CV typos | Stray `“‘` characters in the Gayanadeep bullets, "Position of **responibility**". | Fix before you attach the CV anywhere. |

---

## 2. What FOXO is (so "Why FOXO" is specific)

Two companies use the name. Your recruiter is India-based, so the likely one is the **Bengaluru longevity startup**. **Confirm this on their LinkedIn or careers page first**, because I could not verify it was the one that emailed you.

- Bengaluru, founded 2024 by Subhendu Panigrahi, Akash Gehani and Sanmaya Dhal; backed by Blume Ventures; about 11–50 people.
- A premium longevity platform combining **precision diagnostics, AI-driven biomarker analysis and coaching**, plus an **AI co-pilot on WhatsApp** that builds a "digital twin" of each user and sends personalised recommendations.
- Sources: [Crunchbase](https://www.crunchbase.com/organization/foxo-34c2), [Blume Ventures](https://blume.vc/foxo), [YourStory](https://yourstory.com/2024/12/foxo-health-is-building-a-personal-health-assistant), [Inc42](https://inc42.com/startups/how-longevity-startup-foxo-wants-to-turn-individuals-into-ceos-of-their-health/), [Wellfound](https://wellfound.com/company/foxo-2).
- The other FOXO is FOXO Technologies (US, epigenetic biomarkers for life-insurance risk). If the email came from that one, the "Why FOXO" paragraph still works. Only swap the product details.

**Your angle:** health AI is where trust matters most. You bring (1) **explainability** (SHAP and LIME), (2) **guardrails against LLM hallucination** (Paper2Code), (3) **medical-imaging experience** (NIT Rourkela), (4) **rigorous validation** (cross-validation, Wilcoxon, bootstrap CIs).

**Spend 10 minutes before recording** reading FOXO's site and LinkedIn posts. Replace the bracketed line in the script with one specific thing you noticed.

---

## 3. The script (word for word)

Read it aloud several times, then use it as cue cards. Do not read it from the screen while recording. Lines marked **[SCREEN]** are actions, not speech.

### Part 1 — Intro (0:00–0:35) — on camera

> Hi, I'm Priyanshu Kumar, a final-year Chemical Engineering student at BIT Mesra.
> I came to AI through problems, not courses. At NIT Rourkela I trained a U-Net for brain-tumour segmentation on MRI and reached an IoU of 0.89. At BIT Mesra I built an explainable defect-prediction pipeline with SHAP and LIME.
> One question connects my work: how do we build AI that people can trust? The project where I explored that most is Paper2Code.

### Part 2 — Problem and live demo (0:35–2:25) — screen share, face cam in the corner

**[SCREEN: start on the Papers page, "My Workspace" tab with the upload box visible]**

> A research paper describes a model, but turning it into working code takes days, and the details are often ambiguous. Paper2Code takes the PDF, extracts the architecture, generates runnable PyTorch, checks that it really runs, and then teaches you the paper.
> Processing takes a couple of minutes, so I processed one earlier: the original Transformer paper.

**[SCREEN: click the paper to open its workspace → Summary tab]**

> The Summary tab shows what was extracted from the paper.

**[SCREEN: click Blueprint]**

> The Blueprint is the reconstructed architecture: embeddings, a six-layer encoder, a six-layer decoder, each with tensor shapes.

**[SCREEN: click Executable. Pause one second so the "Phase 1 verified" badge is readable]**

> This is the generated PyTorch. This badge means it was actually executed in a sandbox and the output shape matched. Let me run it.

**[SCREEN: click Run. It takes about 20 seconds. Keep talking]**

> It starts an isolated sandbox, installs PyTorch and runs a forward pass. I did not want a demo that only looks right, so everything is executed, not just displayed.

**[SCREEN: output "(1, 512)" appears]**

> One by five-twelve, as expected.

**[SCREEN: click AI Tutor, type: "Why does the Transformer use multi-head attention?", press Enter]**

> And I can ask the tutor about this paper. There is also a coding dojo with sandboxed grading, and a lab for mutating architectures.

**[SCREEN: 4 seconds on the Dojo page, then 4 seconds on Labs]**

### Part 3 — How it works (2:25–3:05) — architecture slide (see section 6)

> Under the hood: Next.js, FastAPI, and Celery with Redis so long jobs run in the background. An LLM on Groq reads the paper, with retrieval over its own text, and extracts a structured architecture.
> Then the part I care about most: I don't trust the LLM blindly. A deterministic layer with a NetworkX knowledge graph classifies the architecture. For known families like Transformers, ViT and U-Net, code comes from tested templates filled with values from the paper. Otherwise the LLM writes it. Either way, it runs in an E2B sandbox and is checked, with up to three repair attempts.

### Part 4 — Challenges (3:05–3:50) — stay on the slide, or show code

> Two challenges stand out.
> First, hallucination. A model will invent plausible layers. The knowledge graph plus executing the output removed most of that. But I'll be honest about the limit: on the Mamba paper the code passes the shape check, yet uses a convolution as a stand-in for the state-space layer. So "verified" means it runs and shapes match, not that it's a faithful reimplementation. That's my next step.
> Second, reliability. My tests passed, but clicking through the real app, Run failed: the sandbox had no PyTorch, and a fifteen-second timeout cut the request. I fixed both, and now test full flows in a real browser: over two thousand backend tests and thirty-five end-to-end tests.

### Part 5 — Why FOXO and close (3:50–4:20) — on camera

> Why FOXO? You're building AI for health, and that's where my three habits matter most. Explainability: I've used SHAP and LIME to show why a model predicted something. Guardrails: I've built systems that stop an LLM stating what it can't back up. And careful validation: cross-validation and statistical tests, not just accuracy.
> **[Replace this line with one specific thing you found on FOXO's site or LinkedIn, for example the WhatsApp health co-pilot or the biomarker analysis. Keep it to one sentence.]**
> I'd add medical-imaging experience, and as a chemical engineer I'm comfortable with the noisy measurements behind health data. I want to work somewhere small enough that an intern's work ships. Thank you for watching.

### If you run over 5:00, cut in this order

1. The Dojo/Labs line (about 10 s).
2. The Summary-tab sentence (5 s).
3. Part 3: drop "Next.js, FastAPI, and Celery with Redis so long jobs run in the background" and keep only the guardrail paragraph (8 s).

---

## 4. Demo run-sheet (do this the day before and again right before recording)

### 4.1 Start everything

Open **separate terminals** in `C:\papper2code`.

1. Redis (works around the Docker crash, starts Docker if needed):
```bash
powershell -ExecutionPolicy Bypass -File scripts\start-local-redis.ps1
```
2. API:
```bash
.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```
3. Worker:
```bash
.venv\Scripts\python.exe -m celery -A backend.celery_app worker --loglevel=info --pool=solo --concurrency=1
```
4. Frontend (production build, not dev mode, so pages are fast):
```bash
npm run build
```
```bash
npx next start -p 3003
```
5. Check health: open `http://127.0.0.1:8000/api/health/celery`. It must show `"ready":true`.

### 4.2 Make your own demo login

The verification email may never arrive, so create a pre-verified account directly. Use your own email and password:
```bash
.venv\Scripts\python.exe scripts\make_demo_user.py you@example.com "choose-a-password"
```

### 4.3 Pre-process the paper (do this at least an hour before)

1. Copy `C:\papper2code\benchmarks\.cache\pdfs\1706.03762.pdf` to your Desktop and **rename it `Attention Is All You Need.pdf`** (the filename becomes the paper title).
2. Open `http://localhost:3003`, sign in, go to **Papers**, tick the terms box, upload the file.
3. Wait for the redirect to the paper page (about 2–8 minutes depending on Groq). Open the **Executable** tab and confirm it says "Phase 1 verified".
4. **Click Run once** to confirm it works (about 20 seconds, prints `(1, 512)`).

Use **only this uploaded paper** for the demo. The built-in library papers (LeNet to ViT) have no Blueprint or Executable tab data, and the Labs page is rough.

### 4.4 Browser and screen setup

- Use Chrome or Edge in a **new window**, bookmarks bar hidden, one tab per step. Pre-open: Papers page, your paper, Dojo, Labs.
- Zoom the page to **110–125%** so text is readable on a phone.
- Turn on **Do Not Disturb** (Windows: Focus assist). Close email, WhatsApp, Slack.
- Close extra terminals or minimise them. Never show `.env` or any key.
- Clear the browser's developer tools (keep them closed).
- Set a clean desktop wallpaper. Hide desktop icons if you show the desktop.

### 4.5 If something breaks while recording

| Problem | Fix |
|---|---|
| Run takes more than 40 s | Say "this installs PyTorch in a fresh sandbox, so the first run is slower", wait, and keep going. Cut the wait when editing. |
| Run fails | Stop, restart the API, click Run again. Keep the take. A clean second take is fine. |
| Page says "Access denied" | Refresh once. The login refreshes itself. If it persists, sign out and in. |
| Tutor is slow (Groq limits) | Ask it before the Run step. Cut the wait. |
| Redis/Docker down | Re-run step 4.1.1. |

---

## 5. Recording setup

### 5.1 Tools (all free)

- **Easiest:** [Loom](https://www.loom.com). One click records screen and face, uploads, and gives a link. You can trim the start and end only.
- **Best quality:** **OBS Studio** to record, **DaVinci Resolve** or **CapCut** or **Clipchamp** to edit. Use this if you want to record in segments and cut mistakes.
- Recommended workflow: **OBS, record in 5 short takes (one per Part), join in an editor.** It is far less stressful than one perfect take.

### 5.2 OBS settings (if you use it)

- Settings → Video: Base and Output resolution **1920×1080**, FPS **30**.
- Settings → Output: Recording quality **High**, format **MP4** (or MKV then remux), encoder **x264** or hardware.
- Sources: **Display Capture** (screen) + **Video Capture Device** (webcam) placed small in the bottom-right corner, about 20% of the width.
- Make a second scene "Face only" (webcam full screen) for Parts 1 and 5.
- Audio: **mic only**. Mute desktop audio so notifications never leak in.

### 5.3 Audio (this matters more than video quality)

- Quiet room, door closed, fan and AC off. Soft furnishings help.
- Use **wired earphones with a mic**, or a USB mic, held close and just below your mouth. Do not use the laptop mic across the room.
- Record a **10-second test**, play it back with headphones: no hiss, no echo, no clipping. Volume peaks around the middle of the meter, never red.

### 5.4 Camera and light

- Camera at **eye level** (stack books under the laptop).
- Face a window or put a lamp **in front of you**. Never sit with a window behind you.
- Plain, tidy background. Wear a plain solid-colour shirt.
- Look at the **camera lens**, not at your own face on screen, during Parts 1 and 5.

---

## 6. The architecture slide (build it in 10 minutes)

One slide, in PowerPoint, Google Slides or Canva. Left to right:

```
PDF / arXiv  →  Extract text + sections  →  LLM architecture extraction (Groq, retrieval)
            →  Knowledge-graph guardrails (NetworkX)  →  Family classifier
            →  Template builders (Transformer / ViT / U-Net)  OR  LLM code
            →  Run in E2B sandbox  →  verify shapes, up to 3 repairs
            →  Blueprint · Executable graph · Knowledge graph · Tutor · Dojo
```

Under it, one line of stack: **Next.js · FastAPI · Celery + Redis · Qdrant · Groq (open models) · E2B · PyTorch · pytest, Vitest, Playwright**.

Keep it plain: boxes and arrows, dark text on white, large font.

---

## 7. Delivery

- **Pace:** about 150 words a minute. Slower than feels natural. Pause for one second at every section break.
- **Energy:** smile before you start, then talk to one friendly person. Stand or sit upright.
- **Do not memorise.** Know the five Parts and the key phrases: "trust", "execute, don't just display", "verified means runs and shapes match", "test the real flow".
- **Rehearse four times:** once reading, once from cue cards, once with the demo while timing it, once full dress rehearsal recording. Aim for 4:00–4:30.
- **Mistakes:** stop, pause two seconds, repeat the sentence. Editing the gap out is easy.
- **Screen:** move the cursor slowly and deliberately. Do not wave it around. Let each screen sit for a second before you talk about it.

---

## 8. Questions you may be asked, and honest answers

Know these cold, because a follow-up call is likely.

1. **How do you stop the LLM from hallucinating?** Three layers: retrieval over the paper's own text, a deterministic knowledge graph that rejects impossible structures, and executing every result in a sandbox and checking output shapes, with a bounded repair loop.
2. **What does "verified" actually mean?** The generated code runs and the output shape matches. It does **not** prove the maths is identical to the paper (the Mamba example). A fidelity report exists, and better semantic checks are the next step.
3. **Which parts are LLM and which are deterministic?** Extraction and non-template code are LLM. Family classification, shape propagation, template code for Transformer/ViT/U-Net, verification and grading are deterministic.
4. **Hardest bug?** The silent fallback: the Groq→Gemini failover always failed because Gemini rejected the `seed` parameter, so any Groq outage would have had no backup. It only showed up when I ran the real path, and the fix was one parameter plus a test.
5. **What would you improve?** Faithful implementations for architectures without templates (Mamba), proper evaluation across a larger paper set with measured numbers, and caching to cut the 2–4 minute processing time.
6. **How did you test it?** Unit and integration tests, browser end-to-end tests, and real runs through the whole upload → worker → workspace flow.
7. **Why this over a simpler project?** I wanted to build something with real failure modes: asynchronous jobs, an unreliable LLM, untrusted code execution.
8. **Which model and why?** Open models on Groq for speed and cost. The default model was retired once and I switched it through configuration, which is why the model name is not hard-coded.
9. **What did you build yourself versus use?** Be specific and truthful here. Name the pieces you wrote and the libraries you used. If you used AI coding tools, say so and describe how you reviewed and tested the output. That is a normal, respected way to work.
10. **How does your chemical-engineering background help?** Comfort with noisy physical measurements, mass-balance style thinking about data, and a habit of validating against first principles. It also shows in the satellite thermal project, where you ruled out physical confounders.

---

## 9. Export, upload and send

1. **Export** 1080p MP4, about 4–5 minutes. Watch it once fully, with headphones, checking sound and every on-screen word.
2. **Upload** to Google Drive or Loom.
3. **Permissions:** Drive → Share → "**Anyone with the link**" → **Viewer**. Test by opening the link in an **incognito window**.
4. **Reply to the email** (the one from Saroj Sahoo):

> Subject: Re: AI Intern video submission — Priyanshu Kumar
>
> Dear Saroj,
>
> Thank you for the opportunity. Please find my video introduction and project walkthrough here: **[link]** (viewing permission is set to anyone with the link).
>
> The video covers my background, Paper2Code (an ML-paper-to-PyTorch platform with sandbox-verified code), and why I'm excited about FOXO. The code is on GitHub: **[link]**.
>
> I'd be glad to answer any questions.
>
> Best regards,
> Priyanshu Kumar
> +91-9065668859

Do **not** attach a large file.

---

## 10. One-page checklist

**Day before**
- [ ] Confirm which FOXO it is; write your one specific "Why FOXO" line.
- [ ] Fix CV typos and the "<60 s" claim.
- [ ] Start all four services; health check shows ready.
- [ ] Create demo login; upload and verify the Transformer paper; click Run once.
- [ ] Build the architecture slide.
- [ ] Rehearse twice.

**Recording day**
- [ ] Do Not Disturb on. Phone silent. Charger plugged in.
- [ ] Mic test, light test, camera at eye level.
- [ ] Restart the API, confirm Run works once more.
- [ ] Record Part 1, 2, 3, 4, 5 separately. Re-record any part freely.
- [ ] Join, trim, export 1080p MP4.
- [ ] Watch it fully. Check length is under 5:00.
- [ ] Upload, set permissions, test in incognito, send the email.

**While you talk, remember:** trust → show it running → be honest about limits → why health AI.
