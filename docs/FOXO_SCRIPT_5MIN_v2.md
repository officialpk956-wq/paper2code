# FOXO Video — Script v2 (structured, about 4:45–5:00)

## The idea that holds it together

Three habits: **explain it, constrain it, verify it.**

You say them in your intro, prove them in the demo, test them in the challenges, and apply them to health at the end. The interviewer should be able to repeat them after the video.

## Structure at a glance

| # | Part | Time | What the interviewer learns | On screen |
|---|---|---|---|---|
| 0 | Hook | 0:00–0:20 | Why the project matters | Face |
| 1 | Who I am | 0:20–0:55 | Background, interests, the three habits | Face, then cover slide on the last line |
| 2 | Problem and demo | 0:55–2:30 | It works, and you can show it | Screen share |
| 3 | How it works | 2:30–3:15 | Your technical decisions and your part | Slide 2 (pipeline) |
| 4 | Challenges | 3:15–4:15 | Honest problems, fixes, lessons | Slide 3 (two problems) |
| 5 | Why FOXO | 4:15–4:55 | Fit, specific and short | Face |

## Does it cover FOXO's email? (check)

| FOXO asked for | Where |
|---|---|
| Introduction, academic background, interests in AI | Part 1 |
| Problem you aimed to solve | Part 0 and Part 2 |
| Your approach and specific contributions | Part 3 |
| Technologies, tools, frameworks | Part 3 |
| Key challenges and how you overcame them | Part 4 |
| Why FOXO and what excites you | Part 5 |

How to read it: steady pace, about 145 words a minute. **Bold words** are the ones to lean on. `[pause]` means one full second of silence. `[SCREEN]` lines are actions, not words.

---

## PART 0 — HOOK   ⏱ 0:00–0:20   (on camera)

Every ML paper has a sentence like this: **"we use a six-layer encoder."**

Turning that one sentence into running code used to take me **days.**

[pause]

So I built a system that does it in a couple of minutes, and **checks that the code runs.**

---

## PART 1 — WHO I AM   ⏱ 0:20–0:55   (on camera)

I'm Priyanshu Kumar, a final-year Chemical Engineering student at BIT Mesra.

My interest in AI is in places where **a wrong answer is expensive.**

At NIT Rourkela, I trained a U-Net for brain-tumour segmentation on MRI, with an IoU of 0.89.

At BIT Mesra, I built an explainable defect-prediction pipeline with SHAP and LIME.

Across my work, I keep returning to **three habits:** explain it, constrain it, verify it. [pause]

Paper2Code is where I used all three.

**[SCREEN: show the cover slide on that last line, then switch to the browser]**

---

## PART 2 — PROBLEM AND DEMO   ⏱ 0:55–2:30   (screen share)

**[SCREEN: Papers page, upload box visible]**

The problem: papers describe models in prose, and the details are often ambiguous.

Paper2Code takes the PDF, produces runnable PyTorch, and then teaches you the paper.

Processing takes a couple of minutes, so I processed one earlier: the original **Transformer** paper.

**[SCREEN: open the paper, Summary tab]**

First, **explain.** The Summary shows what was extracted.

**[SCREEN: Blueprint tab]**

The Blueprint is the reconstructed architecture: embeddings, a six-layer encoder and a six-layer decoder, each with tensor shapes.

**[SCREEN: Executable tab. Pause one second on the "Phase 1 verified" badge]**

Now, **verify.** This is the generated PyTorch. This badge means it was actually executed in a sandbox, and the output shape matched.

Let me run it.

**[SCREEN: click Run. It takes about 20 seconds, so keep talking]**

It starts an isolated sandbox, installs PyTorch, and runs a forward pass.

I didn't want a demo that only looks right. So everything is **executed, not just displayed.**

**[SCREEN: "(1, 512)" appears]**

One by five-twelve, as expected.

**[SCREEN: AI Tutor tab. Type "Why does the Transformer use multi-head attention?" and press Enter]**

And I can ask the tutor about this paper. It answers from the paper's own content.

---

## PART 3 — HOW IT WORKS   ⏱ 2:30–3:15   (slide 2, the pipeline)

**[SCREEN: switch to the pipeline slide]**

Under the hood: Next.js, FastAPI, and Celery with Redis for background jobs.

My contribution was the pipeline, and the layers that make it trustworthy: extraction, guardrails, verification, the job infrastructure, and the interface.

It works in **three moves.**

**Extract.** An LLM on Groq reads the paper, with retrieval over its own text.

**Constrain.** I don't trust the LLM blindly. A NetworkX knowledge graph classifies the architecture. For Transformers, ViT and U-Net, the code comes from tested templates, filled with values from the paper.

**Verify.** Everything runs in an E2B sandbox, with up to three repair attempts.

---

## PART 4 — CHALLENGES   ⏱ 3:15–4:15   (slide 3, the two problems)

**[SCREEN: switch to the challenges slide]**

Two challenges taught me the most.

**First, hallucination.** A model invents plausible layers. The knowledge graph, plus executing the output, removed most of that.

But I'll be honest about the limit. On the Mamba paper, the code passes the shape check, yet it uses a convolution as a stand-in for the state-space layer.

So "verified" means it runs and the shapes match. It does not mean it's faithful. That is my next step.

**Second, reliability.** My tests passed. But when I clicked through the real app, Run failed. The sandbox had no PyTorch, and a fifteen-second timeout cut it off.

I fixed both, and now I test complete flows in a real browser. That's over two thousand backend tests, and thirty-five end-to-end tests.

[pause]

**Passing tests is not the same as a working product.**

---

## PART 5 — WHY FOXO   ⏱ 4:15–4:55   (on camera)

Why FOXO? **Three reasons.**

**One.** In health, explain, constrain, verify matter most, because a wrong answer affects a real person.

**Two.** I read that FOXO combines diagnostics, AI-driven biomarker analysis, and a personal health co-pilot. A health co-pilot is exactly an LLM that needs guardrails.

**Three.** I'd bring medical-imaging experience, SHAP and LIME for explainability, and, as a chemical engineer, comfort with noisy measurements.

And FOXO is small enough that an intern's work ships.

Thank you for watching. I'd love to talk more.

---

## Before you read it

- **Which FOXO.** Reason Two describes the Bengaluru longevity startup. If your email came from FOXO Technologies in the US, change that sentence to match them.
- **Your contribution.** The sentence "My contribution was the pipeline, and the layers that make it trustworthy…" must be true for you. Change it to what you actually built.
- **Never say** "under 60 seconds", "98% compatible", or "two cents a paper". They were not verified.
- **The slides.** Slide 2 has five rows. Say "Extract" at row 01, "Constrain" at rows 02–03, and "Verify" at row 04. Row 05 ("Teach") is the explain habit.

## If you run over 5:00, cut in this order

1. The tutor demo and its sentence (about 15 s).
2. "First, explain. The Summary shows what was extracted." (4 s).
3. "Under the hood: Next.js, FastAPI…" line (5 s).

## The five lines to remember if you forget everything

1. "Explain it, constrain it, verify it."
2. "Executed, not just displayed."
3. "I don't trust the LLM blindly."
4. "Verified means it runs and the shapes match, not that it's faithful."
5. "Passing tests is not the same as a working product."
