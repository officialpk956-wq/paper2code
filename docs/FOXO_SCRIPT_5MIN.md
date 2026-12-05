# FOXO Video — 5-Minute Read-Aloud Script

How to use it: read at a calm, steady pace (about 145 words a minute). The grey `[SCREEN]` lines are things you do, not words you say. The `⏱` marks show where you should be, so you can speed up or slow down as you go. Every line in the plain text is meant to be spoken.

---

## PART 1 — INTRO   ⏱ 0:00 – 0:40   (on camera)

Hi, I'm Priyanshu Kumar, a final-year Chemical Engineering student at BIT Mesra.

I came to AI through problems, not courses.

At NIT Rourkela, I trained a U-Net for brain-tumour segmentation on MRI, and reached an IoU of 0.89.

At BIT Mesra, I built an explainable defect-prediction pipeline with SHAP and LIME.

And at IIM Ranchi, I built a bandit system that learns online how to manage inventory for thirty thousand products.

One question connects all of it: how do we build AI that people can trust?

The project where I explored that most is Paper2Code.

---

## PART 2 — THE PROBLEM AND THE DEMO   ⏱ 0:40 – 2:20   (screen share)

**[SCREEN: Papers page, upload box visible]**

A research paper describes a model. But turning it into working code takes days, and the details are often ambiguous.

Paper2Code takes the PDF, extracts the architecture, generates runnable PyTorch, checks that it really runs, and then teaches you the paper.

Processing takes a couple of minutes, so I processed one earlier: the original Transformer paper.

**[SCREEN: open the paper → Summary tab]**

The Summary tab shows what was extracted.

**[SCREEN: Blueprint tab]**

The Blueprint is the reconstructed architecture: embeddings, a six-layer encoder and a six-layer decoder, each with tensor shapes.

**[SCREEN: Executable tab, pause one second on the "Phase 1 verified" badge]**

This is the generated PyTorch. This badge means it was actually executed in a sandbox, and the output shape matched.

Let me run it.

**[SCREEN: click Run. It takes about 20 seconds, so keep talking]**

It starts an isolated sandbox, installs PyTorch, and runs a forward pass.

I didn't want a demo that only looks right. So everything here is executed, not just displayed.

**[SCREEN: output "(1, 512)" appears]**

And there it is: one by five-twelve, as expected.

**[SCREEN: AI Tutor tab. Type: "Why does the Transformer use multi-head attention?" and press Enter]**

I can also ask the tutor about this paper, and it answers from the paper's own content.

---

## PART 3 — HOW IT WORKS   ⏱ 2:20 – 3:10   (slide 2: the pipeline)

**[SCREEN: switch to the pipeline slide]**

Under the hood: Next.js, FastAPI, and Celery with Redis, so long jobs run in the background.

I designed the pipeline, and built the extraction, guardrail and verification layers, the job infrastructure, and the interface.

An LLM on Groq reads the paper, with retrieval over its own text, and extracts a structured architecture.

Then comes the part I care about most: I don't trust the LLM blindly.

A deterministic layer, with a NetworkX knowledge graph, classifies the architecture.

For known families like Transformers, ViT and U-Net, the code comes from tested templates, filled with values from the paper. Otherwise, the LLM writes it.

Either way, it runs in an E2B sandbox and is checked, with up to three repair attempts.

---

## PART 4 — CHALLENGES   ⏱ 3:10 – 4:10   (slide 3: the two problems)

**[SCREEN: switch to the challenges slide]**

Two challenges stand out.

First, hallucination. A model will invent plausible layers. The knowledge graph, plus executing the output, removed most of that.

But I'll be honest about the limit. On the Mamba paper, the code passes the shape check, yet it uses a convolution as a stand-in for the state-space layer.

So "verified" means it runs and the shapes match. It does not mean it's a faithful reimplementation. That is my next step.

Second, reliability. My tests passed. But when I clicked through the real app, Run failed. The sandbox had no PyTorch, and a fifteen-second timeout cut the request off.

I fixed both, and now I test complete flows in a real browser. That's over two thousand backend tests, and thirty-five end-to-end tests.

Passing tests is not the same as a working product.

---

## PART 5 — WHY FOXO, AND CLOSE   ⏱ 4:10 – 5:00   (on camera)

Why FOXO?

You're building AI for health, and that's where my three habits matter most.

Explainability: I've used SHAP and LIME to show why a model predicted something.

Guardrails: I've built systems that stop an LLM stating what it can't back up.

And careful validation: cross-validation and statistical tests, not just accuracy.

**[YOUR ONE LINE. Say this one, or replace it with something you noticed yourself on FOXO's site:]**
I read that FOXO combines diagnostics, AI-driven biomarker analysis and a personal health co-pilot, and that is exactly the kind of problem I want to work on.

I'd also bring medical-imaging experience. And as a chemical engineer, I'm comfortable with the noisy measurements behind health data.

I want to work somewhere small enough that an intern's work ships.

Thank you for watching. I'd love to talk more.

---

## Before you read it

- **Confirm which FOXO it is.** The one-line sentence above describes the Bengaluru longevity startup. If your email came from the US company (FOXO Technologies, epigenetic biomarkers), replace that sentence with something true for them.
- **Edit anything that is not literally true for you.** The sentence "I designed the pipeline, and built the extraction, guardrail and verification layers, the job infrastructure, and the interface" must match what you actually did.
- **Do not say** "under 60 seconds", "98% compatible", or "two cents a paper." They were not verified. Say "a couple of minutes."

## If you run over 5:00, cut in this order

1. "I can also ask the tutor..." line and the tutor demo (about 15 s).
2. "The Summary tab shows what was extracted." (3 s).
3. "I designed the pipeline, and built…" sentence (8 s).

## If you finish early (under 4:40), add this after the tutor line in Part 2

**[SCREEN: four seconds on Dojo, four seconds on Labs]** Around this there's a coding dojo with sandboxed grading, and a lab for mutating architectures. *(about 10 seconds)*
