# Real user walkthrough

Tested local production frontend at localhost:3001 with real backend services and an isolated disposable account/database. This is not verification of the Vercel production deployment.

## Verified in the walkthrough

- Homepage has non-zero counts: 216 architectures, 195 papers, 12 learning domains, 12 system designs, 79 Dojo problems.
- Paper search, article reading, concept answer disclosure and diagram switching.
- Actual sign-in with a preverified disposable regular account (signup/email verification not tested).
- Dojo MSE code execution and submission: Accepted, 3/3 tests passed; leaderboard reflected 150 XP and one solved problem.
- Curriculum and architecture browsing; architecture search.
- Labs mutation metrics changed; ResNet and Transformer cost estimates differed; zero dataset size showed validation.
- System Design catalog and Vector Databases article load, including 3D-to-2D toggle.
- Collapsed Learn navigation expands to Curriculum, Architectures, System Design and Labs.
- Extract Code CTA opens the workspace tab; Model Visualizer entry loads supported format and export guidance.
- No browser error logs reported on the final Model Visualizer page.

## Findings and limits

- Duplicate visible page headings/introduction appear on Labs, System Design, Extract Code and Model Visualizer. Server summaries duplicate client headings.
- Architecture comparison reaches the backend but returns a useful missing-analysed-paper error in the empty isolated database. Successful comparison remains unverified.
- PDF upload requires explicit acceptance of Terms of Service. Approval was requested but not received; the checkbox was not ticked and no PDF uploaded. Consequently parsing, generation, low-confidence recovery, uploaded-paper workspace and tutor remain unverified through this real UI session.
- Model file parsing, saving and sharing not exercised.
- Notes persistence not conclusively verified; signup, email delivery and password reset not exercised.
- A preverified account does not establish that the entire registration journey works.
- Some browser locator clicks failed to activate controls; fresh screenshot coordinate clicks succeeded. These were not classified as proven application defects.

No commit or push performed during this walkthrough.

## Follow-up after upload approval

- Accepted Terms for the disposable account with explicit user approval and uploaded the repository's tiny architecture fixture.
- Observed real worker progress: Read PDF, Extract structure, Build architecture, Generate and check code; completion opened `/papers/1`.
- Summary showed persisted PDF evidence and separated cited fields from inferred values.
- Executable Run returned `(1, 1000)`, matching its verified output shape.
- Challenges correctly displayed that no exercises have been published, with a general Dojo link.
- Blueprint showed 0% confidence with a source-review warning. A faithful blueprint is not established by this fixture.
- Implement loaded shape information and layer guidance; the full guided completion journey remains unverified.
- Tutor initially invented 32x32 inputs, ten classes and a quotation. Root cause: the endpoint supplied abstract/layer names but no source chunks. Fixed endpoint to supply persisted PDF chunks; tutor retrieves relevant excerpts, requires valid citations and rejects unsupported direct quotations. A repeat UI question returned the correct 3x224x224 input and 1000 classes, citing page 1.
- Removed duplicated page headers/intros on Labs, Extract Code, Model Visualizer, Architecture catalog/comparison, and public architecture/curriculum/system detail pages. Public server-rendered article headings and metadata remain; gated tools retain their server summaries.
- User explicitly chose synthetic test users. Created exactly 237 unique labeled fictional records in CSV, JSON and an isolated SQLite fixture under `fixtures/synthetic-users/`; verified counts and an idempotent generator rerun. No production records or statistics changed.
- Final validation: 80 frontend tests passed; 48 backend tests passed with 2 skipped; production build passed. The rebuilt Labs page visibly has one heading and introduction.
