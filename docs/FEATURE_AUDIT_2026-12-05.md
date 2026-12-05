# Feature audit — 5 December 2026

Audited local commit `67c3763` using a fresh production build. This is a local-code audit, not certification of the deployed site. The original findings below describe that baseline; the repair follow-up at the end records the subsequent uncommitted fixes.

## Build and automated checks

- Production build: passed, including TypeScript validation and all 24 static pages.
- Frontend tests: 71 passed across 13 files.
- Production browser tests: 45 passed; 1 skipped (real asynchronous PDF upload requires the backend, Redis, Celery and explicit enablement).
- Route smoke checks: 29 valid URLs returned HTTP 200 with no application-error page; an unknown URL correctly returned 404. Checked every major section, representative detail pages, authentication pages, robots and sitemap.
- Additional browser checks: comparison responses rendered, and architecture search found the matching architecture. API responses were simulated for these checks.
- Backend suite: 2,061 passed, 9 skipped, 15 warnings in 473.50 seconds. Tests use isolated databases and replace external dependencies where configured; these passes do not certify deployed providers or worker infrastructure.

## Feature status at the initial audit

| Feature | Evidence and result | Verification limit |
| --- | --- | --- |
| Homepage, motion, screenshots | Production browser checks passed, including reduced motion | Local production build |
| Desktop and mobile navigation | Hover dropdown, closing dropdown and mobile drawer checks passed | Earlier simplification request remains unimplemented: Tools is still a global group |
| Authentication | Login, email-token verification/reuse/expiry, MFA valid/wrong/expired/backup flows passed in browser tests using real local handlers | Email/provider calls replaced; actual email delivery and Google sign-in unverified |
| Architecture library and detail | All 216 articles compiled; representative detail route and browser search passed | Additional content review is separate from rendering validation |
| Architecture comparison | Sent comparison request and rendered returned differences | Browser API response simulated |
| Curriculum | All 94 lessons compiled; domain/topic routes and public navigation passed | Does not establish factual accuracy of every lesson |
| System Design | All 12 articles compiled; public browsing passed | Existing audit has punctuation-sensitive false positives, described below |
| Paper library | All 195 articles compiled; list/detail routes passed | Search is broken; see findings |
| Paper upload | Unit checks cover Terms acceptance, size rejection, task completion navigation and failure handling | Real upload-to-worker-to-result integration skipped; backend not listening on localhost:8000 |
| Paper workspace | Summary, tutor request contracts, implementation editor and executable rendering have passing frontend tests | Processing refresh is broken; generated challenges are not connected for new uploads |
| Dojo | 79 generated problem entries; browser editor, Run/Submit request contracts, signed-out sign-in prompt, mobile/desktop layout, citations and local notes passed | Browser Run/Submit responses simulated; external execution service unverified |
| Guided implementation | Browser editor/progress restoration and disclosure of local-only storage passed | External execution service unverified |
| Labs training estimator | Four architecture families, validation, malformed responses and retry behavior passed in browser tests | Browser backend responses are fixtures; backend calculations tested separately |
| Labs mutations | Implementation exists and backend suite includes mutation tests | No real browser-to-live-backend mutation run in this audit |
| Model visualization | Saved ONNX graph, actual graph node, search and inspector passed in browser tests; graph helper unit tests passed | Saved graph supplied by fixture; real uploads/share persistence need running backend |
| Extract Code | Route, metadata and upload entry page load | Actual PDF extraction/generation requires running services |
| SEO, legal pages and error handling | Frontend tests, route checks, sitemap and robots passed | No claim about deployed indexing or search rank |

## Confirmed problems and incomplete behavior

### 1. Paper processing tabs stop refreshing (high priority)

`src/app/(protected)/papers/[id]/WorkspacePaperClient.tsx:474`, `:488`, `:502`, `:550`.

Each loading function returns immediately when its data object exists, even if the object says `status: processing`. The three-second timer calls those same functions, so no subsequent request is sent.

Reproduced separately for Knowledge Graph, Blueprint and Executable: the simulated endpoint returned `processing` first and was ready to return success on the second request. After 6.8 seconds, each tab had sent exactly one request and still displayed “Still processing...”.

### 2. Papers search does not filter (medium priority)

`src/app/(protected)/papers/PapersListClient.tsx:337`.

The search field has no change handler or search state. After waiting for the library to render, entering a nonexistent paper title left all 11 section headings unchanged and an unrelated paper visibly present.

### 3. Uploaded-paper challenges use generic defaults (medium priority)

`src/app/(protected)/papers/[id]/WorkspacePaperClient.tsx:358`, `:640`, `:857`.

Only curated IDs receive mapped challenges. Other IDs use the same three fixed exercises: attention, softmax and gradient descent. The UI nevertheless labels these as derived from the uploaded paper. Reproduced with a new numeric paper ID and unrelated title. The workspace does not fetch generated challenges for that upload.

### 4. Requested processing UX is incomplete

`src/app/(protected)/papers/PapersListClient.tsx:250`, `:456`; `src/app/(protected)/papers/[id]/WorkspacePaperClient.tsx:792`.

The upload modal displays a current stage string and a permanently two-thirds-wide pulsing bar. There is no five-step completed/current/pending checklist. Task failures display the returned error or a generic failure; there is no dedicated parse-failure recovery panel. Blueprint confidence below 70% has an approximate-match badge, but no dedicated recovery guidance. A low-confidence indication therefore exists, but the previously requested fuller experience is unfinished.

### 5. Content auditing scripts are out of date

- `scripts/audit-system-design-content.mjs:75`: exact-string checks flag 170 passages as missing. Every flagged passage is present when punctuation and whitespace are ignored; registry punctuation and article punctuation differ. All 12 articles compiled.
- `scripts/audit-internal-content-links.mjs:47`: scans `src/data/problems.ts` for inline slugs, but that file now imports generated JSON. All 51 flagged Dojo links exist in `src/generated/dojo-problems.json`.
- Consequently `npm run audit:content` currently fails, even though these particular findings do not establish missing content or broken links. Architecture, curriculum, paper compilation and TypeScript portions passed.

## What remains unverified

The configured local API is `http://localhost:8000`; its health request could not connect. A running backend, Redis/worker, configured AI provider and execution service are required to verify actual PDF ingestion, generation quality, live tutor answers, live code execution, graph persistence and the complete queued upload flow. Email delivery and Google sign-in also need real provider testing. Passing fixture-based browser tests does not prove these integrations work.

## Evidence files

Ignored local logs: `.feature-audit-build.log`, `.feature-audit-vitest.log`, `.feature-audit-browser.log`, `.feature-audit-backend.log`, `.feature-audit-content.log`, `.feature-audit-routes.log`, `.feature-audit-polling.log`, `.feature-audit-search.log`, `.feature-audit-extra.log`.

## Repair follow-up

The confirmed application problems and outdated checks have been repaired locally:

- Paper search filters both the library and uploaded papers by title, author and relevant topics, with a useful empty state.
- Processing tabs now bypass cached pending responses, request the next result after three seconds, stop after completion, and offer retry after an error. Changing papers resets cached tabs.
- Uploaded papers fetch their published exercises from the actual paper API. Exercises can be edited and checked, and passing a part refreshes the unlock state. Empty lists are labelled honestly; unrelated default challenges are no longer presented as derived content. Automatic exercise authoring was not added: papers without published exercises show an empty state.
- Challenge endpoints now check paper ownership/visibility, publication and the relationship between the route's paper and selected part.
- The upload modal has five explicit completed/current/waiting steps. A progress callback connects PDF parsing, structure extraction, architecture construction and code generation to durable task-stage updates; the last step prepares and saves the workspace. It does not pretend that unpublished challenges have been generated.
- Parse failures explain selectable-text PDFs, OCR, encryption and damaged files, with retry and another-file actions. Unverified completed uploads pause at a review notice before opening the workspace. Low-confidence blueprints include recovery guidance.
- Navigation is Papers, Dojo and Learn. Extract Code and Model Viz are contextual actions in Papers; Compare and Model Viz are available in Architectures. Mobile Learn expands into separate rows; Escape closes the drawer, focus returns to the menu button, and background scrolling is locked while open.
- Content audits use the generated Dojo registry and punctuation-tolerant, word-preserving System Design comparisons. They retain article compilation, diagram counts, minimum case-study length, prerequisite, metadata and route validation.

Repair validation:

- Production build and TypeScript: passed.
- Frontend tests: 80 passed, including nine regression tests.
- Relevant backend tests: 62 passed, including task progress, generator stages, parsing, code verification, exercise access control and grading.
- All eight new production-browser regression cases passed, covering search, each processing tab, mobile navigation, upload stages, parse failure retry and published-exercise unlocking.
- Final complete production-browser suite: 53 passed, 1 skipped. The skipped case is the real asynchronous upload integration requiring running services.
- Complete content audit: passed; 1,727 internal links checked with zero broken links.
- Python lint and formatting checks for changed production modules: passed.
- Upload checklist and expanded mobile navigation were also inspected in screenshots.

Repair logs are in `.feature-fix-build.log`, `.feature-fix-vitest.log`, `.feature-fix-backend-final.log`, `.feature-fix-browser-regressions.log`, `.feature-fix-browser-final.log` and `.feature-fix-content.log`. The live-service verification limits above still apply. No fixes have been committed or pushed.

## Subsequent complete retest

- Production build, TypeScript, full content audit and changed Python modules' lint/format checks passed again.
- Frontend: 80 passed.
- Production browser suite: 53 passed, 1 skipped (live asynchronous upload).
- Full backend run: 2,065 passed, 9 skipped, 1 failed. The failure was the hermetic upload integration fixture: its simulated ingestion function did not accept the newly added `progress` callback, so the queue wrapper correctly returned 503. The real ingestion function already accepts this callback.
- Updated only that test fixture to accept and exercise the callback, and assert all five reported stages. Its isolated rerun passed (`1 passed in 0.90s`). The complete backend suite was not rerun a second time after this fixture-only correction; every other backend test passed in the full run.
- Retest logs: `.retest-build.log`, `.retest-frontend.log`, `.retest-backend.log`, `.retest-browser.log`, `.retest-content.log`, `.retest-upload-integration.log` and `.retest-upload-integration-fixed.log`.
- No additional application changes, commits or pushes were made during this retest. External-service verification limits still apply.
