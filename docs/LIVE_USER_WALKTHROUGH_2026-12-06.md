# Live website user walkthrough

Target: https://paper2code-one.vercel.app/ on December 6, 2026. Browser interaction against the deployed website, not localhost. No production data changed.

## Signed-out checks

- Homepage loads and animates normally. Counts: 216 architectures, 195 papers, 12 learning domains, 12 system designs, 49 Dojo problems.
- Production visibly differs from the local build: Tools remains in global navigation, and the Dojo count is 49 rather than the local 79. Deployment commit identity was not determined by this UI check.
- Papers, Dojo, Curriculum, Architecture Library and System Design links navigate to the expected routes and show specific page titles/descriptions, followed by a sign-in wall.
- Sign-in forms expose email/password, Google sign-in and password recovery. No credentials entered and no account created.
- Learn and Tools dropdowns can remain open simultaneously; this is a navigation polish issue.
- No browser console errors observed during these signed-out checks.

## Requires an authenticated production session

Catalog search/detail content, Dojo run/submit, saved progress/notes, leaderboard/account behavior, paper uploads and processing, generated model execution, source-grounded tutoring, blueprint review, comparison, Labs and model-file visualization have not been verified in production. Local successes do not establish production success. User sign-in requested through browser takeover before continuing these flows.

## Signed-in follow-up

User completed sign-in and returned browser control. All checks below were performed through the deployed website UI. No local API was used for these results.

| Journey | Result | Evidence / limit |
| --- | --- | --- |
| Authenticated account | Passed | Protected content renders; session persists across tabs and reload. Registration and verification were completed by the user, not independently traced. |
| Golden Library | Partial | Opens and lists papers. Attention article and concept answer disclosure work. Many titles are plain text rather than links. |
| Paper search | Failed | Entering `attention is all` leaves unrelated papers visible; list does not filter. |
| Dojo search | Passed | `Mean Squared` returns one matching exercise. |
| Code execution | Passed | MSE solution returns `Ran Successfully`. |
| Code submission | Passed | MSE solution accepted with 3/3 tests passed. This creates a real accepted submission on the account. |
| Account progress/history | Passed | Medium solved count becomes 1; leaderboard reflects the account; accepted submission remains in history after navigation/reload. |
| Browser drafts/notes | Passed | Code draft persists. Added a walkthrough note, reloaded, and verified it remained. UI correctly discloses browser-local storage. |
| Curriculum | Passed, sampled | Mathematics catalog, Statistical Learning Theory article, and its Scaling Law Theory cross-link load. Not every lesson was individually read. |
| Architecture search/detail | Partial | Transformer search returns five matches and detail page renders. Unfiltered catalog incorrectly says `216 of 207 architectures`; filtered result says `5 of 207`. |
| Architecture comparison | Failed | Transformer vs ResNet returns `One or both papers not found.` instead of comparison data. |
| System Design | Passed, sampled | Vector Databases article and diagram render; 3D-to-2D toggle works. |
| Labs mutation | Passed | Increase Depth changes parameters 6.6M to 11.3M, FLOPs score 15 to 17, depth 7 to 8. |
| Labs cost estimate | Passed | Default ResNet/A100 returns 5.0 hours, $16.02, 39,070 steps, 20.2 GB. Dataset size zero yields positive-whole-number validation. |
| Extract Code entry | Passed | CTA opens `/papers?tab=workspace`; actual extraction is blocked below. |
| PDF processing | Blocked / stalled | With explicit live-account Terms/upload approval, uploaded the 1,307-byte repository architecture fixture as `live-walkthrough-paper.pdf`. Modal stays `pending` throughout remaining walkthrough, with no step-by-step indicator, completion, or error. Second tab shows no papers. Upload tab preserved for follow-up. No duplicate PDF upload attempted. |
| Uploaded-paper workspace / code / tutor / blueprint / guided implementation | Not verified | No completed paper exists for this upload. Do not infer production success from local tests. |
| Model Visualizer upload/parse | Passed | Explicitly approved demo ONNX upload parses a one-layer ReLU graph, input/output [1,4], 0 parameters, 4 FLOPs, opset 17. Zero parameters is correct for ReLU. |
| Model search/save/reopen | Passed | `Relu` search returns one match. Share saves graph and returns `/model-viz?g=1`; opening that URL reloads the same graph. Demo graph intentionally saved on the live account. |
| Visual consistency | Issues remain | Duplicate visible headings/intros on several catalogs/articles/tools. Desktop Learn and Tools can stay open simultaneously. Mobile nav still lists all destinations as permanent groups. |

The live build visibly lacks the local repairs: Tools menu remains, Dojo count is 49 versus local 79, paper search is broken, PDF progress is only a generic pending message, and duplicate headers remain. This establishes differing behavior, not the production deployment's exact Git SHA.

No console errors were captured on final checks. That does not establish backend health; the stalled PDF queue remains unresolved. No sign-out, password changes, deletion, deployment, commit or push was performed.
