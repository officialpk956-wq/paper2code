# Live UI/UX review — December 6, 2026

Target: https://paper2code-one.vercel.app/. Review only; no product code, account data, or deployment changed.

## Method and limits

Reviewed the deployed UI at 1440×900 and 390×844 CSS pixels using screenshots, real navigation, DOM geometry, and computed styles. Reset the viewport afterward. Checked the homepage, navigation drawer, paper catalog/workspace entry, Dojo catalog/editor, sign-in modal, architecture catalog/article, curriculum/domain/lesson, system-design catalog/article, model upload and saved graph. Opened the existing demo graph; did not upload or submit anything during this review.

The session became signed out after a workspace request timed out. Authenticated Labs, comparison results, tutor, and generated-paper workspace states were not exhaustively rechecked in this pass. Their notes below are explicitly source-review items. This is a substantive review of the main surfaces, not certification of every possible button, hover state, dynamic result, screen-reader combination, or device.

Priority: P0 blocks a central task; P1 significantly harms usability/accessibility; P2 is clarity or polish. Live measurements describe this viewport, not every phone.

## What should stay

- Warm dark palette and restrained orange accent give the product a consistent identity.
- The simplified Papers / Dojo / Learn navigation is easier to understand than the former Tools menu.
- Paper search now filters correctly, architecture counts are accurate, and cards generally have useful difficulty/category information.
- The mobile navigation groups expand; keyboard Escape dismisses it after the closing transition.
- Public educational content is useful before sign-in. Keep browsing public and gate actions where required.
- Dojo distinguishes Run from Submit and discloses that drafts/notes are browser-local. Retain that information with less permanent visual weight.

## Fix first: confirmed live defects

| Priority | Surface | Observed evidence | Improvement |
| --- | --- | --- | --- |
| P0 | Architecture article, mobile | `/architectures/transformer` retains fixed sidebars. At 390px, both article H1 elements have **0px width** at x=308; a fresh reload reproduces it. The phone shows the contents sidebar and a clipped related-content column instead of the article. | Use a single-column reader below the desktop breakpoint. Put contents in an expandable panel/drawer and related material after the article. Make the article `min-width: 0; width: 100%`. |
| P1 | Paper cards, mobile | The Attention paper title is squeezed into a **66px-wide** link; its words stack vertically while badges/actions are clipped. The first paper title occupies 113px in height. | Put title on a full-width row, metadata below, and the action on a separate row. Allow authors/descriptions to wrap or clamp intentionally. Hide only secondary metadata, not actions. |
| P1 | Model graph toolbar, mobile | At 390px, search begins at **x=441** and Share at **x=594**, with its right edge at x=648. Important controls are outside the visible viewport. | Use two toolbar rows: filename/actions, then searchable layer controls. Collapse metrics into a summary. Keep Share, New upload, search, and Fit view reachable without horizontal page scrolling. |
| P1 | Workspace error/empty state | The page showed `Request timed out. Check your connection and try again` above the uploader, followed by `No papers yet`. No inline Retry action was shown. | Separate loading, empty, error, and signed-out states. Never imply that a failed list request proves the account has no papers. Provide Retry next to the error and explain service unavailability without automatically blaming the user's connection. |
| P1 | Text contrast | The active-use secondary text token **#787269 on #211F1C is 3.45:1**; on #262421 it is **3.25:1**. It appears in small labels/actions. | Use a brighter secondary-text token for enabled controls and meaningful metadata. Reserve the dim token for decoration or truly inactive elements. Audit badge text/background combinations individually. |
| P1 | Small controls | Homepage carousel targets measured **8×6px** (selected target 22×6px). Dojo previous/next links measured **26×18px** and have empty accessible names. Reset/Copy are about 21px high; Run 30px; Submit 28px. | Add padded hit areas without enlarging every icon. Aim for 44px touch targets; label Previous problem and Next problem. Keep visible small dots inside larger buttons. Check spacing exceptions before asserting formal WCAG failures. |
| P1 | Model upload keyboard access | The upload prompt's click-handling parent is a DIV with no role or tabindex; the file input is hidden. | Provide a native Choose file button with a clear accessible name, visible focus, keyboard activation, and the same validation as drag/drop. Drag/drop should be an extra method. |
| P1 | Sign-in modal | Email has no associated label and relies on its placeholder. The modal container has no dialog role/aria-modal. The screen offers tabs and fields but no clear dialog heading. | Add a heading, persistent labels, proper dialog semantics, focus containment/restoration, and a Show password control. Use a tested dialog primitive. Escape already closes after animation; do not regress it. |

Contrast reference: normal text should meet 4.5:1; large text has a 3:1 threshold. Inactive/decorative text has exceptions. Target-size minimum is 24×24px with exceptions; 44×44px is the stronger touch-friendly target, not the universal AA minimum. See [W3C contrast guidance](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) and [W3C target-size guidance](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html). This review is not a complete accessibility conformance audit.

## Main workflow improvements

| Priority | Surface | User problem | Recommended change |
| --- | --- | --- | --- |
| P1 | Dojo discovery | At 390px, search is **1,127px** from the document top and the first problem starts at **1,265px**. Progress, daily challenge and dozens of chips come before the user's task. | Put search first. Keep 4–6 common topics, then All filters with an active-filter count and Clear all. Collapse progress/daily challenge on phones. Make first problems visible much earlier. |
| P1 | Topic naming | Chips repeat concepts with different case/spelling: NumPy/numpy, NLP/nlp, Transformers/transformers, Optimization/optimization. Some display implementation-style slugs such as paper-capstone. | Normalize one display taxonomy and merge equivalent filters. Use human labels such as Paper implementation; keep internal slugs out of the UI. |
| P1 | Dojo editor | Large page summary, storage notice, toolbar, main tabs and secondary tabs consume about the first 400px on mobile. Title and description repeat. | Use a compact editor header with one title. Put storage details behind an info control. Keep Run/Submit reachable. On mobile use three clear panes; show secondary tabs only where relevant. |
| P1 | Article hierarchy | Lesson and system article titles still repeat inside the MDX after the route heading. Lesson overview/prerequisites/unlocks panels precede the lesson itself. | Render one H1. Keep a short introduction before the article. On mobile collapse supporting metadata and move next-lesson navigation to the end. |
| P1 | Diagrams | The Vector Databases diagram fits a complete horizontal flow into a narrow phone box; its labels are too small to read comfortably. Desktop graph view also wastes much of the canvas on the one-node example. | Add Zoom, Fit, Reset and Fullscreen controls; make their hit areas large. Support pan/pinch and an accessible textual explanation. Refit after resizing and loading. Keep 2D the straightforward reading option. |
| P1 | Upload readiness | A disabled Browse button depends on a Terms checkbox below it. Service failures are not explained at the point of action. | Explain the prerequisite beside the button. Keep consent visible before file selection. Check processing availability before promising a running job; offer recovery when unavailable. Do not leave people in an indefinite modal. |
| P2 | Paper catalog scale | The desktop library lists 195 items in a long scroller; the header spans the screen while the list is much narrower. `Research Hub`, page title, tab strip and tools compete for attention. | Align title, toolbar and results to the same container. Add useful category/year/difficulty filters and stable result counts. Choose one primary page label. Consider progressive loading rather than a wall of cards. |
| P2 | Architecture reader | Three independent desktop columns compete with the article. Contents links are labeled `1. 1. Overview`, `2. 2. Historical Context`, etc. | Remove double numbering. Keep a restrained sticky contents panel and active-section highlight. Move generic constraints into relevant explanatory content; make related links secondary. |
| P2 | Curriculum orientation | Difficulty-distribution bars look like completed progress. Mathematics is presented in a basics-to-research curriculum but its five visible topics are all Advanced. | Label the bar Difficulty mix, or replace it with level counts. Provide a clear Start here route for beginners and show prerequisite requirements before choosing a path. Keep completion separate from difficulty. |
| P2 | Lesson cards | Some descriptions end as sentence fragments; `24h`/`20h` do not explain whether they mean reading time, practice time or total study. | Write a complete one-sentence learning outcome and label estimates explicitly, e.g. Estimated study: 24 hours. Distinguish reading from exercises. |
| P2 | Prerequisite chips | Several prerequisite pills look interactive but are plain text. | Give linked prerequisites a consistent link treatment. Render unavailable prerequisite labels differently and explain where to learn them. |
| P2 | System-design catalog | Several cards advertise `0 Hands-on Projects`, making them look unfinished. | Describe the actual available experience, such as Reading guide, while retaining accurate counts where projects exist. Do not invent projects. |
| P2 | Model onboarding | Example workflow says download then upload, which adds file-management steps on a phone. | Provide a small Load demo model action that fits the advertised file limit. Keep external downloads as secondary resources. Put advanced export instructions in a disclosure. |
| P2 | Homepage | Rotating headline and small carousel controls compete with the primary task. The first CTA prioritizes uploading even when processing may be unavailable. | Prefer a stable value proposition and one dominant next action. Make animation optional/reduced-motion friendly. Use honest availability messaging and offer a working browse/practice path. |
| P2 | Account context | Permanent Sign Out occupies a primary navbar position; guest progress shows zeros without helping the user distinguish guest state from saved account progress. | Use a labeled profile menu for account actions. Show Sign in to save progress for guests, and a proper loading/error state when account progress cannot be retrieved. |

## Gated screens: source-review findings, not current live measurements

- **Labs:** base-architecture selector uses a non-wrapping flex row; verify it at 320/390/768px. Mutation selection relies on visual styling without an `aria-pressed` state. Dataset/batch/GPU labels are not associated with their controls. A shared error block is above both tools rather than beside the input/action that caused it. Use wrapping/select controls, programmatic labels, selected counts, local field errors, and a clear baseline/reset action. Recheck mobile results tables and result scrolling while signed in.
- **Comparison:** distinguish eligible analyzed architectures from catalog-only entries before submission. A missing analyzed paper should tell the user what to do next. Verify arrow-key operation and focus management of the custom combobox, not just mouse selection. Preserve visible selections and allow swapping sides.
- **Generated-paper workspace:** the existing pending/retry/low-confidence work should be assessed once a worker can finish a paper. Review all seven tabs at mobile widths; group them into Read, Explore and Build if the flat tab strip becomes cramped. Display task status on a persistent paper card so the user can leave the screen safely. Put uncertainty beside the affected blueprint/code rather than in a distant global notice.

Relevant implementation locations: `src/app/(protected)/architectures/[slug]/page.tsx`, `src/components/arch/ArchSidebar.tsx`, `src/app/(protected)/papers/PapersListClient.tsx`, `src/app/(protected)/dojo/[slug]/DojoEditor.tsx`, `src/components/AuthModal.tsx`, `src/app/(protected)/model-viz/ModelVizClient.tsx`, `src/components/model-viz/UploadZone.tsx`, and `src/app/(protected)/labs/LabsClient.tsx`.

## Spacing and component rules for the redesign

These are recommended design targets, not claims about existing implementation or universal accessibility requirements.

| Element | Proposed rule |
| --- | --- |
| Spacing scale | 4, 8, 12, 16, 24, 32, 48px; choose one deliberate value per relationship |
| Phone page gutters | 16–20px; use 24–32px on desktop |
| Card padding | 16px phone, 20–24px desktop |
| Card/list gaps | 12–16px for dense catalogs; 24px for distinct content groups |
| Label → field / helper | 6–8px; helper/error remains directly below its field |
| Related controls | 8–12px gap; 24–32px between unrelated groups |
| Primary button/input | 44–48px height; 14–16px text; consistent radius and focus ring |
| Icon-only touch control | At least 44×44px hit area, even if the icon is 16–20px |
| Article text | 16–18px, line-height 1.6–1.75; comfortable 65–75-character measure |
| Interface text | 14–16px; secondary metadata generally 12–13px with adequate contrast |
| Heading scale | One H1 per page; 28–32px phone page headings, 32–40px desktop; compact editor headings |
| Tabs | Clear active state plus keyboard semantics; wrap/group on phone rather than hiding actions |
| Status | Distinct loading, empty, error, disabled, success and unavailable states; never use the same blank panel for all |

## Implementation order and acceptance checks

1. **Responsive repairs:** architecture reader, paper cards, graph toolbar. At 320/390/768px, central content remains readable and every primary action is reachable; do not hide broken content with overflow clipping.
2. **Shared controls/readability:** buttons, inputs, focus, contrast, dialog, file selection, labels and icon names. Test keyboard-only operation and actual touch targets.
3. **Task-first layouts:** simplify Dojo discovery/editor, align library containers, reduce repeated headers and metadata before article content.
4. **Feedback and onboarding:** actionable errors, processing availability, resumable jobs, honest empty states, beginner entry point and demo loading.
5. **Polish:** consistent language, pluralization (`1 paper`, `1 problem`), table-of-contents numbering, study-time labels and optional motion.

Recheck at 320, 390, 768, 1024 and 1440px; use browser zoom as well as viewport resizing. Test signed-in and signed-out states, long titles, zero results, slow requests and failures. For dialogs, check keyboard entry/exit and return focus. For diagrams, check labels and controls without a mouse. The current review sampled 390 and 1440px only; the other breakpoints are acceptance targets for the implementation.
