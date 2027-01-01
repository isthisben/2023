# Additional test of Think on two commonsense tasks

This follow-up was proposed after seeing the first 200 results per task for the 9B edition. The two tasks below were selected because the 9B file was below the historical figures in that first analysis. The primary seven-task plan stays frozen. This follow-up cannot change its scores, coverage or count of higher results.

## What changes

Test the same 3.75 GB 9B HTML. Compare its original no-draft run against turning on the checkpoint's thinking template with greedy decoding and the same maximum draft allowance as the desktop UI. Use the same query, demonstration text, answer options, final letter selection and device. Keep both WinoGrande option orders and the same ten mixed HellaSwag demonstrations. No new examples, training, outside data, answer repair or tools are allowed.

The browser can spend at most 768 reasoning tokens per view. A closing thinking delimiter switches to the visible reply. On exhaustion or early termination before a closing delimiter, restart the query without the draft as in the app. Keep and count every restart. Use the highest next-token logit among the offered letters. WinoGrande sums aligned scores across both views. The browser records draft lengths and restarts, without saving draft text or intermediate reasoning tokens. Report time, draft counts, answer IDs, first-view and primary-policy scores and paired changes.

## New questions and stopping

Use the next 200 WinoGrande and HellaSwag IDs in the original deterministic hash order, ranks 201 through 400. Exclude the entire already-scored first 200. No labels beyond the original 200 were graded before the additional lock. The direct comparison uses exactly the same IDs from the original experiment. No outcome-based exclusions or restarts are permitted. Preflight every prompt with the thinking template so that no prompt is shortened to fit a draft.

The minimum is 200 per task. If the measured throughput permits completing a further 312 per task within the time budget for launch, extend both to 512 per task, ranks 201 through 712. The extension decision uses only runtime, outstanding primary coverage and remaining time. Report the latest shared completed stage regardless of direction. Treat this as a paired exploratory comparison on previously ungraded items. The primary runs take precedence. A sample here cannot establish the result on a whole split or on the private HellaSwag holdout.

## Reproduce

Use the 9B setup in the reproduction guide, including the primary preflight, in a fresh extraction. After the full 9B score receipts are present, run `node test/replay.mjs 9B` and `.venv/bin/python test/think.py prepare`. This reconstructs the extra label-free inputs and checks the existing secondary lock. Move any existing supplementary score files aside in the fresh copy. Run the same guarded browser as the primary experiment with `node test/generation.mjs 9B-think official wino-draft:200 hella-draft:200`, substituting the released common endpoint for 200. To regrade the delivered token IDs instead of rerunning inference, use `node test/trace.mjs restore 9B-think` before moving aside the supplementary scores and summary. Finish with `.venv/bin/python test/think.py grade`. This requires the primary comparison CSVs from the bundle. Aggregate conclusions remain separate.
