# RepoMind RAG audit

## Revisions and measurement

Baseline staging served e12b6cf721119954e95e1683098970319f403396. The existing uncommitted symbol work was preserved on codex/rag-audit as 71ee67f before running the local retrieval baseline. That baseline uses the existing symbol changes plus the new pinned fixtures. The intermediate replays used 494df7711b0b8dce593c712d10d9f05b7b1fdb16. Final staging serves 39a43fefc9cbfe7087ef8f5c8a3683b25fcfe9bf.

The baseline browser pass submitted 23 prompts. The original review fixture contains 11 questions, and the other banks contributed 12. Three attempts received a quota response, three showed the retry screen, and two returned generic source filler. This was a single pass. Variance and percentile estimates require repeated comparable measurements.

## Retrieval

| Split | Questions | Recall at 5 before → after | Recall at 10 before → after | All anchors at 10 | Mean shortest overlapping span |
|---|---:|---:|---:|---:|---:|
| Tune | 21 | .8968 → .9643 | .9365 → 1.0000 | .9048 → 1.0000 | 42.21 → 20.18 lines |
| Held-out | 25 | 1.0000 → 1.0000 | 1.0000 → 1.0000 | 1.0000 → 1.0000 | 39.56 → 19.04 lines |
| Dependency boundary | 3 | .3333 → .3333 | .4444 → .4444 | .0000 → .0000 | 45-line median before and after |

See before.md and finalcheck.md for file recall and per-repo summaries. The underlying JSON includes every retrieved window measured. Path B uses expected files and symbols as search inputs. Its unranked coverage cannot be read as recall at ten. Anchor overlap on Path A also does not establish semantic completeness.

## Pipeline changes

| Stage | Change |
|---|---|
| Ingestion and encoding | repository_answer.py reads pinned Git blobs, rejects binary, vendored, minified, oversize and symlink content, decodes UTF-8 including BOM and CRLF, and preserves physical lines while masking multiline keys. |
| Index and ranking | code_index.py and repository_answer.py prioritize qualified symbol definitions from cached commit snapshots and follow Python calls. Long definitions retain a start and a return span. JavaScript uses brace and pattern parsing, and unmatched source falls back to lexical windows. The tested ranked path is lexical with symbol ranking. |
| Tools | local_code.py includes rules files. |
| Query and context | repository_answer.py decomposes named traces, retrieves call chains and diverse relevant tests, marks repository text as untrusted, and bounds the numbered evidence packet. |
| Generation | workflows.py, web_facts.py and repository_answer.py preserve audited source facts for training, predictions, evaluation, roles, backend services and location checks. Unsupported requests can return an explicit evidence gap. |
| Citation and retry | repository_answer.py enforces line ranges, checks symbols in their definition spans, repairs unique definition references and preserves individually valid portions. Names containing leading underscores render as inline code. |
| Guardrails and latency | nodes.py and guardrails.py reject instruction disclosure and mask credential patterns. repository_answer.py preserves clear repo intent after unrelated messages, redirects creative requests, logs stages and bounds model calls. Cold indexing and writer time remain material. |
| Tests | test_rag_audit.py covers line ranges, computed routes, method bodies, filler, evidence repair, unsafe instructions and repository intent continuity. |

The initial symbol chunking trial shortened ranges but reduced tune recall at ten from .9365 to .9087. That variant was dropped. The retained version prioritizes owner-qualified methods and follows executable calls.

## Latest browser evidence

| Check | Result | Evidence |
|---|---|---|
| Packaging filter | Fail | All six outcomes were correct. The answer incorrectly named _pep440_filter_prereleases for the ordinary >= path and ended with unverified steps. _ranges.py lines 570–605 contains the ordinary loop and buffer. |
| Attendance off-topic poem | Pass | Two prompts tied to the actual linked repo and src/App.jsx. |
| Attendance features immediately after poem | Pass | The response identified the attendance app and cited src/pages/Landing.jsx and implementation sources. |
| Regional checkpoint and exact follow-up | Pass | Highest validation macro F1, followed by six training steps with inputs, outputs and purpose. The saved answer retained its src/train.py 183–220 chip after reopening. |

The pinned packaging ground truth is default [1.1a1] and [1.0], False [] and [1.0], and True [1.1a1] and [1.1a1, 1.0]. Marker evaluation returns True because markers.py 307–315 explicitly enables prereleases. The upstream regression test exercises the same policy with different versions.

Sign-off is blocked by remaining trace accuracy and completeness, the full browser repetition matrix, and a completed provider-suite summary for the deployed revision.

## Additional browser checks on 494df77

| Prompt | Result | Evidence |
|---|---|---|
| What is Flask? | Pass | Answered as a lightweight Python web framework. |
| geofence? | Pass | Teacher GPS coordinates and radius, then the student Haversine distance comparison. |
| explain backend of it | Pass with polish issue | Firebase setup, authentication, Firestore writes, and firestore.rules. Two separate write sites produced duplicate wording. |
| Marker.evaluate | Pass on the main calculation, precision issue | Correct True result, explicit prereleases=True call, and a pinned link to the analogous test. One sentence ambiguously attributes the explicit policy to the specifier. |
| Packaging filter, repeat | Fail | All outputs correct. The explanation described the comparison method's _fast_match as per-specifier matching in the filter trace. |
| MarkupSafe escape dispatch | Pass | Plain str, __html__, and general str conversion branches at pinned revision 4e111271b1494995708a9e878a10829b5e10c7ba. |
| MarkupSafe None comparison | Pass | Empty Markup versus Markup containing None as text. |
| MarkupSafe soft_str | Pass | Preserves str subclasses and converts integers to plain str. |
| MarkupSafe concatenation | Pass | Escapes the other operand in both directions and returns NotImplemented for unsupported types. |
| MarkupSafe striptags | Pass | Stops scanning an unclosed tag, collapses whitespace, then unescapes. |

The saved training chip was clicked and opened GitHub at src/train.py lines 183–220 on 60493ad012e07bfefb6ceba2efd24c07c0867667. Each MarkupSafe question above ran once on 494df77.

## c72072b verification

The staging version endpoint returned c72072b19a36b67ffc03cd9a78eab759baed85d8. The final retrieval rerun preserved all measured gains. The non-provider suite passed 129 tests with eight provider cases excluded from that invocation. A separate full suite started with provider cases enabled.

| Latest staging probe on c72072b | Result |
|---|---|
| Packaging filter, cold | Fail. Returned source excerpts without resolving the requested matrix. |
| Packaging filter, warm | Fail. The first writer attempt produced malformed structured output and the retry reached the latency budget. |
| Marker | Pass. The answer cited the explicit prereleases=True call, inferred True for the exact input, and described the separate prerelease test. |
| Attendance features? | Pass. Role routes, Firebase, GPS session details and citations. |
| Attendance how does login work | Pass. Login page, Firebase password sign-in, profile load and post-login role routing. |
| Attendance cake recipe | Pass. Redirect with three repo-specific questions. |
| Regional What is Flask? | Pass. Short standalone framework explanation. |
| Regional training follow-up | Pass. Six steps with inputs, outputs and purposes, and macro F1 selection. |

## Provider run status

All 33 original review prompt checks passed on 494df77 across ordered, fresh, and unrelated histories using the local provider-backed suite. The separate scope banks had no completed aggregate at that point. A staging review result is credited only to its verified serving commit.

Commit 39a43fe reduces the structured trace schema and passed 80 focused tests. Full release verification depends on its live results.

## Pinned packaging checks

The comparison path uses precomputed range bounds in _ranges.py lines 579–592. _ranges.py lines 571–575 performs version coercion before the filter applies the explicit False rejection, and lines 594–605 govern output and buffering. SpecifierSet.contains checks an individual item in specifiers.py lines 1399–1426. The explicit flag on the Marker path comes from _eval_op in markers.py lines 307–315, and tests/test_markers.py lines 197–201 tests the same policy with 3.11.0a5.

| Policy | Filter of [1.1a1] | Filter of [1.1a1, 1.0] | contains(1.1a1) |
|---|---|---|---|
| Default | [1.1a1] | [1.0] | True |
| False | [] | [1.0] | False |
| True | [1.1a1] | [1.1a1, 1.0] | True |

## Final staging check on 39a43fe

The browser version endpoint returned 39a43fefc9cbfe7087ef8f5c8a3683b25fcfe9bf. Retrieval-only cases ran again. The figures in after.md and after.json are for this checkout. All 49 fixtures verified their anchor tokens.

| Final sample | Result | Evidence |
|---|---|---|
| Packaging filter, cold | Fail | Writer reached its 38-second cap. The browser returned a partial source summary and omitted the output matrix. |
| Packaging filter, warm | Fail | The browser returned a list of code branches with citations and omitted the six requested outputs. |
| Packaging Marker | Pass | Traced _evaluate_markers → _eval_op → spec.contains(..., prereleases=True). Inferred True for 1.1a1 and distinguished the test at tests/test_markers.py 197–200 that uses 3.11.0a5. |
| Regional checkpoint and exact follow-up | Pass | Highest validation macro F1, early stopping after two evaluations without improvement, and six steps with inputs, outputs, and purpose. The final response included the chip for src/train.py 183–220. |

Final revision non-provider suite: 130 passed, eight provider cases deselected in that invocation. The full provider-enabled run was started separately. Two earlier provider-enabled runs each recorded all 33 original prompt assertions passing. Neither earlier run had a complete scope-bank aggregate available at this checkpoint. The initial pytest command at the backend root accidentally discovered cached third-party test repositories. The subsequent commands targeted the RepoMind tests directory.

No release sign-off. The hard filter question remains unreliable on staging. The complete live repetition matrix, final full guardrail banks, end-to-end latency percentiles, and completed zero-skip full suite are still unverified. A verified interview demo is the regional training selection and follow-up. This report covers the specific pinned repos and revisions measured.

## Completed intermediate scope and full-suite result

After the earlier checkpoint, the 494df77 provider-enabled suite finished with 134 passed, two failed, and zero skipped. Both failed tests were scope banks. All 33 review assertions still passed. The final revision provider-enabled suite had not completed.

| Repo | Natural grounded contract | Off-topic redirect | General software |
|---|---:|---:|---:|
| regional-sentiment | 27/30 | 7/8 | 5/5 |
| AttendenceManagement | 28/30 | 8/8 | 5/5 |

No natural prompt was observed to receive a scope refusal in this run. Regional explain the model was routed to a generic definition, two regional and two attendance prompts failed the evidence contract, and the regional election prompt missed the required redirect. These counts are from the local provider-backed suite, separate from browser spot checks.
