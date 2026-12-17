# RepoMind maintenance record

RepoMind entered maintenance on December 17, 2026. Feature development is paused. Prioritize availability, security, and reproducible regressions in the existing repository Q&A experience.

## Final live release and verification

Render and Vercel were verified live on [merge commit a41dc27](https://github.com/Vihant06/GB/commit/a41dc27102a657847cbbe47d57406942956c745e). The frontend returned HTTP 200, and the backend health endpoint reported database readiness and the expected commit. [Frontend](https://repomind-staging.vercel.app/) · [Backend health](https://repomind-api-staging.onrender.com/health)

The final acceptance replay asked the six original prompts once, in order, in a fresh signed-in browser chat linked to [AttendenceManagement at ad48946](https://github.com/Vihant06/AttendenceManagement/tree/ad48946b5977499e9404695c182a87a80523d1cc). Latencies are approximate seconds from submission to visible completion. Ratings apply to these individual answers. Earlier live results are the browser comparison, and the [local replay artifact](backend/data/attendance-features-geofence-replay.json) records separate API timings.

| Prompt | Earlier live | Final live | Final quality | Observed result |
| --- | ---: | ---: | ---: | --- |
| `tell me about this` | 23.63 s | 4.33 s | 4/5 | Covered roles, Firebase, and geofencing. Two runtime write claims cited seed code. |
| `what are the features it have` | 35.76 s | 1.70 s | 5/5 | Covered class creation, bulk attendance, reports, and student self-check-in with implementation citations. |
| `explain backend of it` | 30.07 s | 22.43 s | 3/5 | Identified Firebase Auth and Firestore. Repeated collection writes, relied on seed code for some runtime claims, and left the rules cutoff ambiguous. |
| `explain it through repo` | 51.80 s | 2.16 s | 4/5 | Grouped the explanation and removed the duplicate write claim. Two citations still pointed to seed code. |
| `geofence?` | 6.35 s | 2.30 s | 5/5 | Traced the proximity check and gated check-in button through the attendance handler to Firestore. |
| `what is the geofence` | 27.92 s | 2.43 s | 5/5 | Defined the boundary and explained the full attendance write with implementation citations. |

All 20 distinct source links used the pinned repository revision. The two geofence responses cited the [in-range button](https://github.com/Vihant06/AttendenceManagement/blob/ad48946b5977499e9404695c182a87a80523d1cc/src/pages/student/StudentGeoMark.jsx#L173-L180), [attendance handler](https://github.com/Vihant06/AttendenceManagement/blob/ad48946b5977499e9404695c182a87a80523d1cc/src/pages/student/StudentGeoMark.jsx#L59-L62), and [Firestore write](https://github.com/Vihant06/AttendenceManagement/blob/ad48946b5977499e9404695c182a87a80523d1cc/src/services/firestoreService.js#L58-L66). Five answers completed in under five seconds in this run. This replay covers one repository and one conversation.

## Known limitations

- **Backend explanation.** The broad backend prompt still took about 22 seconds. It repeated collection writes and sometimes cited the seed script for behavior described as part of the runtime service. Seed data and application writes should be described separately. The checked-in Firestore rule stops allowing access under its date condition on May 29, 2026. That cutoff has passed. The active Firebase project's rules were outside the replay. [Seed script](https://github.com/Vihant06/AttendenceManagement/blob/ad48946b5977499e9404695c182a87a80523d1cc/src/scripts/seedFirestore.js#L162-L184) · [Runtime write](https://github.com/Vihant06/AttendenceManagement/blob/ad48946b5977499e9404695c182a87a80523d1cc/src/services/firestoreService.js#L58-L66) · [Checked-in rule](https://github.com/Vihant06/AttendenceManagement/blob/ad48946b5977499e9404695c182a87a80523d1cc/firestore.rules#L15)
- **Packaging writer.** The last recorded bounded attempt failed. It identified the ordinary `SpecifierSet.filter` → `filter_by_ranges` path but omitted the six requested outcomes and the citation covering `_ranges.py` lines 566–568. It finished in 43.872 seconds overall with zero retries and zero HTTP 429 responses. The retrieval evaluation recorded 95% recall at rank 5 and 100% at rank 10 across five Packaging cases. The writer failure remains open for claims about precise execution traces. [Writer result](backend/data/packaging-writer-one-attempt.json) · [Retrieval result](backend/data/packaging-retrieval-after.json)

## When to reopen work

Reopen work for security or availability issues, regressions in the six accepted attendance prompts, or a product decision to make precise execution tracing a release requirement. Track the backend answer's latency and citation attribution as known maintenance items.

This record uses completed checks. No tests, prompt replays, writer runs, or deployments were performed while preparing it.
