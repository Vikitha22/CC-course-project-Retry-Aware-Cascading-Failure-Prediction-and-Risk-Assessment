# Related work and gap validation (week 1)

Checked 14 Dec 2026 by web search. "Verified" means the paper exists with the stated ID, title and topic. It does not mean I read it fully. Items I did not check are listed at the end.

## 1. Citation check

| Ref | Result |
|-----|--------|
| [6] TopoEvo, arXiv:2605.15611 | Verified (15 May 2026). Topology-aware multi-agent RCA. Its judge agent checks hypotheses for propagation consistency, which is relevant to Gap 3. |
| [7] Stalled, Biased, and Confused, arXiv:2601.22208 | Verified. Published at FORGE 2026 (doi:10.1145/3793655.3793732). Add the venue to the reference. |
| [8] Formal Analysis of Metastable Failures, arXiv:2510.03551 | Verified. Retry storms in request-response systems, queueing and CTMC analysis. |
| [9] Retry Amplification in Distributed Systems, arXiv:2608.25403 | Verified (26 Aug 2026). **Close to your eq. (4); see section 2.** Authors are independent researchers. |
| [10] RetryGuard, arXiv:2511.23278 | Verified. Tavori, Bremler-Barr, Levy, Lavi. A retry-control mechanism, not a risk predictor. |
| [1] AIOpsLab, arXiv:2501.06706 | ID confirmed only through a third-party cross-reference. Check the MLSys 2025 venue yourself. |

## 2. Overlaps found (must be cited and distinguished)

1. **[9] defines a Retry Amplification Factor** for a service with load, capacity and independent failure probability `p`. For one tier with retry limit `n` it is the same geometric sum as your `A(p, r)`. Your contribution is not the amplification factor. State it as the load-dependent failure probability `φ(λ/μ)`, the fixed point across the call graph, the spectral stability margin `m(s)`, headroom `s*`, and its use for a specific change under test. Cite [9] for `A(p, r)`.
2. **Collina, Maraschi and Pirini, "Evaluating the Risk of Changes in a Microservices Architecture", arXiv:2309.06238.** This is the nearest prior art for Gap 1. It gives a traffic-weighted risk index for breaking API changes from call counts. It has no load or retry dependence, no failure-probability estimation, and no decision rule. Add it to related work and say how you differ.
3. **OpsCortex, arXiv:2606.20758 (independent prototype).** It derives root cause deterministically and uses the LLM only to explain. That overlaps with the idea in Gap 3 of keeping the LLM away from the numbers, though for post-failure RCA. Narrow Gap 3 to "release decisions, with a verifier that checks explanations against model output".
4. **Prioritizing Microservice Requests via Retries, arXiv:2610.20567.** It uses traffic equations and the spectral radius of a routing matrix. Read it before claiming novelty for the spectral-margin idea.
5. **Krasnovsky and Zorkin, arXiv:2506.11176.** Monte Carlo fault injection on a static dependency graph to predict resilience. Related to Gaps 2 and 5.

## 3. Gap status

| Gap | Status | What to change |
|-----|--------|----------------|
| 1. Pre-release risk of a specific change | Plausible, narrower than written. Industry tools (Harness and others) predict deployment risk from history and metadata. Collina et al. do a static traffic-weighted index. | Say "probability estimated from early test traffic at several scales, with uncertainty". |
| 2. Load- and retry-blind impact | Partly covered. [9] models retry amplification and [8] analyses retry storms formally. | Claim traffic-dependent weights, the stability margin, and headroom `s*`, not amplification itself. |
| 3. Unverified agent decisions | Narrower than written (see overlap 3). | Restrict to release decisions with deterministic verification. |
| 4. Test budget under uncertainty | Not searched. | Search before claiming. |
| 5. Evaluation of change-level risk | Not searched beyond the items above. | Search before claiming. |

## 4. Not yet checked

- References [2], [3], [4], [5]. Verify title, venue and year. [4] has no ID or venue in the proposal.
- Gaps 4 and 5. Suggested queries: "uncertainty-driven test selection canary release Bayesian", "benchmark change-level risk microservice out-of-model scenarios".
- Whether Istio, Linkerd or Kayenta document retry-budget behaviour that your model should match.
