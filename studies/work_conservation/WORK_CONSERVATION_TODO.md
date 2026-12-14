# Work-conservation cleanup and publication gate

This file is the local action list for the work-conservation study.  The
coupled comparison is deliberately limited to these three pairs:

1. `CRM / CRM` - non-moment-conservative baseline.
2. `RBF / RBF` - Wendland-C2 conservative baseline.
3. `line_mccrm / CRM` - the current line-load MC-CRM_l implementation.

The old MC-CRM, MC-CRM+mu, and additional geometry-map combinations remain
useful **offline diagnostic controls**.  They are not required as coupled
cases and must not be described as part of an 8- or 9-pair campaign.

## Immediate corrections

- [ ] Fix the cumulative metric in `tables/wc_table3_coupled.tex` / paper
  Table 4d.  Its caption defines an absolute quantity,
  `abs(sum_k(W_f^k-W_s^k))/sum_k sum_a |F_a^k||Delta X_a^k|`, but the analysis
  writes the signed value.  Choose one definition, implement it consistently
  in `analysis/work_conservation_analysis.py`, the CSV, figure labels, and
  captions.  For a conservation-error magnitude, publish the absolute value;
  retain the signed cumulative defect only as a separately labelled diagnostic.
- [ ] Restore or rerun the raw histories for the three `operators` cases.
  The generated Table 4d reports 499 intervals, but
  `studies/work_conservation/results/` is absent, so the values cannot now be
  regenerated or audited.
- [ ] Re-run `./run.sh --analyse-only` from those raw histories and copy the
  resulting `wc_table3_coupled.tex` into the paper only after the metric fix.
- [ ] Remove the redundant generated `tables/coupled_operators.tex`, and stop
  `work_conservation_analysis.py` from regenerating it.  Keep
  `coupled_operators.csv` as the machine-readable data behind Table 4d.

## Documentation/configuration cleanup

- [ ] Make `README.md`, `run.sh`, `cases.yaml` comments, `studies/TODO.md`,
  `studies/COMMANDS.md`, `studies/STUDIES_OVERVIEW.md`, and
  `studies/RESULTS_INDEX.md` agree on the actual campaign: three cases,
  `n_span=80`, 50x150 plate, `dt=1e-3 s`, 0.5 s / 500 steps.
- [ ] Remove stale statements such as "8 pairs", "9 pairs", "1.5 s", "not run
  yet", and old port lists.  Do not remove the offline diagnostic operators
  from `operator_verification.py` or Tables 1, 2, and 4.
- [ ] Reconcile status wording: Table 4d currently exists as a populated,
  provisional copy, whereas paper/status files call it "TO RUN".  After raw
  results are available, mark it "reproduced"; until then, mark it
  "provisional / raw histories missing".

## Technical questions requiring an author decision

- [ ] Is the production pair to remain `line_mccrm / CRM`, or should it be
  `line_mccrm / trace`?  The latter is documented as recommended elsewhere,
  but has not had the Table-3 coupled campaign.  If it is the production
  choice, add it as a fourth coupled case or replace the line/CRM case, run it,
  and report that actual pair in Table 4d.
- [ ] Decide the exact paper claim.  Current evidence supports: "MC-CRM_l
  removes the legacy MC-CRM consistency plateau while conserving force and
  moment to round-off."  It does **not** yet support: "MC-CRM_l is uniformly
  more accurate than Wendland-C2 RBF."  The MMS table has lower raw response
  errors for RBF in the reported test, although both are second order.
- [ ] Decide whether the coupled record needs a refinement/time-window check
  before a convergence claim is made.  One mesh and 0.5 s establishes a
  coupled comparison, not coupled convergence.

I JUST WANT OUR FINAL VERSION ALONG WITH RBF, CRM TO REMAIN STRICTLY, others all and any results on them is trash.
## Evidence still required before publication

- [ ] Verify the three rerun cases have matching baseline/configuration,
  identical interval counts, and archived `interface_energy_history.csv` plus
  `coupling_history.csv`.
- [ ] Confirm that Table 4d's reported force/moment residuals use the intended
  physical force points and geometry map for each pair.
- [ ] Check Table 4d after the sign fix: compare median and maximum
  interval-work defect, absolute cumulative defect, mean `e_F`, mean `e_M`,
  and CP-geometry RMS without declaring a winner from one metric alone.
- [ ] Run an independent review of the derivation and ensure the manuscript
  says the no-transpose result is conditional: exact for the stated rigid
  modes and asymptotically second-order under its listed assumptions, not an
  unrestricted identity for arbitrary `T_F` and `G`.

## Current facts to preserve

- Legacy MC-CRM and MC-CRM+mu conserve resultant force/moment but plateau in
  the force-transfer MMS at approximately `4e-4`; adding the mixed-moment
  constraint does not cure this consistency failure.
- MC-CRM_l has second-order MMS response convergence on aligned and cut meshes
  and round-off resultant force/moment residuals in the offline checks.
- The old Shepard filter is retired and must not re-enter comparisons.
- The current Table 4d caption/number mismatch and missing raw result folder
  mean its displayed coupled values are not yet publication evidence.


CLEAN UP UNWANTED FILES IN THE WORK CONSERVATION FOLDER, THE MOST UPDATED ONES AND CONFIDENT ONES STAY. MAKE THE TABLE NAMES CLEAR INSTEAD OF 4A 4B 4C ETC ON WHAT THE TABLE IS. 