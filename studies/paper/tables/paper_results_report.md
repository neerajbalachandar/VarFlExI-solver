# Paper results (paper)

| item                                                                    | status   | file                                  | note                                                                                                                 |
|:------------------------------------------------------------------------|:---------|:--------------------------------------|:---------------------------------------------------------------------------------------------------------------------|
| Table 3 (baseline)                                                      | written  | tables/table3_baseline.tex            |                                                                                                                      |
| Table 4 (work conservation)                                             | written  | tables/table4_work_conservation.tex   |                                                                                                                      |
| Table 4b (work defect under refinement)                                 | written  | tables/table4b_wc_refinement.tex      | copied from work_conservation/tables/wc_table2_refinement.tex                                                        |
| Table 4c (force-transfer consistency, MMS)                              | written  | tables/table4c_wc_consistency.tex     | copied from work_conservation/tables/wc_table4_consistency.tex                                                       |
| Table 4d (coupled interface energy balance)                             | written  | tables/table4d_wc_coupled.tex         | copied from work_conservation/tables/wc_table3_coupled.tex                                                           |
| Fig. 1 (interface: meshes, load map T_F, geometry map G)                | written  | figures/fig1_interface.pdf            | line_mccrm / CRM operators of coupling/utils on a 3x5 plate with 2 non-matching panels                               |
| Fig. 2 (staggered time step)                                            | written  | figures/fig2_time_step.pdf            | load_time_level extrapolated                                                                                         |
| Fig. 3 (work defect of the transfer operators, non-matching)            | written  | figures/fig3_work_conservation.pdf    |                                                                                                                      |
| Table 5 (Heathcote parameters)                                          | written  | tables/table5_heathcote.tex           |                                                                                                                      |
| Fig. 6 (Heathcote tip history, kG 1.82)                                 | written  | figures/fig6_heathcote_history.pdf    |                                                                                                                      |
| Fig. 7 (Heathcote a_tip/a_root and phase lag vs kG)                     | written  | figures/fig7_heathcote_sweep.pdf      |                                                                                                                      |
| Table 5b (Heathcote R and phase vs experiment)                          | written  | tables/table5b_heathcote_results.tex  |                                                                                                                      |
| Table 5c (Heathcote numerical checks)                                   | written  | tables/table5c_heathcote_numerics.tex |                                                                                                                      |
| Table 6 (time complexity)                                               | SKIPPED  |                                       | time_complexity set paper_table6 not run                                                                             |
| Fig. time complexity                                                    | SKIPPED  |                                       | time_complexity set paper_table6 not run                                                                             |
| Table 6b (cost exponents)                                               | SKIPPED  |                                       | scaling sets not run/analysed (time_complexity ./run.sh paper; --analyse-only)                                       |
| Table 7 (MMS observed orders)                                           | written  | tables/table7_mms_orders.tex          |                                                                                                                      |
| Fig. 4 (MMS components: plate space/time, transfer, rVPM space)         | written  | figures/fig4_mms_components.pdf       |                                                                                                                      |
| Fig. 5 (coupled MMS)                                                    | written  | figures/fig5_mms_coupled.pdf          | two-way and prescribed: line_mccrm; negative control and finite rotations: CRM                                       |
| Table 9 (Eulerian reconstruction)                                       | written  | tables/table9_reconstruction.tex      |                                                                                                                      |
| Table 10 (reconstruction grid refinement)                               | SKIPPED  |                                       | no data: the MMS does not save particle states, so the finer-grid check needs a new MMS hook (see RESULTS_STATUS.md) |
| Table 11 (MMS parameters)                                               | written  | tables/table11_mms_parameters.tex     |                                                                                                                      |
| Table 8 (Appendix A refinement levels)                                  | written  | tables/table8_sweeps.tex              |                                                                                                                      |
| Table A1 (convergence, observed order, GCI)                             | written  | tables/tableA1_convergence_gci.tex    |                                                                                                                      |
| Fig. A1 (convergence)                                                   | written  | figures/figA1_convergence.pdf         |                                                                                                                      |
| Fig. A2 (N_span solutions: tip deflection, C_L, spanwise C_l per level) | written  | figures/figA2_sweep_solutions.pdf     |                                                                                                                      |
| Table A2 (stiffness parameter study)                                    | SKIPPED  |                                       | set physical_stiffness not run                                                                                       |
| Fig. 6 (tip displacement vs dt)                                         | SKIPPED  |                                       | legacy paper_* sweep not run (replaced by Appendix A conv_* sets, revision plan item 23)                             |
| Fig. 7 (C_L and spanwise C_l vs dt)                                     | SKIPPED  |                                       | legacy paper_* sweep not run (replaced by Appendix A conv_* sets, revision plan item 23)                             |
| Fig. 8 (C_L and spanwise C_l vs N_span)                                 | SKIPPED  |                                       | legacy paper_* sweep not run (replaced by Appendix A conv_* sets, revision plan item 23)                             |
| Fig. 9 (C_L, C_D vs particles/step)                                     | SKIPPED  |                                       | legacy paper_* sweep not run (replaced by Appendix A conv_* sets, revision plan item 23)                             |
| Table 8b (legacy sweep QoIs)                                            | SKIPPED  |                                       | legacy paper_* sweep not run (replaced by Appendix A conv_* sets, revision plan item 23)                             |
| Table flutter (U-sweep)                                                 | written  | tables/table_flutter.tex              |                                                                                                                      |
| Fig. 8 (static divergence, U-sweep)                                     | written  | figures/fig8_divergence.pdf           |                                                                                                                      |
| Table finite-rotation gate                                              | written  | tables/table_finite_rotation_gate.tex | copied from finite_rotations/tables/finite_rotation_gate.tex                                                         |

## Figure files renamed in the figure revision

| old                                                        | new                                                    |
|:-----------------------------------------------------------|:-------------------------------------------------------|
| fig3_heathcote_tip_history                                 | fig6_heathcote_history                                 |
| fig4_heathcote_amplitude_ratio + fig4b_heathcote_phase_lag | fig7_heathcote_sweep                                   |
| fig5_mms (component panels)                                | fig4_mms_components                                    |
| fig5_mms (coupled panel) + fig5b_mms_finite                | fig5_mms_coupled                                       |
| fig_flutter                                                | fig8_divergence                                        |
| figA1_convergence (old layout)                             | figA1_convergence                                      |
| figA2_sweep_solutions (4x4 with insets)                    | figA2_sweep_solutions (N_span row only)                |
| (new)                                                      | fig1_interface, fig2_time_step, fig3_work_conservation |
