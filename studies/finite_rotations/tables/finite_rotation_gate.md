| gate item | criterion | measured | status |
|---|---|---|---|
| rigid-body rotation patch (x, y, z, skew; 0.5-3 rad) | strains, force, energy at round-off | max strain 1.2e-13, energy/(Eh) 1.8e-27, force/(Eh) 1.2e-14 | pass |
| objectivity: energy under a superposed 1 rad rotation | -> 0 under refinement | 2.6e-09 at n = 32, orders 3.86, 3.97, 3.99 (small model: 2.77) | pass |
| objectivity: body-frame response, rotated cantilever | difference -> discretisation level | ny=16: tip 4.6e-07, director 4.9e-07; ny=32: tip 4.9e-08, director 4.6e-08; ny=64: tip 4.5e-09, director 4.1e-09 | pass |
| constant curvature: roll-up to a full circle | converges to the circle | ny=12: |dx_tip|/L 2.7e-01; ny=24: |dx_tip|/L 3.0e-02; ny=48: |dx_tip|/L 1.8e-03; orders 3.15, 4.09 | pass |
| large-rotation cantilever, end shear (Sze et al. 2004) | tip u, w, rotation vs elastica | ny=10: w 6.5027 (err 2.9e-02), u -3.0880 (err 6.1e-02), rot 1.0971; ny=20: w 6.6849 (err 2.2e-03), u -3.2745 (err 4.5e-03), rot 1.1196; ny=40: w 6.6991 (err 8.0e-05), u -3.2887 (err 2.2e-04), rot 1.1211; ny=80: w 6.7001 (err 6.7e-05), u -3.2896 (err 7.0e-05), rot 1.1212; elastica w 6.6996, u -3.2894, rot 1.1212 | pass |
| spatial MMS, rotations to 1.3 rad | L2 order ~3, H1 order ~2 | e_u_L2 3.08, e_w_L2 3.18, e_theta_L2 3.17, e_w_H1 2.00, e_theta_H1 2.00 | pass |
| temporal MMS, director inertia, rho_inf 0.9 | order ~2 | e_w 2.01, e_theta 2.00, e_u 2.04 | pass |
| Newton: tangent directional-derivative (Taylor) test | slope 2 | slopes 2.000-2.009 | pass |
| Newton: residual reduction (quadratic) | quadratic convergence | 9.3e+01 -> 4.1e+02 -> 4.7e+01 -> 1.1e+01 -> 9.7e-01 -> 1.9e-02 -> 1.2e-05 | pass |
| transfer/work with finite rotations (0.5 rad rigid, 1 rad roll) | rigid: D at round-off; roll: O(h^2) | rigid max e_W 7.1e-15, max e_M (deformed) 1.2e-14; roll e_W 1.8e-07-2.0e-02 | pass |
| coupled run in the finite-rotation range (TODO 2 open item) | finite case completes with tip rotation > 0.5 rad | finite: completed, max tip rotation 0.750 rad; |w_finite - w_small|/|w_finite| = 4.06%, cum defect 2.0e-04 | pass |
| coupled smoke cases (small vs finite) | all complete; finite = small at small deflection | coupled_smoke/finite: completed, tip w 2.320e-04 m, cum defect 3.7e-05; coupled_smoke/small: completed, tip w 2.318e-04 m, cum defect 3.7e-05; coupled_flexible/finite: completed, tip w 7.979e-02 m, cum defect 1.0e-04; coupled_flexible/small: completed, tip w 7.984e-02 m, cum defect 1.0e-04 | pass |
