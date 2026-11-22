## An Aeroelastic Solver Integrating Reformulated-Vortex-Particle and Finite-Element Methods across Non-Conforming Interfaces
### $\texttt{VarFlExI}$: Variable Fidelity Unsteady Flow – FEniCS Exchange Interface

Arxiv publication: 

This codebase implements **$\texttt{VarFlExI}$**, a partitioned framework that facilitates information exchange between variable-fidelity non-conforming interface solvers ($\texttt{FLOWUnsteady}$) and $\texttt{FEniCS}$ for unsteady bi-directionally coupled $\textit{FSI}$ simulations. Loads and displacements are exchanged through transfer operators built either from Wendland kernels (RBF) or from a common refinement mesh (CRM, optionally moment-constrained about the force-application line). The load and virtual-displacement operators are mutually adjoint, so the transfer conserves virtual work for the displacement field that the load operator itself defines. This does not guarantee conservation of energy across the interface, because the aerodynamic geometry is reconstructed by a separate operator and the coupling is explicit (staggered). The interface energy balance actually achieved (fluid force × motion of its application points vs. work done on the structure) is written per step to `coupling/interface_energy_history.csv`.

<img width="1084" height="565" alt="Screenshot from 2026-08-30 18-42-47" src="https://github.com/user-attachments/assets/c95eef81-2e2f-4ae7-a6c4-f92f189bae21" />
<img width="1018" height="416" alt="Screenshot from 2026-08-30 18-43-53" src="https://github.com/user-attachments/assets/be8b5697-d437-4b4d-97ae-6784b91a0f01" />

