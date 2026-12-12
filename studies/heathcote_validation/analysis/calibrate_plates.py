"""Plate calibration: fit a one-mode base-excitation model (wet first frequency f_wet, damping zeta)
to Heathcote et al. (2008) Fig. 5(a) tip/root amplitude and Fig. 5(b) phase lag (data/), and scale the
preset E by (f_fit / f_preset)^2 (preset f_wet from the clamped-plate eigenproblem with added mass,
review/changes_validation.md sec. 6.4). Run from studies/heathcote_validation: python analysis/calibrate_plates.py"""
import numpy as np
from scipy.optimize import least_squares
U,C=0.30,0.10; PHI=1.566
ref={"Flexible":(2.7375,200e9,"flexible"),"Inflexible":(17.63,200e9,"inflexible_rods"),"HighFlex":(1.6756,70e9,"highly_flexible")}
def load(n): return np.loadtxt(f"data/{n}.csv",delimiter=",")
for p,(fref,Eref,name) in ref.items():
    a=load(f"Fig5(a)_{p}"); b=load(f"Fig5(b)_{p}")
    fa=a[:,0]*U/(np.pi*C); fb=b[:,0]*U/(np.pi*C)
    def H(f,fw,z):
        r=f/fw; return 1+PHI*r**2/(1-r**2+2j*z*r)
    def res(x):
        fw,z=x
        ra=(np.abs(H(fa,fw,z))-a[:,1])/0.02
        lag=-np.degrees(np.angle(H(fb,fw,z)))
        rb=(lag-b[:,1])/2.0
        return np.r_[ra,rb]
    s=least_squares(res,[fref,0.1],bounds=([0.3,0.0],[200,2]))
    fw,z=s.x
    J=s.jac; cov=np.linalg.inv(J.T@J)*np.sum(s.fun**2)/max(len(s.fun)-2,1); sd=np.sqrt(np.diag(cov))
    Ecal=Eref*(fw/fref)**2
    print(f"{p:10s} f_wet fit={fw:.3f}±{sd[0]:.3f} Hz zeta={z:.3f}±{sd[1]:.3f}  preset f_wet={fref} -> E_cal={Ecal:.3e} Pa (EI scale {(fw/fref)**2:.3f}), rms resid={np.sqrt(np.mean(s.fun**2)):.2f}")
    print("    kG, R_meas, R_fit:", [(round(k,2),round(r,3),round(abs(H(f,fw,z)),3)) for k,r,f in zip(a[::3,0],a[::3,1],fa[::3])])
    print("    kG, lag_meas, lag_fit:", [(round(k,2),round(l,1),round(-np.degrees(np.angle(H(f,fw,z))),1)) for k,l,f in zip(b[::3,0],b[::3,1],fb[::3])])
