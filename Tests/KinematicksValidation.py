
import numpy as np
from Classes.robot_kinematicks import Kinematics
from Classes.robot_workspace import WorkSpace

spm_kin = Kinematics()
spm_ws = WorkSpace()



# 1) Dexterity at a single pose
x = [0.3, -0.1, 0.2]


# get grid with condition numbers
limits = [(-np.deg2rad(110), np.deg2rad(110))]*3
pts, meta, grid = spm_ws.scan_workspace_euler(
    n_psi=50, n_theta=50, n_phi=50,
    branches=("---",))
print("dexterous orientations:", len(pts))
# grid["cond2"] now contains the best-branch condition number per cell

# 1) plot a theta slice at 0 deg, showing condition numbers
spm_ws.plot_workspace_zeta_slice(grid, fixed_axis='psi', value_deg=0.0, vmin=0.0, vmax=1.0)