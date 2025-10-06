
import numpy as np
import matplotlib.pyplot as plt
from Classes.robot_kinematicks import Kinematics
# SIGNS = ('+++','++-','+-+','+--','-++','-+-','--+','---')
SIGNS = {'---'}

class WorkSpace(Kinematics):
    def __init__(self):
        Kinematics.__init__(self)

    def scan_workspace_euler(self,
                                   n_psi=36, n_theta=25, n_phi=36,
                                   psi_range=(-np.pi, np.pi),
                                   theta_range=(-np.pi/2, np.pi/2),
                                   phi_range=(-np.pi, np.pi),
                                   branches=("+++","++-","+-+","+--","-++","-+-","--+","---"),
                                   zeta_min=0.05,   # Fig. 9 caption mentions ζ(JIK) ≥ 0.05
                                   return_all=True):
        psi_vals   = np.linspace(*psi_range,   n_psi,   endpoint=False)
        theta_vals = np.linspace(*theta_range, n_theta, endpoint=True)
        phi_vals   = np.linspace(*phi_range,   n_phi,   endpoint=False)

        ok  = np.zeros((n_psi, n_theta, n_phi), dtype=bool)
        zed = np.zeros((n_psi, n_theta, n_phi), dtype=float)

        feasible_pts, meta = [], []
        for i, psi in enumerate(psi_vals):
            for j, th in enumerate(theta_vals):
                for k, ph in enumerate(phi_vals):
                    x = np.array([psi, th, ph])
                    best_z = -np.inf
                    best   = None
                    for sign in branches:
                        try:
                            dp = self.dexterity_value(x, Sign=sign)
                        except Exception:
                            continue
                        if dp["second_kind"]:
                            continue  # reject interior singularities
                        z = dp["zeta"]
                        if z >= zeta_min:
                            best_z = z
                            best   = {"pose": x, "Sign": sign, "zeta": z, "kappa": dp["kappa"]}
                    if best is not None:
                        ok[i,j,k]  = True
                        zed[i,j,k] = best["zeta"]
                        feasible_pts.append(x)
                        meta.append(best)

        feasible_pts = np.array(feasible_pts) if feasible_pts else np.empty((0,3))
        if not return_all:
            return feasible_pts, meta
        grid = {"psi": psi_vals, "theta": theta_vals, "phi": phi_vals, "ok": ok, "zeta": zed}
        return feasible_pts, meta, grid




    def compute_discriminants(self, x, Sign = "---", euler_degrees = False, joint_limits_rad = None):
        """
            Inverse kinematics for a 3-leg spherical parallel manipulator (your MATLAB SPMIK_Fcn).
            Parameters
            ----------
            x1 : array-like of length 3
                Euler angles [psi, theta, phi]. Uses Q = Rz(psi) * Ry(theta) * Rx(phi).
                Radians by default. Set euler_degrees=True if x1 is in degrees.
            SIGN : str
                SIGN in {'+++','++-','+-+','+--','-++','-+-','--+','---'}.
                e.g., '++-', same meaning as in your MATLAB switch.
            euler_degrees : bool
                If True, x1 is interpreted in degrees.

            Returns
            -------
            THETAv : np.ndarray shape (3,)
                Joint angles [theta1, theta2, theta3] in radians for the chosen branch.
            """
        x = np.asarray(x, dtype=float).reshape(3, )
        if euler_degrees:
            x = np.deg2rad(x)

        psi, theta, phi = x

        Qm = self.rot_z(psi) @ self.rot_y(theta) @ self.rot_x(phi)
        v1v = Qm @ self.v1v_int
        v2v = Qm @ self.v2v_int
        v3v = Qm @ self.v3v_int

        # --- LEG 1 ---
        q11s, q12s = self.inverse_kinematics_leg(v1v, self.e1s)
        D1 = self.leg_discriminant(v1v, self.e1s)

        # --- LEG 2 ---
        q21s, q22s = self.inverse_kinematics_leg(v2v, self.e2s)
        D2 = self.leg_discriminant(v2v, self.e2s)

        # --- LEG 3 ---
        q31s, q32s = self.inverse_kinematics_leg(v3v, self.e3s)
        D3 = self.leg_discriminant(v3v, self.e3s)

        sign = Sign.strip()
        match sign:
            case '+++':
                actuatorQ = np.array([q11s, q21s, q31s], dtype=float)
            case '++-':
                actuatorQ = np.array([q11s, q21s, q32s], dtype=float)
            case '+-+':
                actuatorQ = np.array([q11s, q22s, q31s], dtype=float)
            case '+--':
                actuatorQ = np.array([q11s, q22s, q32s], dtype=float)
            case '-++':
                actuatorQ = np.array([q12s, q21s, q31s], dtype=float)
            case '-+-':
                actuatorQ = np.array([q12s, q21s, q32s], dtype=float)
            case '--+':
                actuatorQ = np.array([q12s, q22s, q31s], dtype=float)
            case '---':
                actuatorQ = np.array([q12s, q22s, q32s], dtype=float)
            case _:
                raise ValueError("SIGN must be one of {'+++','++-','+-+','+--','-++','-+-','--+','---'}")

        Ds = np.array([D1, D2, D3], dtype=float)

        # feasibility: all discriminants nonnegative and within limits (if provided)
        feasible = bool(np.all(Ds >= 0.0))
        if feasible and joint_limits_rad is not None:
            feasible = feasible and self._within_limits(actuatorQ, joint_limits_rad)



        out = {
                "actuators": np.array(actuatorQ, dtype=float),
                "discriminants": Ds,
                "minD": float(np.min(Ds)),
                "feasible": feasible,
                "branch": sign
                }

        return out


    def leg_discriminant(self, vector, eta):
        vx, vy, vz = vector
        A = (np.sin(self.a1s - self.b1s) * (np.sin(eta)*vx + np.cos(eta)*vy) +
             np.cos(self.a1s - self.b1s)*vz + np.cos(self.a2s))

        B = np.sin(self.a1s)*(np.cos(eta)*vx - np.sin(eta)*vy)

        C = (-np.sin(self.a1s + self.b1s)*(np.sin(eta)*vx + np.cos(eta)*vy) +
             np.cos(self.a1s + self.b1s)*vz + np.cos(self.a2s))

        D = B**2 - A*C

        return D

        # ---------- NEW: dexterity metrics ----------


    def compute_Ja_Jacobian(self, x, Sign="---", euler_degrees=False):
        U, V, W, thetas = self.unitVector_at_pose(x, Sign=Sign, euler_degrees=euler_degrees)
        u1, u2, u3 = U[:, 0], U[:, 1], U[:, 2]
        v1, v2, v3 = V[:, 0], V[:, 1], V[:, 2]
        w1, w2, w3 = W[:, 0], W[:, 1], W[:, 2]

        # J1 rows: (ŵ_i × v̂_i)^T   (Eq. 4.18a)
        J1 = np.vstack([
            np.cross(w1, v1),
            np.cross(w2, v2),
            np.cross(w3, v3),
        ])

        # J2 diagonal: (ŵ_i × û_i)^T v̂_i   (Eq. 4.18b)
        h1 = float(np.dot(np.cross(w1, u1), v1))
        h2 = float(np.dot(np.cross(w2, u2), v2))
        h3 = float(np.dot(np.cross(w3, u3), v3))
        J2 = np.diag([h1, h2, h3])

        # First-kind singularity if any hi == 0;
        first_kind = (abs(h1) < 1e-12) or (abs(h2) < 1e-12) or (abs(h3) < 1e-12)
        # Second-kind if det(J1)==0
        second_kind = abs(np.linalg.det(J1)) < 1e-12

        if first_kind:
            raise ZeroDivisionError("First-kind singularity: (w×u)^T v = 0 for some leg.")
            # JIK = - J2^{-1} J1  (Eq. 4.20b)
        JIK = -np.linalg.inv(J2) @ J1
        D1 = self.leg_discriminant(v1, self.e1s)
        D2 = self.leg_discriminant(v2, self.e2s)
        D3 = self.leg_discriminant(v3, self.e3s)
        Ds = np.array([D1, D2, D3], dtype=float)

        return JIK, {"J1": J1, "J2": J2, "first_kind": first_kind,
                     "second_kind": second_kind, "thetas": thetas, "Discriminants": Ds}

    def dexterity_value(self, x, Sign="---", euler_degrees=False):
        JIK, info = self.compute_Ja_Jacobian(x, Sign=Sign, euler_degrees=euler_degrees)
        # κ = ||J|| * ||J^{-1}||  with the weighted norm
        nrmJ = self._weighted_norm(JIK)
        nrmJi = self._weighted_norm(np.linalg.inv(JIK))
        kappa = float(nrmJ * nrmJi)
        zeta = 0.0 if not np.isfinite(kappa) or kappa <= 0 else 1.0 / kappa
        return {"kappa": kappa, "zeta": zeta, **info}

    # ----------------- PLOTTING: 2D slice -----------------
    def plot_workspace_zeta_slice(self, grid,
                                  fixed_axis='psi', value_deg=0.0,
                                  vmin=0.0, vmax=1.0,
                                  title=None, show=True, save_path=None, cmap='viridis'):
        """
        2D heatmap slice of the paper's condition index zeta (1/kappa).

        Parameters
        ----------
        grid : dict from scan_workspace_euler_paper(..., return_all=True)
               keys: 'psi','theta','phi','ok','zeta'
        fixed_axis : {'psi','theta','phi'}  -> which axis to fix
        value_deg  : float  -> slice value (deg) on that axis (nearest grid value is used)
        vmin, vmax : float  -> color bar limits for zeta
        cmap       : str    -> matplotlib colormap
        """

        psi = np.asarray(grid['psi'])
        psi_deg = np.rad2deg(psi)
        theta = np.asarray(grid['theta'])
        theta_deg = np.rad2deg(theta)
        phi = np.asarray(grid['phi'])
        phi_deg = np.rad2deg(phi)
        ok = np.asarray(grid['ok'])
        zeta = np.asarray(grid['zeta'])

        def nearest_idx(arr_deg, val_deg):
            return int(np.argmin(np.abs(arr_deg - val_deg)))

        if fixed_axis == 'theta':
            j = nearest_idx(theta_deg, value_deg)
            data = zeta[:, j, :].T
            mask = ok[:, j, :].T
            xvals, yvals = psi_deg, phi_deg
            xlabel, ylabel = r'$\psi$ [deg]', r'$\phi$ [deg]'
        elif fixed_axis == 'psi':
            i = nearest_idx(psi_deg, value_deg)
            data = zeta[i, :, :].T
            mask = ok[i, :, :].T
            xvals, yvals = theta_deg, phi_deg
            xlabel, ylabel = r'$\theta$ [deg]', r'$\phi$ [deg]'
        elif fixed_axis == 'phi':
            k = nearest_idx(phi_deg, value_deg)
            data = zeta[:, :, k].T
            mask = ok[:, :, k].T
            xvals, yvals = psi_deg, theta_deg
            xlabel, ylabel = r'$\psi$ [deg]', r'$\theta$ [deg]'
        else:
            raise ValueError("fixed_axis must be 'psi', 'theta', or 'phi'")

        img = data.copy().astype(float)
        img[~mask] = np.nan  # hide non-feasible (or below zeta_min) cells

        fig, ax = plt.subplots()
        extent = [xvals.min(), xvals.max(), yvals.min(), yvals.max()]
        im = ax.imshow(img, origin='lower', extent=extent, aspect='auto',
                       vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_xlabel(xlabel);
        ax.set_ylabel(ylabel)
        ax.set_title(title or f'Workspace slice (fix {fixed_axis}={value_deg:.1f}°), zeta')
        cbar = plt.colorbar(im, ax=ax);
        cbar.set_label(r'$\zeta = 1/\kappa$')

        if save_path: plt.savefig(save_path, bbox_inches='tight', dpi=150)
        if show: plt.show()
        return fig, ax

    def plot_workspace_zeta_scatter(self, grid,
                                    zeta_min=None, sample=1,
                                    title=None, show=True, save_path=None):
        """
        3D scatter of feasible orientations colored by zeta.

        Parameters
        ----------
        grid : dict from scan_workspace_euler_paper(..., return_all=True)
        zeta_min : float or None -> if set, only plot cells with zeta >= zeta_min
                                    (on top of grid['ok'] mask)
        sample : int -> subsample factor (plot every 'sample'-th point)
        """
        psi = np.asarray(grid['psi']);
        psi_deg = np.rad2deg(psi)
        theta = np.asarray(grid['theta']);
        theta_deg = np.rad2deg(theta)
        phi = np.asarray(grid['phi']);
        phi_deg = np.rad2deg(phi)
        ok = np.asarray(grid['ok'])
        zeta = np.asarray(grid['zeta'])

        mask = ok.copy()
        if zeta_min is not None:
            mask &= (zeta >= zeta_min)

        idxs = np.where(mask)
        if idxs[0].size == 0:
            raise ValueError("No points to plot with current filters (ok/zeta_min).")

        sel = slice(None, None, sample)
        ii, jj, kk = idxs[0][sel], idxs[1][sel], idxs[2][sel]

        x = psi_deg[ii]
        y = theta_deg[jj]
        z = phi_deg[kk]
        c = zeta[ii, jj, kk]

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(x, y, z, s=6, c=c)
        cbar = plt.colorbar(sc, ax=ax, pad=0.1);
        cbar.set_label(r'$\zeta$')
        ax.set_xlabel(r'$\psi$ [deg]');
        ax.set_ylabel(r'$\theta$ [deg]');
        ax.set_zlabel(r'$\phi$ [deg]')
        ax.set_title(title or 'Workspace (paper metric, zeta color)')

        if save_path: plt.savefig(save_path, bbox_inches='tight', dpi=150)
        if show: plt.show()
        return fig, ax

    # -------- helpers --------
    @staticmethod
    def _within_limits(q, limits_rad):
        """limits_rad: iterable of (lo,hi) per joint, radians."""
        return all(lo <= qi <= hi for qi, (lo, hi) in zip(q, limits_rad))


    @staticmethod
    def _weighted_norm(J):
        n = J.shape[0]
        # ||J|| = sqrt(tr(J^T * (I/n) * J)) = ||J||_F / sqrt(n)
        return np.linalg.norm(J, ord='fro') / np.sqrt(n)