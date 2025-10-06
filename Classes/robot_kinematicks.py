import numpy as np
from Functions.paramstore import ParamStore

class Kinematics(ParamStore):
    def __init__(self):
        super().__init__()

    def inverse_kinematics(self, x, Sign = "---", euler_degrees = False):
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

        # --- LEG 2 ---
        q21s, q22s = self.inverse_kinematics_leg(v2v, self.e2s)

        # --- LEG 3 ---
        q31s, q32s = self.inverse_kinematics_leg(v3v, self.e3s)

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

        return actuatorQ


    def differential_inverse_kinematics(self, r, dr,  Sign = "---", euler_degrees = False):
        """
            Differential IK for 3-RRR SPM (coaxial case).
            r  = [psi, theta, phi]           (Euler Z-Y-X)
            dr = [dpsi, dtheta, dphi]
            branch in {'+++','++-','+-+','+--','-++','-+-','--+','---'} selects tan-half roots per leg
            euler_degrees: if True, r is treated as degrees
            damp: optional damping in 1/h denominators (Tikhonov)
            return_extras: if True, also returns dict with Ja, ŵi, v̂i, h-values, thetas, discriminants
            geometry: dict to override geometry angles (deg):
                {'a1_deg':65, 'a2_deg':60, 'b1_deg':0, 'b2_deg':110, 'eta_deg':(0,240,120)}
            """

        r = np.asarray(r, dtype=float).reshape(3, )
        dr = np.asarray(dr, dtype=float).reshape(3, )
        if euler_degrees:
            r = np.deg2rad(r)


        # platform rotation Q = Rz(psi) Ry(theta) Rx(phi), upper unit vectors
        v1v , v2v , v3v = self.upperVectors(r)

        # inverse static kinematics
        actuatorQ = self.inverse_kinematics(r, Sign = Sign, euler_degrees = euler_degrees)
        actuatorQ = np.asarray(actuatorQ, dtype=float).reshape(3, )
        q1, q2, q3 = actuatorQ

        # middle unit vectors w
        w1v, w2v, w3v = self.middleVectors(actuatorQ)

        # E matrix: ω = E(ψ,θ) [dψ dθ dφ]^T   (Z-Y-X sequence)
        Em = self.jacobian_euler_rates(r)

        # Construct Jacobian matrix Ja
        Ja1, h11 = self.differantial_jac_row(Em, self.u1v, v1v, w1v)
        Ja2, h12 = self.differantial_jac_row(Em, self.u2v, v2v, w2v)
        Ja3, h13 = self.differantial_jac_row(Em, self.u3v, v3v, w3v)
        Ja = np.vstack([Ja1, Ja2, Ja3])  # 3x3
        actuatorQ_dot = Ja @ dr

        return actuatorQ_dot





    def upperVectors(self,x):

        x = np.asarray(x, dtype=float).reshape(3, )
        psi, theta, phi = x
        Qm = self.rot_z(psi) @ self.rot_y(theta) @ self.rot_x(phi)
        v1v = Qm @ self.v1v_int
        v2v = Qm @ self.v2v_int
        v3v = Qm @ self.v3v_int

        return v1v, v2v, v3v

    def middleVectors(self,actuators):

        actuators = np.asarray(actuators, dtype=float).reshape(3, )
        q1, q2, q3 = actuators

        # --- LEG 1 ---
        w1v = np.array([self.Se1s*(self.Sb1s*self.Ca1s+self.Cb1s*self.Sa1s*np.cos(q1)) - self.Ce1s*self.Sa1s*np.sin(q1),
                              self.Ce1s*(self.Sb1s*self.Ca1s+self.Cb1s*self.Sa1s*np.cos(q1)) + self.Se1s*self.Sa1s*np.sin(q1),
                              self.Sa1s*self.Sb1s*np.cos(q1) - self.Ca1s*self.Cb1s], dtype=float)

        # --- LEG 2 ---
        w2v = np.array([self.Se2s*(self.Sb1s*self.Ca1s+self.Cb1s*self.Sa1s*np.cos(q2)) - self.Ce2s*self.Sa1s*np.sin(q2),
                              self.Ce2s*(self.Sb1s*self.Ca1s+self.Cb1s*self.Sa1s*np.cos(q2)) + self.Se2s*self.Sa1s*np.sin(q2),
                              self.Sa1s*self.Sb1s*np.cos(q2) - self.Ca1s*self.Cb1s], dtype=float)

        # --- LEG 3 ---
        w3v = np.array([self.Se3s*(self.Sb1s*self.Ca1s+self.Cb1s*self.Sa1s*np.cos(q3)) - self.Ce3s*self.Sa1s*np.sin(q3),
                              self.Ce3s*(self.Sb1s*self.Ca1s+self.Cb1s*self.Sa1s*np.cos(q3)) + self.Se3s*self.Sa1s*np.sin(q3),
                              self.Sa1s*self.Sb1s*np.cos(q3) - self.Ca1s*self.Cb1s], dtype=float)


        return w1v, w2v, w3v

    def differantial_jac_row(self,Em, u, v, w, damp: float = 1e-8):
        P1 = np.cross(w, v)
        h1 = float(np.dot(P1, u))
        if damp > 0.0:
            inv_h1 = h1 / (h1*h1 + damp*damp)
        else:
            if abs(h1) < 1e-12:
                raise ZeroDivisionError("First-kind singularity: |h1| ~ 0.")
            inv_h1 = 1.0 / h1
        return inv_h1 * (P1 @ Em), h1


    def unitVector_at_pose(self, x, Sign = "---", euler_degrees = False):
        x = np.asarray(x, dtype=float).reshape(3,)
        if euler_degrees:
            x = np.deg2rad(x)
        psi, theta, phi = x



        # inverse kinematics
        actuators = self.inverse_kinematics(x, Sign, euler_degrees)

        v1v, v2v, v3v = self.upperVectors(x)
        w1v, w2v, w3v = self.middleVectors(actuators)

        u1v = self.u1v
        u2v = self.u2v
        u3v = self.u3v

        U = np.column_stack([u1v, u2v, u3v])
        W = np.column_stack([w1v, w2v, w3v])
        V = np.column_stack([v1v, v2v, v3v])

        return U, W, V, actuators




    def inverse_kinematics_leg(self, vector,eta):
        vx, vy, vz = vector
        A = (np.sin(self.a1s - self.b1s) * (np.sin(eta)*vx + np.cos(eta)*vy) +
             np.cos(self.a1s - self.b1s)*vz + np.cos(self.a2s))

        B = np.sin(self.a1s)*(np.cos(eta)*vx - np.sin(eta)*vy)

        C = (-np.sin(self.a1s + self.b1s)*(np.sin(eta)*vx + np.cos(eta)*vy) +
             np.cos(self.a1s + self.b1s)*vz + np.cos(self.a2s))

        D = B**2 - A*C

        T1 = (-B+np.sqrt(D))/(A)
        T2 = (-B-np.sqrt(D))/(A)

        theta1 = 2*np.arctan(T1)
        theta2 = 2*np.arctan(T2)

        return theta1, theta2



    # Utillities Functions
    @staticmethod
    def rot_x(theta, degrees: bool = False) -> np.ndarray:
        """3x3 rotation about X."""
        angle = np.deg2rad(theta) if degrees else theta
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1, 0, 0],
                         [0, c, -s],
                         [0, s, c]], dtype=float)

    @staticmethod
    def rot_y(theta, degrees: bool = False) -> np.ndarray:
        """3x3 rotation about Y."""
        angle = np.deg2rad(theta) if degrees else theta
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, 0, s],
                         [0, 1, 0],
                         [-s, 0, c]], dtype=float)

    @staticmethod
    def rot_z(theta, degrees: bool = False) -> np.ndarray:
        """3x3 rotation about Z."""
        angle = np.deg2rad(theta) if degrees else theta
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0],
                         [s, c, 0],
                         [0, 0, 1]], dtype=float)


    @staticmethod
    def jacobian_euler_rates(x):
        # E matrix: ω = E(ψ,θ) [dψ dθ dφ]^T   (Z-Y-X sequence)
        x = np.asarray(x, dtype=float).reshape(3, )
        psi, theta, phi = x
        Spsi, Cpsi = np.sin(psi), np.cos(psi)
        Steta, Cteta = np.sin(theta), np.cos(theta)
        Em = np.array([[0.0, -Spsi, Cpsi * Cteta],
                       [0.0, Cpsi, Spsi * Cteta],
                       [1.0, 0.0, -Steta]], dtype=float)

        return Em

