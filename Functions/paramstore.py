import numpy as np

class ParamStore:
    def __init__(self):
        dg2rd = np.pi/180
        rd2dg = 180/np.pi

        self.dg2rd = dg2rd
        self.rd2dg = rd2dg

        ########################################
        ## Geometric Parameters
        ########################################

        a1s, a2s = 65*dg2rd , 60*dg2rd
        b1s, b2s = 0 * dg2rd, 110 * dg2rd
        e1s, e2s, e3s = 0*dg2rd, 240*dg2rd, 120*dg2rd

        self.a1s = a1s
        self.a2s = a2s

        self.b1s = b1s
        self.b2s = b2s

        self.e1s = e1s
        self.e2s = e2s
        self.e3s = e3s

        Sa1s, Ca1s = np.sin(a1s), np.cos(a1s)
        Sb1s, Cb1s = np.sin(b1s), np.cos(b1s)
        Sb2s, Cb2s = np.sin(b2s), np.cos(b2s)
        Se1s, Ce1s = np.sin(e1s), np.cos(e1s)
        Se2s, Ce2s = np.sin(e2s), np.cos(e2s)
        Se3s, Ce3s = np.sin(e3s), np.cos(e3s)

        self.Sa1s = Sa1s
        self.Ca1s = Ca1s

        self.Sb1s = Sb1s
        self.Cb1s = Cb1s

        self.Sb2s = Sb2s
        self.Cb2s = Cb2s

        self.Se1s = Se1s
        self.Ce1s = Ce1s

        self.Se2s = Se2s
        self.Ce2s = Ce2s

        self.Se3s = Se3s
        self.Ce3s = Ce3s

        ########################################
        ## Unit Vectors Constants
        ########################################

        u1v = [Sb1s * Se1s, Sb1s * Ce1s, -Cb1s]
        u2v = [Sb1s * Se2s, Sb1s * Ce2s, -Cb1s]
        u3v = [Sb1s * Se3s, Sb1s * Ce3s, -Cb1s]

        v1v_int = [Sb2s * Se1s, Sb2s * Ce1s, Cb2s]
        v2v_int = [Sb2s * Se2s, Sb2s * Ce2s, Cb2s]
        v3v_int = [Sb2s * Se3s, Sb2s * Ce3s, Cb2s]

        self.u1v = u1v
        self.u2v = u2v
        self.u3v = u3v

        self.v1v_int = v1v_int
        self.v2v_int = v2v_int
        self.v3v_int = v3v_int




