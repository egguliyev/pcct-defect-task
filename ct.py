"""Third-generation fan-beam CT chain: analytic projector, detector defects, masking, FBP.

Conventions: source at R(cos b, sin b); a ray at fan angle g has parallel coordinates
theta = b + g - pi/2 and s = R sin g. The detector rotates with the source, so a defect
in channel k is the same in every view and maps to a ring of radius R |sin g_k|.
"""
import numpy as np
from params import GEO

MU_WATER = 0.019  # 1/mm, water at ~70 keV effective energy (0.19 /cm)


def hu_to_mu(hu):
    return MU_WATER * (1.0 + hu / 1000.0)


class Scanner:
    def __init__(self, n_views=1440, geo=GEO):
        self.geo = geo
        self.R = geo.sid_mm
        self.n_ch = geo.n_mod * geo.n_pix
        self.dg = geo.pitch_mm / geo.sdd_mm
        self.gam = (np.arange(self.n_ch) - (self.n_ch - 1) / 2) * self.dg
        self.n_views = n_views
        self.beta = np.arange(n_views) * 2 * np.pi / n_views
        # parallel grid for rebinning
        self.n_theta = n_views // 2
        self.theta = np.arange(self.n_theta) * np.pi / self.n_theta
        self.ds = self.R * self.dg
        smax = self.R * np.sin(self.gam[-1])
        n_s = int(np.floor(smax / self.ds))
        self.s = np.arange(-n_s, n_s + 1) * self.ds
        self.fan_deg = np.degrees(self.gam[-1] - self.gam[0] + self.dg)

    # ---------- projection ----------
    def project_circles(self, circles):
        """Fan sinogram (n_views, n_ch) of line integrals for circles [(cx, cy, r, mu), ...]."""
        b = self.beta[:, None]
        g = self.gam[None, :]
        th = b + g - np.pi / 2
        s = self.R * np.sin(g)
        nx, ny = np.cos(th), np.sin(th)
        p = np.zeros((self.n_views, self.n_ch))
        for cx, cy, r, mu in circles:
            d = cx * nx + cy * ny - s
            p += mu * 2.0 * np.sqrt(np.clip(r * r - d * d, 0.0, None))
        return p

    # ---------- detector effects ----------
    def measure(self, p, n0, rng=None, ch_err=None, dead=None):
        """Measured line integrals. n0: air counts per channel per view (None = noise-free).
        ch_err: residual relative gain error per channel (uncorrected by calibration).
        dead: bool per channel, zero counts (clipped to 1 count / n0 -> large value)."""
        if n0 is None:
            q = p.copy()
        else:
            counts = rng.poisson(n0 * np.exp(-p)).astype(float)
            q = np.log(n0 / np.maximum(counts, 0.5))
        if ch_err is not None:
            q = q - np.log1p(ch_err)[None, :]
        if dead is not None and dead.any():
            q[:, dead] = np.log(2.0 * (n0 if n0 is not None else 1e5))
        return q

    @staticmethod
    def mask(q, flagged):
        """Replace flagged channels by linear interpolation from nearest good channels (in-plane)."""
        if not flagged.any():
            return q
        good = np.flatnonzero(~flagged)
        bad = np.flatnonzero(flagged)
        out = q.copy()
        # vectorised over views: interpolate each row
        lo_idx = np.searchsorted(good, bad) - 1
        hi_idx = lo_idx + 1
        lo_idx = np.clip(lo_idx, 0, len(good) - 1)
        hi_idx = np.clip(hi_idx, 0, len(good) - 1)
        g0, g1 = good[lo_idx], good[hi_idx]
        w = np.where(g1 != g0, (bad - g0) / np.where(g1 != g0, g1 - g0, 1), 0.0)
        out[:, bad] = (1 - w)[None, :] * q[:, g0] + w[None, :] * q[:, g1]
        return out

    # ---------- reconstruction ----------
    def rebin(self, q):
        """Fan (beta, gamma) -> parallel (theta, s) by bilinear interpolation."""
        th = self.theta[:, None]
        s = self.s[None, :]
        g = np.arcsin(s / self.R)
        b = np.mod(th - g + np.pi / 2, 2 * np.pi)
        fb = b / (2 * np.pi / self.n_views)
        fg = (g - self.gam[0]) / self.dg
        b0 = np.floor(fb).astype(int)
        wb = fb - b0
        g0 = np.clip(np.floor(fg).astype(int), 0, self.n_ch - 2)
        wg = np.clip(fg - g0, 0, 1)
        b0 %= self.n_views
        b1 = (b0 + 1) % self.n_views
        return ((1 - wb) * (1 - wg) * q[b0, g0] + (1 - wb) * wg * q[b0, g0 + 1]
                + wb * (1 - wg) * q[b1, g0] + wb * wg * q[b1, g0 + 1])

    def filt(self, sino, window="hann"):
        n = sino.shape[1]
        nfft = int(2 ** np.ceil(np.log2(2 * n)))
        # Ram-Lak in spatial domain (Kak & Slaney) -> exact discrete ramp
        k = np.arange(-(nfft // 2), nfft // 2)
        h = np.zeros(nfft)
        h[k == 0] = 1 / (4 * self.ds ** 2)
        odd = (k % 2) != 0
        h[odd] = -1 / (np.pi * k[odd] * self.ds) ** 2
        H = np.abs(np.fft.fft(np.fft.ifftshift(h))) * self.ds
        if window == "hann":
            f = np.fft.fftfreq(nfft)
            H = H * (0.5 + 0.5 * np.cos(2 * np.pi * f))
        F = np.fft.fft(sino, nfft, axis=1)
        return np.real(np.fft.ifft(F * H[None, :], axis=1))[:, :n]

    def backproject(self, qf, fov_mm, n_pix=512, centre=(0.0, 0.0)):
        dx = fov_mm / n_pix
        c = (np.arange(n_pix) - (n_pix - 1) / 2) * dx
        X, Y = np.meshgrid(c + centre[0], -c + centre[1])  # image row 0 at +y
        X = X.ravel().astype(np.float32)
        Y = Y.ravel().astype(np.float32)
        img = np.zeros(X.size, dtype=np.float64)
        s0 = self.s[0]
        for i, th in enumerate(self.theta):
            t = (X * np.cos(th) + Y * np.sin(th) - s0) / self.ds
            i0 = np.floor(t).astype(np.int32)
            w = t - i0
            np.clip(i0, 0, len(self.s) - 2, out=i0)
            row = qf[i]
            img += (1 - w) * row[i0] + w * row[i0 + 1]
        img *= np.pi / self.n_theta
        return img.reshape(n_pix, n_pix), dx

    def recon(self, q, fov_mm, n_pix=512, window="hann", centre=(0.0, 0.0)):
        mu, dx = self.backproject(self.filt(self.rebin(q), window), fov_mm, n_pix, centre)
        return 1000.0 * (mu / MU_WATER - 1.0), dx

    def ring_radius_mm(self, ch):
        return self.R * np.abs(np.sin(self.gam[ch]))
