"""Exact linear propagation of a 2-D defect map to a fixed CT image-domain observer.

Image = slice average of N_SLICE rows, each reconstructed by rebinning + Hann FBP (ct.Scanner).
A fixed non-prewhitening template w acts on the image: t = w^T R M q, with M the defect correction
(same in all views). With a = R^T w the signal and variance need only channel-lag tables, so a
map is scored exactly (small-signal, Gaussian noise) without reconstructing it."""
import numpy as np, scipy.sparse as sp
from ct import Scanner, MU_WATER
SC = Scanner()
N_SLICE, MARGIN, L = 6, 12, 40
C0, C1 = 1200-350, 1200+350           # channels simulated (14 modules)
NCH = C1-C0
DZ = 0.33*595/1085.6                  # row pitch at isocentre (mm)
RADII = [0., 10., 20., 40., 60.]
DIAMS = [0.5, 1.0, 3.0]
N0 = 8.5e5                            # air counts per channel per view
R_WATER = 100.
DX, NP = 0.1, 64
FOCAL_ISO = 0.6*(1085.6-595)/1085.6   # 0.6 mm focal spot projected to isocentre
_s = SC.R*np.sin(SC.gam[C0:C1])
VAR = np.exp(MU_WATER*2*np.sqrt(np.clip(R_WATER**2-_s**2, 0, None)))/N0  # log-signal variance

def sphere_proj(r, diam):
    """(views, NCH, rows) line integrals per unit contrast (1/mm); sphere centred on slice and (r,0)."""
    nrow = N_SLICE+2*MARGIN
    z = (np.arange(nrow)-(nrow-1)/2)*DZ
    th = SC.beta[:, None]+SC.gam[None, C0:C1]-np.pi/2
    d = r*np.cos(th)-_s[None]
    ap, fo = (np.arange(3)-1)/3*SC.ds, (np.arange(5)-2)/5*FOCAL_ISO
    off = (ap[:, None]+fo[None]).ravel()
    out = np.zeros((SC.n_views, NCH, nrow), np.float32)
    R = diam/2
    for o in off:
        for dz in (np.arange(3)-1)/3*DZ:
            h2 = R*R-(z+dz)**2
            for k in np.flatnonzero(h2 > 0):
                out[:, :, k] += 2*np.sqrt(np.clip(h2[k]-(d+o)**2, 0, None))
    return out/(len(off)*3)

def roi_xy(r):
    c = (np.arange(NP)-(NP-1)/2)*DX
    X, Y = np.meshgrid(c+r, -c); return X.ravel(), Y.ravel()

def recon_roi(q_full, x, y):
    qf = SC.filt(SC.rebin(q_full)); s0 = SC.s[0]; img = np.zeros(x.size)
    for i, th in enumerate(SC.theta):
        t = (x*np.cos(th)+y*np.sin(th)-s0)/SC.ds; i0 = t.astype(int); w = t-i0
        img += (1-w)*qf[i][i0]+w*qf[i][i0+1]
    return img*np.pi/SC.n_theta/MU_WATER*1000

def adjoint(w, x, y):
    nS = len(SC.s); ap = np.zeros((SC.n_theta, nS)); s0 = SC.s[0]
    for i, th in enumerate(SC.theta):
        t = (x*np.cos(th)+y*np.sin(th)-s0)/SC.ds; i0 = t.astype(int); f = t-i0
        ap[i] = np.bincount(i0, w*(1-f), nS)+np.bincount(i0+1, w*f, nS)
    ap = SC.filt(ap*np.pi/SC.n_theta/MU_WATER*1000)
    th = SC.theta[:, None]; g = np.arcsin(SC.s[None]/SC.R)
    fb = np.mod(th-g+np.pi/2, 2*np.pi)/(2*np.pi/SC.n_views); fg = (g-SC.gam[0])/SC.dg
    b0 = np.floor(fb).astype(int); wb = fb-b0; g0 = np.clip(np.floor(fg).astype(int), 0, SC.n_ch-2)
    wg = np.clip(fg-g0, 0, 1); b0 %= SC.n_views; b1 = (b0+1) % SC.n_views
    g0 = np.broadcast_to(g0, fb.shape); wg = np.broadcast_to(wg, fb.shape)
    A = np.zeros(SC.n_views*SC.n_ch)
    for b, wbb in ((b0, 1-wb), (b1, wb)):
        for k, wgg in ((g0, 1-wg), (g0+1, wg)):
            A += np.bincount((b*SC.n_ch+k).ravel(), (ap*wbb*wgg).ravel(), A.size)
    return A.reshape(SC.n_views, SC.n_ch)

class Task:
    def __init__(s, r, diam):
        s.r, s.diam = r, diam
        S = sphere_proj(r, diam); sl = slice(MARGIN, MARGIN+N_SLICE)
        q = np.zeros((SC.n_views, SC.n_ch)); q[:, C0:C1] = S[:, :, sl].mean(2)
        x, y = roi_xy(r); img = recon_roi(q, x, y)
        w = img-img.mean(); s.w = w/np.linalg.norm(w)
        Af = adjoint(s.w, x, y); s.leak = float((Af**2).sum()-(Af[:, C0:C1]**2).sum())/float((Af**2).sum())
        A = Af[:, C0:C1]; s.A1 = A.sum(0)
        nrow = S.shape[2]
        s.G = np.zeros((NCH, 2*L+1, nrow)); s.K = np.zeros((NCH, 2*L+1))
        for j, lag in enumerate(range(-L, L+1)):
            c = np.arange(max(0, -lag), min(NCH, NCH-lag)); cc = c+lag
            s.K[c, j] = np.einsum('ij,ij->j', A[:, c], A[:, cc])
            s.G[c, j] = np.einsum('ij,ijk->jk', A[:, c], S[:, cc])
        s.u = 1/N_SLICE
        s.W = s.G[:, L, sl].T*s.u                # (slice row, ch): observer signal carried by each pixel
        s.d0 = s.W.sum(); s.W = s.W/s.d0
        s.v0 = s.u**2*N_SLICE*(VAR*s.K[:, L]).sum()
    def score(s, M, P):
        """M: csr (slice px, ext px); P = M diag(var) M^T (coo). Returns signal ratio, sd ratio."""
        cr, ce, re, dat = M
        sig = s.u*(dat*s.G[cr, ce-cr+L, re]).sum()
        pr, pc, pd = P
        var = s.u**2*(pd*s.K[pr, np.clip(pc-pr+L, 0, 2*L)]*(np.abs(pc-pr) <= L)).sum()
        return sig/s.d0, np.sqrt(var/s.v0)

def _near(bad, axis):
    """distance to nearest good pixel before/after along axis (large if none)."""
    n = bad.shape[axis]; idx = np.arange(n).reshape((-1, 1) if axis == 0 else (1, -1))
    a = np.maximum.accumulate(np.where(bad, -10**6, idx), axis)
    b = np.flip(np.minimum.accumulate(np.flip(np.where(bad, 10**6, idx), axis), axis), axis)
    return idx-a, b-idx

def correction(bad, z0, mode):
    """Correction operator for slice rows z0..z0+N_SLICE-1 of map bad (rows, NCH). mode 'row' or '2d'."""
    e0 = z0-MARGIN; ne = N_SLICE+2*MARGIN; sub = bad[e0:e0+ne]
    l, r = _near(sub, 1); u, d = _near(sub, 0)
    rr, cc = np.meshgrid(np.arange(MARGIN, MARGIN+N_SLICE), np.arange(NCH), indexing='ij')
    rr, cc = rr.ravel(), cc.ravel(); b = sub[rr, cc]; pid = np.arange(rr.size)
    I, Rw, Cw, D = [pid[~b]], [rr[~b]], [cc[~b]], [np.ones((~b).sum())]
    pb, rb, cb = pid[b], rr[b], cc[b]
    lb, rgb, ub, db = (q[rb, cb].astype(float) for q in (l, r, u, d))
    big = 10**5
    if mode == 'row':
        wl = np.where(lb > big, 0, np.where(rgb > big, 1, rgb/(lb+rgb))); ws = [(0, -lb, wl), (0, rgb, 1-wl)]
    else:   # inverse-square-distance weights of the up-to-four nearest good row/column neighbours
        i = [np.where(q > big, 0, 1/q**2) for q in (lb, rgb, ub, db)]; T = sum(i)
        ws = [(0, -lb, i[0]/T), (0, rgb, i[1]/T), (-ub, 0, i[2]/T), (db, 0, i[3]/T)]
    for dr, dc, w in ws:
        ok = w > 0
        I.append(pb[ok]); Rw.append((rb+dr)[ok].astype(int)); Cw.append((cb+dc)[ok].astype(int)); D.append(w[ok])
    I, Rw, Cw, D = map(np.concatenate, (I, Rw, Cw, D))
    M = sp.csr_matrix((D, (I, Rw*NCH+Cw)), shape=(rr.size, ne*NCH))
    P = (M.multiply(np.tile(VAR, ne)[None]).tocsr()@M.T).tocoo()
    gap = np.zeros(rr.size); gap[pb] = np.minimum(lb+rgb-1, 99)
    return (cc[I], Cw, Rw, D), (cc[P.row], cc[P.col], P.data), b.reshape(N_SLICE, NCH), gap.reshape(N_SLICE, NCH), M
