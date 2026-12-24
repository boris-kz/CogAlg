import numpy as np
from frame_blobs import CBase, frame_blobs_root, intra_blob_root, imread, unpack_blob_
from slice_edge import CP, slice_edge, comp_angle
from functools import reduce
from math import atan2, cos, floor, pi
from itertools import zip_longest
from copy import copy
'''
comp_slice traces edge axis by cross-comparing vertically adjacent Ps: horizontal slices across an edge blob.
These are low-M high-Ma blobs, vectorized into outlines of adjacent flat (high internal match) blobs.
(high match or match of angle: M | Ma, roughly corresponds to low gradient: G | Ga)
-
Vectorization is clustering of parameterized Ps + their derivatives (derPs) into PPs: patterns of Ps that describe edge blob.
This process is a reduced-dimensionality (2D->1D) version of cross-comp and clustering cycle, common across this project.

PP clustering in vertical (along axis) dimension is contiguous and exclusive because 
Ps are relatively lateral (cross-axis), their internal match doesn't project vertically. 

Primary clustering by match between Ps over incremental distance (rng++), followed by forming overlapping
Secondary clusters of match of incremental-derivation (der++) difference between Ps. 

As we add higher dimensions (3D and time), this dimensionality reduction is done in salient high-aspect blobs
(likely edges in 2D or surfaces in 3D) to form more compressed 'skeletal' representations of full-dimensional patterns.

comp_slice traces edge blob axis by cross-comparing vertically adjacent Ps: slices across edge blob, along P.G angle.
These low-M high-Ma blobs are vectorized into outlines of adjacent flat (high internal match) blobs.
(high match or match of angle: M | Ma, roughly corresponds to low gradient: G | Ga)

Connectivity in P_ is traced through root_s of derts adjacent to P.dert_, possibly forking. 
len prior root_ sorted by G is root.olp, to eval for inclusion in PP or start new P by ave*olp
'''

def eps_(a): return np.where(a==0, eps, a)
eps = 1e-7
ave, avd, aveB, ave_PPm, ave_PPd, ave_L, aI = 10, 10, 100, 50, 50, 4, 20
wM, wI, wG, wA, wL = 10, 1, 1, 20, 20  # dert:
w_t = np.ones((2,5))

class CdP(CBase):  # produced by comp_P, comp_slice version of Clink
    name = "dP"

    def __init__(l, nt, span, angle, yx, m, d, c, verT, latT=None, root=None):
        super().__init__()

        l.nt = nt  # e_ in kernels, else replaces _node,node: not used in kernels?
        l.L = 1  # min nodet
        l.verT = verT  # m_,d_
        l.angl = angle  # dy,dx between node centers (for PP's internal L_)
        l.span = span  # distance between node centers
        l.yx = yx  # sum node_
        l.m = m
        l.d = d
        l.c = c
        l.root = root  # PPds containing dP
        l.rim = []
        l.lrim = []
        l.prim = []
    def __bool__(l): return l.nt

def comp_slice_root(frame, rV=1, ww_t=None):

    blob_ = unpack_blob_(frame)
    for blob in blob_:
        if not blob.sign and blob.G > aveB * blob.root.olp:
            edge = slice_edge(blob, rV)  # ww_t[0][2:-1])  # wI,wG,wA?
            if edge.G * (len(edge.P_) - 1) > ave_PPm:  # eval PP, olp=1
                comp_slice(edge, rV, ww_t=ww_t)

def comp_slice(edge, rV=1, ww_t=None, avad_=None, mass_=None):  # root function

    global ave, avd, wM, wD, wI, wG, wA, wL, ave_L, ave_PPm, ave_PPd, w_t
    ave, avd, ave_L, ave_PPm, ave_PPd = np.array([ave, avd, ave_L, ave_PPm, ave_PPd]) / rV  # projected value change
    if np.any(ww_t):
        iwM, _, iwI, iwG, iwa,  iwL, iwS, iwA = ww_t[0]  # skip N
        w_t[0] = [wM, wI, wG, wA, wL] * np.array([iwM, iwI, iwG, iwA, iwL])
        # der weights
    for P in edge.P_:  # add higher links
        P.verT = np.full((2,5), eps)
        P.rim = []; P.lrim = []; P.prim = []
    edge.dP_ = []
    comp_P_(edge,avad_,mass_)  # vertical P cross-comp -> PP clustering, if lateral overlap
    PPt, mverT, mm, md, mc = form_PP_(edge.P_, fd=0)  # all Ps are converted to PPs
    if PPt:
        edge.node_ = PPt
        comp_dP_(edge, mm, mc, avad_, mass_)
        edge.link_, dverT, dm, dd, dc = form_PP_(edge.dP_, fd=1)  # separate PPd_ per edge
        edge.verT = mverT + dverT
        edge.m, edge.d, edge.c = mm + dm, md + dd, mc + dc
    return PPt

def form_PP_(iP_, fd):  # form PPs of dP.valt[fd] + connected Ps val

    PPt_ = []; M, D, C = eps, eps, eps; VerT = np.full((2,5),eps)

    for P in iP_: P.fin = 0
    for P in iP_:  # dP from link_ if fd
        if P.fin: continue
        _prim_ = P.prim; _lrim_ = P.lrim; B_ = []; P.fin = 1
        if fd: m, d, c = P.m, P.d, P.c  # summed verT, min L in dP
        else:  I,G,Dy,Dx,_M,_D,L = P.latT; m, d, c = _M, G+abs(_D), L
        _P_ = {P}; link_ = set()
        verT = np.full((2,5),eps)
        while _prim_:
            prim_,lrim_ = set(),set()
            for _P,_link in zip(_prim_,_lrim_):
                if _P.fin: continue
                if [_link.m, _link.d][fd] > [ave,avd][fd]:
                    _P_.add(_P); link_.add(_link)
                    verT += _link.verT
                    if fd: _m, _d, _c = _P.m, _P.d, _P.c
                    else: _I,_G,_Dy,_Dx,_M,_D,_L = _P.latT; _m, _d, _c = _M,_G+abs(_D),_L
                    m += _m; d += _d; c += _c # intra-P similarity and variance
                    prim_.update(set(_P.prim) - _P_)
                    lrim_.update(set(_P.lrim) - link_)
                    _P.fin = 1
                else: B_ += [_link]  # PP boundary-> comb_B
            _prim_, _lrim_ = prim_, lrim_
        M += m; D += d; C += c; VerT += verT
        PPt_ += [sum2PP(list(_P_), list(link_), list(set(B_)), m, d, c)]

    return PPt_, VerT, M, D, C

def comp_P_(edge, avad_, mass_):  # form links from prelinks

    edge.rng = 1
    for _P, pre_ in edge.pre__.items():
        for P in pre_:  # prelinks
            dy,dx = np.subtract(P.yx,_P.yx)  # between node centers
            if abs(dy)+abs(dx) <= edge.rng * 2: # <max Manhattan distance
                angle=[dy,dx]; distance=np.hypot(dy,dx)
                verT, m, d, c = comp_latT(_P.latT, P.latT, len(_P.dert_), len(P.dert_), avad_, mass_)
                dP = convert_to_dP(_P,P, verT, angle,distance, m, d, c)
                _P.rim += [dP]  # up only
                edge.dP_ += [dP]  # to form PPd_ by dval, separate from PPm_
    del edge.pre__

def comp_dP_(edge, M, c, avad_, mass_):  # node_- mediated: comp node.rim dPs, call from form_PP_

    rM = M/c / ave  # dP D borrows from normalized PP M
    for _dP in edge.dP_: _dP.prim = []; _dP.lrim = []
    for _dP in edge.dP_:
        D, _c = _dP.d, _dP.c
        if D/_c * rM > avd:
            _P, P = _dP.nt  # _P is lower
            rc = c/_c; minn = min(_c,c)
            for dP in P.rim:  # higher links
                if dP not in edge.dP_: continue  # skip removed node links
                verT, m, d, dc = comp_vert(_dP.verT[1], dP.verT[1]*rc, minn, avad_=avad_, mass_=mass_)
                angle = np.subtract(dP.yx,_dP.yx)  # dy,dx of node centers
                distance = np.hypot(*angle)  # between node centers
                # up only:
                convert_to_dP(_dP,dP, verT, angle, distance, m, d, dc)

def convert_to_dP(_P,P, verT, angle, distance, m, d, c):

    link = CdP(nt=[_P,P], m=m, d=d, c=c, verT=verT, angle=angle, span=distance, yx=np.add(_P.yx, P.yx)/2)
    # Ps are dPs
    _P.verT+= link.verT; P.verT += link.verT
    _P.lrim += [link]; P.lrim += [link]
    _P.prim += [P];    P.prim +=[_P]
    link.L = min(_P.latT[-1],P.latT[-1]) if isinstance(_P,CP) else min(_P.L,P.L)  # P is CdP
    return link

def sum2PP(P_, dP_, B_, m, d, c):  # sum links in Ps and Ps in PP

    fd = isinstance(P_[0],CdP)
    if fd: latT = np.sum([n.latT for n in set([n for dP in P_ for n in  dP.nt])], axis=0)
    else:  latT = np.full(7,eps)
    verT = np.full((2,5),eps)
    link_ = []
    if dP_:  # add uplinks:
        S,A = 0,[0,0]
        for dP in dP_:
            if dP.nt[0] not in P_ or dP.nt[1] not in P_: continue  # peripheral link
            link_ += [dP]
            verT += dP.verT
            a = dP.angl; A = np.add(A,a); S += np.hypot(*a)  # span, links are contiguous but slanted
    else:  # single P PP
        S = P_[0].span if fd else 0  # no distance between nodes
        A = P_[0].angl if fd else P_[0].latT[2:4]  # [I, G, Dy, Dx, M, D, L] or zeros?
    box = [np.inf,np.inf,0,0]
    for P in P_:
        if not fd:  # else summed from P_ nodets on top
            latT += P.latT
        verT += P.verT
        for y,x in P.yx_ if isinstance(P, CP) else [P.nt[0].yx, P.nt[1].yx]:  # CdP
            box = accum_box(box,y,x)
    y0,x0,yn,xn = box
    PPt = [P_, link_, B_, verT, latT, A, S, box, np.array([(y0+yn)/2,(x0+xn)/2]), m, d, c]
    for P in P_: P.root = PPt
    return PPt

def comp_latT(_latT, latT, _n,n, avad_, mass_):  # 0der params, add align?

    _I,_G,_Dy,_Dx,_M,_D,_L = _latT
    I, G, Dy, Dx, M, D, L = latT
    rn = _n / n
    _pars = np.array([_M,_I,_G, np.array([_Dy,_Dx]),_L], dtype=object)
    pars  = np.array([ M, I, G, np.array([ Dy, Dx]), L], dtype=object) * rn
    m_,d_ = comp(_pars,pars, avad_, mass_)
    return (np.array([m_,d_]),  # verT
            m_ @ w_t[0] / w_t[0].sum(),  # we only need direct m_@w now?
            np.abs(d_)@ w_t[1], # d
            min(L,_L))          # c

# similar with comp_dT
def comp_vert(_i_,i_, minn, align=1, avad_ = np.ones(5), mass_=np.zeros(5)):  # i_ is ds, ext A align

    d_ = _i_ - i_; ad_ = np.abs(d_); _a_,a_ = np.abs(_i_), np.abs(i_)
    rm_ = (avad_-ad_) / eps_(avad_+ad_)  # massless m
    mm_ = np.minimum(_a_,a_); mm_[(_i_<0) != (i_<0)] *= -1  # gap between comparands
    M_ = np.maximum(_a_,a_)
    w_ = mass_ * (mass_>0)  # massive share if +ve
    m_ = (mm_/eps_(M_)) * w_ + rm_ * (1-w_)
    return (np.array([m_,d_]),  # I, G, A, M, D, L
            (m_ * align) @ w_t[0] / w_t[0].sum(),
            np.abs(d_) * (2-align) @ w_t[1], # d
            minn)  # c

def comp(_pars, pars, avad_=np.ones(5),mass_=np.zeros(5)):  # raw inputs or derivatives, add meA=0, deA=0?

    m_,d_ = [],[]
    for _p, p, avd, mass in zip(_pars, pars, avad_, mass_):
        if isinstance(_p, np.ndarray):
            mA, dA = comp_A(_p, p)  # both in -1:1
            m_ += [mA]; d_ += [dA]
        else:
            d = _p - p; ad = abs(d); d_ += [d]
            rm = (avd-ad) / ((avd+ad) or eps)  # massless
            if mass > 0:  # massive
                _a, a = abs(_p), abs(p)
                m = min(_a,a) if (_p<0)==(p<0) else -min(_a,a)
                M = max(_a,a)
                rm = m/M*mass + rm*(1-mass)
            m_ += [rm]
    return np.array(m_), np.array(d_)

def comp_A(_A,A):

        dA = atan2(*_A) - atan2(*A)
        if   dA > pi: dA -= 2 * pi  # rotate CW
        elif dA <-pi: dA += 2 * pi  # rotate CCW

        return cos(dA), dA/pi  # mA, dA in -1:1

def accum_box(box, y, x):  # extend box with kernel
    y0, x0, yn, xn = box
    return min(y0,y), min(x0,x), max(yn,y), max(xn,x)

def min_dist(a, b, pad=0.5):
    if np.abs(a - b) < 1e-5:
        return a-pad, b+pad
    return a, b

if __name__ == "__main__":

    # image_file = './images//raccoon_eye.jpeg'
    image_file = './images//toucan_small.jpg'
    image = imread(image_file)

    frame = frame_blobs_root(image)
    intra_blob_root(frame)
    comp_slice_root(frame)
    # ----- verification -----
    # draw PPms as graphs of Ps and dPs
    # draw PPds as graphs of dPs and ddPs
    # dPs are shown in black, ddPs are shown in red
    import matplotlib.pyplot as plt
    from frame_2D_alg.slice_edge import unpack_edge_
    num_to_show = 5
    edge_ = sorted(
        filter(lambda edge: hasattr(edge, "node_") and edge.node_, unpack_edge_(frame)),
        key=lambda edge: len(edge.yx_), reverse=True)
    for edge in edge_[:num_to_show]:
        yx_ = np.array(edge.yx_)
        yx0 = yx_.min(axis=0) - 1
        # show edge blob
        shape = yx_.max(axis=0) - yx0 + 2
        mask_nonzero = tuple(zip(*(yx_ - yx0)))
        mask = np.zeros(shape, bool)
        mask[mask_nonzero] = True
        # flatten
        assert all((isinstance(PPm, list) for PPm in edge.node_))
        PPm_, PPd_, P_, dP_ = edge.node_, edge.link_, edge.P_, edge.dP_

        plt.imshow(mask, cmap='gray', alpha=0.5)
        # plt.title("")
        print("Drawing Ps...")
        for P in P_:
            (y, x) = P.yx - yx0
            plt.plot(x, y, "ok")
        print("Drawing dPs...")
        nodet_set = set()
        for dP in dP_:
            _node, node = dP.nodet  # node is P or dP
            if (_node.id, node.id) in nodet_set:  # verify link uniqueness
                raise ValueError(
                    f"link not unique between {_node} and {node}. Duplicated links:\n" +
                    "\n".join([
                        f"dP.id={dP.id}, _node={dP.nt[0]}, node={dP.nt[1]}"
                        for dP in dP_
                        if dP.nt[0] is _node and dP.nt[1] is node
                    ])
                )
            nodet_set.add((_node.id, node.id))
            assert (*_node.yx,) > (*node.yx,)  # verify that link is up-link
            (_y, _x), (y, x) = _node.yx - yx0, node.yx - yx0
            style = "o-r" if isinstance(_node, CdP) else "-k"
            plt.plot([_x, x], [_y, y], style)

        print("Drawing PPm boxes...")
        for PPm in PPm_:
            # P_, link_, vert, lat, A, S, box, yx, Et = PPm
            _, _, _, _, _, _, (y0, x0, yn, xn), _, _ = PPm
            (y0, x0), (yn, xn) = ((y0, x0), (yn, xn)) - yx0
            y0, yn = min_dist(y0, yn)
            x0, xn = min_dist(x0, xn)
            plt.plot([x0, x0, xn, xn, x0], [y0, yn, yn, y0, y0], '-k', alpha=0.4)

        print("Drawing PPd boxes...")
        for PPd in PPd_:
            _, _, _, _, _, _, (y0, x0, yn, xn), _, _ = PPd
            (y0, x0), (yn, xn) = ((y0, x0), (yn, xn)) - yx0
            y0, yn = min_dist(y0, yn)
            x0, xn = min_dist(x0, xn)
            plt.plot([x0, x0, xn, xn, x0], [y0, yn, yn, y0, y0], '-r', alpha=0.4)
        print("Max PPd size:", max((0, *(len(PPd[1]) for PPd in PPd_))))
        print("Max PPd link_ size:", max((0, *(len(PPd[2]) for PPd in PPd_))))

        plt.show()