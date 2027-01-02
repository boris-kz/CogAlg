import numpy as np
from copy import copy, deepcopy
from math import atan2, cos, pi
from functools import reduce
from itertools import zip_longest, combinations, product, chain  # from multiprocessing import Pool, Manager
from frame_blobs import frame_blobs_root, imread, comp_pixel
from slice_edge import slice_edge
from comp_slice import comp_slice, w_t
from meta_code import oF_,nF_,iF_,CF,CN,CoF,wT,wTT, eps,eps_,avm,avd, trace_func,parse_funcs, call_sites, split_oF,clust_oF_,inject_oF_,gv_
'''
This is a main module of open-ended clustering algorithm, designed to discover empirical patterns/clusters of indefinite complexity. 
Lower modules cross-comp and cluster image pixels and blob slices(Ps), forming PPs: segments of matching Ps.
These PPs are atomic inputs here.
Cycles of (generative cross-comp, compressive clustering, filter-adjusting feedback) should form hierarchical model of input stream: 

Cross-comp forms Miss and Match (min: shared_quantity for directly predictive params, else inverse deviation of miss or variation), in 2 forks:
rng+: incremental-range cross-comp nodes: edge segments at < max distance, cluster if they match. 
der+: incremental-derivation cross-comp links, from node cross-comp, if abs_diff * relative_adjacent_match

Clustering compressively groups the elements into compositional hierarchy, initially by pair-wise similarity or density thereof.
High-contrast links are correlation clustered to form a boundary per connectivity cluster of the nodes.
Each level may extend clustering through 4 increasingly fuzzy stages, each seeded by prior-stage output:

- select sparse exemplars to seed the clusters, top k for parallelization (exemplar_), no clustering?
- CN: connectivity-based agglomerative ( divisive clustering (cluster_N), with boundary link clustering inside Bt
- CC: CN-seeded centroid-based marginally fuzzy extended clustering (cluster_C), selects medoids for incremental-distance xcomp
- CP: CC-seeded centroid-parallel FCM-like refine, if >ave global overlap (cluster_P)

Clustering forms hierarchical graphs, each a dual tree of down-forking elements: node_H, and up-forking clusters: root_H:
https://github.com/boris-kz/CogAlg/blob/master/frame_2D_alg/Illustrations/generic%20graph.drawio.png
Similar to neural dendritic input tree and axonal output tree, but with lateral cross-comp and nested param sets per layer.

Overall fitness function is predictive value of the model, estimated through multiple orders of projection:
initially summed match, refined by external projection in space and time (where match is combined with directional diffs),
then by comparing projected to actual match, testing the accuracy of prior cross_comp and clustering process, etc. 
Higher projection orders should be generated recursively from lower-order cross-comp, per sufficient number of newly formed clusters.

Feedback: projected match adjusts filters to maximize next marginal match, with coord filters selecting new input (in ffeedback()),
to be refined by cross_comp of co-projected patterns: "imagination, planning, action" in part 3)   
This is similar to backprop but sparse, and the filters only control operations, they are not weights on input parameters.

Higher-order feedback should modify the code by adding weights on code elements according to their contribution to projected match.
Code weights, currently nw,cw,Nw,Cw,specw, control skipping / recursing over corresponding functions ( blocks ( operations.
Also cross-comp and cluster (compress) code elements and function calls, real and projected, though much more coarsely than data?

notation:
prefix  f denotes flag
postfix t denotes tuple, multiple ts is a nested tuple
prefix  _ denotes prior of two same-name vars, multiple _s for relative precedence
postfix _ denotes array of same-name elements, multiple _s is nested array
capital vars are summed small-case vars
'''
wM, wi, wI,wG,wa, wL,wS,wA = wT; Ly=Lx= 64  # fractal tile dims
cFrm,cX,cTrc,cN,cF, cE,ccN,ccC,ccP,csG, cBac,cPrj,cVct = cF_ = [F.fc for F in oF_]  # function complexity
wFrm,wX,wTrc,wN,wF, wE,wcN,wcC,wcP,wsG, wBac,wPrj,wVct = wF_ = cF_.copy()  # ave gain/call, init=cost
avFrm,avX,avTrc,avN,avF, avE,avcN,avcC,avcP,avsG, avBac,avPrj,avVct = [avm*c/w for c,w in zip(cF_,wF_)]
ttFrm,ttX,ttTrc,ttN,ttF, ttE,ttcN,ttcC,ttcP,ttsG, ttBac,ttPrj,ttVct = [F.wTT for F in oF_]  # attr weight tuples added per function, [0] only?
Frmw_,Xw_,Trcw_,Nw_,Fw_,Ew_,cNw_,cCw_,cPw_,sGw_,Bacw_,Prjw_,Vctw_ = ttFrm[0],ttX[0],ttTrc[0],ttN[0],ttF[0],ttE[0],ttcN[0],ttcC[0],ttcP[0],ttsG[0],ttBac[0],ttPrj[0],ttVct[0]
# compute mass__:
p___,m___,gc__ = [],[],[]  # |par|, G.m-par: [der][clus][par], gc__: [der][clus]
d___,cc__ = [],[]  # |dpar|: [der][comp][par], cc__: [der][comp]
mass__,avad__,acov__ = [],[],[]  # [der][par], acov__: evidence for mass__/_span
avmp, avdist, aDM,DM,PM, Dist,LC = avm, 1,0,0, 0,0,0  # avm: input induction decay, avmp: pm induction decay

def mT___(N, _j):  # per comparand: |params| per dLev vs its G.m without that param's column
    if not hasattr(N,'mt_'): return  # no Lt | Bt: no estimate
    I, G = N.kern[:2]
    j_it_c_ = [(_j, np.abs([0,N.c,I,G,0,len(N.N_),N.span,0]), N.c), (_j+1, np.abs(N.dTT[1]), N.c)]  # as in base_comp
    j_it_c_+= [(_j+1+d, np.abs(l.dTT[1]), l.c) for lev in N.H if lev for d,l in enumerate(lev.H) if l]  # as comp_H
    for j, it, c in j_it_c_:
        add_fH(j+1); p___[j] += [it]; m___[j] += [N.mt_]; gc__[j] += [c]

def val_(TT, wT=wT): return TT[0] @ wT / wT.sum()  # multi-variate rel match for membership, diff for boundary, in -1:1

def sum_vt(N_, fr=0, fm=0, wTT=wTT):  # c-weighted mean dTT,r of CN|CF list, + m if fm

    C = sum(n.c for n in N_); R = 0; TT = np.zeros((2,8))
    for n in N_:
        w = n.c / C; R+= n.r * w
        if fr: TT[0] += n.rT * w
        else:  TT += n.dTT * w
    if fm: return val_(TT,wTT[0]), TT,C,R  # m of the mean: TT[0] is linear in m now
    return TT,C,R

def cent_TT(dTT, r):  # EM-like weight attr matches | diffs by their match to the sum, recompute to convergence

    wTT,_wTT = [],np.ones((2,8)); coT = np.abs(dTT[0])+np.abs(dTT[1])  # complemented vals
    while True:
        for fd, _wT, dT in zip((0,1),_wTT, dTT):
            vT = np.abs(dT)  # -m: wrong | surprise value?
            rvT = vT / eps_(coT) * _wT  # weighted normalized vals
            mean = rvT.mean() or eps  # scalar
            invdev_ = np.minimum(rvT / mean, mean / eps_(rvT))
            wT = invdev_ / (invdev_.mean() or eps)   # mean(wT)=1
            wTT += [wT]
        if np.sum(np.abs(wTT-_wTT)) < avm * r:  # if np.linalg.norm(wT - _wT, 1) < r?
            break
        _wTT = np.array(wTT); wTT = []
    return _wTT  # single-mode dTT, extend to 2D-3D lev cycles in H, cross-level param max / centroid?
'''  
  cycle:
- cross-comp nodes, evaluate incremental-derivation cross-comp of new >avm difference links, recursively. 
- connectivity-cluster from exemplars by >avm match links, correlation-cluster links by >avm diff
- form core+contour objects, divisive sub-clustering, higher-composition cross_comp
- centroid-cluster, from exemplars via their rim within a frame, increasing overlap
- parallel fully-fuzzy centroid refining if >min overlap
- forward: selective extend cross-comp, clustering across tiles, re-order centroids by eigenvalues
- feedback filter updates
rng+ comp-> compression + novelty, 
agg+ and der+-> secondary compression?
'''

def xcomp(root, pL_, dF=None, fall=0, _j=0):  # comp pLs by pM, then extend by induction from shared rim nodes

    L_,N_,pl_ = [],[],[]
    for dist, dy_dx, _N,N, lc,lr, pTT,pm,pM in pL_:
        if _N != N:  # CN | CC in agg+
            N_ += [_N,N]  # all linked
            if fall or pM > avN:  # additive comp value
                L_+= [comp_N(_N,N, lr,lc, full=not dF, A=dy_dx,span=dist,rL=root,_j=_j, pmT=pTT[0], pM=pM)]
            elif not dF:  # += prelink
                _y,_x = _N.yx; y,x = N.yx; box = np.array([min(_y,y),min(_x,x),max(_y,y),max(_x,x)])
                L_+=[pL:= CN(typ=-1,nt=[_N,N],dTT=pTT,m=pm,M=pM,c=lc,r=lr, span=dist,box=box,angl=[dy_dx,1],yx=np.add(_N.yx,N.yx)/2)]; pl_ += [pL]
                N.prim+=[pL]; _N.prim+=[pL]  # comp in >ave clusters?
    while pl_:
        cL_ = []  # confirmed pLs
        for pL in pl_:
            _rm,rm = [{_n:l.m for l in n.rim for _n in l.nt if _n is not n} for n in pL.nt]
            if mm_:= [min(_rm[n],rm[n]) for n in _rm.keys() & rm.keys()]:  # via shared nodes
                # Why M/m? use the same "Dec = (1-(1-(dec:=avmp**(span/avdist))) /(-np.log(dec))) *span *(c/r)"?    
                Dec = pL.M / (pL.m or eps)
                mM = np.mean(mm_) * Dec
                if abs(mM-pL.M) > avN: cL_ += [pL]
        for pL in cL_:
            L_[L_.index(pL)] = comp_N(*pL.nt, pL.r,pL.c, A=pL.angl[0],span=pL.span,rL=root,_j=_j,pmT=pL.dTT[0],pM=pL.M)
            for n in pL.nt: n.prim.remove(pL)
        if not cL_: break  # converged
        pl_ = [l for l in pl_ if l not in cL_]  # recycle rejected
    return L_,N_

def cross_comp(root, pL_, _r, dF=None, fall=0, _j=0):  # always per tile: recursion root, compare objects or types
        
    L_,N_ = xcomp(root, pL_, dF=dF, fall=fall, _j=_j); G_,C_ = [],[]
    if L_:
        Lt = sum2F(L_,None if dF else root,nF='Lt')
        if dF: add2F(dF,Lt, merge=1); return  # comp_F: adds to dF vals, no pLs, no agg+
        for N in (N_:=list(set(N_))):
            mT___(N,_j)
            if N.rim: sum2F(N.rim, N, nF='Rt')
        M, c,r = Lt.M,Lt.c,Lt.r; lenV = (len(N_)-1)*wL; E_ = exemplar_(N_,r+1)  # same E_ for CC and CN
        if gv_(M * lenV - avcN):  # CN, global or sub-tile
            G_ = cluster_N(root,E_,r+1,c,_j) if (rS:=root.span/Lt.span)<16 else sub_tile_(root,rS,_j=_j)
        if gv_(M * (lenV/2) - avcC):  # global CC on base N_, >lenV in CC?
            E_ = [[n for L in E.rim if L.typ==1 and L.m>avm for n in L.nt] for E in E_]  # one-hop CN
            C_ = cluster_C(root, N_, [sum2F(list(set(n_)), root,nF='C',typ=3) for n_ in E_ if n_], r+2,_j)
        tF= oF_[CoF.get().nF]; tF.c+=c; tF.r+=r; tF.V_+=[Lt.M]  # xcomp/lev
        if dL_:= [l for l in L_ if -l.m>avm]:
            Dt = sum2F(dL_,root=root, nF='Dt'); Dt.r+=_r+1  # internal contrast
            if gv_(Dt.M * ((len(dL_)-1)*wL) -avX):  # der+
                cross_comp(F2N(Dt), proj_L_(combinations(dL_,2),Dt.r,_j), Dt.r,_j=_j)
            if Dt.Lt: add2F(root.Lt if root.nF=='Dt' else root, Dt.Lt, merge=2, fH=0)  # Dt.Lt+=dLs
        root.dTT,root.c,root.r = sum_vt([f for f in (root.Nt,root.Lt,root.Dt) if f]); root.m = val_(root.dTT,root.wTT[0])
        if G_+C_ and gv_(root.m * (root.c/root.r) * ((len(G_+C_)-1)*wL) - avX):  # root update in CN and CC
            pair_ = [(_G,G) for _G,G in combinations(G_+C_,2) if _G not in N_ or G not in N_]  # no singles
            G_ = cross_comp(root, proj_L_(pair_,_r,_j=_j), _r,_j=_j) or G_  # replace root.Lt
    return G_  # composition flag

def comp_N(_N,N, r,c, full=1, A=None,span=None, rL=None, _j=0,  pmT=None, pM=0):  # _j: index in dH if spec

    L = CN(typ=1, nt=[_N,N], c=c,r=r,root=rL,span=(span:=np.hypot(*_N.yx-N.yx)) if span is None else span)
    if full:
        dTT,ddTT = base_comp(_N,N,_j)  # N.dTT is combined from top-level forks
        yx = np.add(_N.yx,N.yx) /2; _y,_x = _N.yx; y,x = N.yx
        box = np.array([min(_y,y),min(_x,x), max(_y,y),max(_x,x)])
        angl = [np.zeros(2) if A is None else A, np.sign(dTT[1] @ ttN[1])]
        L.yx=yx; L.box=box; L.angl=angl; L.kern=(_N.kern+N.kern)/2; L.dTT = dTT+ddTT  # for comp_F
    else:
        L.dTT = ddTT = comp_dT(_N.dTT[1], N.dTT[1], c, _j + 1)  # 1st der only, no M,D,ext,kern
        L.yx = np.add(_N.yx, N.yx) / 2
        if A is not None and rL is not None and rL.nt and rL.angl:
            Ry,Rx = (rL.nt[0].yx - rL.nt[1].yx) * rL.angl[1]  # parent direction in image coords, any depth
            Ay,Ax = A; R=np.hypot(Ry,Rx); L.angl= [np.array([Ay*Rx-Ax*Ry, Ax*Rx+Ay*Ry]) /R, np.sign(ddTT[1] @ ttN[1])]  # turn from parent, own polarity
    m = val_((ddTT+dTT)/2 if full else ddTT, Nw_)
    Dec = (1-(1-(dec:=avmp**(span/avdist))) /(-np.log(dec))) *span *(c/r)
    if N.typ:
        if N.E_ or _N.E_:  # C scope > G scope, Cs compete for Ns in-tile, comp,clust x-tile only
            if N.E_ and _N.E_ and m > avm: add2F(_N,N, merge=1,_j=_j)
            elif gv_(m * Dec * ((len(pair_:= list(product(N.E_ or [N], _N.E_ or [_N])))-1)*wL) - avX*2):  # rdn
                 cross_comp(L, proj_L_(pair_, r,_j=_j), r,_j=_j)
        elif gv_(m * Dec - avF*2):  # fork spec, not for Cs?
            for _Ft,Ft,nF in zip((_N.Nt,_N.Lt,_N.Bt,_N.Dt,_N.Ct), (N.Nt,N.Lt,N.Bt,N.Dt,N.Ct), ('Nt','Lt','Bt','Dt','Ct')):
                if _Ft and Ft:  # dFt -> L.Ft
                    comp_F(_Ft,Ft, nF,r,L,_j)
    if dF_:= [F for F in (L.Nt,L.Lt,L.Bt,L.Dt,L.Ct) if F]:  # fork-wise | trans 1st der replaces whole-N ddTT
        ddTT,C,R = sum_vt(dF_); L.r = (L.r*L.c + R*C) / (L.c+C); L.c+=C
    if full: ddTT += dTT
    L.dTT = ddTT; L.m = val_(ddTT,Nw_); dec = avmp** (span/avdist); L.M = L.m * Dec  # additive weighted m
    if full:
        for n,_n in (_N,N),(N,_N): n.rim += [L]
    if pM:
        pm = val_([pmT],Nw_)/dec; dm = (L.m-pm) *c  # undecay pm so ffeedback recomputes decay: avmp = PM/(PM+aDM)
        global PM, aDM, DM, Dist, LC
        DM += dm; aDM += abs(dm); PM += pm*c; Dist += span*c; LC +=c  # avdist = Dist / PM, all weighted?
    tF=oF_[CoF.get().nF]; tF.c+=L.c; tF.r+=L.r; tF.V_+=[abs(L.M-pM)]  # correction / projection
    return L

def comp_F(_F, F, nF, ir=0, rL=None, j=None):  # doesn't add links?

    c = min(_F.c,F.c)
    ddTT = comp_dT(_F.dTT[1],F.dTT[1],c, j+1)  # 1st der, same dLev as base_comp ddTT
    m = val_(ddTT,Fw_); r = (_F.r+F.r)/2 + ir
    dF = CF(dTT=ddTT, m=m,r=r,c=c, nF=nF, root=rL)
    if nF in ('Nt','Dt','Ct'):  # spec, !Ct?
        if (_N_:=_F.N_) and (N_:=F.N_):  # always true?
            tt = (rL.dTT*rL.c + ddTT*c) / (rL.c+c)  # vertical comb?
            if gv_(val_(tt,Xw_) * ((rL.c+c)/r) - avX):
                cross_comp(rL, proj_L_(list(product(_N_,N_)),r,j), r, dF,_j=j)  # tL-> dF.N_
            elif _F.H and F.H:  # short-cut, dF.H[-1]+[dLt]?
                comp_H(_F,F, dF,j)  # rL: lev in L.H, no cross-fork N_, no L ext updates?
    if nF=='Dt' and gv_(m * (c/r) - avF):
        ddF_ = []  # der+
        for nf in ('Lt','Dt'):  # current ders
            if (_f:=getattr(_F,nf,None)) and (f:=getattr(F,nf,None)):
                comp_F(_f,f, nf, r,dF, j+1); ddF_ += [getattr(dF,nf)]  # -> dF.Lt | dF.Dt
        if ddF_: dF.dTT,dF.c,dF.r = sum_vt([dF]+ddF_); dF.m = val_(dF.dTT,Fw_)  # higher ders
    setattr(rL,nF,dF)
    tF=oF_[CoF.get().nF]; tF.c+=dF.c; tF.r+=dF.r; tF.V_+=[val_(dF.dTT)*(dF.c/dF.r)]  # correction: dF.m - base L.m

def comp_H(_N, N, L,_j):
    dH = []
    for _lev, lev in zip(reversed(_N.H), reversed(N.H)):  # top-down in composition
        if _lev and lev:  # no break
            ddH = []
            for j, (_l, l) in enumerate(zip(_lev.H, lev.H)):  # bottom-up in derivation
                if _l and l:
                    lc = min(_l.c,l.c); lr = (_l.r+l.r)/2
                    ltt = comp_dT(_l.dTT[1], l.dTT[1], lc, _j+j+1)
                    ddH += [CF(dTT=ltt, m=val_(ltt,Nw_), c=lc, r=lr, root=L)]  # bottom-up
            if ddH:
                tt, c, r = sum_vt(ddH)
                dH += [CF(H=ddH, dTT=tt, m=val_(tt,Nw_), c=c, r=r, root=L)]  # lev.H: ders, lev.N_: dN_?
    L.H += dH[::-1]  # revert to bottom-up
    L.m,L.dTT,L.c,L.r = sum_vt([L]+L.H, fm=1)  # H is additive for Ls

def base_comp(_N,N, j=0, fder=1):  # j: root depth, comp Et, kern, extT, dTT; rational M?

    M = N.dTT[0].sum();  C= N.c;  I, G, Dy, Dx = N.kern;  L = len(N.N_)  # M,D, 0-der params? or N.m, xsign sum d_: directional or abs?
    _M=_N.dTT[0].sum(); _C=_N.c; _I,_G,_Dy,_Dx =_N.kern; _L = len(_N.N_)  # N_: density in span
    rn = C/_C; mA=dA=0
    _pars = np.array([_M*rn,_C, _I*rn,_G*rn, [_Dy,_Dx],_L*rn,_N.span], dtype=object)  # Et, kern, extT
    pars  = np.array([M,C, I,G,[Dy,Dx], L,N.span], dtype=object)
    if hasattr(_N,'angl') and _N.angl and N.angl:  # mostly Ls, some Gs
        mA,dA = comp_A(_N.angl[0]*_N.angl[1], N.angl[0]*N.angl[1])
    # dT: M,n, I,G,a, L,S,A:
    m_,d_ = comp_(_pars,pars, mA,dA, c:= min(_N.c,N.c), j, fder)
    dm_,dd_ = comp_dT(_N.dTT[1],N.dTT[1], c,j+1, fder)  # ddTT, same c / comb-F dTT?
    return np.array([m_,d_]), np.array([dm_,dd_])
'''
    if np.hypot(*_N.angl[0])*_N.mang + np.hypot(*N.angl[0])*N.mang > avm*wA:  # aligned L_'As, mang *= (len_H)+fi+1
    mang = (rn*_N.mang + N.mang) / (1+rn)  # avm, weight each side by rn
    align = 1 - mang* (1-mA)  # in 0:1, weigh mA 
'''
def comp_(_pars, pars, meA,deA, c=1, j=0, fder=1):  # m is min for massive core attrs, or combined with inv_m?

    m_,d_ = [],[]
    for i, (_p,p, mass,avad) in enumerate(zip(_pars,pars, mass__[j],avad__[j])):  # prior-frame mean |d| = massless m
        if isinstance(_p, list):  # vector angle
            mA, dA = comp_A(_p, p); m_+= [2*mA-1]; d_+= [dA]  # cos: 1 aligned, 0 orthogonal, -1 opposite
        else:
            d_ += [d := (_p - p)]
            rm = (avad) / (avad+abs(d))  # massless m
            if mass > 0:  # cov(mag,stability)
                m = min(abs(_p),abs(p)); M = max(abs(_p),abs(p))
                if (_p<0) != (p<0): m =- m  # gap in p vals
                rm = (m/M) *mass + rm *(1-mass)
            m_ += [rm]
    if fder: global d___, cc__; d___[j] += [np.abs(d_+[deA])]; cc__[j] += [c]  # ini dH=[lev0], mA mass=0
    return np.array(m_+[meA]), np.array(d_+[deA])

def comp_dT(_i_,i_, c, j, fder=1):  # scalars, j: dLev index, >1 in comp_H only

    add_fH(j+1); mass_,avad_ = mass__[j], avad__[j]  # der+ / comp_F, comp_H
    d_ = _i_ - i_; ad_ = np.abs(d_); _a_,a_ = np.abs(_i_), np.abs(i_)
    rm_ = avad_ / eps_(avad_+ad_)  # massless m
    m_ = np.minimum(_a_,a_); m_[(_i_<0) != (i_<0)] *= -1  # gap in p vals
    M_ = np.maximum(_a_,a_)
    w_ = mass_ * (mass_ >0)  # massive share: cov(mag,stability) if +ve
    rm_ = (m_/eps_(M_)) * w_ + rm_ * (1-w_)
    if fder: global d___, cc__; d___[j] += [ad_]; cc__[j] += [c]
    return np.array([rm_,d_])

def comp_A(_A,A):
    dA = atan2(*_A)- atan2(*A)  # * direction
    if   dA > pi: dA -= 2 * pi  # rotate CW
    elif dA <-pi: dA += 2 * pi  # rotate CCW
    '''  or 
    den = np.hypot(*_A) * np.hypot(*A) + eps
    mA = (_A @ A / den +1) / 2  # cos_da in 0:1, no rot = 1 if dy * _dx - dx * _dy >= 0 else -1  # +1 CW, −1 CCW, ((1-cos_da)/2) * rot? '''
    return (cos(dA)+1) / 2, dA/pi  # mA in 0:1, dA in -1:1, or invert dA, may be negative?

def sub_tile_(root, rS, _j=0):  # bin root Gs into Ly x Lx cells, cluster_N per cell, splice G_s

    y0,x0, yn,xn = root.box
    s = max(1, int(np.ceil(rS)))  # min 1 cell, create equal x and y cell, but different x and y size
    dy,dx = (yn-y0+eps)/s, (xn-x0+eps)/s  # draft cell dims (higher rS = lower cell size = higher cell number = higher resolution)
    cell__ = [[[] for _ in range(s)] for _ in range(s)]
    for G in root.N_:
        y,x = G.yx; cell__[int((y-y0)/dy)][int((x-x0)/dx)] += [G]
    G_ = []
    for row in cell__:
        for N_ in row:
            in_ = set(N_)
            L_ = list({l for n in N_ for l in n.rim+n.prim if l.nt[0] in in_ and l.nt[1] in in_})  # Ls inside the cell
            if L_:
                m,_,c,r = sum_vt(L_,fm=1)
                if gv_(m * (c/(r+1)) * ((len(L_)-1)*wL) - avcN):
                    G_+= cluster_N(root, exemplar_(N_,r+1), r+1,c,_j)
    if G_: G_ = comb_G_(root,G_, {L for G in G_ for L in G.R_}, _r=root.Lt.r,_j=_j)
    return G_

def Ft2G(Ft, R_=[], root=None, wTT=wTT, _r=0, _j=0):  # Ft: Nt,Lt,Bt forks | lists -> CN: forks, vals, no sub+

    G = CN(root=root, wTT=wTT); G.R_ = R_
    if isinstance(Ft[0], list): Ft= [sum2F(F_,G,nF=nF,core_=Ft[0]) if F_ else CF(nF=nF) for F_,nF in zip(Ft, ('Nt','Lt','Bt'))]
    for F,nF in zip(Ft, ('Nt','Lt','Bt')): F.root=G; F.wTT = G.wTT; setattr(G, nF, F)
    Nt, Lt, Bt = Ft
    for N in (N_:= Nt.N_):
        if N.rim: N.Rt = sum2F(N.rim,root=N,nF='Rt')
    G.yx, G.kern, G.box = Nt.yx,Nt.kern,Nt.box
    G.span = np.hypot(*(np.array(G.box[2:])+1-G.box[:2])) /2
    for n in N_: n.root = G; add_H(Nt.H,n.H,Nt)
    if C_:= list({C for n in N_ for C,_ in n.root_}): sum2F(C_, G, nF='Ct')  # shared
    if Lt:  # always true?
        G.angl = Lt.angl = [A:= np.sum(A_:= [L.angl[0]*L.angl[1] for L in Lt.N_],axis=0),1]
        G.mang = Lt.mang = np.mean([comp_A(A,a)[0] for a in A_])
    G.m,G.dTT,G.c,G.r = sum_vt([Nt, Lt], fm=1)  # use m_func?
    for F in (Lt,Bt):  # mder+| dder+ of L_ and B_ to F.H[0]
        dL_ = []
        if F and gv_(F.m * (F.c/(F.r+_r)) * ((len(F.N_)-1)*wL) - avX):
            l_ = F.N_; pair_ = {p for n in {n for l in l_ for n in l.nt} for p in combinations([l for l in n.rim if l in l_],2)}
            xcomp(F, proj_L_(pair_,F.r+_r,_j), _j=_j)
            dL_ = list({dl for l in l_ for dl in l.rim if dl.nt[0] in l_ and dl.nt[1] in l_})  # + dLs from top, or all levels?
        if dL_: F.H = [sum2F(dL_,nF='Lt')] + F.H  # add top der+ level
    G.M = Nt.M * (Lt.M * (Lt.H[0].M if Lt.H else 1) + Bt.M * (Bt.H[0].M if Bt.H else 1))
    # or refined, draft:
    cM = sum(n.c * max(m for _,m in n.root_) for n in N_ if n.root_)  # type vals
    M = Nt.M + Lt.M + cM  # all match found in G
    # rsplit = Lt.m * (Lt.H[0].m/avmm if Lt.H else 1)  # strength * consistency of L_, mder+
    # rmerge = Bt.m * (Bt.H[0].m/avmd if Bt.H else 1)  # strength * consistency of contrast, dder+ by unsigned d
    # G.M = M * (1 + wLt* rsplit/avL + wBt* rmerge/avB) / (1 + wLt + wBt)
    for n in [n for n in N_ if n.root_]:  # typed nodes
        G.c+= n.c; G.M+= n.c * max(m for _,m in n.root_)  # not sure
    nm_,lm_ = [m_func(tt[0]) for tt in (Nt.dTT,Lt.dTT)]
    bm_ = m_func(np.abs(Bt.dTT[1]) / (avad__[0]+avad__[1])) if Bt else 1  # L.dTT[1] = d+dd
    G.mt_ = (nm_*Nt.c + lm_*Lt.c) / (Nt.c+Lt.c) * bm_  # G.m w/o own param?
    tF=oF_[CoF.get().nF]; tF.c+=G.c; tF.r+=G.r; tF.V_+=[val_(G.dTT)*(G.c/G.r)]
    if Lt and gv_(Lt.m * (Lt.c/(Lt.r+_r)) * ((len(Nt.N_)-1)*wL) - avcN):  # eval xcomp, agg+ first?
        cluster_N(G, exemplar_(N_,_r+1),_r+1,Lt.c,_j)  # nested sub+
    return G

def exemplar_(N_,_r):  # multi-layer non-maximum suppression -> sparse clustering seeds = rim-medoids

    N_= sorted(N_, key=lambda n: n.Rt.M, reverse=True); E_,Inh_ = [],set()
    for rdn, N in enumerate(N_,start=1):  # strong-first
        inh_ = list(Inh_ & set(N.rim))  # stronger Es in N.rim
        oM = sum(i.M for i in inh_)
        if N.Rt.M > avE * (1 + oM / (N.Rt.M or eps)):  # relative olp V, lateral only
            E_+= [N]; N.exe = 1  # point cloud of focal nodes
            Inh_.update(set(N.rim))  # rim-based
        elif N.Rt.M <= avE:
            break  # rest is weaker w/o olp, trace via rims
    if E_:
        iM, oM = [sum(n.Rt.M for n in n_) for n_ in (N_,E_)]; _,oC,oR = sum_vt(E_)
        tF= oF_[CoF.get().nF]; tF.c+=oC; tF.r+=oR; tF.V_+=[oM/len(E_) - iM/len(N_)]
    else:  E_ = [N_[0]]; N_[0].exe=1  # no gain, no inhibition, any N can be seed
    return E_

def cluster_N(root, _N_, _r,_c,_j):  # fill -> G: sub+ at r+1 | Ft2G, G_ is empty if no Gs formed

    def top(n):  # climb to scope level, None if out of scope
        while n and n not in g_ and n.root is not root: n = n.root
        return n
    G_, g_ = [],set(root.N_)  # g_: unclustered scope, local
    for N in _N_:
        if N not in g_: continue
        N_,in_,iM_ = [],set(),{N: np.inf}  # net match to N_ per frontier node
        while iM_:
            _N = max(iM_, key=iM_.get)
            if iM_.pop(_N) <= avcN: break  # the rest is weaker
            N_ += [_N]; in_.add(_N)
            for l in _N.rim+_N.prim:
                if l.m > avm:  # clustering crit
                    for n in l.nt:
                        if (n :=top(n)) in g_ and n not in in_:
                            iM_[n] = iM_.get(n,0) + (l.m-avm) * l.c/(l.r+_r)  # not sure
        if len(N_) == 1: continue
        L_,B_,R_ = [],[],[]  # internal links, perimeter contrast, +ve external Ls
        for L in {l for n in N_ for l in n.rim}:
            if all(top(n) in in_ for n in L.nt): L_ += [L]
            elif L.m > avm: R_ += [L]
            else: B_ += [L]
        Nt,Lt,Bt = [sum2F(F_,nF=nF,core_=in_) if F_ else CF(nF=nF,m=1) for F_,nF in zip((N_,L_,B_),('Nt','Lt','Bt'))]
        c = Nt.c+Lt.c; r = (Nt.r*Nt.c +Lt.r*Lt.c) /c
        ndec = avmp ** (Lt.span/ Nt.span)
        m = (Nt.m*Nt.c*ndec + Lt.m*Lt.c) / c * Bt.m  # clust/m, comp/M?
        if gv_(m * (c/r) * ((len(N_)-1)*wL) - avcN):
            G_ += [Ft2G([Nt,Lt,Bt], R_,root,ttcN,_r+1,_j)]  # sub+ eval
            g_ -= in_
    if G_:
        iV = sum(N.m*N.c for N in root.N_)/len(root.N_)
        G_ += list(g_); root.Nt = sum2F(G_, root, nF='Nt')  # _Nt->Nt.H, mixed composition orders
        oV = sum(G.m*G.c for G in G_)/len(G_)
        tF = oF_[CoF.get().nF]; tF.c += root.Nt.c; tF.r += root.Nt.r; tF.V_ += [oV-iV]
    return G_

def cluster_C(root, rN_, _C_, _r,_j):  # refine/expand C seeds through their N_ rims, add re-seeding by rejected Ns?

    N_ = {n for C in _C_ for n in C.E_}; term_C_ =[]
    iV = sum(C.m*C.c for C in _C_) / (len(_C_))
    for n in N_: n._root_ = n.root_; n.root_ = []  # prior Cs in _root_
    while True:
        C_,cnt,rdn,Up,lc = [],0,0,0,0  # reform C_, update, test C rims
        for _C in _C_:
            n_,m_,M,T,R,up,c = [],[],0,0,0,0,0
            for n in set(_C.E_) | set(_C.F_):  # members + frontier
                if n not in rN_: continue
                if n not in N_: N_.add(n); n.root_,n._root_ = [],[]
                tt = base_comp(_C, n,_j, fder=0)[0]
                m = val_(tt,cCw_); c += n.c
                _m = next(((rt[1]) for rt in n._root_ if rt[0] is _C), 0)  # prior membership
                if m * (n.c/n.r) > avcC:  # += new nodes
                    up += abs(_m - m); n_+=[n]; m_ += [m]; T += n.c; M += m * n.c; R += n.r * n.c
                else: up += _m  # exclusion
            if n_:
                r = _r + R/T
                if M * _C.m * (c/(_C.r+r)) * (((L:=len(n_))-1)*wL) > avcC:
                    C = sum2F(n_, root, m_, nF='C', typ=3)  #-> n.root_, C.F_: next frontier
                    if fC := n_[0].typ==3 and sum(m_) > avcC: C.E_ = list({n for c in n_ for n in c.N_})  # fuse member Cs, else nest
                    if fC or up * (c*wcC/ (r*ccC)) * ((L-1)*wL) > avd:
                        C_ += [C]; Up += up; lc += c  # active Cs change, fused C is refit
                    else: term_C_ += [C]  # converged C
                    cnt += T; rdn += R  # loop cost
        r = _r + rdn / (cnt or eps)
        oC_ = term_C_+ C_
        if C_ and Up * (lc*wcC / (r*ccC)) > avd:
            uN_ = {n for C in oC_ for n in C.E_}
            totL= len(uN_) * len(oC_); mL = sum(m>avm for C in oC_ for n,m in zip(C.E_,C.m_) if n in uN_)
            olp = (mL - len(uN_))/ ((totL-len(uN_)) or eps)  # 0: disjoint, 1: fully fuzzy
            if gv_(olp * (lc/r) * ((len(oC_)-1)*wL) - avcP):
                oC_ = cluster_P(oC_,root,_j); break
            else:
                for n in N_: n._root_ = n.root_; n.root_ = [rt for rt in n.root_ if rt[0] in term_C_]
                _C_ = C_  # for next loop
        else: break
    if oC_:
        for C in oC_:
            for N, m in zip(C.E_, C.m_):
                if N.m > m: C.r += 1/len(C.N_)  # xr: cross-fork redundancy
                else: N.r += 1/len(oC_)
        if oC_ := [C for C in oC_ if C.m * (C.c/C.r) > avcC]:  # -> xcomp med_N_ or G_
            for C in oC_:
                for n,m in zip(C.E_,C.m_): n.root_+= [[C,m]]
            sum2F(oC_, root, nF='Ct')
            _,oC,oR = sum_vt(oC_); oV = sum(C.c_@C.m_ for C in oC_)/len(oC_)
            tF = oF_[CoF.get().nF]; tF.c += oC; tF.r += oR; tF.V_ += [oV-iV]
    return oC_

def cluster_P(_C_,root,_j):  # matrix mean shift: parallel centroid refine to pooled nodes, new _C_ per loop

    iC_ = _C_; _m__ = 0; N_ = list({N for C in _C_ for N in C.N_})  # pool: all Ns in all Cs
    av_ = np.array([avcP *(N.r/N.c) for N in N_])  # filters per N  (weight/ cost here too?)
    while True:
        m__ = np.array([[val_(base_comp(C,N,_j,fder=0)[0],cPw_) for C in _C_] for N in N_])  # NxC
        rdn__ = (-m__).argsort(1).argsort(1)  # N redundancy in C = C rank in N
        for N in N_: N.root_ = []  # refill in sum2F
        C_, i_ = [],[]
        for i,(m_,rdn_) in enumerate(zip(m__.T, rdn__.T)):  # reform each C from its column
            v_ = m_- av_*rdn_; in_= v_> av_  # filter m/N
            if in_.any():
                C = sum2F([N for N,f in zip(N_,in_) if f], root, m_[in_], nF='C',typ=4)
                C.m = C.c_ @ v_[in_] / C.c  # mean m net of rdn
                if C.m * (C.c/C.r) > avcP:  # C eval
                    C_+= [C]; i_+= [i]
        for N in N_: N.root_ = sorted([rt for rt in N.root_ if rt[0] in C_], key=lambda rt: rt[1], reverse=True)  # C index = rdn
        if C_ and np.abs(m__-_m__).sum() * (wcP/ccP) > avm:
            _C_ = C_; _m__ = m__[:,i_]
        else: break
    if C_:
        iM,oM = [sum(C.c_ @ C.m_ for C in c_) for c_ in (iC_,C_)]; _,oC,oR = sum_vt(C_)
        tF = oF_[CoF.get().nF]; tF.c += oC; tF.r += oR; tF.V_ += [oM/len(C_) - iM/len(iC_)]  # M / crude costs
    return C_

def m_func(m_, wT=wT):  # G.m / param w/o its own column
    wm_ = m_ * wT
    return (wm_.sum()-wm_) / (wT.sum()-wT)

def sum2F(N_, root=None, m_=None, nF=None, core_=[], typ=3, m=None, nest=1):  # c|c*m -weighted sum -> CF|CL, bound to root.nF unless fuzzy C

    N = N_[0]; c_ = np.array([n.c for n in N_], dtype=float); C = c_.sum(); fC = m_ is not None
    w_ = c_ * np.array(m_) if fC else c_.copy()
    w_ /= w_.sum()
    TT = np.tensordot(w_, [n.dTT for n in N_], 1); R = w_ @ [n.r for n in N_]
    if nF=='Bt' and core_:  # orient ds outward
        TT[1]= (w_* [1 if L.nt[0] in core_ else -1 for L in N_]) @ [L.dTT[1] for L in N_]
    F = (CN if (geo:=hasattr(N,'yx')) else CF)(N_=N_,M=sum(n.M for n in N_),dTT=TT,c=C,r=R, nF=nF, root=root,typ=typ)
    if geo:  # links and higher
        F.yx,F.kern = [w_ @ np.array([getattr(n,a) for n in N_]) for a in ('yx','kern')]; F.span = w_ @ [n.span for n in N_]
        F.box = reduce(extend_box, [n.box for n in N_ if hasattr(n,'box')], np.array([np.inf,np.inf,-np.inf,-np.inf]))
    if fC:  # centroid
        F.E_ = list(N_); F.m = F.w = c_@m_ /C; F.m_ = m_; F.c_ = c_  # m: c-weighted mean membership
        for n,m in zip(N_,m_): n.root_ += [[F,m]]
    elif nF in ('Lt','Bt','Dt'):
        [add_H(F.H, n.H, F) for n in N_ if n.H]
        F.m = val_([np.abs(TT[1]) / (avad__[0]+avad__[1])])  # contrast or match for Lt, L.dTT[1]=d+dd
        # add mder+| dder+ here?
    else:
        F.m = val_(TT) if m is None else m
    if root is None: return F
    F.wTT = root.wTT
    if nF in ('Nt','Lt'): root.dTT = (root.dTT*root.c + TT*C) / (root.c+C); root.c+=C  # root r is not affected?
    if nF=='C' and typ == 3: F.F_ = list({_n for n in N_ for L in n.rim for _n in L.nt} - set(N_))  # boundary or frontier
    if nF=='Lt':  # oriented, as in base_comp
        root.angl = F.angl = (A:= [np.sum(A_:= [L.angl[0] * L.angl[1] for L in F.N_], axis=0), 1])  # Lt.angl for proj_V
        root.mang = F.mang = np.mean([comp_A(A[0], a)[0] for a in A_])
    elif nF in ('Nt','Ct'):
        if nF=='Nt':
            root.yx,root.kern,root.box = F.yx,F.kern,F.box; root.span=np.hypot(*(F.box[2:]+1 -F.box[:2])) / 2  # extent, as in PP2N
            for n in N_: n.root = root
        if (Ft:=getattr(root,nF,[])) and nest: F.H = copy(Ft.H) + [Copy_(Ft, root=root)]
        else: [add_H(F.H, n.H, F) for n in N_]
    if not fC and nF and hasattr(root,nF): setattr(root,nF,F)  # Nt|Lt|Bt|Rt|C, not L.tF
    return F

def add2F(F,f, merge=0, fH=1, fFt=0,_j=0):  # unpack for batching in sum2F

    if F.c:
        C=F.c+f.c; _w,w = F.c/C, f.c/C; F.r = F.r*_w + f.r*w; F.c = C
        if isinstance(F,CoF) and isinstance(f,CoF): F.fw += f.m  # sum subtree gain, fixed cost, extensive: no weighting?
        setattr(F, 'dTT', getattr(F,'dTT')*_w + getattr(f,'dTT')*w)
    else:
        setattr(F,'dTT',getattr(f,'dTT')); F.c=f.c; F.r=f.r
        if isinstance(F,CoF) and isinstance(f,CoF): F.fw=f.m
    F.m = val_(F.dTT); F.M += f.M
    if merge <2:
        F.N_ += (f.N_ if merge else [f])
    if fC := merge==1 and (getattr(F,'E_',0) or getattr(f,'E_',0)):  # if either
        sum2F(list(set(F.E_+f.E_)), F, nF='C')  # provisional
    if F.nF=='Lt' and (R:= F.root) is not None:  # rng+ merge into root.Lt, skip dF: no root, full=0 links have no angl
        R.dTT = (R.dTT*R.c + f.dTT*f.c) / (R.c+f.c); R.c += f.c  # complete root binding, as in sum2F
        R.angl = F.angl = [A:= np.sum(A_:= [L.angl[0] * L.angl[1] for L in F.N_], axis=0), 1]
        R.mang = F.mang = np.mean([comp_A(A, a)[0] for a in A_])
        for N in f.N_: N.root = F
    if fH==2: F.H += [f]  # f is F's next level
    elif fH and hasattr(F,'H') and getattr(f,'H',None): add_H(F.H, f.H, F)  # redundant to add_Nt?
    if not fC and getattr(f,'Ct',None) and hasattr(F,'Ct'): add2F(F.Ct, f.Ct, merge=1)
    return F

def add_H(H,h, root, fN=0):
    for i, (Lev,lev) in enumerate(zip_longest(H, h)):  # bottom-up
        if lev is not None:
            if Lev:
                if lev: add2F(Lev,lev,1)  # unpack nested Hs in add2H (both are CF levs)
            else:  # Lev is list or None, lev is CF or list
                new_lev = Copy_(lev, root, cls=(CF,CN)[fN]) if lev else []
                if Lev is None: H.append(new_lev)  # pack empty list to preserve level
                else:           H[i] = new_lev  # replaces empty list with lev
# utilities
def F2N(F):  # convert for cross_comp

    Nt = Copy_(F, root=F, cls=CF,typ=3); Nt.N_=F.N_; L_=F.L_; H = F.H  # replace in cross_comp
    if not hasattr(F,'prim'): F.prim = []
    F.__class__ = CN; F.Nt = Nt
    [setattr(F, ft, CF(root=F)) for ft in ('Lt','Bt','Dt','Ct','Xt','Rt') if not getattr(F, ft, None)]
    box = F.box if hasattr(F, 'box') else np.array([np.inf,np.inf,-np.inf,-np.inf])  # keep existing box
    Na_ = dict(H=copy(H), mang=1, box=box, exe=0, root_=copy(F.root_), compared = set())
    if not hasattr(F, 'kern'):  # CF | PP, no overlap for Cs (only CF)
        Na_.update(kern=np.zeros(4), span=1, angl=None, yx=np.zeros(2))
    for k,v in Na_.items(): setattr(F, k, copy(v))
    if L_: F.H += [sum2F(L_, F)]
    return F

def Copy_(N, root=None, r=1, cls=None, init=0, typ=None, froot=0):
    cls = cls or type(N)
    a = dict(dTT=N.dTT*r,m=N.m,d=N.d,M=N.M,c=N.c,r=N.r, root=root or N.root, nF=N.nF,wTT=copy(N.wTT),typ=N.typ if typ is None else typ,
             N_=copy(N.N_), L_=copy(N.L_))
    if hasattr(N, 'w'): a['w'] = N.w
    if getattr(N,'nt',None): a['nt'] = copy(N.nt)
    if isinstance(N, CN): a.update(yx=copy(N.yx), kern=copy(N.kern), span=N.span, angl=[copy(N.angl[0]), N.angl[1]] if N.angl else None)
    if hasattr(N, 'root_'): a.update(root_=copy(N.root_))  # CC
    if isinstance(N,CoF): a.update(call_=copy(N.call_), typ_=copy(N.typ_) if hasattr(N,'typ_') else [], fw=N.fw if hasattr(N,'fw') else 0, fc=N.fc,fr=N.fr)
    C = cls(**a)
    if isinstance(N, CN):
        if init:
            C.yx=[N.yx]; C.angl=[copy(N.angl[0]), N.angl[1]] if N.angl is not None else None
            C.L_=[l for l in N.rim if l.m>avm]; N.root=C; C.N_=[N]
        else:
            for f in ('Nt','Lt','Bt','Dt','Ct','Xt','Rt'):
                setattr(C, f, Copy_(getattr(N,f), root=C))
                if f in ('Nt','Lt','Bt','Dt','Ct'): getattr(C,f).H = [Copy_(lev, root=C) if lev else [] for lev in getattr(N,f).H]
            C.angl=deepcopy(N.angl); C.yx=copy(N.yx); C.box=copy(N.box); C.mang=N.mang; C.exe=N.exe; C.root_=list(N.root_)
    if hasattr(N,'mt_'): C.mt_ = np.array(N.mt_, copy=True)
    if hasattr(N,'rT'): C.rT = copy(N.rT)
    if froot:
        for n in C.N_+C.L_: n.root = C  # reassign for feedback, or root_+= if multiple roots?
    return C

def extend_box(_box, box):
    y0, x0, yn, xn = box; _y0, _x0, _yn, _xn = _box
    return np.array((min(y0,_y0), min(x0,_x0), max(yn,_yn), max(xn,_xn)))

def sort_H(H, fi):  # lev.rc = complementary to root.rc and priority index in H, if selective and aligned

    i_ = []  # priority indices
    for i, lay in enumerate(sorted(H.node_, key=lambda lay: [lay.m,lay.d][fi], reverse=True)):
        di = lay.i - i  # lay index in H
        lay.r += di  # derR - valR
        i_ += [lay.i]
    H.i_ = i_  # H priority indices: node/m | link/d
    if fi > 1: H.root.node_ = H.node_
    # more advanced ordering: dH | H as medoid cluster of layers, nested cent_TT across layers?

def eval(V, weights):  # conditional progressive eval, with default avm in weights[0]
    W = 1
    for w in weights:
        W *= w
        if V < W: return 0
    return 1
def mdecay(L_):  # slope function
    L_ = sorted(L_, key=lambda l: l.span)
    dm_ = np.diff([l.m/l.c for l in L_])
    ddist_ = np.diff([l.span for l in L_])
    return - (dm_/ eps_(ddist_)).mean()  # -dm/ddist

def proj_L_(pairs, r, _j=0):
    pL_ = []
    for _N,N in pairs:
        if N is _N or len(_N.H)!=len(N.H) or set(N.rim) & set(_N.rim) or N in _N.E_ or _N in N.E_ or N in _N.C_ or _N in N.C_:
            continue  # same-composition and not already in counter-elements | Cs:
        dy_dx = _N.yx-N.yx; lc = min(_N.c,N.c); lr = (_N.r+N.r)/2; dist = np.hypot(*dy_dx); rdist = dist/avdist
        pTT = (N.dTT +_N.dTT) /2  # bilateral projection, directional for dTT[1]?
        if N.nt:  # val = contrast in der+
            ad_ = abs(pTT[1]); pTT[0] *= ad_/ (avad__[_j]+avad__[_j+1] + ad_)
        Dec = (1- (1- (dec:= avmp**rdist))/-np.log(dec)) * dist * (lc/(lr+r))  # induction Dec
        pTT *= Dec; pm = val_(pTT, Nw_)
        pM = (N.M +_N.M) * Dec  # shortcut?
        if pM > avPrj:  # refine pTT:
            _tt,_w = proj_N(_N,dist,-dy_dx, r,_N.c,_j)  # spec/ N
            tt, w = proj_N(N,dist, dy_dx, r,N.c,_j)
            pTT = (tt*w +_tt*_w) / (_w+w)
            if N.nt:  # val = contrast in der+
                ad_ = abs(pTT[1]); pTT[0] *= ad_/ (avad__[_j]+avad__[_j+1] + ad_)
            pM = (pm:=val_(pTT,Nw_)) * Dec
        pL_ += [[dist, dy_dx,_N,N, lc,lr, pTT, pm, pM]]  # projection, criterion
    return pL_

def proj_N(N, dist, A,_r,_c, j=0):  # arg rc += N.rc+Nw, recursively specify N projection val, add pN if comp_pN?

    def proj_TT(L, pTT, lend_=1):  # accumulate L' projected dTT, f_: borrow | lend
        avad_ = avad__[j] + avad__[j+1]  # L.dTT[1] = d + dd: dLevs j and j+1
        cos_d = L.angl[0].dot(A) / ((np.hypot(*L.angl[0]) * dist) or eps)  # signed L x gap alignment
        m_,d_ = L.dTT; ad_ = np.abs(d_)
        pd_ = d_ * cos_d * Dec  # projected signed d, +ve: input increases toward target
        nd_ = -pd_ * (pd_ < 0)  # projected decrease, 0 where input increases
        pm_ = m_ * lend_* Dec / (1+ nd_/(avad_+ad_))  # pm_- neg d_
        w = (L.c/L.r) * L.span  # proj * c * span
        pTT += np.array([pm_,pd_]) * w
        return w
    Dec = avmp ** (dist/avdist)  # common decay, as in proj_L_
    pTT, W = np.zeros((2,8)), 0
    for L in N.L_:  W += proj_TT(L, pTT, 1- N.Bt.dTT[0] if N.Bt else 1)  # int links lend to Bt
    for L in N.B_:  W += proj_TT(L, pTT, N.Lt.dTT[0])  # boundary links borrow from Lt
    for L in N.rim: W += proj_TT(L, pTT)  # ext links
    pTT /= W or eps
    tF=oF_[CoF.get().nF]; tF.c+=W; tF.r+=_r; tF.V_+=[val_(pTT)*(W/_r)]
    return pTT, W

''' frame expansion: cross_comp lower-tile N_,C_, forward results to next lev, project feedback to scan new lower windows
add comp_prj_nt?
def comp_prj_dH(_N, N, ddH, rn, link, angl, span, dec):

    # comp proj dH to actual dH-> surprise, not used
    _cos_da = angl.dot(_N.angl) / (span * _N.span)  # .dot for scalar cos_da
    cos_da = angl.dot(N.angl) / (span * N.span)
    _rdist = span / _N.span
    rdist  = span / N.span
    prj_DH = add_H(proj_H(_N.derH, _cos_da, _rdist * dec),
                   proj_H(N.derH, cos_da, rdist * dec))  # comb proj dHs
    # add imagination: cross_comp proj derHs?
    # Et+= confirm:
    dddH = comp_H(prj_DH, ddH, rn, link)
    link.m += dddH.m; link.d += dddH.d; link.c += dddH.c; link.dTT += dddH.dTT
    add_H(ddH, dddH)    
'''
def proj_focus(PV__, new__, y, x, tile, elev):  # radial accum of projected focus value in PV__, new__: unprocessed cells

    H, W = PV__.shape  # = win__
    m = val_(tile.dTT, tile.wTT[0] * Frmw_); c = tile.c  # rel match
    d = (np.abs(tile.dTT[1]) / avad__[0]) @ wT / wT.sum()  # rel |d| in m weights, sign in angl
    A = tile.angl[0] * tile.angl[1] if tile.angl else np.zeros(2)  # direction of increase, as in base_comp, angl=None if no Lt
    Vm = (m - avm) * c  # dTT is averaged: *c for both
    Vd = d * tile.mang * c
    nA = np.hypot(*A) or eps
    Dec = avmp ** (np.hypot(H**elev,W**elev) / (np.hypot(*(tile.box[2:] - tile.box[:2])) + eps))  # decay in units of tile span
    for n in range(1, max(y, x, H - 1 - y, W - 1 - x) + 1):  # rim layer n: (2n+1)^2 kernel perimeter, 8n cells
        rim = np.arange(-n, n + 1)
        dy_ = np.r_[np.full(2 * n + 1, -n), np.full(2 * n + 1, n), rim[1:-1], rim[1:-1]]  # top, bottom rows, left, right cols w/o corners
        dx_ = np.r_[rim, rim, np.full(2 * n - 1, -n), np.full(2 * n - 1, n)]
        y_,x_ = dy_+y, dx_+x; i_ = (y_>=0) & (y_<H) & (x_>=0) & (x_<W)  # clip to frame
        dy_,dx_,y_,x_ = dy_[i_], dx_[i_], y_[i_], x_[i_]
        dist_ = np.hypot(dy_, dx_)  # diag = 1.41 axial
        pV_ = (Vm + Vd * (dy_ * A[0] + dx_ * A[1]) / (dist_ * nA)) * Dec ** dist_  # layer projection: signed alignment, decay by cell dist
        PV__[y_, x_] += new__[y_, x_] * pV_  # skip processed cells
        if pV_.max() * Dec < avm:
            break  # projected next-layer max < min adjustment

def trace_edge(N_,_G_,_TT,_C, r,root):  # cluster contiguous shapes via PPs in edge blobs or lGs in boundary/skeleton?

    L_,cT_ = [], set()  # comp co-mediated Ns:
    for N in N_:  # PPs
        B_= []; _N_= [rN for B in N.B_ for rN in B.root_ if rN is not N]  # + node-mediated
        for _N in list(set(_N_)):  # share boundary or cores if lG with N, same val?
            cT = tuple(sorted((N.id,_N.id)))
            if cT in cT_: continue
            cT_.add(cT)
            dy_dx = _N.yx-N.yx; dist = np.hypot(*dy_dx)  # Rc = r+ (N.r+_N.r)/2
            L = comp_N(_N,N, r,min(N.c,_N.c),A=dy_dx, span=dist)  # dPP, in N.rim
            m = np.array(val_(L.dTT,Trcw_)) * ((L.c+wTrc)/(r+cTrc))
            if m > 0:      L_ += [L]
            elif -m > avTrc: B_ += [L]  # contrast: the opposite side of marginal predictability?
        N.B_ = B_
    Gt_ = []; fin_ = []
    for N in N_:  # flood-fill G per seed N
        if N.rim: N.Rt = sum2F(N.rim,root=N,nF='Rt')
        for B in N.B_: B.root_ = []
        if N in fin_: continue
        fin_ += [N]; _N_=[N]; Gt=[]; N.root=Gt
        n_,ntt,nc = [N],N.dTT.copy(),(N.c or 1); l_,ltt,lc = [],np.zeros((2,8)),0; b_,btt,bc = copy(N.B_),np.zeros((2,8)),0  # Gt
        while _N_:
            _N = _N_.pop(0)
            for L in _N.rim:
                if L in L_:
                    if L.m>avm:  # pos L only?
                        n = L.nt[0] if L.nt[1] is _N else L.nt[1]
                        if n in N_:
                            if n.root is Gt: continue
                            l_+=[L]  # default link
                            if n in fin_:  # merge n root
                                _root = n.root; n_+=_root[0];l_+=_root[3]; b_+=_root[6]; _root[-1]=1
                                for _n in _root[0]: _n.root = Gt
                            else: _N_+=[n]; n_+=[n]; b_+=n.B_; fin_ += [n]  # add single n
                            n.root = Gt
        ntt,nc,_ = sum_vt(n_, wTT=ttTrc)
        if l_: ltt,lc,_= sum_vt(l_, wTT=ttTrc); ltt*=lc/nc
        if b_: btt,bc,_= sum_vt(b_, wTT=ttTrc); btt*=bc/nc  # needs a review
        Gt += [n_,ntt,nc, l_,ltt,lc, b_,btt,bc, 0]; Gt_+=[Gt]
    G_, TT,C,R = [],np.zeros((2,8)),0,0
    for n_,ntt,nc,l_,ltt,lc,b_,btt,bc,merged in Gt_:
        if not merged:
            if gv_(val_(ntt+ltt+btt, Trcw_) * ((nc+lc+bc)/r) - avTrc):  # wrap singletons
                TT += ntt+ltt+btt; C += nc+lc+bc; R += r*(nc+lc+bc)  # add Bt from neg Ls per PP?
                Ft = [sum2F(F_,nF=nF,core_=n_) if F_ else CF(nF=nF,m=1) for F_,nF in zip((n_,l_,b_),('Nt','Lt','Bt'))]
                G_+= [Ft2G(Ft,[],root, ttTrc,r,0)]  # edge G sub+?
            else:
                for N in n_: N.root=root
    if val_(TT,root.wTT[0]*Trcw_) * (C/(r+1)) * ((len(G_)-1)*wL) > avTrc:
        _G_+=G_; _TT+=TT; _C+=C  # concat in tile
        iV = sum(N.m*N.c for N in N_)/len(N_); oV = sum(G.m*G.c for G in G_)/len(G_)
        tF = oF_[CoF.get().nF]; tF.c += C; tF.r += R/C; tF.V_ += [oV-iV]
    return _G_, _TT, _C, r+R/_C

# comp_slice hand-off:
def vect_edge(T, rV=1):  # T=tile, PP_ cross_comp and floodfill to init focal frame graph, no recursion:

    global avm,avd,Fw_,Fc_  # /= projected V change:
    def PP2N(PP):
        P_,L_,B_,verT,latT,A,S,box,yx, m,d,c = PP
        kern = np.array(latT[:4])
        [mM, mI, mG, mA, mL], [dM, dI, dG, dA, dL] = verT  # re-pack in dTT:
        dTT = np.array([ np.array([mM, mL, mI, mG, mA, mL, mL / 2, 0]),  # extA=0
                         np.array([dM, dL, dI, dG, dA, dL, dL / 2, 0])])
        y,x,Y,X = box; dy,dx = Y+1-y, X+1-x
        A = [np.array(A), np.sign(dTT[1] @ ttVct[1])]  # append sign
        # no CN.M until accumulation from L.M?
        PP = CN(typ=0, dTT=dTT/c, m=m/c,c=c,r=1, kern=kern/c,yx=yx,angl=A,span=np.hypot(dy/2,dx/2))  # set root in trace_edge
        m_, d_ = np.zeros(5), np.zeros(5); PP.B_ = B_; PP.box = box
        for B in B_: m_ += B.verT[0]; d_ += B.verT[1];
        ad_ = np.abs(d_); t_ = m_ + ad_  # ~ max comparand
        m = m_/eps_(t_) @ w_t[0] - avm*2  # d = ad_/eps_(t_) @ w_t[1] - avd*2
        PP.Bt = CF(N_=B_, m=m, r=2, root=PP,nF='Bt')
        for P in P_: P.root = PP
        if hasattr(P,'nt'):  # typ=1?
            PP.root_ = []  # Gd.root_: cores, no centroids? multiple PPms may share same PPd?
            for dP in P_:
                for P in dP.nt: PP.root_ += [P.root]  # PPm
        return PP
    blob_ = T.N_; G_,TT,C,R = [],np.zeros((2,8)),0,0
    for blob in blob_:
        if not blob.sign:
            if gv_(blob.G - avVct):  # proxy for comp_slice and slice_edge
                edge = slice_edge(blob, rV); L = len(edge.P_)-1
                if gv_(edge.G * (wVct*L) - sum([P.latT[4] for P in edge.P_]) * (cVct*L)):
                    PPm_ = comp_slice(edge, rV, ttVct, avad__[0][[0,2,3,4,5]],mass__[0][[0,2,3,4,5]])  # add comp_slice's weights?
                    N_ = [PP2N(PPm) for PPm in PPm_]
                    for PPd in edge.link_: PP2N(PPd)  # we don't form Gds?
                    for N in N_:
                        if N.B_:
                            PPd_ = list({B.root for B in N.B_}); N.Bt = sum2F(PPd_, nF='Bt')
                            N.Bt.N_ = PPd_; [setattr(B,'root',N.Bt) for B in PPd_]
                    m,tt,c,r = sum_vt(N_, fm=1, wTT=ttVct); C += c
                    if gv_(m * (c/3) * ((len(PPm_)-1)*wL) - avVct):
                        G_,TT,c,R = trace_edge([F2N(N) for N in N_], G_,TT,c,3,T)  # flatten B_-mediated Gs
    if G_:
        tF=oF_[CoF.get().nF]; tF.c+=C; tF.r+=1; tF.V_+=[val_(TT)*C]
        T = Ft2G((G_,[],[]), [],T, ttVct,R)  # tile, T.N_= G_
        if gv_(T.m * (T.c/(T.r+1)) * ((len(G_)-1)*wL) - avX):
            cross_comp(T, proj_L_(combinations(G_,2),R), R)  # base in-tile xcomp, across edges
        return T

def frame_H(image, iY,iX, Y,X, rV, elev=1, max_elev=4, ffb=0):

    def fill_frame(_iy,_ix, elev, T):  # expand level_frame from pixel-level seed tile, similar to frame_blobs
        # higer tile Ly,Lx = lower tile Ly,Lx ** 2:
        frame = np.full((Ly,Lx),None, dtype=object)
        cy,cx = Ly//2, Lx//2  # seed is the center of frame
        PV__ = np.zeros([Ly,Lx])  # projected value map
        frame[cy,cx] = T; T_,tL_=[],[]; __T_=[(T,cy,cx)]  # output, shared sides, eval wave
        while __T_:
            _T_ = []  # next wave
            for _T, y,x in __T_:  # last wave
                if gv_(val_(_T.dTT,_T.wTT[0]*Frmw_) * (_T.c/_T.r) - avFrm):
                    T_ += [_T]
                    proj_focus(PV__,frame==None,y,x,_T,elev)  # -> projected value map
                    for _y,_x in ((y-1,x), (y+1,x), (y,x-1), (y,x+1)):  # fill 4 adjacent cells
                        if not (0<=_y<Ly and 0<=_x<Lx) or frame[_y,_x] is not None: continue  # outside frame or checked
                        if gv_(PV__[_y,_x] - avFrm):  # accumulated from all adjacent tiles
                            iy = _iy + (_y-cy) * Ly**elev; ix = _ix + (_x-cx) * Lx**elev  # cell coords in image
                            if T := frame_H(image, iy,ix, Y,X, rV,max_elev=elev):  # side tile agg+-> seed level
                                _T_+= [(T,_y,_x)]; frame[_y,_x]=T
                                tL_+= [(frame[y_,x_],T, (_iy+ (y_-cy)*Ly**elev, _ix+ (x_-cx)*Lx**elev),
                                        (iy,ix)) for y_,x_ in ((_y-1,_x),(_y+1,_x),(_y,_x-1),(_y,_x+1))
                                       if 0<=y_<Ly and 0<=x_<Lx and frame[y_,x_]]  # sides of filled _Ts
                            else: frame[_y,_x] = 0
            __T_ = _T_
        if T_:
            TT,C,R = sum_vt(T_, wTT=Frmw_); R += elev
            if val_(TT,Frmw_)*C > avFrm*R:
                return T_, [(_t,t,_yx,yx) for _t,t,_yx,yx in tL_ if _t in T_ and t in T_], C,R
        return [],[],0,0
    Fr, aH,oH = [],[],[]; aTT=oTT=np.zeros((2,8)); global avm,avd  # regime refs across levs / ffeedback
    T = vect_edge( frame_blobs_root( comp_pixel( image[iY:iY+Ly**elev, iX:iX+Lx**elev]), rV), rV)  # base process
    while T and elev < max_elev:
        tile_,tL_,C,R = fill_frame(iY, iX, elev, T)  # seed tile -> sparse higher scope tile( oH( aH
        if tile_:
            Fr = CN(wTT=ttFrm)  # concat tile C_ and G_:
            if C_:= [C for t in tile_ for C in t.C_]: sum2F(C_,Fr,nF='Ct')
            G_ = comb_G_(Fr, [g for t in tile_ for g in t.N_], [],tL_)
            m,_, c,r = sum_vt(G_, fm=1)  # C_ support is in G_
            if gv_(m * (c/(r+1))- avX):  # xcomp unpacked tiles
                if cross_comp(Fr, proj_L_(combinations(G_+C_,2), r), r):
                    if ffb: Fr, aTT,oTT, aH,oH = ffeedback(Fr,aTT,oTT,aH,oH)  # term,form oH ( aH, ffb=1 in main, not in side tiles
                    elev += 1; T=Fr  # next-extension seed
                else: break
            else: break
        else: break
    if Fr: tF=oF_[CoF.get().nF]; tF.c+=Fr.c; tF.r+=Fr.r; tF.V_+=[val_(Fr.dTT)*(Fr.c/Fr.r)]
    return Fr if max_elev > 1 else T  # base tile if no elevation

def comb_G_(root, G_,rL_,tL_=[], _r=1,_j=0):  # flat merge of root Gs connected by +ve seam Ls, transitive
    def top(n):  # root G
        while n and n not in G_: n = n.root
        return n
    rL_ = set(rL_)  # non empty from sub_tile_, else initempty
    for _t,t,_yx,yx in tL_:
        for _N,N in product([n for g in _t.N_ for n in g.N_], [n for g in t.N_ for n in g.N_]):
            dy_dx = (_N.yx+_yx) - (N.yx+yx); dist = np.hypot(*dy_dx)
            if dist < _N.span+N.span:
                L = comp_N(_N,N, (_N.r+N.r)/2, min(_N.c,N.c), A=dy_dx,span=dist,_j=_j)
                if L.m > avm: rL_.add(L)
    V_ = {}  # summed side L value per G pair
    for L in rL_:
        _G,G = top(L.nt[0]), top(L.nt[1])
        if L.m > avm and _G and G and _G is not G:
            k = frozenset((_G,G))
            V_[k] = V_.get(k,0) + (L.m-avm) * L.c/(L.r+_r)
    gg_ = [[G] for G in G_]  # merge groups, init single G
    for _G,G in [k for k,V in V_.items() if V > avcN]:
        _gg = next(gg for gg in gg_ if _G in gg)
        gg = next(gg for gg in gg_ if G in gg)
        if _gg is not gg: _gg += gg; gg_.remove(gg)  # transitive
    oG_ = []
    for gg in gg_:
        if len(gg)==1: oG_ += gg; continue
        N_ = [n for G in gg for n in G.N_]
        L_,B_,R_ = [],[],[]
        for L in {l for n in N_ for l in n.rim}:
            if L.nt[0] in N_ and L.nt[1] in N_: L_ += [L]  # internal
            elif L.m > avm: R_ += [L]  # +ve external
            else: B_ += [L]  # perimeter contrast
        oG_ += [Ft2G([N_,L_,B_], R_,root,ttcN,_r,_j)]
    sum2F(oG_, root, nF='Nt', nest=0)  # flat: same level
    return oG_

def ffeedback(frame, _TT,oTT, aL,oL):  # recompute filters from regime drift; fork: reform oF_ on cross-regime drift

    global avm,avd,avmp,aDM,DM,PM,Dist,LC,avdist, avFrm,avX,avTrc,avN,avF,avE,avcN,avcC,avcP,avsG,avBac,avPrj,avVct, oF_,nF_,iF_, p___,m___,gc__, d___,cc__,acov__

    def Mass_(Dec):  # per dLev: avad from comps, mass from clusters
        for p__,m__,gc_,d__,cc_, mass_,avad_,acov_ in zip(p___,m___,gc__,d___,cc__, mass__,avad__,acov__):
            acov_ *= Dec  # past evidence, decayed by relative span
            if cc_:
                cc_ = np.array(cc_)[:,None]; avad_[:] = (d__*cc_).sum(0) / cc_.sum()  # mean |d| / param
            if gc_:
                gc_ = np.array(gc_)[:,None]; C = gc_.sum()
                devI__ = p__ - (p__*gc_).sum(0) / C  # |param| dev / G
                devM__ = m__ - (m__*gc_).sum(0) / C  # dev of G.m w/o own column / G
                covI__ = devI__ * devM__ * gc_
                acovI_ = np.abs(covI__).sum(0)  # epoch evidence
                mass_[:] = (mass_*acov_ + covI__.sum(0)) / eps_(acov_+acovI_)  # -1:1: prior * past evidence + epoch share * epoch evidence
                acov_ += acovI_
    '''
    val/G: rsplit_, rmerge_, 
    whole_: c of the largest sub-G after sub+ / G.c
    split_: G.c / c of the G it's in after comb_G_
    avL,avB, whole, apart = [np.average(v_, weights=M_) for v_ in (split_, merge_, whole_, apart_)]
    covL_ = (rsplit_-avL) * (whole_-whole) * M_  # co-deviation of resistance and outcome, like covI__
    covB_ = (rmerge_-avB) * (apart_-apart) * M_
    wLt = covL_.sum() / (np.abs(covL_).sum() or eps)  # 0 if the outcome is the same for all Gs
    wBt = covB_.sum() / (np.abs(covB_).sum() or eps) '''
    for oF in oF_:
        if oF.V_: oF.w += sum(oF.V_) + sum(oF.gV_); oF.V_ = []  # all extensive
    dTT = dc = dr = 0
    _ac,_ar = (aL.c,aL.r) if aL else (0,0); _oc,_or = (oL.c,oL.r) if oL else (0,0)
    # H init @ 1st term:
    if aLev := dFilt(frame,'aH',wBac, cBac,_TT):  # update filters per Lev: lev_
        aL= aLev; dTT = aL.dTT-_TT; _TT=aL.dTT; dc= aL.c-_ac; dr= aL.r-_ar  # draft
        avm = val_(_TT)  # filters *= avm
        avFrm,avX,avTrc,avN,avF,avE,avcN,avcC,avcP,avsG,avBac,avPrj,avVct = [avm*c/w for c,w in zip(cF_,wF_)]  # / aLev?
        Mass_(avmp ** (frame.span/avdist))  # decay
        avmp = PM/ (PM+aDM); avdist = Dist / LC  # relative M adjustment, 0:1, DM: bias / rdist only
        aDM = PM= DM= LC= Dist= 0
        p___,m___,gc__,d___,cc__ = ([[[] for _ in mass__] for _ in range(5)])
        if oLev := dFilt(frame,'oH', wBac, cBac**2, oTT):
            oL= oLev; dTT += oL.dTT- oTT; oTT=oL.dTT; dc+=oL.c-_oc; dr+=oL.r-_or
            for _oF in copy(oF_): _oF.body = [split_oF(t,_oF) for t in _oF.body]
            oF_ = clust_oF_(); map_ = {}
            for T in oF_:
                if T.N_:  # new clustered T
                    T.caller_ = set().union(*[F.caller_ for F in T.N_]); T.c = sum(F.c for F in T.N_)
                    for F in T.N_:
                        if nF_[F.nF] is not None: map_[nF_[F.nF].name] = T.fdef.name  # map oFs to oF clusters
            nF_ = [oF.fdef for oF in oF_]
            iF_.clear(); iF_.update({fd.name: i for i,fd in enumerate(nF_)})
            for oF in oF_:
                for n in call_sites(oF.fdef):  # callees may be replaced
                    if n.func.id in map_: n.func.id = map_[n.func.id]
            inject_oF_(oF_, globals())
    if dc: tF=oF_[CoF.get().nF]; tF.c+=dc; tF.r+=dr; tF.V_+=[val_(dTT)*(dc/dr)]
    return frame, _TT, oTT, aL, oL

def dFilt(frame, nF, w, c, _dTT):  # drift-gated regime termination for aH and oH

    H = frame.Nt.H
    n = ('aH','oH') if nF=='aH' else ('oH',)
    i = next((j+1 for j in reversed(range(len(H))) if H[j].nF in n), 0)  # packed levs
    if tail := H[i:] if nF=='aH' else [l for l in H[i:] if l.nF=='aH']:  # lev_| aH_
        D = sum(np.sum(np.abs(t.dTT-_dTT) * wTT) for t in tail)  # drift
        if (vD := D*w - avm*c) > 0:  # update value
            seg = CN(nF=nF, root=frame); seg.H=tail; seg.dTT = tail[-1].dTT; seg.c = sum(l.c for l in tail)  # default regime summary
            if vD > avm:
                seg.dTT,seg.c,seg.r = sum_vt(tail); seg.m = val_(seg.dTT)  # deep summary
            H = frame.Nt.H; frame.Nt.H = H[:i]+[seg]; seg.Nt.H = tail
            return seg

def add_fH(nlev):  # add dLevs: filters + their empty sample lists
    while len(mass__)<nlev:
        mass__.append(copy(mass__[-1]) if mass__ else np.zeros(8))  # init from j-1: d of massive is massive
        avad__.append(copy(avad__[-1]) if avad__ else copy(wT))
        acov__.append(copy(acov__[-1]) if acov__ else np.zeros(8))  # inherit evidence with the prior
        p___.append([]); m___.append([]); gc__.append([]); d___.append([]); cc__.append([])

if __name__ == "__main__":  # './images/toucan_small.jpg' './images/raccoon_eye.jpeg', add larger global image
    trace_func(vars()); g = vars()
    parse_funcs(["agg_recursion.py"])   # populate nF_
    for oF in oF_: oF.fdef = nF_[oF.nF]  # update fdef with ast node
    inject_oF_(oF_,g)
    Y, X = imread('./images/toucan.jpg').shape
    add_fH(2)  # filters for 2 dLevs for base_comp
    frame = frame_H(image=imread('./images/toucan.jpg'), iY=Y//2 -31, iX=X//2 -31, Y=Y, X=X, rV=1, ffb=1)
    # search frames ( tiles inside image, at this size it should be 4K, or 256K panorama, won't actually work on toucan