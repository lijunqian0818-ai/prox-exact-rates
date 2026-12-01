"""Exact/symbolic checks for the stepwise composition rule of the paper (Theorem "stepwise
composition rule", Section "A stepwise sufficient condition for the sum rule"; complete proof in
the appendix "The stepwise composition rule: complete proof"):
the identities of the lemmas "one-step identity, S > 0", "one-step identity, S = 0" and
"conversion", the relation C = S + alpha + kappa - (S + alpha)^2 with kappa = 2S(S + alpha)/alpha
(variable y below) used in the proof of the first one,
the diagonal entries of the lemma "the 2x2 block", the factorisation of C + S + alpha, and the
rational entries of the table of examples in that section (the two rows with sqrt 2 are
checked in Lean, lean/ProxExactRates/StepwiseD1.lean).
One-dimensional symbols suffice: each identity is linear in the inner products (polarisation).
Usage (from the repository root): python verify/thmD1_verify.py
(expected: all printed differences 0, and a final line "OVERALL: PASS")"""
import sympy as sp
from fractions import Fraction as Fr
S,A,Ap,a=sp.symbols('S A Ap alpha',real=True)
# 1-D symbols suffice: the identities are linear in the inner products
x,u,g,gp,gu,s,sp_,f,fp,fu,h,hp,hu=sp.symbols('x u g gp gu s sp f fp fu h hp hu',real=True)
xp=x-a*(g+sp_)
Sp=S+a
C=Sp*((2-a)*S+a*(1-a))/a
y=2*S*Sp/a; z=2*S**2/a
def V(Sv,Av,X,G,Sg,Fv,Hv): return (X-u)**2+Sv**2*(G+Sg)**2+Av*(G-gu)**2+2*Sv*(Fv+Hv-fu-hu)
Qf=lambda fi,fj,xi,xj,gi,gj: fi-fj-gj*(xi-xj)-sp.Rational(1,2)*(gi-gj)**2
Qh=lambda hi,hj,xi,xj,sj: hi-hj-sj*(xi-xj)
d=g-gp; b=g-gu
lhs=V(S,A,x,g,s,f,h)-V(Sp,Ap,xp,gp,sp_,fp,hp)
rhs=(2*a*(Qf(fu,f,u,x,gu,g)+Qh(hu,hp,u,xp,sp_))+(2*S+2*a+y)*Qf(f,fp,x,xp,g,gp)+y*Qf(fp,f,xp,x,gp,g)
     +(2*S+z)*Qh(h,hp,x,xp,sp_)+z*Qh(hp,h,xp,x,s)+S**2*(s-sp_)**2+(C-Ap)*d**2+(A+a-Ap)*b**2+2*Ap*d*b)
print('one-step identity, S > 0: difference',sp.simplify(sp.expand(lhs-rhs)))
# S=0 version without h(x), s
V0=(x-u)**2+A*(g-gu)**2
rhs0=(2*a*(Qf(fu,f,u,x,gu,g)+Qh(hu,hp,u,xp,sp_))+2*a*Qf(f,fp,x,xp,g,gp)+(C.subs(S,0)-Ap)*d**2+(A+a-Ap)*b**2+2*Ap*d*b)
print('one-step identity, S = 0: difference',sp.simplify(sp.expand(V0-V(a,Ap,xp,gp,sp_,fp,hp)-rhs0)))
# C identity
print('relation for C: difference', sp.simplify(C-(S+a+y-Sp**2)))
# conversion
q=g+s
print('conversion identity: difference',sp.simplify(sp.expand(V(S,A,x,g,s,f,h)-4*S*(f+h-fu-hu)-(2*S*(Qf(fu,f,u,x,gu,g)+Qh(hu,h,u,x,s))+(x-u-S*q)**2+(A+S)*b**2))))
# PSD
T=C+A+a; D=A+a; App=C*D/T
print('2x2 block, diagonal entries: differences',sp.simplify(C-App-C**2/T),sp.simplify(D-App-D**2/T))
print('C+S+a',sp.factor(sp.simplify(C+S+a)))
print('-C-a at alpha=2',sp.expand((-C-a).subs(a,2)), ' -C-a general', sp.expand(sp.simplify(-C-a)))
def Cf(S,a): return (S+a)*((2-a)*S+a*(1-a))/a
def chain(sch):
    S,A=Fr(0),Fr(0); out=[]
    for al in sch:
        c=Cf(S,al); T=c+A+al
        if T>0: A=c*(A+al)/T
        elif c==0 and A+al==0: A=Fr(0)
        else: out.append(('break',S,A,al,c,T)); return out
        S+=al; out.append((S,A,c,T))
    return out
for sch in [[Fr(1),Fr(8,5)],[Fr(8,5),Fr(1),Fr(31,20)],[Fr(8,5),Fr(3,2)],[Fr(3,2),Fr(3,2)],[Fr(1),Fr(1)],[Fr(6,5),Fr(9,5)],[Fr(3,2)],[Fr(1),Fr(1),Fr(1),Fr(9,5)]]:
    r=chain(sch); print([str(v) for v in sch], r, 'A+S' , (r[-1][1]+r[-1][0]) if r[-1][0]!='break' else '')
def cr(sch):
    out=[]
    for t,g in enumerate(sch):
        R=sum(sch[t:]); out.append(g+g/(2*R))
    return [str(v) for v in out]
for sch in [[Fr(1),Fr(8,5)],[Fr(8,5),Fr(1),Fr(31,20)],[Fr(8,5),Fr(3,2)]]:
    print('CR',[str(v) for v in sch],cr(sch))

# ---- summary ----
_ok = []
_ok.append(sp.simplify(sp.expand(lhs-rhs)) == 0)
_ok.append(sp.simplify(sp.expand(V0-V(a,Ap,xp,gp,sp_,fp,hp)-rhs0)) == 0)
_ok.append(sp.simplify(C-(S+a+y-Sp**2)) == 0)
_ok.append(sp.simplify(C-App-C**2/T) == 0 and sp.simplify(D-App-D**2/T) == 0)
_r = chain([Fr(8,5),Fr(1),Fr(31,20)])
_ok.append(_r[-1][0] == Fr(83,20) and _r[-1][1] == Fr(-8148193,4961380) and _r[-1][1] >= -_r[-1][0])
_r = chain([Fr(1),Fr(8,5)])
_ok.append(_r[-1][1] == Fr(-728,345) and _r[-1][1] >= -_r[-1][0])
_r = chain([Fr(3,2),Fr(3,2)])
_ok.append(_r[-1][:2] == (Fr(3), Fr(0)))
_ok.append(chain([Fr(8,5),Fr(3,2)])[-1][0] == 'break')
print("OVERALL:", "PASS" if all(_ok) else "FAIL", f"({sum(_ok)}/{len(_ok)} checks)")
