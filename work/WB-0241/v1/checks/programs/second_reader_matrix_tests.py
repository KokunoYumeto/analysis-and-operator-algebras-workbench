"""Section 5 (c): T(x)=sum y_j x y_j^* over an orthonormal basis y_j zeta_0 of N' zeta_0, for N = M_k (x) 1 on C^k (x) C^m, N' = 1 (x) M_m; and the sign in (2.1)"""
import numpy as np
rng=np.random.default_rng(3); cg=lambda *s: rng.normal(size=s)+1j*rng.normal(size=s)
worst=0
for it in range(400):
    k=int(rng.integers(2,5)); m=int(rng.integers(1,k+1)); r=int(rng.integers(1,m+1))
    Z=cg(k,r)@cg(r,m)                       # zeta_0 as a k x m matrix; N acts from the left, N' = transposed action from the right
    U,s,Vh=np.linalg.svd(Z); q=U[:,:r]@U[:,:r].conj().T
    # zeta_0 is cyclic for N iff Z has rank m; restrict to that case
    if r<m: continue
    z=Z.reshape(-1); B=[]                   # y = 1 (x) e_ab
    E=[np.kron(np.eye(k),np.eye(m)[:,[a]]@np.eye(m)[[b],:]) for a in range(m) for b in range(m)]
    V=np.array([e@z for e in E]).T; Q,R=np.linalg.qr(V); C=np.linalg.inv(R)   # columns of V C are orthonormal
    Y=[sum(C[i,j]*E[i] for i in range(m*m)) for j in range(m*m)]
    T=lambda x: sum(y@x@y.conj().T for y in Y)
    x=cg(k*m,k*m); x=x@x.conj().T; t=T(x); t4=t.reshape(k,m,k,m); n=np.einsum('iaja->ij',t4)/m
    e1=np.abs(t-np.kron(n,np.eye(m))).max()/np.abs(t).max()                       # T(x) belongs to N
    a=cg(k,k); A=np.kron(a,np.eye(m)); e2=np.abs(T(A.conj().T@x@A)-A.conj().T@t@A).max()/np.abs(A.conj().T@t@A).max()
    a=cg(k,k)@q; A=np.kron(a,np.eye(m)); eta=A@z; e3=np.abs(T(np.outer(eta,eta.conj()))-A@A.conj().T).max()/np.abs(A@A.conj().T).max()
    worst=max(worst,e1,e2,e3)
print('T(x) in N, T(a*xa)=a*T(x)a, T(theta_{a zeta})=aa*: largest relative error',worst)
bad=0; gap=1
for it in range(300):
    n=int(rng.integers(2,5)); w=np.exp(rng.normal(size=n)); h=np.diag(w); y=cg(n,n)
    s=np.diag(w**-.5)@y@np.diag(w**.5)      # sigma_{i/2}(y) = h^{i.i/2} y h^{-i.i/2}
    # sup of psi(y* x y)/psi(x) over x>=0 is the top eigenvalue of h^{-1/2} (y h y*) h^{-1/2}
    top=np.linalg.eigvalsh(np.diag(w**-.5)@y@h@y.conj().T@np.diag(w**-.5))[-1]; r=top/np.linalg.norm(s,2)**2; gap=max(gap,abs(r-1)+1)
print('(2.1): sup psi(y*xy)/psi(x) divided by ||sigma_{i/2}(y)||^2 differs from 1 by at most',gap-1)
