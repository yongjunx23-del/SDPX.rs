# Massive planar two-matrix model

Both benchmarks bound $E/N^2$, with $m>0$ and $\lambda=g_{\rm YM}^2 N\ge0$.
They use [one algebra](matrix_model.py) and the D=2 normalization of
[the bosonic matrix bootstrap, Eqs. (1)–(2)](https://arxiv.org/pdf/2507.21007#page=2).
For two Hermitian matrices $X_1,X_2$ with conjugate momenta $P_1,P_2$,

$$
H=\frac12\sum_{a=1}^2{\rm Tr}(P_a^2+m^2X_a^2)
  -\frac{\lambda}{2N}{\rm Tr}[X_1,X_2]^2 .
$$

Set $x,y=(X_1\pm iX_2)/\sqrt{2N}$, $d,e=i(P_1\pm iP_2)/\sqrt{2N}$ and
$t(w)=\langle{\rm Tr}(w)\rangle/N$. The crossed canonical pairs are
$(d,y)$ and $(e,x)$ with positive contact $1/N$. In these variables,

$$
K=-t(de),\quad R=t(xy),\quad V=t(xyxy)-t(xxyy),\qquad
E/N^2=K+m^2R+\lambda V,\quad K=m^2R+2\lambda V.
$$

The last identity is the stationary virial relation. Check it against
the returned moments. In a harmonic state $V=R^2$ and
$2mR=\coth(\beta m/2)$. In the singlet vacuum $2mR=1$.

## Operators and irreducible real blocks

The cutoff L counts each coordinate once and each momentum twice. A Gram
test uses operators through $\lfloor L/2\rfloor$. Since the commutator
raises weight by at most one, energy and KMS tests use
$\lfloor(L-1)/2\rfloor$. The solver receives multiplicity matrices after
rational elimination.

| Colour | $O(2)$ spin | Reflection | Charge | Dimension of one copy |
|---|---:|---|---|---:|
| SU(N) singlet | 0 | even | even | 1 |
| Traceless adjoint | 0 | $+$ or $-$ | $+$ or $-$ | $N^2-1$ |
| Traceless adjoint | $s=1,2,\ldots$ | pair of helicities $\pm s$ | $+$ or $-$ | $2(N^2-1)$ |

* $x,d$ have spin +1, $y,e$ have spin −1. Reflection interchanges
  the two helicities. For spin zero its two eigenvalues give distinct
  one-dimensional irreps. Rotations and reflection include exchange of
  the matrices and both coordinate parities.
* Charge conjugation transposes colour indices. Reversing a word also
  requires lower-order canonical contacts. Hermitian conjugation reverses
  the word, interchanges helicities and signs every momentum. Time reversal
  composed with reflection gives a real form. None of these symmetries
  is an extra independent degeneracy.
* At leading planar order, products of traces factorize in a single phase.
  Charged scalar one-point functions vanish. The singlet block is a
  moment lift of neutral trace products. Rank-one factorization is relaxed,
  as in [Appendix B](https://arxiv.org/pdf/2507.21007#page=6).
  Adjoint matrix words have the trace part subtracted. This is the
  single-open-colour-line hierarchy, not a finite-N trace-identity scheme.

The trace of an operator-valued matrix is not cyclic without contacts.
Moving a letter $a$ past a word $w$ adds
$\sum_i\epsilon(a,w_i)t(w_{<i})t(w_{>i})$ with the signed crossed pairs
above. The same rational reduction imposes stationarity
$t([H,w])=0$, the discrete symmetries and their trace multiples within L.
In the vacuum only, $G=xe-ex+yd-dy+2I$ annihilates both ends of a word.

## Ground state and Gibbs trace

For the traceless operators in each block form
$A_{ij}=t(O_i^\dagger O_j)$, $B_{ij}=t(O_jO_i^\dagger)$ and
$C_{ij}=t(O_i^\dagger[H,O_j])$. At zero temperature impose $A,C\succeq0$.
For the ungauged thermal ensemble use the stronger **operator** KMS
inequality [Eq. (1.6)](https://arxiv.org/pdf/2410.04262#page=4),

$$
\beta C\succeq D_{\rm op}(A\Vert B)
=-A^{1/2}\log(A^{-1/2}BA^{-1/2})A^{1/2}.
$$

Substituting $T=\beta C$ eliminates the epigraph variable and saturates
the multiplicity-weighted trace inequality. The thermal problem does
not project the Gibbs trace onto singlets. For the normalization in
[the two-matrix thermal benchmark, Eq. (2.5)](https://arxiv.org/pdf/2511.01209#page=4),
$g=\lambda/2$ at unit mass. Match the operator cutoff as well as the
coupling when comparing intervals.

[Projection](matrix_faces.py) handles conserved rows by a common Schur
complement. With $D=A-B$, the remainder after the linear term is

$$
D_{\rm op}(A\Vert B)-D =
D\left[\int_0^1 t((1-t)A+tB)^{-1}\,dt\right]D.
$$

For a common recession direction, keep the input kernel and epigraph
kernel separately and retain the rectangular cross term. A zero restricted
difference reduces the inverse integral to $A^{-1}/2$. Otherwise an exact
congruence produces a bordered entropy cone. A Float64 auxiliary solve
only suggests directions. Every retained direction must pass rational PSD
and linear-identity checks. Projecting to a limiting face preserves the
necessary inequalities, even when the limit requires unbounded moments.

## Independent comparisons

[Comparison bounds](matrix_bounds.py) constrain lifted energy products.
They never use the measured answer or a literature value as an input.

* Freeze $X_1$, diagonalize the $X_2$ oscillator and apply Jensen to
  the frequency sum in each row. Split the remaining kinetic energy into
  fractions $c^2$ and $1-c^2$. The harmonic part and the linear-potential
  planar Fermi integral give the lower comparison
  $mc+\frac35(9\pi^2\lambda/128)^{1/3}(1-c^2)^{2/3}$ for $0\le c<1$.
  The harmonic lower bound $m$ is also available.
* A Gaussian of frequency $\omega$ gives the upper comparison
  $\omega+(m^2-\omega^2)v+\lambda v^2$ with $v=1/(2\omega)$.
  At finite temperature the Gibbs variational principle supplies an
  upper comparison for $-\log Z(\beta)/(\beta N^2)$ by adding
  $2\log(1-e^{-\beta\omega})/\beta$ and using the thermal variance.
  Lower comparisons follow from $H\ge(1-a)E_0+aH_{\rm harmonic}$.
  Secants of the concave $-\log Z$ bound its derivative, the internal
  energy. These scalar inequalities need no extra conic solve.
* Comparisons use interval arithmetic with outward-rounded endpoints.
  The returned SDP and ORE optima still have numerical solve errors.
  Use both objective values, residuals and termination status. At
  $m=\lambda=1$ the reference vacuum interval in
  [Table II](https://arxiv.org/pdf/2507.21007#page=4) is
  $[1.172098376,1.172098408]$. A lower-order relaxation should enclose it.

## Recheckable energy bounds

For a direct solve, `--certify` adds a separate witness search after the
original objective passes all numerical checks. For zero coupling it
returns an outward enclosure of the harmonic answer. Otherwise write the
exact reduced problem as $\min q^T x$ subject to $F_0+\sum_i F_i x_i\in K$.
Use the signed objective for the upper bound. The auxiliary solve searches
with $q_i-\delta\langle e,F_i\rangle$, where $e$ is the tuple of identities
with zero rectangular parts. Add $\delta e$ to its multiplier and solve the
sparse equations $\langle z,F_i\rangle=q_i$ over the rationals. The search
can end before convergence. The checker uses only the reconstructed
weights, the original rational problem and the cone tests below. The
bound is $-\langle z,F_0\rangle$ with the objective sign and offset restored.

Symmetric blocks use exact fraction-free elimination. For an entropy
multiplier $(U,L,V,W)$ write $U$ in border and core coordinates, and take
$L$ in border-by-core orientation. Require $U\succeq0$. Simultaneous
congruence of the two positive inputs reduces the dual test to the
following matrix for each eigenvalue ratio $t>0$,

$$
\begin{pmatrix}
 N(t)U_{00} & \ell(t)U_{01}+L/2\\
 * & V+tW-\log(t)U_{11}
\end{pmatrix}\succeq0,\quad
N(t)=\frac{t-1-\log t}{(t-1)^2},\quad
\ell(t)=\frac{\log t}{t-1}.
$$

At one use the continuous limits $1/2$ and $1$. Ordinary ORE has no
border. With $D=U_{00}^+$, $B=U_{01}+L/2$, the checker tests the range
condition and computes $Z=U_{11}-U_{10}DU_{01}$, $P=B^TDB$ and
$J=P-L^TDL/4$. The Schur complement is

$$
S(t)=V+tW+(t-1)J-\log(t)Z-P/N(t).
$$

Both $S(r)$ and $r S(1/r)$ are matrix convex on $0<r\le1$. In the
reciprocal expression exchange $V,W$, negate $J$, replace $-\log r$
by $r\log r$ and replace $N$ by $(1-r+r\log r)/(r-1)^2$. The two kernels
are weighted integrals of $1/(1-s+sr)$ with weights $s$ and $1-s$.
Cauchy–Schwarz gives $NN''\ge2(N')^2$, so their negative reciprocals
are convex. Both $Z$ and $P$ are PSD.

[The checker](matrix_certificate.py) subdivides $[0,1]$ until a midpoint
tangent is PSD at both ends of each subinterval. It brackets each
correctly rounded decimal logarithm by neighbouring decimals. The remaining
operations use rationals and fixed-point lower bounds with diagonal error
allowances. A failed proof rejects the certificate. These bounds apply to
the stated planar hierarchy under its symmetry and factorization assumptions.
