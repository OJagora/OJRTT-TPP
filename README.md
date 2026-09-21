# OJRTT-TPP — backward Glauber dynamics for point processes, with a Ginibre oracle

Learning the backward rates of a birth–death ("Glauber") diffusion on
configuration space, and validating them against an exactly solvable case.

## The forward process

```
X_t  =d=  e^{-t} o X_0  +  (1 - e^{-t}) o N_sigma
```

Every point of the data configuration is killed at rate 1; new points are born
at rate `sigma(x) dx`. For a Ginibre `X_0` on `D(0, R)`, the law `q_t` of `X_t`
is the superposition of a determinantal process with Janossy kernel
`Jan_t = e^{-t} K (I - e^{-t} K)^{-1}` and an independent Poisson of intensity
`c(x) = (1 - e^{-t}) sigma(x)`.

## The backward rates

Reversing a birth–death process exchanges its two mechanisms, so with
`c_t(x, eta)` the Papangelou conditional intensity of `q_t`:

```
b_t(x, eta) = c_t(x, eta)                    = (1 - e^{-t}) sigma(x) + f*(t, x, eta)
d_t(x, eta) = sigma(x) / c_t(x, eta \ {x})
```

`f*(t, x, eta) = E_{I ~ pi_{eta,t}}[delta_t(x, I)]` is the quantity the GNN is
trained to regress.

> **Note the `sigma(x)` in the death rate.** It is 1 only for a unit-intensity
> reference Poisson; here `sigma = N / (pi R^2) = 1/pi` on `D(0, sqrt(N))`, so
> dropping it inflated every death rate by a factor `pi`. This was fixed in
> `samplers/glauber_backward.py`.

## The oracle: `f*` is analytic

The sum over `2^{|eta|}` sub-configurations that defines `f*` collapses. By
multilinearity of the determinant,

```
sum_{I subset S} det(A_I) prod_{y in S\I} c_y = det(A_S + D_S),
```

so `j_t(eta) = gamma_K(t) det(M_eta)` with `M_eta = Jan_{t,eta} + D_{t,eta}`,
and by the Schur-complement formula for a bordered determinant

```
f*(t, x, eta) = Jan_t(x, x) - v_x^* M_eta^{-1} v_x,     v_x = (Jan_t(y, x))_{y in eta}
```

`f*` is a **Schur complement of the Janossy kernel** — no Monte Carlo, no
network. Two consequences used throughout `rtt_tpp/noising/oracle.py`:

* all death rates of a configuration come from one matrix diagonal, since
  `(M_eta^{-1})_{zz} = 1 / c_t(z, eta \ {z})`;
* the whole thinning step (all birth proposals + all deaths) costs **one**
  `O(|eta|^3)` factorisation.

The implementation goes through the thin SVD of `A = Jan_t^{1/2}`, which makes
the bound `0 <= f* <= Jan_t(x, x)` hold by construction rather than up to
rounding, and avoids differencing two large determinants.

### What this changes about the project

It does not make the learning pipeline pointless — it relocates its claim. The
right role of the Ginibre experiment is as an **oracle**: ground-truth
`b_t, d_t` against which the general-purpose learned pipeline is validated
pointwise, at every `t`, separately on the birth and the death branch. No
competing method (Add-Thin, Point Set Diffusion, DiffSTPP) can produce that.

## Layout

| path | what |
| --- | --- |
| `src/rtt_tpp/noising/janossy_core.py` | Ginibre kernel on `D(0,R)`, Janossy kernel, `delta_t(x,I)`, exact L-ensemble sampler for `pi_{eta,t}` (benchmark only) |
| `src/rtt_tpp/noising/oracle.py` | **exact `f*`, Papangelou intensity, energy, backward rates**; `OracleScoreFn` is a drop-in for the trained scorer |
| `src/rtt_tpp/evaluation/gnz.py` | GNZ residual diagnostics + pointwise error against the oracle |
| `src/rtt_tpp/samplers/glauber_backward.py` | thinning (Ogata) backward sampler; takes either scorer |
| `src/rtt_tpp/models/kernel_energy.py` | **energy parametrisation**: learned Hermitian kernel + log-determinant |
| `src/rtt_tpp/training/janossy_regression_module.py` | the regression, with exact or Monte-Carlo targets |
| `src/rtt_tpp/training/kernel_energy_module.py` | the same training loop driven by the energy model |
| `scripts/oracle_ginibre.py` | `validate` / `sample` / `diagnose` |

## Usage

```bash
# self-test: closed form vs the literal 2^n sum, identities, GNZ residuals
python scripts/oracle_ginibre.py validate --n-points 12

# ground-truth backward samples (no network involved)
python scripts/oracle_ginibre.py sample --n-points 32 --n-samples 20 --output out/oracle.npz

# score a trained checkpoint against the oracle, per t and per branch
python scripts/oracle_ginibre.py diagnose --checkpoint path/to/best.ckpt --n-points 64

# training (exact target by default; --parametrisation energy for the energy model)
python scripts/janossy_train_eval.py --train-events 64 --target-mode exact
# the Monte-Carlo target a non-determinantal model would have to use
python scripts/janossy_train_eval.py --train-events 64 --target-mode mc --loss-type bregman_kl
```

## The energy parametrisation

A network mapping `(t, x, eta) -> log f*` returns an arbitrary function. A real
Papangelou intensity is not arbitrary: `c_t(x, eta) = f(eta u x) / f(eta)`
forces the **cocycle**

```
c(x, eta) c(y, eta u {x}) = c(y, eta) c(x, eta u {y})
```

and heredity, and — for this sampler — ties the birth head to the death head,
which evaluates the *same* function at `eta \ {x}` and inverts it. A free head
satisfies none of it.

So parametrise the energy instead:

```
log b_theta(t, x, eta) = H_theta(t, eta) - H_theta(t, eta u {x})
```

and the cocycle becomes an identity between determinants — true at every
parameter value, including at random initialisation. The oracle tells us which
energy: `H_t(eta) = -log det(Jan_{t,eta} + D_{t,eta})`, so the right class is a
**learned kernel plus a log-determinant**,

```
k_theta(t, z, z') = phi_theta(t,z) phi_theta(t,z')^*      (Hermitian by construction)
H_theta(t, eta)   = -log det( k_theta(t, eta) + D_{t,eta} )
```

with `D` the *known* Poisson part, `diag((1-e^{-t}) sigma(y))` — not learned,
which is what leaves the model identified (no free `log Z`, unlike generic NCE
for energy-based models).

**It is also cheaper.** With `Phi` the `n x m` feature matrix and
`A = (I_m + Phi^* D^{-1} Phi)^{-1}`, both branches are one quadratic form:

```
q(z)              = phi(z) A phi(z)^*  = || L^{-1} phi(z)^* ||^2
f*(t, x, eta)     = q(x)
f*(t, z, eta\{z}) = c_z q(z) / (c_z - q(z))
log det M         = sum_y log c_y + log det(I_m + Phi^* D^{-1} Phi)
```

One `m x m` Cholesky per configuration serves every birth proposal and every
death in a thinning step: `O(n m^2 + m^3)`, independent of `|eta|^3`. And
`0 < f* <= k_theta(x,x)` holds identically, so heredity and the range bound
survive off-distribution instead of being learned and then violated.

The default feature map is rotation-equivariant,
`phi_{k,l}(t,z) = a_{k,l}(t,|z|^2) e^{i k theta}` — exactly the form of the
Ginibre features `varphi_k(z) = rho_k(|z|) e^{i k theta}`, so **the class
contains the exact solution**: driving the head with
`GinibreAnalyticFeatures` reproduces the oracle to machine precision, which
`tests/test_kernel_energy.py` pins down.

```bash
python scripts/janossy_train_eval.py --parametrisation energy --train-events 64 \
    --angular-modes 96 --kernel-channels 4
python scripts/oracle_ginibre.py diagnose --score-type energy \
    --checkpoint path/to/best.ckpt --angular-modes 96 --kernel-channels 4
```

## Two things to keep in mind

**Do not validate with a loss against a noisy target.** The log-space MSE
against a single draw `delta_t(x, I)` converges to `exp(E[log delta])`, not to
`E[delta]`: the minimiser of an `L^2` loss in log space is not the conditional
mean. With `target_mode="exact"` the target *is* the conditional mean, so log
MSE is fine; with `target_mode="mc"` use `loss_type="bregman_kl"` — every
Bregman divergence has the conditional expectation as its unique minimiser
(Banerjee, Guo & Wang 2005), and the generalised-KL one penalises relative
rather than absolute error, which matters because `f*` spans orders of
magnitude in `t`. Validation logs `val/oracle_rel`: error against ground
truth, which no target noise can hide.

**The finite Ginibre ensemble is singular at `t = 0`.** The eigenvalues of an
`N x N` complex Gaussian matrix form a rank-`N` *projection* DPP: `lambda_k = 1`
to machine precision, so `mu_k(t) ~ (1 - e^{-t})^{-1} -> infinity`, and the law
of `X_0` is carried by `{|omega| = N}` where no Janossy density exists. The
oracle stays exact for every `t > 0` and degrades gracefully, but backward
simulation must stop at `t_min > 0` (`GinibreOracle.t_min`, honoured
automatically by `thinning_backward`). The principled alternatives are a
`beta`-thinned Ginibre kernel (Lavancier, Møller & Rubak 2015), whose
eigenvalues stay away from 1, or conditioning the sampler on `|omega| = N`.

## References

* Baddeley, Turner, Møller & Hazelton (2005), *Residual analysis for spatial point processes*, JRSS-B 67(5).
* Coeurjolly & Lavancier (2013), *Residuals and goodness-of-fit tests for stationary marked Gibbs point processes*, JRSS-B 75(2).
* Nguyen & Zessin (1979), *Integral and differential characterizations of the Gibbs process*, Math. Nachr. 88.
* Banerjee, Guo & Wang (2005), *On the optimality of conditional expectation as a Bregman predictor*, IEEE T-IT 51(7).
* Hough, Krishnapur, Peres & Virág (2006), *Determinantal processes and independence*, Probab. Surveys 3.
* Lavancier, Møller & Rubak (2015), *Determinantal point process models and statistical inference*, JRSS-B 77(4).
