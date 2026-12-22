# Sensitivity Analysis

In this section we aim to discuss the main choices and strategies regarding sensitivity analysis within the ODINN ecosystem.
Sensitivity analysis is important in order to differentiate the different ice flow simulations and enable parameter calibration during the inverse modelling stage.

ODINN currently supports two main strategies regarding the computation of model sensitivity of hybrid models combining differential equations (e.g. SIA2D) and regressors: manual adjoints and [SciMLSensitivity.jl](https://docs.sciml.ai/SciMLSensitivity/).

## Why do we need gradients?

To calibrate a model against observations (see [Optimization](./optimization.md)), we need to know how the loss function changes when a parameter changes. For example, whether increasing the creep coefficient $A$ brings the simulated ice thickness closer to the observed one or not. This is given by the **gradient** of the loss function with respect to the parameters, which the optimizer uses to update them at each iteration.

Computing this gradient is not trivial, because the loss depends on the parameters through a whole simulation, i.e. through the solution of a differential equation in time. Testing each parameter one by one would require a forward simulation per parameter, which is unaffordable when a neural network has thousands of them.

The **adjoint method** solves this problem. It computes the gradient with respect to all the parameters at once, at a cost that does not depend on their number, by solving a second differential equation backwards in time, from the end of the simulation to the beginning (see [sapienza_differentiable_2024](@cite) for a complete overview). At each step of this backward computation we need a **vector-Jacobian product** (VJP), an operation that propagates the sensitivity of the loss backwards from the output of a function to its inputs. VJPs can be implemented by hand, or computed with **automatic differentiation** (AD), which differentiates the code of the model automatically.

!!! note "New to ODINN?"

    The rest of this page describes advanced options to control how gradients are computed, and you do not need to go through all of it to run your first inversions. To get started, we recommend using the automatic adjoints from SciMLSensitivity.jl, which work for any configuration of the model, see the [quick-reference configuration](#Quick-reference-configuration-examples). ODINN's manual adjoints only support inverting `A` and `D`. The section on which parameters can be inverted in [Inversion types](./inversions.md) compares both options and gives an overview of the different kinds of inversions.

## Manual adjoints

ODINN includes an implementation of both discrete and continuous adjoint methods (see [sapienza_differentiable_2024](@cite) for a complete overview of these different methods).
In both cases, the adjoint variable is computed as the solution of a time reversed differential equation.
The adjoint state variable is then used to efficiently compute the gradient of a prescribed loss function.

For the SIA2D equation, the iceflow equations can be written as

```math
    \frac{\partial H}{\partial t}
    =
    \dot b
    +
    \nabla \cdot
    \left(
    D(H, \nabla S)
    \nabla S
    \right)
```

where $D$ is a diffusivity term (see [cuffey_physics_2010](@cite) for more information).
The loss is a weighted sum over the observations (see the [Optimization](./optimization.md) section): thickness surveys and velocity maps, each weighted by the time it stands for (`:time_span`), or all with the same weight (`:uniform`). The time-aggregated losses (`LossDhdt`, `LossAvgV`) enter in the same way, through several jumps inside their time window. Between observations, the adjoint variable $\lambda$ is the solution of the following partial differential equation:

```math
    \frac{\partial \lambda}{\partial t}
    =
    - \nabla \cdot \left( D \nabla \lambda \right)
    + \frac{\partial D}{\partial H} \nabla S \cdot \nabla \lambda
    - \nabla \cdot \left( \frac{\partial D}{\partial (\nabla H)} \nabla S \cdot \nabla \lambda \right)
    - \frac{\partial \dot m}{\partial H} \lambda
```

with final condition $\lambda(x,y,t_1) = 0$ and $\lambda |_{\partial \Omega} \equiv 0$.

The loss does not appear in the equation: each observation enters as a jump of $\lambda$ at its observation time $t_o$,

```math
    \lambda(t_o^-) = \lambda(t_o^+) + w_o \frac{\partial \ell_o}{\partial H}
```

where $\ell_o$ is the loss of the whole observation, the integral over the glacier of the pointwise loss $\ell$ defined in the [Optimization](./optimization.md) page, and $w_o$ its weight. An observation exactly at $t_1$ is added to the final condition, and an observation exactly at $t_0$ is what the gradient of a trained initial condition reads. The reverse solve applies the jumps with callbacks at the observation times.

The mass balance term $\dot m$ is a source term of the forward equation, so its sensitivity
enters the adjoint the same way any other term of the right hand side does. It is *local*:
the rate at a cell depends on the surface only through that cell, so
$\partial \dot m / \partial H$ is diagonal and the contribution is an elementwise product
rather than an operator. Note it is not zero even when no mass balance parameter is trained,
since $\dot m$ depends on $H$ through the surface $S = B + H$, and that dependence reaches
the gradient with respect to ice flow parameters such as $A$.

Applying mass balance as a periodic jump instead would put a discontinuity in the trajectory,
which the adjoint would have to be told about explicitly and which
`SciMLSensitivity` could not differentiate through at all. Evaluating it in the right hand
side is what removes that special case.
The gradient of the loss function $L(\theta)$ with respect to the parameter $\theta$ then can be computed using the following expression:

```math
    \frac{dL}{d\theta_i}
    =
    - \iint
    \frac{\partial D}{\partial \theta_i} \nabla S \cdot \nabla \lambda\, \mathrm{d}t\, \mathrm{d}\Omega
    +
    \sum_o w_o \frac{\partial \ell_o}{\partial \theta_i}
```

The first term carries the sensitivity of the whole trajectory through $\lambda$, and is integrated in time (with a Gauss quadrature for the `ContinuousAdjoint`, see below). The second term is a sum over the observation times, not a time integral: parts of the loss read the parameters directly, for example the law inside the surface velocity, and each term is added once with its weight.

The integration of the adjoint equation can be performed using the discrete adjoint (discretize-then-differentiate) or the continuous adjoint (differentiate-then-discretize).
Both types of adjoints are implemented as an `AbstractAdjointMethod`:

  - `DiscreteAdjoint`: The discrete adjoint is a very simple adjoint that uses an explicit Euler scheme to solve the adjoint ODE. The timestep is prescribed by the frequency at which the results are saved in the forward run. It is usually set to one month but it can also adapt when the loss function is evaluated at non uniform time steps.
  - `ContinuousAdjoint`: With this adjoint method, the adjoint ODE is treated and solved as a standard ODE using [`DifferentialEquations.jl`](https://diffeq.sciml.ai/). The VJP with respect to the ice thickness of the ice flow equation (e.g. `SIA2D!`) is integrated backward in time. The gradients with respect to the parameters involved in the iceflow equation are then computed using a simple Gauss Quadrature at prescribed time steps. These time steps are determined by the Gauss Quadrature method and in a general case they are different from the time steps at which results are gathered in the forward run. This way the adjoint solution is interpolated. For the moment only linear interpolators are supported.

The default choice for the manual adjoint is `ContinuousAdjoint`, which relies on [`DifferentialEquations.jl`](https://diffeq.sciml.ai/) for solving the reverse adjoint equations, then
providing better error control on the computation of the gradients.

### Computing the VJPs inside the solver

When evaluating the adjoint differential equations used to compute the gradient of the loss function, vector-Jacobian products (VJPs) need to be evaluated at every given timestep (see Section 4.2.1.1 in [sapienza_differentiable_2024](@cite)).
These VJPs are then used inside both continuous and discrete adjoints, where the adjoint equation is integrated in time.
The computation of these VJPs can be efficiently computed using automatic differentiation.
ODINN provides manual implementations of the pullback operations required to compute these VJPs, together with the interface to
compute these VJPs using the native Julia automatic differentiation libraries.
The VJP methods in ODINN are implemented as concrete types of `AbstractVJPMethod`:

  - `EnzymeVJP`: The Enzyme VJPs rely on [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/) to compute the (spatially) discrete VJPs of the iceflow equation. It corresponds to the true VJP of the numerical code.
  - `DiscreteVJP`: This is a manual implementation of what the (spatially) discrete Enzyme VJP does. Equations were derived manually by differentiating the discretized differential operators. For example, this means that the partial derivative $\frac{\partial f}{\partial x}$ is first discretized as, for example, `df[i] = (f[i + 1] - f[i]) / dx` and then the pullback operator is directly applied to the discretization `df`.
  - `ContinuousVJP`: In the special case of `SIA2D!`, as we are dealing with a diffusion equation, a (spatially) continuous VJP can be derived by integrating by parts the spatial differential operators inside the SIA equation. This means the pullback operator of the differentiation step $\frac{\partial f}{\partial x}$ is first computed before discretizing. It is then discretized after differentiation

## SciMLSensitivity

Gradients can also be computed using [SciMLSensitivity.jl](https://docs.sciml.ai/SciMLSensitivity/). It enables to automate the computation of the adjoint method and the VJPs (Vector-Jacobian Products), done using automatic differentiation via `Enzyme.jl`.

Because this path differentiates through the entire ODE solve automatically, it can invert **any parameter that is wired as a `Law` in `TrainableComponents`** — including the basal sliding coefficient `C` — without requiring a manually implemented inversion target (`AbstractSIA2DTarget`). By contrast, ODINN's manual adjoints (`ContinuousAdjoint`, `DiscreteAdjoint`) require a dedicated target type for each invertible quantity; currently only `A` and `D` have one. This makes `SciMLSensitivityAdjoint` the practical choice when inverting parameters beyond `A` and `D`.

In order to ensure end-to-end differentiability of the whole model using `Enzyme.jl`, special attention needs to be taken in terms of code style and type stability. For this, we leverage the adjoint capabilities of `SciMLSensitivity.jl` from the SciML ecosystem.

Here, we compile the main considerations and things that need to be taken into account when developing differentiable code within ODINN:

  - **Ensure and test type stability**. All new functions and types need to be type stable. This is crucial for them to be differentiable with [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/). This is mainly implemented in tests using `JET.@test_opt`, a macro from the [`JET.jl`](https://aviatesk.github.io/JET.jl/stable/) package that performs static analysis on Julia code to detect potential type instabilities, method errors, or other issues at compile time. In particular, structures with abstract fields must use parametric types.
  - **Make sure that the input variables of the ice flow equation (e.g. `SIA2D!`) are not mutated**. As calls to `Enzyme.jl` in `SciMLSensitivity.jl` use [`Enzyme.Const`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.Const) for the input variable `H` when computing the VJP with respect to the parameters, it expects `H` to not be modified in-place. A typical example is `SIA2D!` where in the first lines, `H` is copied even though this is an in-place implementation because we need to clip the negative values of the input variable `H`. Failing to respect this constraint will result in the following error:

!!! danger "ERROR"

    ```
    Constant memory is stored (or returned) to a differentiable variable.
    As a result, Enzyme cannot provably ensure correctness and throws this error.
    This might be due to the use of a constant variable as temporary storage for active memory (https://enzyme.mit.edu/julia/stable/faq/#Runtime-Activity).
    If Enzyme should be able to prove this use non-differentiable, open an issue!
    To work around this issue, either:
        a) rewrite this variable to not be conditionally active (fastest, but requires a code change), or
        b) set the Enzyme mode to turn on runtime activity (e.g. autodiff(set_runtime_activity(Reverse), ...) ). This will maintain correctness, but may slightly reduce performance.
    ```

  - **The [`ODEProblem`](https://docs.sciml.ai/DiffEqDocs/stable/types/ode_types/) is built inside the function that is being differentiated, from the `θ` that is differentiated**, so that the initial condition `u0 = evaluate_H₀(θ, …)` has a derivative (otherwise the gradient of `θ.IC` is zero). We use `remake(iceflow_prob; p=container)` to define a new `ODEProblem` and the solver will use the parameters defined in `container`.
  - **No closures are used to provide the `Simulation` object to the iceflow equation**. The [SciMLStructures.jl](https://github.com/SciML/SciMLStructures.jl) package has been especially implemented for this use case where one wants to provide both a vector of parameters to optimize, and a complex struct. This struct is designed to store some intermediate results through a cache and simulation parameters that are used to store physical quantities. The documentation provides [an example of how to implement the interface](https://sciml.github.io/SciMLStructures.jl/stable/example/). Special attention should be given to the definition of the `replace` function, which should deepcopy the whole struct and keep its values: with a shared struct Enzyme writes derivatives into the primal values, and with zeroed fields the adjoint runs on an empty glacier.
  - **At the loss function level, all the operations need to be out-of-place** as [`Zygote.jl`](https://fluxml.ai/Zygote.jl/stable/) is used to differentiate this part of the computational graph. This means for example that one cannot affect the `results` in `simulation` and this has to be done outside of the functions that are called by `Zygote.gradient`. The error raised in case an in-place affectation is done is rather explicit.
  - Parts of the computational graph are not needed to compute the true gradient and they can be bypassed thanks to the `@ignore_derivatives` macro. This is the case for example of the reference ice thickness.
  - **The loss must not read `θ` or the simulation from the `InversionBinder`**. The binder is what the solver receives as parameters `p`. If the loss also reads `θ` or the simulation from it, Zygote adds gradient into the binder from two sides and the gradient through the ODE is lost, without any error. Give `θ` and the simulation to the loss as separate arguments.

## Configuring gradient computation via `UDEparameters`

All gradient-related choices are expressed through three independent fields of [`UDEparameters`](@ref ODINN.UDEparameters):

| Field          | Type                                            | Role                                                                                                                             |
|:-------------- |:----------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------- |
| `grad`         | `AbstractAdjointMethod`                         | Which adjoint engine handles the ODE backward pass                                                                               |
| `sensealg`     | `SciMLBase.AbstractAdjointSensitivityAlgorithm` | Which SciMLSensitivity algorithm to use (only active when `grad = SciMLSensitivityAdjoint()`)                                    |
| `optim_autoAD` | `AbstractADType`                                | How Optimization.jl differentiates the outer loss (set to `NoAD()` when ODINN or SciMLSensitivity already supplies the gradient) |

### Layer 1 — `grad`: choosing the adjoint engine

This is the top-level switch that selects which adjoint implementation computes the gradient through the ODE solver.

  - `SciMLSensitivityAdjoint()`: Delegates the entire adjoint computation to [SciMLSensitivity.jl](https://docs.sciml.ai/SciMLSensitivity/). The `sensealg` field is then active and forwarded directly to the ODE solver's `solve` call. This path skips ODINN's internal VJP precompilation callbacks.
  - `ContinuousAdjoint(...)`: Uses ODINN's hand-written continuous adjoint. The `sensealg` field is ignored.
  - `DiscreteAdjoint(...)`: Uses ODINN's hand-written discrete adjoint. The `sensealg` field is ignored.
  - `DummyAdjoint()`: Provides a synthetic gradient for pipeline testing. Does not compute a real gradient.

### Layer 2 — `sensealg`: choosing the SciMLSensitivity algorithm

Only relevant when `grad = SciMLSensitivityAdjoint()`. Any `SciMLBase.AbstractAdjointSensitivityAlgorithm` can be provided here. Typical choices include:

```julia
# Default — interpolating adjoint with Enzyme VJPs.
# Checkpoints the forward solution and reuses it during the backward pass.
# Good balance between memory and accuracy for the SIA.
sensealg = InterpolatingAdjoint(autojacvec = SciMLSensitivity.EnzymeVJP())

# Gauss adjoint — evaluates the adjoint integral via Gauss quadrature.
# Often more accurate than InterpolatingAdjoint for stiff problems.
sensealg = GaussAdjoint(autojacvec = SciMLSensitivity.EnzymeVJP())

# Quadrature adjoint — similar to GaussAdjoint but uses a dedicated
# quadrature library for the time integral. Can be more accurate for
# smooth solutions but requires more memory than the interpolating variant.
sensealg = QuadratureAdjoint(autojacvec = SciMLSensitivity.EnzymeVJP())

# Backsolve adjoint — reconstructs the forward solution on the fly during
# the backward pass instead of storing it. Lowest memory footprint but
# numerically unstable for the SIA; not recommended in practice.
sensealg = BacksolveAdjoint(autojacvec = SciMLSensitivity.EnzymeVJP())
```

!!! warning "Use a stabilized solver"

    With `InterpolatingAdjoint`, the backward solve is not stable with `RDPK3Sp35` for the SIA. The gradient can then have the wrong sign, while its norm looks normal and there are no NaNs. Use `ROCK2()` or `ROCK4()` as `solver` in `SolverParameters`.

### Layer 3 — `optim_autoAD`: outer AD signal

`optim_autoAD` acts as a required signal that tells ODINN which outer differentiation approach is being used. Importantly, ODINN always builds the `OptimizationFunction` internally with `NoAD()` and a custom `grad!` function — `optim_autoAD` is never passed directly to the optimizer machinery. Its role is to validate that the configuration is self-consistent:

  - `Optimization.AutoZygote()` **must** be used with `SciMLSensitivityAdjoint()`. ODINN enforces this with an assertion at runtime. Internally, the custom `grad!` calls `Zygote.gradient` on the loss, which differentiates through the `solve(...)` call; SciMLSensitivity intercepts the ODE adjoint via the `sensealg`. This allows us to handle the differentiation within each process with multiprocessing properly.
  - `optim_autoAD` is **ignored** when using `ContinuousAdjoint` or `DiscreteAdjoint` — any value is accepted. `ODINN.NoAD()` is conventional here since the custom `grad!` calls `SIA2D_grad!` directly without any outer AD.

### Inner VJP for the manual adjoints

When using `ContinuousAdjoint` or `DiscreteAdjoint`, the `VJP_method` field inside those structs controls how the Jacobian of each law is evaluated during the backward pass. The available options are `AbstractVJPMethod` subtypes:

  - `DiscreteVJP(regressorADBackend = DI.AutoMooncake())` (default): Manual pullback implementation, with an AD backend for the regressor VJPs when the user doesn't provide how to compute them.
  - `EnzymeVJP()`: Differentiates the entire `SIA2D` RHS via Enzyme (including all laws). The regressor VJPs are therefore handled by Enzyme directly rather than by a separate AD backend or user-provided pullback.
  - `ContinuousVJP(regressorADBackend = DI.AutoMooncake())`: Uses the continuous spatial formula for the SIA diffusion operator before discretization.
  - `NoVJP()`: Skips the contribution of a given term entirely (e.g. when the mass balance VJP should not be back-propagated).

### Quick-reference configuration examples

**Using the automatic SciMLSensitivity adjoint:**

```julia
# optim_autoAD = AutoZygote() is required — ODINN asserts this at runtime.
# Zygote differentiates through the loss; SciMLSensitivity handles the ODE adjoint via sensealg.
UDE = UDEparameters(
    grad = SciMLSensitivityAdjoint(),
    sensealg = InterpolatingAdjoint(autojacvec = SciMLSensitivity.EnzymeVJP()),
    optim_autoAD = Optimization.AutoZygote()
)
```

**Using ODINN's continuous adjoint with Enzyme VJPs:**

```julia
UDE = UDEparameters(
    grad = ContinuousAdjoint(VJP_method = EnzymeVJP()),
)
```

## Numerical verification of the gradient

Most of the use-cases are covered by our continuous integration (CI) test suite and the gradient can be considered as correct.
However, if you suspect an issue in the computed gradient (for example if the returned gradient is not a direction of ascent and the optimizer stops after a few iterations), you can check the computed gradient directly from a `simulation` object.
For this use

```julia
using FiniteDifferences  # Required to use grad_finite_diff
ratio, angle, relerr, (dθ, dθ_FD) = grad_finite_diff(simulation)
```

which returns respectively the ratio (normalized to zero), angle (normalized to zero) and relative error between the gradient obtained through the adjoint `dθ` and the one obtained with finite differences `dθ_FD`.

With `ROCK2` or `ROCK4`, set `supply_eigen_est = true` and a fixed time step (`adaptive = false`) in `SolverParameters` before such a check. Otherwise the solver can change its number of stages between two close values of `θ`, which adds noise to the loss and makes the finite differences wrong (see `Huginn.with_eigen_est`).
