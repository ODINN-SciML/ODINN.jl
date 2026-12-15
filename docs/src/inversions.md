# Inversion types

In this section we present the main ideas behind the inversions.
In data assimilation, one aims at calibrating a model such that the predictions match the observations.
The observations can be either an initial, intermediate or final state or observations over time. When we try to invert a trajectory by matching multiple states or observations over time, we are referring to a transient inversion.

In the classical setting, inversions are made with respect to some quantity of interest that is involed in the iceflow equation, i.e. the mechanistic model.
This can be for example the creep coefficient $A$ for the Shallow Ice Approximation (SIA) like in [bolibar_universal_2023](@cite).
This parameter can be constant for one glacier or vary with respect to space (i.e. in a grid), in which case a spatial regularization is added to make the inversion problem well-posed.

Another way to invert a parameter in an iceflow equation is to parametrize the quantity of interest, let us say $A$, by other quantities which can be in the case of [bolibar_universal_2023](@cite), the long term air temperature $T$.
The optimized variable is not $A$ but the parameters $\theta$ and the mapping $(T,\theta)\mapsto A(\theta,T)$ defines a parametrization of the ice rheology. We refer hereafter to this kind of inversion as a *functional inversion*, where the goal is to optimize the parameters of a regressor specifying a function, rather than directly optimizing parameters or coefficients of a mechanistic model.

Both kinds of inversions use the same `Inversion`, the same observations, losses and regularizations, and the same sensitivity methods. The only difference is what $\theta$ contains: the quantities to invert themselves (classical), or the parameters of a regressor that computes them (functional). Both can also be used in the same inversion.

We explain both hereafter. We also explain the inversion of the initial conditions (i.e. the glacier state and its bed), which is a sub-case of classical inversions. The transient inversions come at the end of this section: they are not a third kind of inversion, but any inversion whose loss fits dated observations along the trajectory of the glacier instead of one state. Both classical and functional inversions can be transient.

## Classical inversions

We refer to classical inversions as the inverse problems where the objective is to directly invert the parameters $p$ of a mechanistic model itself (e.g. the SIA equation). These type of inversions are handled in ODINN via the `Inversion` subtype of `Simulation`.

The optimization problem is

```math
\min_\theta L \left(\hat S, S \right) + R\left( \hat S, p \right)
```

where $\theta$ is the vector of parameters to invert, for example $\theta=[A]$; $L(\hat S, S)$ is the empirical loss function between a predicted state $\hat S$ and observations $S$ (for example, the ice thickness or the ice surface velocity); and $R(\hat S, p)$ is a regularization term.

### Which parameters can be inverted?

The answer depends on which adjoint method is used (see [Sensitivity analysis](sensitivity.md)):

  - **Manual adjoints** (`ContinuousAdjoint`, `DiscreteAdjoint`): Inversion is implemented for `A` (Glen flow rate factor) and `D` (diffusivity). These are selected through the `target` option of `UDEparameters` (`target = :A`, the default, or `target = :D`), which internally picks the hand-coded expressions of how the target quantity enters the PDE Jacobians.
  - **`SciMLSensitivityAdjoint`**: Can invert any parameter that is wired into `TrainableComponents` as a `Law` — including the basal sliding coefficient `C` — because Zygote + SciMLSensitivity differentiate through the entire ODE automatically, without needing a custom target. No `SIA2D_C_target` is needed in this path.

With a velocity loss and a sliding coefficient `C > 0`, the surface velocity includes the sliding term. The manual adjoints take it into account for the targets `A` and `D`, but not for `SIA2D_D_hybrid_target`: use `SciMLSensitivityAdjoint` for that one.

### Classical inversions tutorial

The [classical inversion tutorial](./classical_inversion.md) provides an example on how to use these methods to invert in a scalar or gridded way a parameter of the Shallow Ice Approximation.

### Inversion with respect to initial state of the glacier

A specific case of a classical inversion is inverting the initial state of glacier. Ice flow models are very sensitive to the initial state of the glacier. For example, it is very common to observe how bad initializations of the ice thickness can lead to unrealistic physical evolutions of the glacier over time (see [Perego_Price_Stadler_2014](@cite) for a good explanation of this phenomenon in the context of ice sheet simulations). For cases where the initial condition of the glacier is not completely known and/or we want to avoid numerical shocks during the forward simulation, ODINN provides an interface to optimize the initial conditions of the ice thickness $H(t = t_0) = H_0$ as an extra parameter of the inversion (e.g. in conjunction with the coefficients of basal sliding or the parameters of a neural network parametrization).

We provide an object `InitialCondition` that enables the prescription of all the important parameters of the initialization. An initial guess can be provided: `:Farinotti19` for the ice thickness product by Farinotti et al. (2019), `:Millan22` for the one by Millan et al. (2022), or `:Farinotti19Random` for the Farinotti product with some added Gaussian noise. In order to guarantee that the ice thickness is always non-negative, we introduce a filter function that maps model parameters into a non-negative initial ice thickness matrix (see `evaluate_H₀`).

`InitialCondition` is the initial geometry of the glacier. By default (`bed = :free`) the bed is inverted with it, see [Inversion of the bed](@ref) below. With `bed = :fixed`, only the initial ice thickness is inverted and the bed stays `glacier.B`. Prescribing an inversion with respect to the initial condition can be directly included by defining the initial condition as one extra regressor inside the model:

```julia
ic = InitialCondition(params, glaciers, :Farinotti19; bed = :fixed)
model = Model(
    iceflow = SIA2Dmodel(params; A = LawA(nn_model, params)),
    mass_balance = nothing,
    regressors = (; A = nn_model, IC = ic)
)
```

From an optimization perspective, the computation of the gradients of the loss function with respect to the initial condition is simply given by the value of the adjoint variable at the initial time, which is part of the standard inversion pipeline of ODINN and it does not add any extra computational overhead.

Once the model has been trained, the value of the initialization can be computed directly from the optimized parameter `θ` using `ODINN.initial_thickness(θ, simulation, id)` for a specific glacier.

Inside `θ`, the initial condition is not stored in metres. For each glacier, `θ.IC[id].H` is the initial thickness divided by a scale (`scale_H`, by default the maximum initial ice thickness of the glacier, `H₀_scale`), so that its values are of order one, like the other parameters. Use `ODINN.initial_thickness` to get the ice thickness in metres (it applies the scale of the `InitialCondition`, the filter and the mask), and don't read `θ.IC` directly. The learning rate of the optimizer acts on these scaled values: a step of Adam moves `H₀` by about the learning rate times `scale_H`. A smaller `scale_H` (for example 50 m) gives smaller steps.

#### Observations and time windows

An inversion compares the model with the observations of each glacier: ice thickness surveys, ice surface velocity maps, DEMs and the glacier-wide elevation change. Use `observations` to list what is available for a glacier, and `plot_observations` or `plot_observation_timeline` to see it:

```julia
observations(glacier)          # one row per observation, sorted in time
plot_observations(glacier)     # 3D: space and time, thickness and velocity in different colours
```

With `use_glathida_data = true`, the dated GlaThiDa surveys are attached to the glacier as thickness observations, merged with the observations of a `thickness_obs` folder when the glacier has one (see [Your own glacier ice thickness observations](@ref)).

The initial condition is best constrained when the simulation starts on an observation: the observation then constrains $H_0$ directly, and not through the dynamics of the first time steps. These are the ways to choose the start of each glacier:

  - By default, all the glaciers use the time window `tspan` of the parameters.

  - You can give a glacier its own time window, by RGI ID. The windows must be inside `tspan`, because the climate data is loaded for `tspan` (see `glacier_tspan`):

    ```julia
    SimulationParameters(tspan = (2000.0, 2020.0),
        glacier_tspans = Dict("RGI60-11.01450" => (2009.24, 2018.0)))
    ```

  - `align_start!(params, glaciers)` moves the start of each glacier to its first observation, however late it is, so that the trajectory is as long as possible. The first observation is the earliest thickness survey, DEM or velocity map inside the window (the glacier-wide elevation change does not count). The end of the window is kept, and an observation before the window is not used.

  - The `Inversion` does part of it for you. When the initial condition is trained, a glacier whose first observation is at most one mass balance step after its start moves onto it, and an `@info` message says so. If the initial condition is not trained, there is only a warning.

`align_start!` and the `Inversion` write the new windows in `params.simulation.glacier_tspans`, so they also apply to other simulations built with the same parameters.

The simulation does not need to be a whole number of mass balance steps: the last window of the climate ends after the end of the simulation, and the simulation stops inside it.

#### Inversion of the bed

`InitialCondition` can invert the bed together with the initial ice thickness. The option `bed` chooses it:

  - `bed = :free` (the default): the bed is part of the inversion.
  - `bed = :fixed`: the bed stays `glacier.B`, and only the initial ice thickness is inverted.

`:free` is the default because the surface of a glacier is much better observed than its bed. DEMs cover the whole surface, while the bed is only seen through a few thickness surveys. With a free bed, the inversion keeps the surface close to the DEMs and uses the thickness surveys to change the bed. A similar formulation is used by [jouvet_deep_2022](@cite) and [jouvet_inversion_2023](@cite). The rest of this section explains how it works.

**The idea**

With a fixed bed, `B = S - H₀`, with `S` the DEM of the glacier. So when the inversion changes $H_0$, it also changes the surface, which is well observed. A survey along a line of cells then digs or builds a wall in the surface, and the ice flow removes it in a few weeks. It is better to see the surface as an observation and the bed as the unknown: the bed does not change in time, so a thickness survey at any date constrains it through $H(t) = S(t) - B$.

**The unknowns**

At the start of the run, the ice thickness $H_0$, the surface $S_0$ and the bed $B$ are linked by $S_0 = B + H_0$. If you know two of them, the third follows. With a free bed, the unknowns of each cell are $H_0$ and $S_0$, and the bed is what is left, $B = S_0 - H_0$. $H_0$ starts at the thickness product and $S_0$ at the DEM of the glacier. If a thickness survey asks for thinner ice, the inversion can raise the bed and keep the surface where the DEM says. The step of the optimizer for $S_0$ is `scale_S` (5 m by default).

With `bed = :fixed`, the bed is known and the only unknown is $H_0$. The surface follows it, $S_0 = B + H_0$.

**The outline**

The outline of the glacier is a hard limit for the ice. Inside the outline (where `glacier.H₀` is not zero), $H_0$ is at least `min_thickness` (1 m by default). Outside it, $H_0$ is zero, also in the zone around the outline where the glacier can advance during the run. In that zone only $S_0$ is free.

We also tested a zone around the outline where $H_0$ is free, to allow for an outline that is not exact. It is not used: with a free bed, the inversion puts ice in a deep bed under the DEM surface, where the surface data cannot see it, and the thickness error improves only a little.

A hard outline is right when the outline is from the date of the start of the run. Gungnir stores the date of the outline of each glacier. The `Inversion` warns when this date is more than 4 years from the start of the run (`ODINN.OUTLINE_DATE_TOLERANCE`), and informs when the date is unknown. If the outline is much older or younger than the start of the run, the real glacier can be larger or smaller than the outline, and the hard outline cannot follow it. The cells where the thickness product has no value are outside the outline too, see [Thickness products](@ref).

**The loss terms**

`LossS` compares the surface `B + H` of the model with each DEM of the glacier, at the date of the DEM. A DEM at the start of the time window is the misfit of $S_0$ itself. The thickness surveys (`LossH`) then constrain the bed. `BedRegularization` keeps the whole bed smooth, following [jouvet_inversion_2023](@cite):

```julia
regressors = (; C = GriddedInv(params, glaciers, :C),
    IC = InitialCondition(params, glaciers, :Farinotti19))     # bed = :free
loss = MultiLoss(losses = (LossH(loss = L2Sum(distance = 0)), LossAvgV(), LossS(),
    BedRegularization()))
```

**The regularization of the bed**

`BedRegularization` keeps the gradient of the bed small: by default its `σ` is the roughness (the root mean square of the slope) of the starting bed (`σ_relative = 1`), so the penalty is about 1 when the inverted bed is as rough as the starting one, whatever the glacier and the grid. Give `σ` for a fixed slope, for example `σ = 0.3` m/m. Its optional convexity term (`convexity`, 0 by default) rewards thicker ice where the data say nothing, so that the smoothness does not flatten the bed. The starting bed `glacier.B` comes from the thickness product of the glacier (`ice_thickness_source`, `:Farinotti19` by default). It only sets the scale of `σ`. It is not a prior on the value of the bed.

**The DEMs**

The DEMs are in `glacier.surfaceData` (see `SurfaceData`), with their date and uncertainty. Gungnir adds them to the glacier directories: the DEM of OGGM (NASADEM, February 2000, for most glaciers) and the Copernicus DEM (TanDEM-X, 2011 to 2015, with the mean date of the acquisitions of the glacier and the error map of the product).

The products do not give the whole uncertainty. A radar signal goes some metres into dry snow and firn, so a radar DEM can be below the real surface of a glacier. This penetration is a bias, and it depends on the elevation, the season and the radar band:

  - For the X-band (TanDEM-X, so the Copernicus DEM), the penetration was negligible below about 2500 m a.s.l. in the Mont-Blanc area, and about 4 m on average at 4000 m [dehecq_elevation_2016](@cite). On a large Alpine glacier, the bias reached 4 to 8 m in the accumulation area, and the signal went into perennial firn [bannwart_elevation_2024](@cite).
  - For the C-band (SRTM, so NASADEM), elevations up to 10 m too low were found at high elevation [berthier_biases_2006](@cite). The penetration of the C-band can be measured by comparing it with the X-band, and it matters for elevation changes [gardelle_impact_2012](@cite).

`LossS` adds an uncertainty `σ_sys` to the one of the product. Its default is 5 m, which is of the order of these values. It also stands for the random error of a DEM that has no uncertainty per pixel (NASADEM). It is a first approximation, because one value for the whole glacier cannot follow a bias that is about 0 at low elevation.

!!! note "Requirements of the free bed"

      - Only `SciMLSensitivityAdjoint` supports a free bed, and the loss needs a `LossS`. Otherwise the `Inversion` stops with an error. With the manual adjoints, use `bed = :fixed`.
      - Each glacier needs at least one DEM inside its time window (an error otherwise), and a DEM at the start of the window pins $S_0$ (a warning otherwise). To use a DEM at its date, the simulation must cover it: for example, start the simulation at the date of the first DEM.
      - The filter must keep $H_0 \geq 0$: `initial_condition_filter = :Zang1980` (the default) or `:softplus`. The `Inversion` warns with `:identity`, which is only for debugging gradients.
      - The code that reads `glacier.B` directly still uses the bed that the glacier started from, and not the inverted one. This is the case for the laws whose input is the bed (`iTopoRough` with `position = :bed`) and for the interpolation nodes of the `U` law.

The [transient inversion tutorial](./transient_inversion.md) puts all of this together on a real glacier.

## Functional inversions

We refer to functional inversions as the inverse problems where the objective is to invert the parameter $\theta$ of a regressor (e.g. a neural network), in order to learn a function that parametrizes a subpart of a mechanistic model (e.g. the SIA) with respect to one or more input variables (e.g. surface melt, basal slope) [bolibar_universal_2023](@cite). The methods behind functional inversions are known as **Universal Differential Equations** [rackauckas_universal_2020](@cite).

A functional inversion extends a classical inversion with regressors. It is not a separate method: everything in the sections above also applies, and the only change is what is inside $\theta$.

  - In a classical inversion, $\theta$ holds the unknown quantities directly: a value of $A$ or $C$ for each glacier or each cell, the initial ice thickness and the bed.
  - In a functional inversion, $\theta$ holds the parameters of a regressor (e.g. the weights of a neural network) that computes a quantity from input variables.

Each quantity has its own entry in `regressors`, so the two can be mixed in the same inversion. The observations, the time windows, and the losses and regularizations work the same way in both. For example, a neural network for $A$ can be trained together with the initial condition and a free bed (see [Inversion of the bed](@ref)), with the thickness, velocity and DEM observations and the regularizations of the initial ice thickness and the bed:

```julia
ic = InitialCondition(params, glaciers, :Farinotti19)          # bed = :free
model = Model(
    iceflow = SIA2Dmodel(params; A = LawA(nn_model, params)),  # functional: θ.A are the weights
    mass_balance = nothing,
    regressors = (; A = nn_model, IC = ic)                     # classical: θ.IC are H₀ and S₀
)
loss = MultiLoss(losses = (LossH(loss = L2Sum(distance = 0)), LossV(), LossS(),
    InitialThicknessRegularization(), BedRegularization()))
```

The restrictions of each part stay the same: for example, a free bed and `LossS` need `SciMLSensitivityAdjoint`.

!!! note "Planned"

    A regressor for the initial condition and the bed is not available yet: for now, `InitialCondition` is a classical inversion, where $\theta$ holds $H_0$ and $S_0$ in each cell. A regressor for the sliding coefficient $C$ is not available yet either (`LawC` inverts a value per glacier or per cell). Both are planned.

We present the concept of a functional inversion for the case where we want to learn a law for the ice rheology $A$ in the Shallow Ice Approximation by using a neural network as a parametrization $A=\text{NN}(\theta,T)$ with weights $\theta$.

```math
\begin{aligned}& \min_\theta \mathcal{D}\left(\hat S, S \right) + \mathcal{R}\left( \hat S, p \right)\\
& A=\text{NN}(\theta,T)
\end{aligned}
```

![Overview of ODINN.jl’s workflow to perform functional inversions of glacier physical processes using Universal Differential Equations.](assets/overview_figure.png)

> **Figure:** Overview of `ODINN.jl`’s workflow to perform functional inversions of glacier physical processes using Universal Differential Equations. The parameters ($θ$) of a function determining a given physical process ($D_θ$), expressed by a neural network $NN_θ$, are optimized in order to minimize a loss function. In this example, the physical to be inferred law was constrained only by climate data, but any other proxies of interest can be used to design it. The climate data, and therefore the glacier mass balance, are downscaled (i.e. it depends on $S$), with $S$ being updated by the solver, thus dynamically updating the state of the simulation for a given timestep.

### Understanding the `Law`s interface

In ODINN, the components of the iceflow equation can be customized with a `Law` type.
It is responsible for linking a given regressor and a set of input variables to a target component of a mechanistic model (for now the SIA).
Here is a quick example on how this looks like:

```julia
law_inputs = (; CPDD = iCPDD(), topo_roughness = iTopoRough())
model = Model(
    iceflow = SIA2Dmodel(params; C = SyntheticC(params; inputs = law_inputs)),
    mass_balance = nothing
)
```

In this piece of code, we are selecting cumulative positive degree days (CPDDs) and topographical roughness as inputs for a law/parametrization named `SyntheticC`. Then, when declaring the ice flow model, we associate it to the parameter `C` of the iceflow model (i.e. the basal sliding). Using this simple interface, we can easily combine all sorts of input variables, with different laws and targets/subparts of mechanistic models.

!!! warning

    It is important to bear in mind that new input types and laws cannot be created on the fly, they need to be specified/added by a user beforehand. For input variables, it is generally a matter of fetching the right data and processing it to the right format for the law/function. For laws, one just needs to specify which function is applied to the different input variables. If the law and input variables involve a regressor (that is a learnable component), then the new types for the law and inputs must be added to `ODINN.jl` [here](https://github.com/ODINN-SciML/ODINN.jl/blob/main/src/laws/Laws.jl); if the law doesn't include any regressors, they can be added directly to `Huginn.jl` [here](https://github.com/ODINN-SciML/Huginn.jl/blob/main/src/laws/Laws.jl).

Here is an example of how the code of an input variable looks like:

```julia
# We first need to declare the type for the input variable, with any fields that might be needed
struct iCPDD{P <: Period} <: AbstractInput
    window::P
    function iCPDD(; window::P = Week(1)) where {P <: Period}
        new{typeof(window)}(window)
    end
end
default_name(::iCPDD) = :CPDD

# And then, using multiple dispatch, we specify the righ `get_input` function for this type, i.e. how to get it
function get_input(cpdd::iCPDD, simulation, glacier_idx, t)
    window = cpdd.window
    glacier = simulation.glaciers[glacier_idx]
    # We trim only the time period between `t` and `t - x`, where `x` is the PDD time window defined in the input attributes.
    period = (partial_year(Day, t) - window):Day(1):partial_year(Day, t)
    get_cumulative_climate!(glacier.climate, period)
    # Convert climate dataset to 2D based on the glacier's DEM
    climate_2D_step = downscale_2D_climate(glacier.climate.climate_step, glacier.S, glacier.Coords)

    return climate_2D_step.PDD
end
function Base.zero(::iCPDD, simulation, glacier_idx)
    (; nx, ny) = simulation.glaciers[glacier_idx]
    return zeros(nx, ny)
end
```

A synthetic `C` law can then be defined using this `iCPDD` input.
Here is a simple example of a synthetic law made following this interface:

```julia
function SyntheticC(params::Sleipnir.Parameters; inputs = (; CPDD = iCPDD()))
    C_synth_law = Law{Array{Float64, 2}}(;
        name = :SyntheticC,
        inputs = inputs,
        max_value = params.physical.maxC,
        min_value = params.physical.minC,
        f! = function (cache, inp, θ)
            # Nonlinear scaling using a sigmoid transformation
            # C = Cmin + (Cmax - Cmin) * sigmoid(β * (inp.CPDD)))
            # β controls the steepness of the sigmoid, ϵ avoids division by zero
            Cmin = params.physical.minC
            Cmax = params.physical.maxC
            β = 1.0      # Steepness parameter for sigmoid
            sigmoid = @. 1.0 / (1.0 + exp(-β * (inp.CPDD - 1.0)))  # Center sigmoid at x=1 for flexibility
            # If the provided C values are a matrix, reduce matrix size to match operations
            cache .= Cmin .+
                     (Cmax - Cmin) .* (isa(sigmoid, Matrix) ? inn1(sigmoid) : sigmoid)
        end,
        init_cache = function (simulation, glacier_idx, θ)
            zeros(size(simulation.glaciers[glacier_idx].S) .- 1)
        end,
        callback_freq = 1/52  # weekly frequency
    )
    return C_synth_law
end
```

Creating a `Law` implies declaring different components which are provided to the constructor function:

  - (1) `inputs`: The inputs that the law uses, which is provided as a named tuple. The values of the named tuple are subtypes of `AbstractInput`.
  - (2) `f!`: The function that applies the law.
  - (3) `init_cache`: A function that describes how the cache needs to be initialized for the law to interact with the simulation. It returns an initialized cache.
  - (4) `callback_freq`: Optionally the callback frequency which determines the time frequency on which the law will be called during the simulation (e.g. weekly).
    It is also possible to not provide the `inputs` in which case the `f!` function is in charge of retrieving the appropriate variables to use in the law.
    See in the [Sleipnir API](API/api_sleipnir.md) the docstring of `Sleipnir.Law`.

Functional inversions in ODINN are also handled by the `Inversion` subtype of `Simulation`.
Whether a classical or a functional inversion should be made with respect to some of the components of the PDE depends on how the law is defined.

### Functional inversion tutorial

The [functional inversion tutorial](./functional_inversion.md) gives an example of how such an inversion can be run in practice with `ODINN.jl`.

### Laws and Law inputs tutorials

For more details on how to actually implement new laws and law inputs, and for a list of all the ones that are already available within `ODINN.jl`, you can check the [Laws tutorial](./laws.md) and the [Laws inputs tutorial](./input_laws.md) respectively.

## Transient inversions

A transient inversion fits the trajectory of the glacier, not only one state. The losses compare the simulation with the dated observations of the glacier — thickness surveys, DEMs, velocity maps — each one at its own date, inside the time window of the simulation. The `Inversion` is the same as for any other inversion: what changes is the data and the time window, not the method.

The ingredients of a transient inversion are:

  - **Dated observations.** `observations(glacier)` lists what is available for each glacier, and when (see [Observations and time windows](@ref)). With `use_glathida_data = true`, the dated GlaThiDa thickness surveys are part of it, and so are the observations of a `thickness_obs` folder when the glacier has one.
  - **Losses that use the dates.** `LossH` compares the simulated thickness with each thickness survey at its date, and `LossS` compares the simulated surface with each DEM at its date. `LossAvgV` compares a time average of the simulated velocities with a velocity map that is itself a time average, such as Millan22. With such data, always use `LossAvgV` instead of `LossV`: `LossV` would compare the simulation at one date with an average. A `MultiLoss` with several of them constrains the trajectory at several dates.
  - **A time window that covers the observations.** Each glacier can have its own window with `glacier_tspans`, and `align_start!` moves the start of each glacier to its first observation (see [Observations and time windows](@ref)).
  - **A well-constrained start.** The trajectory is strongly conditioned by its initial state: invert the initial condition, and let the bed be free so that the surface observations constrain it (see [Inversion with respect to initial state of the glacier](@ref) and [Inversion of the bed](@ref)).

A transient inversion can be classical or functional: everything above about what $\theta$ contains applies unchanged. The [transient inversion tutorial](./transient_inversion.md) shows a complete example on the Aletsch glacier, with dated DEMs, GlaThiDa thickness surveys and Millan22 velocities inverted together with a free bed.
