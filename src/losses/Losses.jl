export L2Sum, LogSum
export LossH, LossV, LossHV
export loss, backward_loss
import Sleipnir: GeneralAbstractLoss, AbstractSimpleLoss, AbstractLoss, velocityProduct

"""
    L2Sum{I <: Integer} <: AbstractSimpleLoss

Struct that defines an L2 sum loss.
The sum is defined only on pixels inside the glacier.
The parameter `distance` controls the pixels that should be used to compute the sum.
In order for a pixel to be used, it should be at least at `distance` from the glacier border.
The mask defining the glacier borders are computed using the ground truth ice thickness.

``loss(a,b) = sum_{i\\in\\text{mask}} (a[i]-b[i])^2 / normalization``

# Fields

  - `distance::I`: Distance to border.
  - `normalize::Symbol`: What the sum is divided by (`normalization` in the formula).
    With `:cells` (default) it is the number of cells of the grid. The loss is then the mean
    misfit times the fraction of the grid that is observed, so a sparse dataset, like a few
    radar lines, counts little next to a dense one, like a velocity map.
    With `:observations` it is the number of pixels in the mask. The loss is then the mean
    misfit per observed pixel, so every dataset counts the same, whatever its coverage and the
    resolution of the grid. Use it to set the balance between datasets only with the weights
    `λ` of a `MultiLoss`.
"""
@kwdef struct L2Sum{I <: Integer} <: AbstractSimpleLoss
    distance::I = 3
    normalize::Symbol = :cells
end

"""
    LogSum{I <: Integer, F <: AbstractFloat} <: AbstractSimpleLoss

Struct that defines a Logarithmic sum loss.

``loss(a,b) = log^2( (a + ϵ) / (b + ϵ) ) / normalization``

# Fields

  - `distance::I`: Distance to border.
  - `ϵ::F`: Epsilon used inside the loss function to handle division by zero and log(0).
    It somehow represents the minimum value the loss function should be sensible to.
  - `normalize::Symbol`: What the sum is divided by, `:cells` (default) or `:observations`.
    See [`L2Sum`](@ref).
"""
@kwdef struct LogSum{I <: Integer, F <: AbstractFloat} <: AbstractSimpleLoss
    distance::I = 3
    ϵ::F = 0.1
    normalize::Symbol = :cells
end

"""
    loss_normalization(lossType, mask, normalization)

Number that the sum of a simple loss is divided by: `normalization` for `normalize = :cells`,
and the number of pixels in `mask` for `normalize = :observations`.
"""
function loss_normalization(lossType, mask, normalization)
    lossType.normalize == :cells && return normalization
    lossType.normalize == :observations && return oftype(normalization, max(count(mask), 1))
    throw(ArgumentError("normalize must be :cells or :observations, got :$(lossType.normalize)."))
end

"""
    LossH{L <: AbstractSimpleLoss} <: AbstractLoss

Struct that defines the ice thickness loss.

# Fields

  - `loss::L`: Type of loss to use for the ice thickness. Default is `L2Sum()`.
  - `weighting::Symbol`: How the observation times count in the loss, see
    [`observation_weights`](@ref). With `:uniform` (default) each observation time counts once,
    which suits a few surveys. With `:time_span` each one counts as much as the time it covers,
    which suits dense time series.
"""
@kwdef struct LossH{L <: AbstractSimpleLoss} <: AbstractLoss
    loss::L = L2Sum()
    weighting::Symbol = :uniform
end

"""
    LossV{L <: AbstractSimpleLoss} <: AbstractLoss

Struct that defines the ice velocity loss.

# Fields

  - `loss::L`: Type of loss to use for the ice velocity. Default is `L2Sum()`.
  - `component::Symbol`: Component of the velocity field used in the loss.
    Options include :xy for both x and y component, and :abs for the norm/magnitude of the velocity.
  - `scale_loss::Bool`: Whether to scale the loss function with the reference ice
    velocity magnitude.
  - `weighting::Symbol`: How the observation times count in the loss, see
    [`observation_weights`](@ref). With `:uniform` (default) each observation time counts once,
    which suits one velocity map or a few. With `:time_span` each one counts as much as the
    time it covers, so many maps close in time do not dominate.
"""
@kwdef struct LossV{L <: AbstractSimpleLoss} <: AbstractLoss
    loss::L = L2Sum()
    component::Symbol = :xy
    scale_loss::Bool = true
    weighting::Symbol = :uniform
end

"""
    LossHV{
        F <: AbstractFloat,
        LH <: AbstractLoss,
        LV <: AbstractLoss,
    } <: AbstractLoss

Struct that defines the ice thickness and ice velocity loss.
It consists of two fields that define the ice thickness and ice velocity loss.
It also has a scaling coefficient that balances the ice velocity term in the loss.

``loss(\\hat H,H) = loss_H(\\hat H,H) + scaling * loss_V(\\hat V,V)``

with ``\\hat V`` computed from ``\\hat H`` for the SIA.

# Fields

  - `hLoss::LH`: Type of loss to use for the ice thickness. Default is `LossH()`.
  - `vLoss::LV`: Type of loss to use for the ice velocity. Default is `LossV()`.
  - `scaling::F`: Scaling of the ice velocity term. Default is `1`.
"""
@kwdef struct LossHV{
    F <: AbstractFloat,
    LH <: AbstractLoss,
    LV <: AbstractLoss
} <: AbstractLoss
    hLoss::LH = LossH()
    vLoss::LV = LossV()
    scaling::F = 1.0
end

### Definition of simple loss functions

function loss(
        lossType::L2Sum,
        a::Matrix{F},
        b::Matrix{F},
        normalization::F
) where {F <: AbstractFloat}
    return loss(lossType, a, b, is_in_glacier(b, lossType.distance), normalization)
end
function backward_loss(
        lossType::L2Sum,
        a::Matrix{F},
        b::Matrix{F},
        normalization::F
) where {F <: AbstractFloat}
    return backward_loss(lossType, a, b, is_in_glacier(b, lossType.distance), normalization)
end

function loss(
        lossType::L2Sum,
        a::Matrix{F},
        b::Matrix{F},
        mask::BitMatrix,
        normalization::F
) where {F <: AbstractFloat}
    return sum(((a .- b)[mask]) .^ 2)/loss_normalization(lossType, mask, normalization)
end
function backward_loss(
        lossType::L2Sum,
        a::Matrix{F},
        b::Matrix{F},
        mask::BitMatrix,
        normalization::F
) where {F <: AbstractFloat}
    d = zero(a)
    d[mask] = a[mask] .- b[mask]
    return 2.0 .* d ./ loss_normalization(lossType, mask, normalization)
end

function loss(
        lossType::L2Sum,
        a::Vector{Matrix{F}},
        b::Vector{Matrix{F}},
        normalization::F
) where {F <: AbstractFloat}
    @assert length(a) == length(b) "Size of a and b don't match: length(a)=$(length(a)) but length(b)=$(length(b))"
    return [loss(
                lossType,
                ai,
                bi,
                is_in_glacier(bi, lossType.distance),
                normalization
            )
            for (ai, bi) in zip(a, b)]
    # return [sum(( (ai .- bi)[is_in_glacier(bi, lossType.distance)] ).^2)/normalization for (ai,bi) in zip(a,b)]
end
function backward_loss(
        lossType::L2Sum,
        a::Vector{Matrix{F}},
        b::Vector{Matrix{F}},
        normalization::F
) where {F <: AbstractFloat}
    @assert length(a) == length(b) "Size of a and b don't match: length(a)=$(length(a)) but length(b)=$(length(b))"
    return [backward_loss(
                lossType,
                ai,
                bi,
                normalization
            )
            for (ai, bi) in zip(a, b)]
end

### Definition of more complete loss functions

"""
    function loss(
        lossType::LogSum,
        a::Matrix{F},
        b::Matrix{F},
        mask::BitMatrix,
        normalization::F,
    ) where {F <: AbstractFloat}

Compute logarithmic loss function for ice velocity fields following Morlighem, M. et al.,
"Spatial patterns of basal drag inferred using control methods from a full-Stokes and
simpler models for Pine Island Glacier, West Antarctica". Geophys. Res. Lett. 37, (2010).
Given a minimum velocity ϵ the absolute velocity given by a and b, it computes the sum of

    log^2( (a + ϵ) / (b + ϵ) )

It has been shown that this loss function enables robust estimation of drag coefficient.
"""
function loss(
        lossType::LogSum,
        a::Matrix{F},
        b::Matrix{F},
        mask::BitMatrix,
        normalization::F
) where {F <: AbstractFloat}
    @assert (minimum(a) >= 0.0) & (minimum(b) >= 0.0)
    return sum((log.((a[mask] .+ lossType.ϵ) ./ (b[mask] .+ lossType.ϵ)) .^ 2)) ./
           loss_normalization(lossType, mask, normalization)
end
function backward_loss(
        lossType::LogSum,
        a::Matrix{F},
        b::Matrix{F},
        mask::BitMatrix,
        normalization::F
) where {F <: AbstractFloat}
    d = zero(a)
    d[mask] = log.((a[mask] .+ lossType.ϵ) ./ (b[mask] .+ lossType.ϵ)) ./
              (a[mask] .+ lossType.ϵ)
    return 2.0 .* d ./ loss_normalization(lossType, mask, normalization)
end

function loss(
        lossType::LogSum,
        a::Matrix{F},
        b::Matrix{F},
        normalization::F
) where {F <: AbstractFloat}
    @assert (minimum(a) >= 0.0) & (minimum(b) >= 0.0)
    return sum(log.((a .+ lossType.ϵ) ./ (b .+ lossType.ϵ)) .^ 2) ./
           loss_normalization(lossType, trues(size(a)), normalization)
end
function backward_loss(
        lossType::LogSum,
        a::Matrix{F},
        b::Matrix{F},
        normalization::F
) where {F <: AbstractFloat}
    return 2.0 .* log.((a .+ lossType.ϵ) ./ (b .+ lossType.ϵ)) ./ (a .+ lossType.ϵ) ./
           loss_normalization(lossType, trues(size(a)), normalization)
end

function loss(
        lossType::LossH,
        H_pred::Matrix{F},
        H_ref,
        V_ref, Vx_ref, Vy_ref,
        t::F,
        glacier_idx::Integer,
        θ,
        simulation,
        normalization::F,
        Δt
) where {F <: AbstractFloat}
    if isnothing(H_ref)
        # That time step has no valid ground truth ice thickness data, so the contribution is zero
        return 0.0
    else
        mask = is_in_glacier(H_ref, lossType.loss.distance)
        return loss(lossType.loss, H_pred, H_ref, mask, normalization) * Δt.H
    end
end
function backward_loss(
        lossType::LossH,
        H_pred::Matrix{F},
        H_ref,
        V_ref, Vx_ref, Vy_ref,
        t::F,
        glacier_idx::Integer,
        θ,
        simulation,
        normalization::F,
        Δt
) where {F <: AbstractFloat}
    ∂L∂θ = zero(θ)
    ∂L∂H = if isnothing(H_ref)
        # That time step has no valid ground truth ice thickness data, so the contribution is zero
        zero(H_pred)
    else
        mask = is_in_glacier(H_ref, lossType.loss.distance)
        backward_loss(lossType.loss, H_pred, H_ref, mask, normalization)
    end
    return ∂L∂H * Δt.H, ∂L∂θ * Δt.H
end

function loss(
        lossType::LossV,
        H_pred::Matrix{F},
        H_ref,
        V_ref, Vx_ref, Vy_ref,
        t::F,
        glacier_idx::Integer,
        θ,
        simulation,
        normalization::F,
        Δt
) where {F <: AbstractFloat}
    if isnothing(V_ref)
        # That time step has no valid ground truth ice surface velocity data, so the contribution is zero
        return 0.0
    end

    # Compute the predicted velocity Vx_pred, Vy_pred, V_pred
    if !isnothing(simulation.model.trainable_components)
        simulation.model.trainable_components.θ = θ
    end
    Vx_pred, Vy_pred, V_pred = Huginn.V_from_H(simulation, H_pred, t, θ)
    # TODO: in the future we should dispatch wrt the iceflow model

    mask = (V_ref .> 0.0)

    ℓ = if lossType.component == :xy
        loss(lossType.loss, Vx_pred, Vx_ref, mask, normalization) +
        loss(lossType.loss, Vy_pred, Vy_ref, mask, normalization)
    elseif lossType.component == :abs
        loss(lossType.loss, V_pred, V_ref, mask, normalization)
    else
        @error "Loss type not implemented."
    end

    # Scale loss function
    ℓ_scale = if lossType.scale_loss
        ℓ / mean(Vx_ref[mask] .^ 2 .+ Vy_ref[mask] .^ 2)^0.5
    else
        ℓ
    end

    return ℓ_scale * Δt.V
end
function backward_loss(
        lossType::LossV,
        H_pred::Matrix{F},
        H_ref,
        V_ref, Vx_ref, Vy_ref,
        t::F,
        glacier_idx::Integer,
        θ,
        simulation,
        normalization::F,
        Δt
) where {F <: AbstractFloat}
    if isnothing(V_ref)
        # That time step has no valid ground truth ice surface velocity data, so the contribution is zero
        return zero(H_pred), zero(θ)
    end

    # Compute the predicted velocity Vx_pred, Vy_pred, V_pred
    if !isnothing(simulation.model.trainable_components)
        simulation.model.trainable_components.θ = θ
    end
    Vx_pred, Vy_pred, V_pred = Huginn.V_from_H(simulation, H_pred, t, θ)
    # TODO: in the future we should dispatch wrt the iceflow model

    mask = (V_ref .> 0.0)

    if lossType.component == :xy
        ∂lV∂Vx = backward_loss(lossType.loss, Vx_pred, Vx_ref, mask, normalization)
        ∂lV∂Vy = backward_loss(lossType.loss, Vy_pred, Vy_ref, mask, normalization)
    elseif lossType.component == :abs
        ∂lV∂V = backward_loss(lossType.loss, V_pred, V_ref, mask, normalization)
        # Chain rule through V = √(Vx² + Vy²): ∂l/∂Vx = ∂l/∂V · Vx/V (and similarly Vy)
        ∂Vx_dir, ∂Vy_dir = VJP_λ_∂V∂Vxy(∂lV∂V, Vx_pred, Vy_pred)
        valid = mask .& (V_pred .> 0.0)
        ∂lV∂Vx = ifelse.(valid, ∂Vx_dir, 0.0)
        ∂lV∂Vy = ifelse.(valid, ∂Vy_dir, 0.0)
    end

    ∂lV∂Vx_scale = if lossType.scale_loss
        ∂lV∂Vx / mean(Vx_ref[mask] .^ 2 .+ Vy_ref[mask] .^ 2)^0.5
    else
        ∂lV∂Vx
    end
    ∂lV∂Vy_scale = if lossType.scale_loss
        ∂lV∂Vy / mean(Vx_ref[mask] .^ 2 .+ Vy_ref[mask] .^ 2)^0.5
    else
        ∂lV∂Vy
    end

    ∂L∂H = VJP_λ_∂surface_V∂H(simulation.parameters.UDE.grad.VJP_method,
        ∂lV∂Vx_scale, ∂lV∂Vy_scale, H_pred, θ, simulation, t)[1]
    ∂L∂θ = VJP_λ_∂surface_V∂θ(simulation.parameters.UDE.grad.VJP_method,
        ∂lV∂Vx_scale, ∂lV∂Vy_scale, H_pred, θ, simulation, t)[1]

    return ∂L∂H * Δt.V, ∂L∂θ * Δt.V
end

function loss(
        lossType::LossHV,
        H_pred::Matrix{F},
        H_ref,
        V_ref, Vx_ref, Vy_ref,
        t::F,
        glacier_idx::Integer,
        θ,
        simulation,
        normalization::F,
        Δt
) where {F <: AbstractFloat}
    lH = loss(lossType.hLoss, H_pred, H_ref, V_ref, Vx_ref, Vy_ref,
        t, glacier_idx, θ, simulation, normalization, Δt)
    lV = loss(lossType.vLoss, H_pred, H_ref, V_ref, Vx_ref, Vy_ref,
        t, glacier_idx, θ, simulation, normalization, Δt)
    # The observation weights are already applied by each loss
    return lH + lossType.scaling * lV
end
function backward_loss(
        lossType::LossHV,
        H_pred::Matrix{F},
        H_ref,
        V_ref, Vx_ref, Vy_ref,
        t::F,
        glacier_idx::Integer,
        θ,
        simulation,
        normalization::F,
        Δt
) where {F <: AbstractFloat}
    ∂lH∂H,
    ∂lH∂θ = backward_loss(lossType.hLoss, H_pred, H_ref, V_ref, Vx_ref, Vy_ref,
        t, glacier_idx, θ, simulation, normalization, Δt)
    ∂lV∂H,
    ∂lV∂θ = backward_loss(lossType.vLoss, H_pred, H_ref, V_ref, Vx_ref, Vy_ref,
        t, glacier_idx, θ, simulation, normalization, Δt)
    # The observation weights are already applied by each loss
    ∂L∂H = isnothing(∂lV∂H) ? ∂lH∂H : ∂lH∂H + lossType.scaling * ∂lV∂H
    ∂L∂θ = if isnothing(∂lV∂θ)
        ∂lH∂θ
    elseif isnothing(∂lH∂θ)
        lossType.scaling * ∂lV∂θ
    else
        ∂lH∂θ + lossType.scaling * ∂lV∂θ
    end
    return ∂L∂H, ∂L∂θ
end

loss_uses_velocity(lossType::LossH) = false
loss_uses_velocity(lossType::Union{LossV, LossHV}) = true
discreteLossSteps(lossType::AbstractLoss, tspan) = Vector{Float64}()

"""
    observation_weighting(lossType, var::Symbol)

Weighting of the observations of `var` (`:H` or `:V`) used in the loss, or `nothing` if
the loss doesn't use these observations. The terms of a composite loss must agree on it:
an `ArgumentError` is thrown if they use different weightings for the observations of the
same variable.
"""
observation_weighting(lossType::AbstractLoss, var::Symbol) = nothing
function observation_weighting(lossType::LossH, var::Symbol)
    var == :H ? lossType.weighting : nothing
end
function observation_weighting(lossType::LossV, var::Symbol)
    var == :V ? lossType.weighting : nothing
end
function observation_weighting(lossType::LossHV, var::Symbol)
    # The weights of the observations are shared by the two losses
    ws = unique(filter(!isnothing,
        (observation_weighting(lossType.hLoss, var),
            observation_weighting(lossType.vLoss, var))))
    length(ws) > 1 && throw(ArgumentError("The two losses of the LossHV use different \
        weightings for the observations of $(var): $(ws). Use the same one."))
    return isempty(ws) ? nothing : only(ws)
end

"""
    observation_weights(weighting::Symbol, t_obs, tspan)

Weight of each observation in the loss, for observations at times `t_obs`.

  - `:uniform`: every observation counts once, wherever it is in time. This is the right
    choice for sparse observations, such as a few thickness surveys or one velocity map.
  - `:time_span`: each observation is weighted by the part of `tspan` it stands for: the
    time closer to it than to any other observation inside `tspan` (the observations
    outside `tspan` get no weight). The first and the last observations also cover the time
    to the start and to the end of the simulation. The loss then approximates an integral
    over time, and a burst of close observations doesn't dominate. This is meant for dense
    time series.
"""
function observation_weights(weighting::Symbol, t_obs, tspan)
    if weighting == :uniform
        return ones(Sleipnir.Float, length(t_obs))
    elseif weighting == :time_span
        # Only the observations inside the window are used by the loss, but the weights are
        # indexed like all of `t_obs`: share the window between the inside observations only,
        # so the observations outside do not take away the time they would cover.
        inside = findall(t -> tspan[1] <= t <= tspan[2], t_obs)
        isempty(inside) && return zeros(Sleipnir.Float, length(t_obs))
        t_inside = t_obs[inside]
        midpoints = (t_inside[begin:(end - 1)] .+ t_inside[(begin + 1):end]) ./ 2
        weights = zeros(Sleipnir.Float, length(t_obs))
        weights[inside] .= diff(vcat(tspan[1], midpoints, tspan[2]))
        return weights
    else
        throw(ArgumentError("Unknown weighting $(weighting). Use :uniform or :time_span."))
    end
end

"""
    observation_weights(lossType, tH_ref, tV_ref, tspan)

Weights of the ice thickness and ice velocity observations, as the named tuple `(; H, V)`
that the losses receive as `Δt`.
"""
function observation_weights(lossType::AbstractLoss, tH_ref, tV_ref, tspan)
    wH = something(observation_weighting(lossType, :H), :uniform)
    wV = something(observation_weighting(lossType, :V), :uniform)
    return (;
        H = observation_weights(wH, tH_ref, tspan),
        V = observation_weights(wV, tV_ref, tspan))
end
