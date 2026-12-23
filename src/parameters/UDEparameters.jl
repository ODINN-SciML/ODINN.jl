export UDEparameters, Parameters

using Sleipnir: label, sep, field, val, hint, check, nullable

"""
A mutable struct that holds parameters for a UDE (Universal Differential Equation).

    UDEparameters{ADJ <: AbstractAdjointMethod} <: AbstractParameters

# Fields

  - `sensealg::SciMLBase.AbstractAdjointSensitivityAlgorithm`: The sensitivity algorithm used for adjoint sensitivity analysis.
  - `optimization_method::String`: The optimization method to be used.
  - `target::Symbol`: The target variable for the optimization.
"""
mutable struct UDEparameters{
    SENSALG <: SciMLBase.AbstractAdjointSensitivityAlgorithm,
    OPTIMAD <: AbstractADType,
    ADJ <: Union{AbstractAdjointMethod, Nothing},
    LOSS <: AbstractLoss,
    TGT <: Union{Symbol, Nothing},
    IC <: Union{Symbol, Nothing}
} <: AbstractParameters
    sensealg::SENSALG
    optim_autoAD::OPTIMAD
    grad::ADJ
    optimization_method::String
    empirical_loss_function::LOSS
    target::TGT
    initial_condition_filter::IC
    catch_forward_failures::Bool
    outline_date_tolerance::Float64
end

function Base.:(==)(a::UDEparameters, b::UDEparameters)
    a.sensealg == b.sensealg &&
        a.optim_autoAD == b.optim_autoAD && a.grad == b.grad &&
        a.optimization_method == b.optimization_method &&
        a.empirical_loss_function == b.empirical_loss_function &&
        a.target == b.target &&
        a.initial_condition_filter == b.initial_condition_filter &&
        a.catch_forward_failures == b.catch_forward_failures &&
        a.outline_date_tolerance == b.outline_date_tolerance
end

"""
    UDEparameters(; sensealg, optim_autoAD, grad, optimization_method, empirical_loss_function, target) where {ADJ <: AbstractAdjointMethod}

Create a `UDEparameters` object for configuring the sensitivity analysis and optimization of a Universal Differential Equation (UDE).

# Keyword Arguments

  - `sensealg::SciMLBase.AbstractAdjointSensitivityAlgorithm`: The sensitivity algorithm to use for adjoint calculations. Defaults to `InterpolatingAdjoint(autojacvec=SciMLSensitivity.EnzymeVJP())`.
  - `optim_autoAD::AbstractADType`: The automatic differentiation type for optimization. Defaults to `Optimization.AutoEnzyme()`.
  - `grad::ADJ`: The adjoint gradient computation method. Defaults to `ContinuousAdjoint()`.
  - `optimization_method::String`: The optimization method to use. Must be either `"AD+AD"` or `"AD+Diff"`. Defaults to `"AD+AD"`.
  - `empirical_loss_function::AbstractLoss`: The loss function to use for optimization. Defaults to `LossH()`.
  - `target::Union{Symbol, Nothing}`: The target variable for optimization. Defaults to `:A`.
  - `initial_condition_filter::Union{Symbol, Nothing}`: Function applied to the trained initial thickness to keep it positive: `:Zang1980` (default), `:softplus` or `:identity`. `:identity` is no filter, so H₀ is exactly `θ × scale`: use it only to debug gradients, since H₀ can be negative and `min_thickness` of `InitialCondition` is not used. With `:Zang1980`, a cell where `θ × scale` is below `min_thickness - 1` m gets no gradient, so it stays at `min_thickness`; `:softplus` always has a gradient.
  - `catch_forward_failures::Bool`: Whether a failed forward at a trial point of the line search returns an infinite loss and a `NaN` gradient instead of raising, so BFGS and LBFGS backtrack instead of stopping. Only two specific errors count as a failed forward (see `loss_or_inf`). Defaults to `true`.
  - `outline_date_tolerance::Real`: Largest difference in years between the date of the RGI outline and the start of the run for which the outline is taken as the glacier at the start. The `Inversion` warns when they are further apart, because the outline is a hard constraint of `H₀`. Defaults to `OUTLINE_DATE_TOLERANCE` (4 years).

# Returns

  - A `UDEparameters` object configured with the specified sensitivity, optimization, and loss settings.

# Description

This function creates a `UDEparameters` object that encapsulates the configuration for sensitivity analysis, optimization, and loss computation in a Universal Differential Equation (UDE) framework. It verifies that the provided `optimization_method` is valid and constructs the solver parameters accordingly.

# Notes

  - The `optimization_method` must be either `"AD+AD"` (automatic differentiation for both forward and backward passes) or `"AD+Diff"` (automatic differentiation combined with finite differences).
  - The `empirical_loss_function` determines how the loss is computed during optimization.
"""
function UDEparameters(;
        sensealg::SciMLBase.AbstractAdjointSensitivityAlgorithm = InterpolatingAdjoint(autojacvec = SciMLSensitivity.EnzymeVJP()),
        optim_autoAD::AbstractADType = Optimization.AutoEnzyme(),
        grad::ADJ = ContinuousAdjoint(),
        optimization_method::String = "AD+AD",
        empirical_loss_function::AbstractLoss = MultiLoss(losses = (LossH(),), λs = (1.0,)),
        target::Union{Symbol, Nothing} = :A,
        initial_condition_filter::Union{Symbol, Nothing} = :Zang1980,
        catch_forward_failures::Bool = true,
        outline_date_tolerance::Real = OUTLINE_DATE_TOLERANCE
) where {ADJ <: AbstractAdjointMethod}

    # Verify that the optimization method is correct
    @assert ((optimization_method == "AD+AD") || (optimization_method == "AD+Diff")) "Wrong optimization method! Needs to be either `AD+AD` or `AD+Diff`"

    # Build the solver parameters based on input values
    UDE_parameters = UDEparameters{typeof(sensealg), typeof(optim_autoAD), typeof(grad),
        typeof(empirical_loss_function), typeof(target), typeof(initial_condition_filter)}(
        sensealg, optim_autoAD, grad, optimization_method,
        empirical_loss_function, target, initial_condition_filter, catch_forward_failures,
        float(outline_date_tolerance)
    )

    return UDE_parameters
end

# Display setup
Base.show(io::IO, ::MIME"text/plain", params::UDEparameters) = Base.show(io, params)
function Base.show(io::IO, params::UDEparameters)
    pad = 15

    println(io, "UDEparameters")

    # Target
    label(io, "  Target", pad)
    field(io, "target");
    print(io, " = ")
    isnothing(params.target) ? hint(io, "(nothing)") : val(io, ":$(params.target)")
    sep(io)
    field(io, "ic_filter");
    print(io, " = ")
    isnothing(params.initial_condition_filter) ? hint(io, "(nothing)") :
    val(io, ":$(params.initial_condition_filter)")
    println(io)

    # Optimization
    label(io, "  Optimization", pad)
    field(io, "method");
    print(io, " = ");
    val(io, "\"$(params.optimization_method)\"")
    sep(io)
    field(io, "autoAD");
    print(io, " = ");
    val(io, "$(nameof(typeof(params.optim_autoAD)))")
    sep(io)
    field(io, "loss");
    print(io, " = ");
    val(io, "$(nameof(typeof(params.empirical_loss_function)))")
    println(io)

    # Adjoint
    label(io, "  Adjoint", pad)
    field(io, "grad");
    print(io, " = ");
    nullable(io, params.grad)
    sep(io)
    field(io, "sensealg");
    print(io, " = ");
    val(io, "$(nameof(typeof(params.sensealg)))")
    println(io)
end

"""
Constructor for the `Parameters` type. Since some of the subtypes of parameters are defined
in different packages of the ODINN ecosystem, this constructor will call the constructors of
the different subtypes and return a `Parameters` object with the corresponding subtypes.
The `Parameters` mutable struct is defined in `Sleipnir.jl` using abstract types, which are
later on defined in the different packages of the ODINN ecosystem.

    Parameters(;
            physical::PhysicalParameters = PhysicalParameters(),
            simulation::SimulationParameters = SimulationParameters(),
            solver::SolverParameters = SolverParameters(),
            hyper::Hyperparameters = Hyperparameters(),
            UDE::UDEparameters = UDEparameters()
            )

# Keyword arguments

  - `physical::PhysicalParameters`: Physical parameters for the simulation.
  - `simulation::SimulationParameters`: Parameters related to the simulation setup.
  - `solver::SolverParameters`: Parameters for the solver configuration.
  - `hyper::Hyperparameters`: Hyperparameters for the model.
  - `UDE::UDEparameters`: Parameters specific to the UDE (Universal Differential Equation).
"""
function Parameters(;
        physical::PhysicalParameters = PhysicalParameters(),
        simulation::SimulationParameters = SimulationParameters(),
        solver::SolverParameters = SolverParameters(),
        hyper::Hyperparameters = Hyperparameters(),
        UDE::UDEparameters = UDEparameters()
)
    # Check Julia version during runtime (in addition to the precompilation check in ODINN.jl) to ensure that users are aware of compatibility issues when they run the code.
    if !(v"1.11.0" <= VERSION <= v"1.11.999")
        # Cf https://github.com/ODINN-SciML/ODINN.jl/issues/463
        error("""ODINN requires Julia 1.11. You are using Julia $VERSION, which is not supported.""")
    end

    parameters = Sleipnir.Parameters{
        typeof(physical), typeof(simulation), typeof(hyper), typeof(solver), typeof(UDE)}(
        physical, simulation, hyper, solver, UDE)

    enable_multiprocessing(parameters)

    return parameters
end
