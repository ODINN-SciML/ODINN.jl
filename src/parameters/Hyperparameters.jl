export Hyperparameters

"""
    mutable struct Hyperparameters{F <: AbstractFloat, I <: Integer} <: AbstractParameters

A mutable struct that holds hyperparameters for training a machine learning model.

# Keyword arguments

  - `current_epoch::I`: The current epoch number.
  - `current_minibatch::I`: The current minibatch number.
  - `loss_history::Vector{F}`: A vector storing the history of loss values.
  - `optimizer::Union{Optim.FirstOrderOptimizer, Optimisers.AbstractRule, Vector{Optim.FirstOrderOptimizer}, Vector{Any}}`: The optimizer used for training.
  - `loss_epoch::F`: The loss value for the current epoch.
  - `epochs::I`: The total number of epochs for training.
  - `batch_size::I`: The size of each minibatch.
"""
mutable struct Hyperparameters{F <: AbstractFloat, I <: Integer} <: AbstractParameters
    current_epoch::I
    current_minibatch::I
    loss_history::Vector{F}
    optimizer::Union{Optim.FirstOrderOptimizer, Optimisers.AbstractRule,
        Vector{Optim.FirstOrderOptimizer}, Vector{Any}}
    loss_epoch::F
    epochs::Union{I, Vector{I}}
    batch_size::I
end

"""
    default_optimizer()

Default optimizers of an inversion: Adam, then LBFGS.

Adam uses momentum, which can help it move past small local minima. LBFGS then converges
faster near the minimum. Its memory grows linearly with the number of parameters, while BFGS
stores an `n × n` matrix, which is too large for gridded parameters. For small problems,
like a neural network, `BFGS(initial_stepnorm = 0.001)` can need fewer iterations.

At its first iteration, LBFGS has no curvature information yet and tries the step `θ - g`.
When the local Lipschitz constant of the gradient is too large, the line search can fail to
find an update that decreases the loss. `InitialStatic(scaled = true)` caps the norm of the
first trial step of each line search to one, and the backtracking can only make it shorter.
So no step of LBFGS is longer than one in the norm of `θ`, in all the iterations. With a
large loss, the first step of the default LBFGS is far too long; this one starts with a
step of length one and converges.
"""
function default_optimizer()
    [
        Adam(0.01),
        LBFGS(alphaguess = LineSearches.InitialStatic(alpha = 1.0, scaled = true),
            linesearch = LineSearches.BackTracking(iterations = 5))
    ]
end

"""
    Hyperparameters(;
        current_epoch::Sleipnir.Int = 1,
        current_minibatch::Sleipnir.Int = 1,
        loss_history::Vector{Sleipnir.Float} = Vector{Sleipnir.Float}(),
        optimizer::Union{Optim.FirstOrderOptimizer, Vector{Optim.FirstOrderOptimizer}, Vector{Any}} = default_optimizer(),
        loss_epoch::Sleipnir.Float = zero(Sleipnir.Float),
        epochs::Union{Nothing, Sleipnir.Int, Vector{Sleipnir.Int}} = nothing,
        batch_size::Sleipnir.Int = 15

)

Constructs a `Hyperparameters` object with the specified parameters.

# Arguments

  - `current_epoch::Sleipnir.Int`: The current epoch number. Defaults to 1.
  - `current_minibatch::Sleipnir.Int`: The current minibatch number. Defaults to 1.
  - `loss_history::Vector{Sleipnir.Float}`: A vector to store the history of loss values. Defaults to an empty vector.
  - `optimizer::Union{Optim.FirstOrderOptimizer, Vector{Optim.FirstOrderOptimizer}, Vector{Any}}`: The optimizer to be used, or a vector of optimizers used one after the other. Defaults to `default_optimizer()`: Adam, then LBFGS.
  - `loss_epoch::Sleipnir.Float`: The loss value for the current epoch. Defaults to 0.0.
  - `epochs::Union{Nothing, Sleipnir.Int, Vector{Sleipnir.Int}}`: The number of epochs, or one number per optimizer when `optimizer` is a vector. Defaults to 25 per optimizer (`[25, 25]` for the default optimizer), or 50 with a single optimizer.
  - `batch_size::Sleipnir.Int`: The size of each minibatch. Defaults to 15.

# Returns

  - A `Hyperparameters` object initialized with the provided values.
"""
function Hyperparameters(;
        current_epoch::Sleipnir.Int = Sleipnir.Int(1),
        current_minibatch::Sleipnir.Int = Sleipnir.Int(1),
        loss_history::Vector{Sleipnir.Float} = Vector{Sleipnir.Float}(),
        optimizer::Union{Optim.FirstOrderOptimizer, Optimisers.AbstractRule,
            Vector{Optim.FirstOrderOptimizer}, Vector{Any}} = default_optimizer(),
        loss_epoch::Sleipnir.Float = zero(Sleipnir.Float),
        epochs::Union{Nothing, Sleipnir.Int, Vector{Sleipnir.Int}} = nothing,
        batch_size::Sleipnir.Int = Sleipnir.Int(15)
)
    epochs = something(epochs,
        optimizer isa Vector ? fill(Sleipnir.Int(25), length(optimizer)) : Sleipnir.Int(50))
    if !(optimizer isa Vector ? length(epochs) == length(optimizer) : epochs isa Integer)
        throw(ArgumentError("Give one number of epochs per optimizer, got \
            $(optimizer isa Vector ? length(optimizer) : 1) optimizer(s) and epochs = $(epochs)."))
    end
    # Build Hyperparameters based on input values
    hyperparameters = Hyperparameters{typeof(loss_epoch), typeof(current_epoch)}(
        current_epoch, current_minibatch,
        loss_history, optimizer, loss_epoch,
        epochs, batch_size)

    return hyperparameters
end

function Base.:(==)(a::Hyperparameters, b::Hyperparameters)
    a.current_epoch == b.current_epoch && a.current_minibatch == b.current_minibatch &&
        a.loss_history == b.loss_history &&
        a.optimizer == b.optimizer && a.epochs == b.epochs &&
        a.loss_epoch == b.loss_epoch &&
        a.batch_size == b.batch_size
end

# Display setup
Base.show(io::IO, ::MIME"text/plain", params::Hyperparameters) = Base.show(io, params)
function Base.show(io::IO, params::Hyperparameters)
    pad = 11

    println(io, "Hyperparameters")

    # Training
    label(io, "  Training", pad)
    field(io, "epochs");
    print(io, " = ")
    val(io, "$(params.epochs)")
    sep(io)
    field(io, "batch_size");
    print(io, " = ");
    val(io, "$(params.batch_size)")
    sep(io)
    field(io, "optimizer");
    print(io, " = ")
    if params.optimizer isa Vector
        opt_names = join([nameof(typeof(o)) for o in params.optimizer], ", ")
        val(io, "[$(opt_names)]")
    else
        val(io, "$(nameof(typeof(params.optimizer)))")
    end
    println(io)

    # State
    label(io, "  State", pad)
    field(io, "epoch");
    print(io, " = ");
    val(io, "$(params.current_epoch)")
    total_epochs = params.epochs isa Vector ? sum(params.epochs) : params.epochs
    hint(io, " / $total_epochs")
    sep(io)
    field(io, "minibatch");
    print(io, " = ");
    val(io, "$(params.current_minibatch)")
    sep(io)
    field(io, "loss");
    print(io, " = ");
    val(io, "$(params.loss_epoch)")
    sep(io)
    field(io, "loss_history");
    print(io, " = ")
    n = length(params.loss_history)
    n == 0 ? hint(io, "(empty)") : hint(io, "$n $(n == 1 ? "entry" : "entries")")
    println(io)
end
