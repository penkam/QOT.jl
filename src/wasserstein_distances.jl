export wasserstein_distance

"""
    wasserstein_distance(ρ, σ, param, problem; optimizer)

Quantum Wasserstein distance of order 2 between the n×n states `ρ` and `σ`. It builds
the cost operator `H` from the matrices in `param`, solves
[`coupling_problem`](@ref) and returns `(W, π)` with `W = √cost` and an optimal coupling `π`.

`problem` selects the distance:
- `:SOAP`: asymmetric projector. `param = [P]`, `P` an n²×n² cost operator, `H = P`.
- `:SSOAP`: stabilized `:SOAP`. `param = [P]`, `P` of size (2n)²×(2n)², marginals `ρ ⊗ I/2`, `σ ⊗ I/2`.
- `:SOQ`: quadratures. `param = [R₁, …, R_M]`, n×n, `H = ∑ (Rᵢ ⊗ I − I ⊗ Rᵢᵀ)²`.
  The coupling lives on ℋ ⊗ ℋ* and has swapped marginals `σ` and `ρᵀ`, matching the literature.
- `:SOPM`: position and momentum. `param = [P, Q]`, n²×n², `H = P'P + Q'Q`;
  see `Hermite.pos_mom_param`.

A slightly negative cost from the solver (H is PSD) is clamped to 0. If the solver
fails, returns `(missing, nothing)`.
"""
function wasserstein_distance(rho::AbstractMatrix, sigma::AbstractMatrix, param::AbstractVector{<:AbstractMatrix}, problem::Symbol; optimizer=nothing)
    optimizer = something(optimizer,optimizer_with_attributes(Hypatia.Optimizer, MOI.Silent() => true))
    N = size(param[1])[1]
    n = size(rho)[1]
    @assert n==size(sigma)[1]
    if problem==:SOPM  # second order position momentum, param = [P,Q]
        @assert n^2== N
        P,Q = param
        H = P'*P + Q'*Q
        cost, π = coupling_problem(rho, sigma, H; optimizer)
    elseif problem==:SOQ   # second order quadrature, param = [R_1,...,R_M]
        @assert n==N
        # cost Σ (R ⊗ I − I ⊗ Rᵀ)² on ℋ ⊗ ℋ*;
        # Xᵀ ∈ L(ℋ*) is the Banach space adjoint: Xᵀ⟨ϕ| = ⟨ϕ|X 
        H = sum((T = kron(R, I(N)) - kron(I(N), transpose(R)); T' * T) for R in param)
        # the coupling π ∈ C*(ρ,σ) has swapped marginals 
        # Tr_{ℋ*} π = σ (first factor) and Tr_ℋ π = ρᵀ (second factor).
        cost, π = coupling_problem(sigma, transpose(rho), H; optimizer)
    elseif problem==:SOAP # second order from asymmetric projector, param = [P_asym]
        @assert n^2== N
        H = param[1]
        cost, π = coupling_problem(rho, sigma, H; optimizer)
    elseif problem==:SSOAP # stabilized second order from asymmetric projector, param = [P_asym]
        @assert (2n)^2== N
        H = param[1]
        rhoI, sigmaI = kron(rho,1/2*I(2)),kron(sigma,1/2*I(2))
        cost, π = coupling_problem(rhoI, sigmaI, H; optimizer)
    else
        throw(ArgumentError("Unknown problem $(repr(problem)). Expected one of :SOPM, :SOQ, :SOAP, :SSOAP."))
    end
    # Every cost H above is PSD, so the exact optimum is ≥ 0. An interior-point solver
    # can still return a value slightly below 0 (within its tolerance) when the optimum is 0.
    if !ismissing(cost) && cost < 0
        if cost < -1e-6 * opnorm(H,1)
            @warn "wasserstein_distance: optimal cost is clearly negative although H is PSD; the solver result is inaccurate. Clamping to 0." cost
        else
            @debug "wasserstein_distance: optimal cost slightly negative (within tolerance). Clamping to 0." cost
        end
    end
    return sqrt(max(cost, zero(cost))), π
end