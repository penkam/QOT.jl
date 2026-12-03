
export coupling_problem

"""
    coupling_problem(ρ, σ, H; optimizer, facial_reduction = true, rank_rtol = nothing)

Solve the coupling problem

    min { tr(H π) : π ≥ 0, Tr₂ π = ρ, Tr₁ π = σ }

for states `ρ` (N₁×N₁) and `σ` (N₂×N₂) and a cost operator `H` on ℂ^N₁ ⊗ ℂ^N₂
((N₁N₂)×(N₁N₂), index ordering of `kron`, see [`partial_trace`](@ref)).
Returns `(cost, π)`: the optimal value and an optimal coupling. If the solver
fails, it warns and returns `(missing, nothing)`.

Keywords:
- `optimizer`: a JuMP optimizer, default Hypatia (silent).
- `facial_reduction`: if the marginals are Hermitian PSD with equal trace, solve on
  range(ρ) ⊗ range(σ), where the problem is strictly feasible. If one marginal is
  pure, skip the solver.
- `rank_rtol`: relative tolerance for the numerical ranks of `ρ` and `σ`, default `10N·eps()`.

See also [`wasserstein_distance`](@ref).
"""
function coupling_problem(rho::AbstractMatrix, sigma::AbstractMatrix, H::AbstractMatrix; 
    optimizer=optimizer_with_attributes(Hypatia.Optimizer, MOI.Silent() => true), 
    facial_reduction=true, rank_rtol=nothing
    )

    N1, N2 = size(rho, 1), size(sigma, 1)
    @assert size(rho) == (N1, N1) "rho must be square, got $(size(rho))"
    @assert size(sigma) == (N2, N2) "sigma must be square, got $(size(sigma))"
    @assert size(H) == (N1 * N2, N1 * N2) "H must be $(N1 * N2)×$(N1 * N2), got $(size(H))"

    # Facial reduction only for clean marginals: Hermitian and PSD with equal positive
    # trace, up to rounding. Otherwise the unchanged problem goes to the solver.
    if facial_reduction
        rho_h, sigma_h = Hermitian((rho + rho') / 2), Hermitian((sigma + sigma') / 2)
        ev_rho, ev_sigma = eigvals(rho_h), eigvals(sigma_h)
        facial_reduction = isapprox(rho, rho') && isapprox(sigma, sigma') &&
            ev_rho[1] ≥ -sqrt(eps(Float64)) * ev_rho[end] &&
            ev_sigma[1] ≥ -sqrt(eps(Float64)) * ev_sigma[end] &&
            ev_rho[end] > 0 && ev_sigma[end] > 0 &&
            isapprox(tr(rho), tr(sigma))
    end

    if facial_reduction
        # Reduction: every coupling lives on range(rho) ⊗ range(sigma). Solve there,
        # where both marginals are positive definite and rho ⊗ sigma is strictly feasible.
        r1 = count(>(something(rank_rtol, 10 * N1 * eps(Float64)) * ev_rho[end]), ev_rho)
        r2 = count(>(something(rank_rtol, 10 * N2 * eps(Float64)) * ev_sigma[end]), ev_sigma)
        if r1 == N1
            U, rho_r = I(N1), rho_h
        else
            U = eigen(rho_h).vectors[:, (N1-r1+1):N1]        # N1 × r1
            rho_r = Hermitian(Diagonal(eltype(rho).(ev_rho[(N1-r1+1):N1])))
        end
        if r2 == N2
            V, sigma_r = I(N2), sigma_h
        else
            V = eigen(sigma_h).vectors[:, (N2-r2+1):N2]      # N2 × r2
            sigma_r = Hermitian(Diagonal(eltype(sigma).(ev_sigma[(N2-r2+1):N2])))
        end
        W = kron(U, V)                   # (N1 N2) × (r1 r2)
        Hr = W' * (H * W)                # Reduce H and
        Hr = (Hr + Hr') / 2              # hermitianize afterwards

        # Fully degenerate case: if one marginal is pure (rank 1), every coupling is a
        # product state, so rho ⊗ sigma / t is the only feasible point (t = trace of the
        # pure marginal). Skip the solver.
        if r1 == 1 || r2 == 1
            πr = kron(rho_r, sigma_r) / (r1 == 1 ? tr(rho_r) : tr(sigma_r))
            return real(sum(Hr .* transpose(πr))), W * πr * W'
        end
    else
        # Without facial reduction: the unchanged problem on the full space.
        r1, r2 = N1, N2
        rho_r, sigma_r = rho, sigma
        Hr = H
    end

    model = Model(optimizer)
    @variable(model, π[1:(r1*r2), 1:(r1*r2)] in HermitianPSDCone())
    @constraint(model, Hermitian(partial_trace(π, (r1, r2), 2)) == rho_r)
    @constraint(model, Hermitian(partial_trace(π, (r1, r2), 1)) == sigma_r)
    @objective(model, Min, real(sum(Hr .* transpose(π))))   # = tr(Hr π), without forming the product
    optimize!(model)
    if !is_solved_and_feasible(model; allow_almost = true)
        @warn "coupling_problem: $(termination_status(model)), $(primal_status(model))"
        return missing, nothing
    end
    return objective_value(model), (facial_reduction ? W * value(π) * W' : value(π))    # computing the full coupling is slow at large N: O(N⁴)
end

