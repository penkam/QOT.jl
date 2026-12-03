"""
    Hermite

Discretization of `L²(ℝ)` in the truncated Hermite function basis
`{ϕ₀^ε, …, ϕ_{N-1}^ε}` at semiclassical scale `ε` (playing the role of `ħ`).
The basis functions are the rescaled Hermite functions

    ϕₙ^ε(x) = ε^(-1/4) ϕₙ(x / √ε),

i.e. the eigenfunctions of the harmonic oscillator `(Q² + P²)/2` with `Q = x`
and `P = -iε d/dx`. Basis indices are 0-based in the mathematics and 1-based in
the vectors and matrices: `ϕₙ` corresponds to entry/row/column `n + 1`.

All functions take the dimension `N` and the keyword `ε` (default `ε = 1`) and
work with plain vectors and matrices. Nothing is exported; call the functions
qualified:

    using QOT: Hermite

    c = Hermite.coeffs(x -> exp(-x^2), N; ε)    # function → coefficients
    ψ = Hermite.evaluate(c, x; ε)               # coefficients → values
    Q = Hermite.position_operator(N; ε)
    P = Hermite.momentum_operator(N; ε)
"""
module Hermite

using LinearAlgebra
using SparseArrays


# ---------------------------------------------------------------------------
# Kernels at ε = 1 (internal)
# ---------------------------------------------------------------------------

"""
    _hermite_functions(N, x)

The first `N` normalized Hermite functions at `ε = 1`, evaluated at the points
in `x`.

The functions are defined by

    ϕ₀(x) = π^(-1/4) exp(-x²/2),
    ϕ₁(x) = √2 x ϕ₀(x),

and the recurrence

    ϕₙ₊₁(x) = √(2/(n+1)) x ϕₙ(x) - √(n/(n+1)) ϕₙ₋₁(x).

Return a `length(x) × N` matrix whose `j`-th row contains the values at `x[j]`
and whose `n`-th column contains the values of `ϕₙ₋₁`.
"""
function _hermite_functions(N::Int, x)
    M = length(x)
    Φ = zeros(Float64, M, N)
    p0 = fill(π^(-1/4), M)
    s = -float.(x).^2 ./ 2
    e = exp.(s)
    Φ[:, 1] .= p0 .* e
    if N == 1
        return Φ
    end
    p1 = sqrt(2) .* x .* p0
    Φ[:, 2] .= p1 .* e
    for n in 1:N-2
        a, b = sqrt(2 / (n + 1)), sqrt(n / (n + 1))
        for j in 1:M
            p2 = a * x[j] * p1[j] - b * p0[j]
            p0[j], p1[j] = p1[j], p2
            if abs(p2) > 1e10
                # Rescale to keep pₙ of order one and move the factor into s
                p0[j] /= abs(p2)
                p1[j] /= abs(p2)
                s[j] += log(abs(p2))
                e[j] = exp(s[j])
            end
            Φ[j, n+2] = p1[j] * e[j]
        end
    end
    return Φ
end

"""
    _gauss_hermite_unweighted(M)

Nodes and weights of an `M`-point Gauss–Hermite quadrature rule for integrals
without the Gaussian weight,

    ∫₋∞^∞ f(x) dx ≈ ∑ⱼ w̃ⱼ f(xⱼ),    w̃ⱼ = (∑ₖ₌₀^(M-1) ϕₖ(xⱼ)²)⁻¹.

Return a tuple `(x, w̃)` of nodes and weights.
"""
function _gauss_hermite_unweighted(M::Int)
    # Nodes: eigenvalues of the Jacobi matrix (Golub–Welsch)
    x = eigvals(SymTridiagonal(zeros(M), sqrt.((1:M-1) ./ 2)))
    Φ = _hermite_functions(M, x)
    w̃ = 1 ./ vec(sum(Φ .^ 2, dims=2))
    return x, w̃
end


# ---------------------------------------------------------------------------
# Expansion: function ↔ coefficients
# ---------------------------------------------------------------------------

"""
    coeffs(f, N; ε = 1, M = max(4N, 100))

The first `N` Hermite coefficients of the function `f : ℝ → ℂ`,

    cₙ = ∫ f(x) ϕₙ^ε(x) dx,    n = 0, …, N-1,

computed with an `M`-point Gauss–Hermite rule. Returns a `ComplexF64` vector of
length `N`.

See also [`evaluate`](@ref).
"""
function coeffs(f, N::Int; ε = 1, M = max(4N, 100))
    # Substituting x = √ε y: cₙ = ε^(1/4) ∫ f(√ε y) ϕₙ(y) dy
    y, w̃ = _gauss_hermite_unweighted(M)
    Φ = _hermite_functions(N, y)
    fy = ComplexF64.(f.(sqrt(ε) .* y))
    return ε^(1/4) .* (Φ' * (w̃ .* fy))
end

"""
    evaluate(c, x; ε = 1)

Evaluate the Hermite expansion with coefficients `c` at the points `x`,

    f(x) = ∑ₙ cₙ ϕₙ^ε(x).

- `c` a vector of length `N`: returns a vector of length `length(x)`.
- `c` an `N × k` matrix: evaluates each column, returns a `length(x) × k` matrix.
- `c = I(N)`: returns the basis functions themselves, column `n + 1` holding `ϕₙ^ε`.

See also [`coeffs`](@ref).
"""
evaluate(c, x; ε = 1) =ε^(-1/4) .* (_hermite_functions(size(c, 1), x ./ sqrt(ε)) * c)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

"""
    position_operator(N; ε = 1)

Matrix of the position operator in the first `N` basis functions.
"""
function position_operator(N::Int; ε = 1)
    a = Matrix{ComplexF64}(Bidiagonal(zeros(N), sqrt.(1.0:N-1), :U))
    return sqrt(ε / 2) .* (a + a')
end

"""
    momentum_operator(N; ε = 1)

Matrix of the momentum operator in the first `N` basis functions.
"""
function momentum_operator(N::Int; ε = 1)
    a = Matrix{ComplexF64}(Bidiagonal(zeros(N), sqrt.(1.0:N-1), :U))
    return im * sqrt(ε / 2) .* (a' - a)
end

"""
    pos_mom_param(N, ε)

Position and momentum `param` to be used in  `wasserstein_distance(ρ, σ, param, :SOPM)`
"""
function pos_mom_param(N::Int, ε)
    q = sparse(position_operator(N; ε))
    p = sparse(momentum_operator(N; ε))
    In = sparse(I, N, N)
    return [kron(p, In) - kron(In, p), kron(q, In) - kron(In, q)]
end

end
