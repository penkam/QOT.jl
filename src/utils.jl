

"""
    partial_trace(P, (d1, d2), traced)

Partial trace of an operator `P` on ℂ^d1 ⊗ ℂ^d2 over the factor `traced` (1 or 2).
Tracing out factor 2 gives a d1×d1 matrix on the first factor; tracing out factor 1
gives a d2×d2 matrix on the second.

The index ordering is that of `kron`: row `(i-1)*d2 + k` ↔ |i⟩ ⊗ |k⟩. Hence

    partial_trace(kron(A, B), (d1, d2), 2) == tr(B) * A
    partial_trace(kron(A, B), (d1, d2), 1) == tr(A) * B

`P` can be a numeric matrix or a matrix of JuMP variables or expressions.

# Examples

Marginals of a coupling `π` of two N×N states (d1 = d2 = N):

    ρ = partial_trace(π, (N, N), 2)
    σ = partial_trace(π, (N, N), 1)

An operator `P` on a qubit ⊗ qutrit (d1 = 2, d2 = 3), i.e. of size 6×6:

    partial_trace(P, (2, 3), 2)    # 2×2, on the qubit
    partial_trace(P, (2, 3), 1)    # 3×3, on the qutrit
"""
function partial_trace(P, dims, traced)
    d1, d2 = dims
    size(P) == (d1 * d2, d1 * d2) ||
        throw(DimensionMismatch("P is $(size(P)), expected $((d1 * d2, d1 * d2)) for dims $dims"))
    # In column-major order, R[k, i, l, j] = P[(i-1)*d2 + k, (j-1)*d2 + l]
    if traced == 2
        R = reshape(P, d2, d1, d2, d1)
        return [sum(R[k, i, k, j] for k in 1:d2) for i in 1:d1, j in 1:d1]
    elseif traced == 1
        R = reshape(P, d2, d1, d2, d1)
        return [sum(R[k, i, l, i] for i in 1:d1) for k in 1:d2, l in 1:d2]
    else
        throw(ArgumentError("traced must be 1 or 2, got $traced"))
    end
end

"""
    swap_operator(d)

Swap operator `S` on ℂ^d ⊗ ℂ^d, defined by

    S (x ⊗ y) = y ⊗ x,    i.e.    S = ∑ᵢₖ |k⟩⟨i| ⊗ |i⟩⟨k|.

The index ordering is that of `kron`: row `(i-1)*d + k` ↔ |i⟩ ⊗ |k⟩, so

    S[(i-1)*d + k, (k-1)*d + i] = 1    for i, k ∈ 1:d,

and all other entries are zero. `S` is a symmetric permutation matrix with 
`tr(S) == d`, and

    S * kron(A, B) * S == kron(B, A).

`(I - S) / 2` is the projector onto the antisymmetric subspace.
"""
function swap_operator(d::Integer)
    d ≥ 1 || throw(ArgumentError("swap_operator needs d ≥ 1, got d = $d"))
    S = zeros(d^2, d^2)
    for i in 1:d, k in 1:d
        S[(i-1)*d + k, (k-1)*d + i] = 1
    end
    return S
end
