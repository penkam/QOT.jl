using Test, LinearAlgebra, JuMP

@testset "utils" begin

    @testset "partial_trace" begin
        d1, d2 = 2, 3
        A, B = randn(ComplexF64, d1, d1), randn(ComplexF64, d2, d2)

        # Product operators
        @test partial_trace(kron(A, B), (d1, d2), 2) ≈ tr(B) * A
        @test partial_trace(kron(A, B), (d1, d2), 1) ≈ tr(A) * B

        # General operator vs. the definition tr_2(P) = ∑ₖ (I ⊗ ⟨k|) P (I ⊗ |k⟩), and likewise for tr_1
        P = randn(ComplexF64, d1 * d2, d1 * d2)
        ket(d, k) = I(d)[:, k]    # basis vector |k⟩ in ℂ^d
        tr2 = sum(kron(I(d1), ket(d2, k)') * P * kron(I(d1), ket(d2, k)) for k in 1:d2)
        tr1 = sum(kron(ket(d1, i)', I(d2)) * P * kron(ket(d1, i), I(d2)) for i in 1:d1)
        @test partial_trace(P, (d1, d2), 2) ≈ tr2
        @test partial_trace(P, (d1, d2), 1) ≈ tr1

        # Both marginals have the full trace
        @test tr(partial_trace(P, (d1, d2), 2)) ≈ tr(P)
        @test tr(partial_trace(P, (d1, d2), 1)) ≈ tr(P)

        # JuMP variables: entries become affine expressions
        model = Model()
        @variable(model, X[1:4, 1:4])
        ρ = partial_trace(X, (2, 2), 2)
        σ = partial_trace(X, (2, 2), 1)
        @test size(ρ) == (2, 2) && size(σ) == (2, 2)
        @test isequal_canonical(ρ[1, 2], X[1, 3] + X[2, 4])
        @test isequal_canonical(σ[1, 2], X[1, 2] + X[3, 4])
    end

    @testset "swap_operator" begin
        d = 3
        S = swap_operator(d)
        @test size(S) == (d^2, d^2)
        @test S == S' && S * S == I && tr(S) == d

        x, y = randn(ComplexF64, d), randn(ComplexF64, d)
        @test S * kron(x, y) ≈ kron(y, x)

        A, B = randn(ComplexF64, d, d), randn(ComplexF64, d, d)
        @test S * kron(A, B) * S ≈ kron(B, A)

        # Antisymmetric projector: idempotent with rank d(d-1)/2
        P = (I - S) / 2
        @test P * P ≈ P
        @test tr(P) ≈ d * (d - 1) / 2
    end

end
