using Test, LinearAlgebra, Random

const ATOL = 1e-7

antisym_projector(d) = (I(d^2) - swap_operator(d)) / 2

# Random density matrix of dimension d and rank r
function random_density_matrix(d, r = d)
    G = randn(ComplexF64, d, r)
    ρ = G * G'
    ρ = (ρ + ρ') / 2              # exactly Hermitian: real diagonal, so tr(ρ) is real
    ρ ./= real(tr(ρ))
    return ρ
end

function random_pure_state(d)
    ψ = randn(ComplexF64, d)
    ψ ./= norm(ψ)
    ρ = ψ * ψ'
    return (ρ + ρ') / 2       # exactly Hermitian, real diagonal
end

function random_hermitian(d)
    X = randn(ComplexF64, d, d)
    return (X + X') / 2
end

 
# Test states. Entries are dyadic so that `tr(ρ) == 1.0` holds exactly
const ρ_mixed2 = ComplexF64[0.75 0.25; 0.25 0.25]                 # qubit, mixed
const ρ_plus   = ComplexF64[0.5 0.5; 0.5 0.5]                     # |+><+|
const ρ_plusi  = ComplexF64[0.5 -0.5im; 0.5im 0.5]                # |+i><+i|
const ρ_zero   = ComplexF64[1 0; 0 0]                             # |0><0|
const σ_mixed3 = ComplexF64[0.5 0.125 0; 0.125 0.25 0.125im; 0 -0.125im 0.25]  # qutrit
 

@testset "coupling_problem" begin
 
    @testset "returned coupling is feasible (N1=2, N2=3)" begin
        A = randn(ComplexF64, 6, 6)
        H = (A + A') / 2
        val, P = coupling_problem(ρ_mixed2, σ_mixed3, H)

        @test size(P) == (6, 6)
        @test P ≈ P' atol = ATOL                          # Hermitian
        @test eigmin(Hermitian((P + P') / 2)) >= -ATOL    # PSD
        @test tr(P) ≈ 1 atol = ATOL                       # trace one
        @test partial_trace(P, (2, 3), 2) ≈ ρ_mixed2 atol = ATOL    # first marginal
        @test partial_trace(P, (2, 3), 1) ≈ σ_mixed3 atol = ATOL    # second marginal
        @test val ≈ real(tr(H * P)) atol = ATOL           # objective matches π
    end
 
    
    @testset "trivial costs" begin
        for (N1, N2) in [(2, 2), (2, 3), (3, 2), (3, 3)], _ in 1:3
            c = 10*randn()
            ρ = random_density_matrix(N1)
            σ = random_density_matrix(N2)
            N = N1 * N2
 
            val0, _ = coupling_problem(ρ, σ, zeros(N, N))
            @test val0 ≈ 0 atol = ATOL
 
            val1, _ = coupling_problem(ρ, σ, Matrix(1.0I, N, N))
            @test val1 ≈ 1 atol = ATOL
 
            valc, _ = coupling_problem(ρ, σ, c * Matrix(1.0I, N, N))
            @test valc ≈ c atol = ATOL
        end
    end
 
    @testset "pure marginal: the product is the only coupling" begin
        A = randn(ComplexF64, 6, 6)
        H = (A + A') / 2
        ρ = random_pure_state(2)
        σ = random_density_matrix(3)
        val, P = coupling_problem(ρ, σ, H)
        @test P ≈ kron(ρ, σ) atol = ATOL
        @test val ≈ real(tr(H * kron(ρ, σ))) atol = ATOL
    end

    @testset "rank-deficient marginal (rank 2 of 3)" begin
        ρ = random_density_matrix(2)
        σ = random_density_matrix(3, 2)

        # Local cost: every coupling has the value tr(Aρ) + tr(Bσ)
        A = random_hermitian(2)
        B = random_hermitian(3)
        val, _ = coupling_problem(ρ, σ, kron(A, I(3)) + kron(I(2), B))
        @test val ≈ real(tr(A * ρ)) + real(tr(B * σ)) atol = ATOL rtol = ATOL

        # Random cost: the returned coupling is feasible
        H = random_hermitian(6)
        val, P = coupling_problem(ρ, σ, H)
        @test eigmin(Hermitian((P + P') / 2)) >= -ATOL    # PSD
        @test partial_trace(P, (2, 3), 2) ≈ ρ atol = ATOL           # first marginal
        @test partial_trace(P, (2, 3), 1) ≈ σ atol = ATOL           # second marginal
        @test val ≈ real(tr(H * P)) atol = ATOL           # objective matches π
    end

    @testset "local costs fix the value (tests the factor ordering)" begin
        for (N1, N2) in [(2, 3), (3, 2), (3, 4)], _ in 1:3
            ρ = random_density_matrix(N1)
            σ = random_density_matrix(N2)
            A = random_hermitian(N1)             # acts on factor 1
            B = random_hermitian(N2)             # acts on factor 2

            valA, _ = coupling_problem(ρ, σ, kron(A, I(N2)))
            @test valA ≈ real(tr(A * ρ)) atol = ATOL rtol = ATOL

            valB, _ = coupling_problem(ρ, σ, kron(I(N1), B))
            @test valB ≈ real(tr(B * σ)) atol = ATOL rtol = ATOL

            valAB, _ = coupling_problem(ρ, σ, kron(A, I(N2)) + kron(I(N1), B))
            @test valAB ≈ real(tr(A * ρ)) + real(tr(B * σ)) atol = ATOL rtol = ATOL
        end
    end

    @testset "commuting states, diagonal cost = classical OT" begin
        # A classical coupling of (s, 1-s) and (t, 1-t) is fixed by x = p(0,0):
        #   p = [x  s-x;  t-x  1-s-t+x],  x ∈ [max(0, s+t-1), min(s, t)] - corresponds 
        # to the diagonal of π
        # The cost is linear in x, so the optimum is at one of the two endpoints.
        for _ in 1:20
            s, t = rand(2)                  # 1 - s is exact, so tr(ρ) == 1.0 holds
            c = randn(4)                    # costs of |00>, |01>, |10>, |11>
            ρ = ComplexF64[s 0; 0 1-s]
            σ = ComplexF64[t 0; 0 1-t]

            cost(x) = c[1]*x + c[2]*(s - x) + c[3]*(t - x) + c[4]*(1 - s - t + x)
            expected = min(cost(max(0, s + t - 1)), cost(min(s, t)))

            val, _ = coupling_problem(ρ, σ, Matrix(Diagonal(c)))
            @test val ≈ expected atol = ATOL rtol = ATOL
        end
    end

    @testset "antisymmetric projector cost (W_asym^2)" begin
        Pa = antisym_projector(2)
 
        # Zero self-distance
        for ρ in (ρ_mixed2, ρ_plus, ρ_zero)
            val, _ = coupling_problem(ρ, ρ, Pa)
            @test val ≈ 0 atol = ATOL
        end
 
        # Pure ρ: W_asym^2 = (1 - Tr[ρσ]) / 2  
        for (ρ, σ) in [(ρ_plus, ρ_mixed2), (ρ_zero, ρ_plusi), (ρ_plusi, ρ_plus)]
            val, _ = coupling_problem(ρ, σ, Pa)
            @test val ≈ (1 - real(tr(ρ * σ))) / 2 atol = 1e-6
        end
 
        # Symmetry: P_asym commutes with SWAP
        v1, _ = coupling_problem(ρ_mixed2, ρ_plusi, Pa)
        v2, _ = coupling_problem(ρ_plusi, ρ_mixed2, Pa)
        @test v1 ≈ v2 atol = ATOL
    end

end