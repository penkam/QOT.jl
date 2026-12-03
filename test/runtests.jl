using QOT
using QOT: partial_trace, swap_operator
using Test

@testset "QOT.jl" begin
    include("test_utils.jl")
    include("test_couplings.jl")
end