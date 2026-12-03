# QOT: Quantum Optimal Transport

A unifying Julia implementation of quantum Wasserstein distances.

Many quantum generalizations of the Wasserstein distance have been proposed, built from couplings, from transport plans on composite systems, from dynamical (Benamou–Brenier-type) formulations, or from Lipschitz duality. For an overview of these approaches see Beatty's survey [1]. QOT.jl aims to make them available in one package, with a common interface, so that they can be computed and compared on the same examples.

**Status.** Currently only *coupling formulations* are implemented. For states $\rho, \sigma \in \mathcal{D}(\mathcal{H})$ and a cost operator $H$, they are semidefinite programs of the form

$$ \min \lbrace \mathrm{Tr}(H \pi) : \pi \geq 0, \ \mathrm{Tr}_2\, \pi = \rho, \ \mathrm{Tr}_1\, \pi = \sigma \rbrace , $$

solved with [JuMP](https://jump.dev) (default solver: [Hypatia](https://github.com/jump-dev/Hypatia.jl)). The package is experimental and not registered; the interface may change.

## Getting started

QOT.jl requires Julia 1.13 or newer and was tested with Julia 1.13.4. Clone the repository and instantiate its environment:

```sh
git clone https://github.com/penkam/QOT.jl.git
cd QOT.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then start Julia in the project environment with `julia --project=.` and load the package with `using QOT`.

**Notebooks.** The notebooks have their own environment, [`notebooks/Project.toml`](notebooks/Project.toml), which uses the local QOT.jl. Instantiate it once with

```sh
julia --project=notebooks -e 'using Pkg; Pkg.instantiate()'
```

and open them with

```sh
jupyter-lab notebooks/
```

This requires a Julia kernel from [IJulia](https://github.com/JuliaLang/IJulia.jl). The kernel runs in the notebook's directory, and with IJulia's default `--project=@.` it activates `notebooks/Project.toml`. Otherwise, run `using Pkg; Pkg.activate(".")` in the first cell.

## Usage

```julia
using QOT, LinearAlgebra

ρ = [0.75 0.25; 0.25 0.25]
σ = [0.5 0.0; 0.0 0.5]
P = (I(4) - QOT.swap_operator(2)) / 2            # antisymmetric projector

W, π = wasserstein_distance(ρ, σ, [P], :SOAP)    # distance and optimal coupling
cost, π = coupling_problem(ρ, σ, P)              # the underlying SDP, cost = W^2
```

Main functions:

- `wasserstein_distance(ρ, σ, param, problem)` constructs a specific quantum Wasserstein distance: it builds the cost operator from the operators in `param` and returns the distance together with an optimal coupling. Available are `:SOAP` (asymmetric projector), `:SSOAP` (its stabilized version), `:SOQ` (quadratures) and `:SOPM` (position and momentum).
- `coupling_problem(ρ, σ, H)` is the low-level function: it solves the coupling problem above for an arbitrary cost operator `H` and returns the optimal cost and an optimal coupling.

The [notebooks](notebooks/) contain worked examples (Pauli matrices, position and momentum operators).

## References

[1] E. Beatty, *Wasserstein distances on quantum structures: An overview*, Rev. Math. Phys. 38(10) (2026). [doi:10.1142/S0129055X26300037](https://doi.org/10.1142/S0129055X26300037), [arXiv:2506.09794](https://arxiv.org/abs/2506.09794)

## Authors

- Geneviève Dusson
- Camille Hernandez
- Étienne Obermeyer
- Maximilian Penka

Authors are listed in alphabetical order. All authors are affiliated with the
[Laboratoire de mathématiques de Besançon](https://lmb.univ-fcomte.fr) (UMR 6623),
Université Marie et Louis Pasteur, CNRS, F-25000 Besançon, France.

## AI usage

The concept, methods and software design of this project are our own. We used
Claude Opus 5.5 (Anthropic) as a coding assistant for narrowly specified
implementation tasks, debugging, and mainly generating plotting code for figures. 
Most of the code was written by us, and AI-drafted parts were extensively revised. 
All code has been reviewed and tested by the authors, who take full responsibility for it.

## License

QOT.jl is released under the MIT License, see [LICENSE](LICENSE).