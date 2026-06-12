# Compatibility entry point for older scripts.
# New code should prefer `using Quasiparticle` from the package root.
include(joinpath(@__DIR__, "..", "src", "Quasiparticle.jl"))
using .Quasiparticle
