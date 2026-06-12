# Compatibility entry point for older scripts.
# New code should prefer `using Quasiparticle` from the package root.
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle