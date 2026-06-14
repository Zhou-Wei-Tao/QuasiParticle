module Quasiparticle

using LinearAlgebra: eigen, Hermitian, det

export Tasaki_chain, Lieb, Tasaki_decorated_square, quasiparticle, probe, spectral_function

include("model.jl")
include("projectedED.jl")
include("spectral.jl")

end # module Quasiparticle
