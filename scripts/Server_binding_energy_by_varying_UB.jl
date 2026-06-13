using Distributed
using DelimitedFiles

addprocs(24)

@everywhere using SharedArrays
@everywhere using LinearAlgebra
@everywhere begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
    using Quasiparticle
end
@everywhere begin
    Nb = 48
    delta = 1.8
    
    energies = zeros(2, Nb, 2)
    Umesh = zeros(ComplexF64, 2, Nb, 2, 2)
    
    for i = 1:Nb, s = 1:2
        k = (i - 1) * 2π / Nb
        energies[s, i, :], Umesh[s, i, :, :] = Tasaki_model(k, delta)
    end

    U₁ = 1.0
end

U₂lims = 0.2:0.02:3

binding_energies = SharedArray{Float64}(length(U₂lims), Nb + 1)

@sync @distributed for i = eachindex(U₂lims)
    U₂ = U₂lims[i]
    U = [U₁, U₂]
    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, kgrid=(Nb,))

    spin_down_energies = zeros(Nb + 1)
    for Q = 0:Nb
        result = quasiparticle(1, 0, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        spin_down_energies[Q+1] = result.values[1]
    end

    # One magnon quasiparticle calculation
    onemagnon_energies = zeros(Nb + 1, Nb)

    for Q = 0:Nb
        result = quasiparticle(1, 1, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        onemagnon_energies[Q+1,:] = result.values
    end

    # Boundary of the continuum
    amd_cont_minimum = zeros(Nb + 1)

    for Q = 0:Nb
        amd_cont_minimum[Q+1] = minimum([onemagnon_energies[k+1,1] + spin_down_energies[k₃+1] for k = 0:Nb-1 for k₃ = 0:Nb-1 if mod(k + k₃, Nb) == mod(Q, Nb)])
    end

    # Spin polaron quasiparticle calculation (one spin-up hole and two spin-down electrons)
    spinpolaron_udd_minimum = []

    for Q = 0:Nb
        result = quasiparticle(2, 1, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        push!(spinpolaron_udd_minimum, result.values[1])
    end

    for Q = 0:Nb
        binding_energies[i,Q+1] = amd_cont_minimum[Q+1] - spinpolaron_udd_minimum[Q+1]
    end
end

output_data = hcat(U₂lims, binding_energies)
filename = "binding_energies_Nb$(Nb)_delta$(delta).txt"
writedlm(filename, output_data)
