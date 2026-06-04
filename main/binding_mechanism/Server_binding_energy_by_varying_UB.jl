using Distributed
using DelimitedFiles

addprocs(24)

@everywhere using SharedArrays
@everywhere using LinearAlgebra
@everywhere include(joinpath(@__DIR__, "Tasaki_boundstate_PED.jl"))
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
    spin_down_energies = zeros(Nb + 1)
    for Q = 0:Nb
        spin_down_energies[Q+1] = spin_down_electron_PED(Q, energies, Umesh, U)
    end

    # One magnon PED calculation
    onemagnon_energies = zeros(Nb + 1, Nb)

    for Q = 0:Nb
        evl, est = one_magnon_PED(Q, energies, Umesh, U)
        onemagnon_energies[Q+1,:]= evl
    end

    # Boundary of the continuum
    amd_cont_minimum = zeros(Nb + 1)

    for Q = 0:Nb
        amd_cont_minimum[Q+1] = minimum([onemagnon_energies[k+1,1] + spin_down_energies[k₃+1] for k = 0:Nb-1 for k₃ = 0:Nb-1 if mod(k + k₃, Nb) == mod(Q, Nb)])
    end

    # Spin polaron PED calculation (one spin-up hole and two spin-down electrons)
    spinpolaron_udd_minimum = []

    for Q = 0:Nb
        evl, est, table = spin_polaron_udd_PED(Q, energies, Umesh, U)
        push!(spinpolaron_udd_minimum, evl[1])
    end

    for Q = 0:Nb
        binding_energies[i,Q+1] = amd_cont_minimum[Q+1] - spinpolaron_udd_minimum[Q+1]
    end
end

output_data = hcat(U₂lims, binding_energies)
filename = "binding_energies_Nb$(Nb)_delta$(delta).txt"
writedlm(filename, output_data)