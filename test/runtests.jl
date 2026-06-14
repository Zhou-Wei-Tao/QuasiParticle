using Test
using Quasiparticle

@testset "Quasiparticle basics" begin
    Nb = 5
    delta = 1.5
    Delta = 0.0
    U = [1.0, 1.0]
    energies = zeros(2, Nb, 2)
    Umesh = zeros(ComplexF64, 2, Nb, 2, 2)

    for s = 1:2, k = 0:Nb-1
        energies[s,k+1,:], Umesh[s,k+1,:,:] = Tasaki_chain(2π * k / Nb, delta; Delta=Delta)
    end

    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, kgrid=(Nb,))
    g = (2π,)
    q = 2 * g[1] / Nb

    electron = quasiparticle(1, 0, 1, q, energies, E, S; dim=1, kgrid=(Nb,), g=g)
    magnon = quasiparticle(1, 1, 1, q, energies, E, S; dim=1, kgrid=(Nb,), g=g)
    udd = quasiparticle(2, 1, 1, q, energies, E, S; dim=1, kgrid=(Nb,), g=g)

    @test length(electron.values) == 1
    @test length(magnon.values) == Nb
    @test !isempty(udd.values)
    @test all(isfinite, electron.values)
    @test all(isfinite, magnon.values)
    @test all(isfinite, udd.values)

    magnon_probe =
        probe(magnon.table, Umesh; holes=[(r=(0,), sub=1)], electrons=[(r=(0,), sub=1)], dim=1, kgrid=(Nb,)) +
        probe(magnon.table, Umesh; holes=[(r=(0,), sub=2)], electrons=[(r=(0,), sub=2)], dim=1, kgrid=(Nb,))
    spectra = spectral_function(magnon, range(-0.5, 4.0, length=20), magnon_probe; kgrid=(Nb,), eta=0.03)

    @test length(spectra) == 20
    @test all(isfinite, spectra)

    qs = collect(0:Nb) .* g[1] ./ Nb
    magnons = quasiparticle(1, 1, 1, qs, energies, E, S; dim=1, kgrid=(Nb,), g=g)
    @test size(magnons.values) == (Nb + 1,)
    @test length(magnons.values[1]) == Nb
    @test size(magnons.vectors) == size(magnons.values)
    @test size(magnons.table) == size(magnons.values)

    magnon_probes = [
        probe(table, Umesh; holes=[(r=(0,), sub=1)], electrons=[(r=(0,), sub=1)], dim=1, kgrid=(Nb,)) +
        probe(table, Umesh; holes=[(r=(0,), sub=2)], electrons=[(r=(0,), sub=2)], dim=1, kgrid=(Nb,))
        for table in magnons.table
    ]
    multi_spectra = spectral_function(magnons, range(-0.5, 4.0, length=20), magnon_probes; kgrid=(Nb,), eta=0.03)
    @test size(multi_spectra) == (Nb + 1, 20)
    @test all(isfinite, multi_spectra)
end

@testset "Two-dimensional Lieb model" begin
    kgrid = (2, 2)
    Nk = prod(kgrid)
    U = ones(3)
    energies = zeros(2, Nk, 3)
    Umesh = zeros(ComplexF64, 2, Nk, 3, 3)

    for i1 = 0:kgrid[1]-1, i2 = 0:kgrid[2]-1, s = 1:2
        ik = LinearIndices(kgrid)[CartesianIndex(i1 + 1, i2 + 1)]
        k = [2π * i1 / kgrid[1], 2π * i2 / kgrid[2]]
        energies[s,ik,:], Umesh[s,ik,:,:] = Lieb(k)
    end

    active_bands = 2:3
    active_energies = energies[:, :, active_bands]
    active_Umesh = Umesh[:, :, :, active_bands]

    E, S = Quasiparticle._E_and_S(active_Umesh, U; dim=2, kgrid=kgrid)
    g = (2π .* [1.0, 0.0], 2π .* [0.0, 1.0])
    q = [π, 0.0]
    magnon = quasiparticle(1, 1, 1, q, active_energies, E, S; dim=2, kgrid=kgrid, g=g)

    @test length(magnon.values) == Nk
    @test all(isfinite, magnon.values)
    @test size(Umesh) == (2, Nk, 3, 3)
end
