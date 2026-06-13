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
        energies[s,k+1,:], Umesh[s,k+1,:,:] = Tasaki_model(2π * k / Nb, delta; Delta=Delta)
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
