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

    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, Nk=(Nb,))
    Q = 2

    electron = quasiparticle(1, 0, 1, Q, energies, E, S; dim=1, Nk=(Nb,))
    magnon = quasiparticle(1, 1, 1, Q, energies, E, S; dim=1, Nk=(Nb,))
    udd = quasiparticle(2, 1, 1, Q, energies, E, S; dim=1, Nk=(Nb,))

    @test length(electron.values) == 1
    @test length(magnon.values) == Nb
    @test !isempty(udd.values)
    @test all(isfinite, electron.values)
    @test all(isfinite, magnon.values)
    @test all(isfinite, udd.values)

    magnon_probe =
        probe(Q, magnon.table, Umesh; holes=[(r=(0,), sub=1)], electrons=[(r=(0,), sub=1)], dim=1, Nk=(Nb,)) +
        probe(Q, magnon.table, Umesh; holes=[(r=(0,), sub=2)], electrons=[(r=(0,), sub=2)], dim=1, Nk=(Nb,))
    spectra = spectral_function(magnon, range(-0.5, 4.0, length=20), magnon_probe; Nk=(Nb,), eta=0.03)

    @test length(spectra) == 20
    @test all(isfinite, spectra)

    Qs = 0:Nb
    magnons = quasiparticle(1, 1, 1, Qs, energies, E, S; dim=1, Nk=(Nb,))
    @test size(magnons.values) == (Nb + 1,)
    @test length(magnons.values[1]) == Nb
    @test size(magnons.vectors) == size(magnons.values)
    @test size(magnons.table) == size(magnons.values)

    magnon_probes = [
        probe(q, table, Umesh; holes=[(r=(0,), sub=1)], electrons=[(r=(0,), sub=1)], dim=1, Nk=(Nb,)) +
        probe(q, table, Umesh; holes=[(r=(0,), sub=2)], electrons=[(r=(0,), sub=2)], dim=1, Nk=(Nb,))
        for (q, table) in zip(magnons.Q, magnons.table)
    ]
    multi_spectra = spectral_function(magnons, range(-0.5, 4.0, length=20), magnon_probes; Nk=(Nb,), eta=0.03)
    @test size(multi_spectra) == (Nb + 1, 20)
    @test all(isfinite, multi_spectra)
end
