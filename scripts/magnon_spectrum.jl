using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

function magnon_spectrum( ; Nb=96, δ=1.5, Δ=0.0, U=[1.0, 1.0], display_fig=true)
    println("=====================================================")
    println("Calculating magnon spectrum with parameters:")
    println("Nb = $Nb   δ = $δ    Δ = $Δ    U = $U")
    println("=====================================================")

    # Prepare the energies and Umesh for bound state PED calculation
    energies = zeros(2, Nb, 2)
    Umesh = zeros(ComplexF64, 2, Nb, 2, 2)
    for i = 1:Nb, s = 1:2
        k = (i - 1) * 2π / Nb
        energies[s,i,:], Umesh[s,i,:,:] = Tasaki_model(k, δ)
    end

    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, kgrid=(Nb,))

    # Spin down electron
    spin_down_energies = zeros(Nb + 1)
    for Q = 0:Nb
        result = quasiparticle(1, 0, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        spin_down_energies[Q+1] = result.values[1]
    end

    eh_cont_boundary = zeros(Nb + 1, 2)
    for Q = 0:Nb
        eh_cont_boundary[Q+1,1] = minimum(spin_down_energies)
        eh_cont_boundary[Q+1,2] = maximum(spin_down_energies)
    end

    # One magnon quasiparticle calculation
    onemagnon_energies = zeros(Nb + 1, Nb)
    onemagnon_ωlims = 0:0.001:0.6
    onemagnon_spectrums = zeros(Nb + 1, length(onemagnon_ωlims))

    for Q = 0:Nb
        result = quasiparticle(1, 1, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        probe_vector =
            probe(result.table, Umesh; holes=[(r=(0,), sub=1)], electrons=[(r=(0,), sub=1)], dim=1, kgrid=(Nb,)) +
            probe(result.table, Umesh; holes=[(r=(0,), sub=2)], electrons=[(r=(0,), sub=2)], dim=1, kgrid=(Nb,))
        onemagnon_energies[Q+1,:] = result.values
        onemagnon_spectrums[Q+1,:] = spectral_function(result, onemagnon_ωlims, probe_vector; kgrid=(Nb,), eta=0.003)
    end

    if display_fig == true
        # Plot
        plt.rc("font", family="serif", serif=["Times New Roman"])
        plt.rc("text", usetex=false)
        plt.rc("xtick", labelsize=10, direction="out", top=false)
        plt.rc("ytick", labelsize=10, direction="out", right=false)
        plt.rc("axes", labelsize=12, linewidth=1.2)
        plt.rc("mathtext", fontset="cm")

        fig = plt.figure(figsize=(2.4, 2.2), dpi=300)
        ax = plt.gca()

        x_axis = 0:Nb

        mesh = ax.pcolormesh(x_axis, onemagnon_ωlims, onemagnon_spectrums' .+ 1e-1, 
            cmap="inferno",
            shading="auto", 
            rasterized=true,
            norm=plt.matplotlib.colors.LogNorm()
        )

        cbar = fig.colorbar(mesh, ax=ax)
        cbar.ax.tick_params(labelsize=10, direction="out")
        cbar.locator = plt.matplotlib.ticker.LogLocator(base=10.0, numticks=15)

        ax.set_title("δ = $(round(δ, digits=2)) Δ=$(Δ) U=($(U[1]),$(U[2]))", fontsize=12)
        ax.set_xlim(0, Nb)
        ax.set_xticks([0, Nb/2, Nb])
        ax.set_xticklabels([L"0", L"\pi", L"2\pi"])
        ax.set_ylim(minimum(onemagnon_ωlims), maximum(onemagnon_ωlims))
        ax.set_ylabel(L"E(k)")

        plt.tight_layout(pad=0.5)
        plt.savefig("magnon_spec_Nb$(Nb)_delta$(round(δ, digits=2))_Delta$(Δ)_U$(U[1])_$(U[2]).pdf")
        display(fig)   # show figure
        return (
            fig = fig, 
            ax = ax, 
            energies = onemagnon_energies,
            spectrum = onemagnon_spectrums,
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    else
        return (
            energies = onemagnon_energies,
            spectrum = onemagnon_spectrums,
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    end
end
