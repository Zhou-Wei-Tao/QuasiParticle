using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

function spin_polaron_spectrum_uud( ; Nb=48, δ=1.5, Δ=0.0, U=[1.0, 1.0], display_fig=true)
    println("=====================================================")
    println("Calculating spin polaron spectrum with parameters:")
    println("Nb = $Nb   δ = $δ    Δ = $Δ    U = $U")
    println("=====================================================")
    
    # Prepare the energies and Umesh for bound state PED calculation
    energies = zeros(2, Nb, 2)
    Umesh = zeros(ComplexF64, 2, Nb, 2, 2)
    for i = 1:Nb, s = 1:2
        k = (i - 1) * 2π / Nb
        energies[s,i,:], Umesh[s,i,:,:] = Tasaki_model(k, δ; Delta=Δ)
    end

    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, kgrid=(Nb,))

    # Spin polaron quasiparticle calculation (two spin-up holes and one spin-down electron)
    spinpolaron_uud_energies = Vector{Float64}[]
    spinpolaron_uud_ωlims = 0:0.001:0.6
    spinpolaron_uud_spectrums = Vector{Float64}[]
    for Q = 0:Nb
        result = quasiparticle(1, 2, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        probe_vector = probe(result.table, Umesh;
                             holes=[(r=(0,), sub=2), (r=(0,), sub=1)],
                             electrons=[(r=(0,), sub=1)],
                             dim=1, kgrid=(Nb,))
        push!(spinpolaron_uud_energies, result.values)
        spectrum = spectral_function(result, spinpolaron_uud_ωlims, probe_vector; kgrid=(Nb,), eta=0.007)
        push!(spinpolaron_uud_spectrums, spectrum)
    end

    # Reshape the data
    spinpolaron_uud_energies = stack(spinpolaron_uud_energies; dims=1)
    spinpolaron_uud_spectrums = stack(spinpolaron_uud_spectrums; dims=1)

    if display_fig == true
        # Plot
        plt.rc("font", family="serif", serif=["Times New Roman"])
        plt.rc("text", usetex=false)
        plt.rc("xtick", labelsize=10, direction="out", top=false)
        plt.rc("ytick", labelsize=10, direction="out", right=false)
        plt.rc("axes", labelsize=12, linewidth=1.2)
        plt.rc("mathtext", fontset="cm")

        fig = plt.figure(figsize=(2.8, 2.2), dpi=300)
        ax = plt.gca()

        x_axis = 0:Nb

        mesh = ax.pcolormesh(x_axis, spinpolaron_uud_ωlims, spinpolaron_uud_spectrums' .+ 1e-1, 
            cmap="inferno",
            shading="auto", 
            rasterized=true,
            norm=plt.matplotlib.colors.LogNorm()
        )

        cbar = fig.colorbar(mesh, ax=ax)
        cbar.ax.tick_params(labelsize=10, direction="out")

        cbar.locator = plt.matplotlib.ticker.LogLocator(base=10.0, numticks=15)

        cbar.ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%.1f"))
        cbar.ax.yaxis.set_minor_formatter(plt.matplotlib.ticker.FormatStrFormatter("%.1f"))

        ax.set_title("δ = $(round(δ, digits=2)) Δ=$(Δ) U=($(U[1]),$(U[2]))", fontsize=12)
        ax.set_xlim(0, Nb)
        ax.set_xticks([0, Nb/2, Nb])
        ax.set_xticklabels([L"0", L"\pi", L"2\pi"])
        ax.set_ylim(0, 0.6)

        ax.set_ylabel(L"E(k)")

        plt.tight_layout(pad=0.5)
        plt.savefig("spinpolaron_spec_uud_Nb$(Nb)_delta$(round(δ, digits=2))_Delta$(Δ)_U$(U[1])_$(U[2]).pdf")
        display(fig)   # show figure
        return (
            fig = fig, 
            ax = ax, 
            energies = spinpolaron_uud_energies, 
            spectrum = spinpolaron_uud_spectrums,
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    else
        return (
            energies = spinpolaron_uud_energies, 
            spectrum = spinpolaron_uud_spectrums,
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    end
end
