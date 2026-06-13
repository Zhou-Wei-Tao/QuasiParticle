using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

function magnon_band( ; Nb=48, δ=1.5, Δ=0.0, U=[1.0, 1.0], display_fig=true)
    println("=====================================================")
    println("Calculating magnon band with parameters:")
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

    for Q = 0:Nb
        result = quasiparticle(1, 1, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        onemagnon_energies[Q+1,:] = result.values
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

        ax.set_rasterization_zorder(0)

        lower_bound = eh_cont_boundary[:,1]
        upper_bound = eh_cont_boundary[:,2]

        ax.fill_between(x_axis, lower_bound, upper_bound,
            color = "lightgray",
            alpha = 0.7,
            edgecolor = "none",
            label = L"\tilde{\varepsilon}^{\downarrow}_{e}(k+q) + \varepsilon^{\uparrow}_{h}(k)",
            zorder = -30
        )

        num_bands = size(onemagnon_energies, 2)

        ax.scatter(x_axis, onemagnon_energies[:,1], 
                s = 4.0,
                color = "royalblue",
                marker = "o",
                edgecolors = "none",
                alpha = 1.0,
                rasterized = -10
            )

        ax.scatter(x_axis, onemagnon_energies[:,2], 
                s = 4.0,
                color = "firebrick",
                marker = "o",
                edgecolors = "none",
                alpha = 1.0,
                rasterized = -10
            )

        for i in 3:num_bands
            ax.scatter(x_axis, onemagnon_energies[:,i], 
                s = 1,
                color = "gray",
                marker = "o",
                edgecolors = "none",
                alpha = 1.0,
                rasterized = -20
            )
        end

        ax.set_title("δ = $(round(δ, digits=2)) Δ=$(Δ) U=($(U[1]),$(U[2]))", fontsize=12)
        ax.set_xlim(0, Nb)
        ax.set_xticks([0, Nb/2, Nb])
        ax.set_xticklabels([L"0", L"\pi", L"2\pi"])
        ax.set_ylabel(L"E(k)")
        ax.set_ylim(0, 0.6)
        ax.legend(fontsize=8)

        plt.tight_layout(pad=0.5)
        plt.savefig("magnon_band_Nb$(Nb)_delta$(round(δ, digits=2))_Delta$(Δ)_U$(U[1])_$(U[2]).pdf")
        display(fig)   # show figure
        return (
            fig = fig, 
            ax = ax, 
            energies = onemagnon_energies, 
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    else
        return (
            energies = onemagnon_energies, 
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    end
end
