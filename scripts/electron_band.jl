using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

function electron_band( ; Nb=96, δ=1.5, Δ=0.0, display_fig=true)
    println("=====================================================")
    println("Calculating electron band with parameters:")
    println("Nb = $Nb   δ = $δ    Δ = $Δ")
    println("=====================================================")

    x_data = range(0, 2π, length=Nb+1)
    energies = [Tasaki_chain(k, δ; Delta=Δ)[1] for k = x_data]
    energies = stack(energies; dims=1)

    if display_fig == true
        # Plot
        plt.rc("font", family="serif", serif=["Times New Roman"])
        plt.rc("text", usetex=false)
        plt.rc("xtick", labelsize=10, direction="in", top=true)
        plt.rc("ytick", labelsize=10, direction="in", right=true)
        plt.rc("axes", labelsize=12, linewidth=1.2)
        plt.rc("mathtext", fontset="cm")

        fig = plt.figure(figsize=(2.6, 2.25), dpi=300) 
        ax = plt.gca()

        ax.plot(x_data, energies[:,1], color="firebrick", linewidth=1.5, label=L"Band 1")
        ax.plot(x_data, energies[:,2], color="royalblue", linewidth=1.5, label=L"Band 2")

        ax.set_xlim(0, 2π)
        ax.set_xticks([0, π, 2π])
        ax.set_xticklabels([L"0", L"\pi", L"2\pi"]) 
        ax.set_xlabel(L"k", labelpad=2)
        ax.set_ylabel(L"\varepsilon(k)", labelpad=2)

        k_point = π
        y_bottom = 0.0
        y_top = energies[Nb÷2+1,2]

        ax.annotate("", 
            xy=(k_point, y_bottom),      # start
            xytext=(k_point, y_top),     # end
            arrowprops=Dict(
                "arrowstyle" => "<->",
                "color" => "darkgray",
                "linewidth" => 1.5,
                "shrinkA" => 0,
                "shrinkB" => 0
            )
        )

        ax.text(k_point - 0.15, (y_top + y_bottom)/2, L"t\delta^2", 
            fontsize=12, 
            color="black",
            ha="right",
            va="center"
        )

        plt.tight_layout(pad=0.5)
        plt.savefig("electron_band_Nb$(Nb)_delta$(round(δ, digits=2))_Delta$(Δ).pdf")
        display(fig)   # show figure
        return (
            fig = fig, 
            ax = ax, 
            energies = energies,
            params = (Nb = Nb, δ = δ, Δ = Δ)
        )
    else
        return (
            energies = energies,
            params = (Nb = Nb, δ = δ, Δ = Δ)
        )
    end
end