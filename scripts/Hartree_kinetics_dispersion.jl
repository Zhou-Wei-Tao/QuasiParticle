using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

function hartree_kinetics_dispersion( ; Nb=96, δ=1.5, Δ=0.0, U=[1.0, 1.0], display_fig=true)
    println("=====================================================")
    println("Calculating Hartree-kinetics dispersion with parameters:")
    println("Nb = $Nb   δ = $δ    Δ = $Δ    U = $U")
    println("=====================================================")

    energies = zeros(2, Nb, 2)
    Umesh = zeros(ComplexF64, 2, Nb, 2, 2)
    for i = 1:Nb, s = 1:2
        k = (i - 1) * 2π / Nb
        energies[s,i,:], Umesh[s,i,:,:] = Tasaki_chain(k, δ; Delta=Δ)
    end

    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, kgrid=(Nb,))

    # Single spin-down electron quasiparticle calculation
    spin_down_energies = zeros(Nb + 1)
    for Q = 0:Nb
        result = quasiparticle(1, 0, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        spin_down_energies[Q+1] = result.values[1]
    end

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

        ax.plot(range(0, 2π, length=Nb+1), spin_down_energies, color="royalblue", linewidth=1.5, label="δ = $(δ)")

        ax.set_xlim(0, 2π)
        ax.set_xticks([0, π, 2π])
        ax.set_xticklabels([L"0", L"\pi", L"2\pi"]) 
        ax.set_xlabel(L"k", labelpad=2)
        ax.set_ylabel(L"\varepsilon(k)", labelpad=2)

        ax.legend(fontsize=12)

        plt.tight_layout(pad=0.5)
        plt.savefig("hartree_kinetics_Nb$(Nb)_delta$(round(δ, digits=2))_Delta$(Δ)_U$(U[1])_$(U[2]).pdf")
        display(fig)   # show figure
        return (
            fig = fig,
            ax = ax,
            energies = spin_down_energies,
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    else
        return (
            energies = spin_down_energies,
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    end
end
