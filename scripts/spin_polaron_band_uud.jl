using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

function spin_polaron_band_uud( ; Nb=48, δ=1.5, Δ=0.0, U=[1.0, 1.0], display_fig=true)
    println("=====================================================")
    println("Calculating spin polaron band with parameters:")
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

    # Spin up electron
    spin_up_energies = zeros(Nb + 1)
    for Q = 0:Nb
        spin_up_energies[Q+1] = Tasaki_model(Q * 2π / Nb, δ; Delta=Δ)[1][1]
    end

    # Spin down electron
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
    uud_cont_boundary = zeros(Nb + 1, 2)
    for Q = 0:Nb
        uud_cont_boundary[Q+1,1] = minimum([-energies[1,k₁+1,1] - spin_up_energies[k₂+1] + spin_down_energies[k₃+1] for k₁ = 0:Nb-1 for k₂ = 0:Nb-1 for k₃ = 0:Nb-1 if mod(-k₁ - k₂ + k₃, Nb) == mod(Q, Nb)])
        uud_cont_boundary[Q+1,2] = maximum([-energies[1,k₁+1,1] - spin_up_energies[k₂+1] + spin_down_energies[k₃+1] for k₁ = 0:Nb-1 for k₂ = 0:Nb-1 for k₃ = 0:Nb-1 if mod(-k₁ - k₂ + k₃, Nb) == mod(Q, Nb)])
    end

    amu_cont_boundary = zeros(Nb + 1, 2)

    for Q = 0:Nb
        amu_cont_boundary[Q+1,1] = minimum([onemagnon_energies[k+1,1] - spin_up_energies[k₂+1] for k = 0:Nb-1 for k₂ = 0:Nb-1 if mod(k - k₂, Nb) == mod(Q, Nb)])
        amu_cont_boundary[Q+1,2] = maximum([onemagnon_energies[k+1,1] - spin_up_energies[k₂+1] for k = 0:Nb-1 for k₂ = 0:Nb-1 if mod(k - k₂, Nb) == mod(Q, Nb)])
    end

    omu_cont_boundary = zeros(Nb + 1, 2)

    for Q = 0:Nb
        omu_cont_boundary[Q+1,1] = minimum([onemagnon_energies[k+1,2] - spin_up_energies[k₂+1] for k = 0:Nb-1 for k₂ = 0:Nb-1 if mod(k - k₂, Nb) == mod(Q, Nb)])
        omu_cont_boundary[Q+1,2] = maximum([onemagnon_energies[k+1,2] - spin_up_energies[k₂+1] for k = 0:Nb-1 for k₂ = 0:Nb-1 if mod(k - k₂, Nb) == mod(Q, Nb)])
    end

    # Spin polaron quasiparticle calculation (two spin-up holes and one spin-down electron)
    spinpolaron_uud_energies = Vector{Float64}[]

    for Q = 0:Nb
        result = quasiparticle(1, 2, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        push!(spinpolaron_uud_energies, result.values)
    end

    # Reshape the data
    spinpolaron_uud_energies = stack(spinpolaron_uud_energies; dims=1)
    if display_fig == true
        # Plot
        plt.rc("font", family="serif", serif=["Times New Roman"])
        plt.rc("text", usetex=false)
        plt.rc("xtick", labelsize=10, direction="out", top=false)
        plt.rc("ytick", labelsize=10, direction="out", right=false)
        plt.rc("axes", labelsize=12, linewidth=1.2)
        plt.rc("mathtext", fontset="cm")

        fig = plt.figure(figsize=(2.4, 2.25), dpi=300)
        ax = plt.gca()

        x_axis = 0:Nb

        ax.set_rasterization_zorder(0)

        ax.fill_between(x_axis, uud_cont_boundary[:,1], uud_cont_boundary[:,2],
            color = "lightgray",
            alpha = 0.7,
            edgecolor = "none",
            label = L"e_{\downarrow}h_{\uparrow}h_{\uparrow}",
            zorder = -30
        )

        ax.fill_between(x_axis, amu_cont_boundary[:,1], amu_cont_boundary[:,2],
            color = "lightblue",
            alpha = 0.7,
            edgecolor = "none",
            label = L"h_{\uparrow}\sigma^{-}_{a}",
            zorder = -30
        )

        ax.fill_between(x_axis, omu_cont_boundary[:,1], omu_cont_boundary[:,2],
            color = "lightcoral",
            alpha = 0.7,
            edgecolor = "none",
            label = L"h_{\uparrow}\sigma^{-}_{o}",
            zorder = -30
        )

        num_bands = size(spinpolaron_uud_energies, 2)
        for i in 1:num_bands
            ax.scatter(x_axis, spinpolaron_uud_energies[:,i], 
                s = 1.5,
                color = "royalblue",
                marker = "o",
                edgecolors = "none",
                alpha = 1.0,
                rasterized = -20
            )
        end

        # ax.set_title(L"\delta=2/\sqrt{3}")
        ax.set_title("δ=$(round(δ, digits=2)) Δ=$(Δ) U=($(U[1]),$(U[2]))")
        ax.set_xlim(0, Nb)
        ax.set_xticks([0, Nb/2, Nb])
        ax.set_xticklabels([L"0", L"\pi", L"2\pi"])
        ax.set_ylabel(L"E(k)")
        ax.set_ylim(0, 0.6)
        ax.legend(fontsize=8, loc="lower right")

        plt.tight_layout(pad=0.5)
        plt.savefig("spinpolaron_band_uud_Nb$(Nb)_delta$(round(δ, digits=2))_Delta$(Δ)_U$(U[1])_$(U[2]).pdf")
        display(fig)   # show figure
        return (
            fig = fig, 
            ax = ax, 
            energies = spinpolaron_uud_energies, 
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    else
        return (
            energies = spinpolaron_uud_energies, 
            params = (Nb = Nb, δ = δ, Δ = Δ, U = U)
        )
    end
end
