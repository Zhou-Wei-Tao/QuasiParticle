using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

# Define the k-mesh of the electron
Nb = 48

# Parameters for Tasaki model
δ = 1
Δ = 0.3     # dispersion of the flat band

# Hubbard strength
Ulims = 1.2:0.1:2.0

hartree_dispersions = []
hartree_widths = []
binding_energies = []

for (i, U) in enumerate(Ulims)
    U = [U, U]  # UA = UB = U

    # Calculate the electron energies and Umesh
    energies = zeros(2, Nb, 2)
    Umesh = zeros(ComplexF64, 2, Nb, 2, 2)
    for j = 1:Nb, s = 1:2
        k = (j - 1) * 2π / Nb
        energies[s,j,:], Umesh[s,j,:,:] = Tasaki_model(k, δ; Delta=Δ)
    end
    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, kgrid=(Nb,))

    # Calculate the Hartree dispersion and its width
    spin_down_energies = zeros(Nb + 1)
    for Q = 0:Nb
        result = quasiparticle(1, 0, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        spin_down_energies[Q+1] = result.values[1]
    end
    push!(hartree_dispersions, spin_down_energies)
    push!(hartree_widths, maximum(spin_down_energies) - minimum(spin_down_energies))

    # Calculate the binding energy of the spin polaron
    evl_sp = quasiparticle(2, 1, 1, 0.0, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,)).values
    # push!(binding_energies, evl_sp[93] - evl_sp[91])
    push!(binding_energies, evl_sp[2] - evl_sp[1])
end

# Plot
plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rc("text", usetex=false)
plt.rc("xtick", labelsize=10, direction="in", top=true)
plt.rc("ytick", labelsize=10, direction="in", right=true)
plt.rc("axes", labelsize=12, linewidth=1.2)
plt.rc("mathtext", fontset="cm")

fig1 = plt.figure(figsize=(3.4, 2.8), dpi=300)
ax1 = plt.gca()

# plot the Hartree dispersions of the spin down electron
kdata = range(0, 2π, length=Nb+1)
for i = eachindex(Ulims)
    ax1.plot(kdata, hartree_dispersions[i];
        linewidth = 1.5,
        label = "U=$(round(Ulims[i], digits=1))",
    )
end

ax1.set_xlim(0, 2π)
ax1.set_xticks([0, π, 2π])
ax1.set_xticklabels([L"0", L"\pi", L"2\pi"]) 
ax1.set_xlabel(L"k", labelpad=2)
ax1.set_ylabel(L"\varepsilon(k)", labelpad=2)

ax1.legend(fontsize=8)
plt.tight_layout(pad=0.5)
display(fig1)

fig2 = plt.figure(figsize=(2.8, 2.4), dpi=300)
ax2 = plt.gca()

# plot the binding energies versus W^2 / U
const mcolors = plt.matplotlib.colors
function get_light_color(color_name::String, white_ratio::Float64)
    c = mcolors.to_rgb(color_name) 
    r, g, b = c[0], c[1], c[2]
    new_r = r + (1.0 - r) * white_ratio
    new_g = g + (1.0 - g) * white_ratio
    new_b = b + (1.0 - b) * white_ratio
    return (new_r, new_g, new_b)
end

xdata = []
for (i, U) in enumerate(Ulims)
    push!(xdata, hartree_widths[i]^2 / U)
end

ax2.plot(xdata, binding_energies;
    color="deepskyblue", linewidth=2,
    marker="o", markersize=6, markerfacecolor=get_light_color("deepskyblue", 0.4), markeredgewidth=1.2
    )

ax2.set_xlabel(L"W^{2}/U", labelpad=2)
# ax2.set_xlim(xdata[1], xdata[end])

ax2.set_ylabel(L"E_{b}", labelpad=2)
# ax2.tick_params(axis="y", labelcolor="royalblue")
# ax2.set_ylim(0, 0.2)
# ax2.set_yticks(0:0.05:0.2)

ax2.grid(true, linestyle="--", alpha=0.5)
plt.tight_layout()
# plt.savefig("binding_with_W2U_with_Delta_sp_q=0.pdf")
display(fig2)
