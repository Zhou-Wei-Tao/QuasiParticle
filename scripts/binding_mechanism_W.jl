using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

# System size
Nb = 48

# Define the Tasaki parameters and the Hubbard terms
Δlims = 0:0.01:0.3
U = [1, 1]

binding_energies_mag = []
binding_energies_sp1 = []
binding_energies_sp2 = []
binding_energies_sph = []
# Spin polaron PED calculation (one spin-up hole and two spin-down electrons)
for (i, Δ) in enumerate(Δlims)
    # Calculate the electron energies and Umesh
    energies1 = zeros(2, Nb, 2)
    Umesh1 = zeros(ComplexF64, 2, Nb, 2, 2)
    energies2 = zeros(2, Nb, 2)
    Umesh2 = zeros(ComplexF64, 2, Nb, 2, 2)
    energies3 = zeros(2, Nb, 2)
    Umesh3 = zeros(ComplexF64, 2, Nb, 2, 2)
    for j = 1:Nb, s = 1:2
        k = (j - 1) * 2π / Nb
        energies1[s,j,:], Umesh1[s,j,:,:] = Tasaki_model(k, 1; Delta=Δ)          # δ = 1.0, spin polaron at Q = 0
        energies2[s,j,:], Umesh2[s,j,:,:] = Tasaki_model(k, 1.5; Delta=Δ)        # δ = 1.5, spin polaron at Q = π
        energies3[s,j,:], Umesh3[s,j,:,:] = Tasaki_model(k, 2/√3; Delta=Δ)        # δ = 1.5, magnon at Q = 0
    end

    E1, S1 = Quasiparticle._E_and_S(Umesh1, U; dim=1, kgrid=(Nb,))
    E2, S2 = Quasiparticle._E_and_S(Umesh2, U; dim=1, kgrid=(Nb,))
    E3, S3 = Quasiparticle._E_and_S(Umesh3, U; dim=1, kgrid=(Nb,))
    evl_mag = quasiparticle(1, 1, 1, 0.0, energies1, E1, S1; dim=1, kgrid=(Nb,), g=(2π,)).values
    evl_sp1 = quasiparticle(2, 1, 1, 0.0, energies1, E1, S1; dim=1, kgrid=(Nb,), g=(2π,)).values
    evl_sp2 = quasiparticle(2, 1, 1, π, energies2, E2, S2; dim=1, kgrid=(Nb,), g=(2π,)).values
    evl_sph = quasiparticle(2, 1, 1, π, energies3, E3, S3; dim=1, kgrid=(Nb,), g=(2π,)).values
    push!(binding_energies_mag, evl_mag[3] - evl_mag[1])
    push!(binding_energies_sp1, evl_sp1[2] - evl_sp1[1])
    push!(binding_energies_sp2, evl_sp2[2] - evl_sp2[1])
    push!(binding_energies_sph, evl_sph[93] - evl_sph[91])
end

# Plot
plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rc("text", usetex=false)
plt.rc("xtick", labelsize=10, direction="in", top=false)
plt.rc("ytick", labelsize=10, direction="in", right=false)
plt.rc("axes", labelsize=12, linewidth=1.2)
plt.rc("mathtext", fontset="cm")

# ####################################### two yaxis ################################################
fig = plt.figure(figsize=(3.4, 2.8), dpi=300)

ax1 = plt.gca()

const mcolors = plt.matplotlib.colors
function get_light_color(color_name::String, white_ratio::Float64)
    c = mcolors.to_rgb(color_name) 
    r, g, b = c[0], c[1], c[2]
    new_r = r + (1.0 - r) * white_ratio
    new_g = g + (1.0 - g) * white_ratio
    new_b = b + (1.0 - b) * white_ratio
    return (new_r, new_g, new_b)
end

ax1.plot(Δlims, binding_energies_sp1, 
    color="steelblue", linewidth=2,
    marker="o", markersize=5, markerfacecolor=get_light_color("steelblue", 0.4), markeredgewidth=1.2
)
ax1.plot(Δlims, binding_energies_sp2, 
    color="royalblue", linewidth=2,
    marker="o", markersize=5, markerfacecolor=get_light_color("royalblue", 0.4), markeredgewidth=1.2,
)
ax1.plot(Δlims, binding_energies_sph, 
    color="darkblue", linewidth=2,
    marker="s", markersize=5, markerfacecolor=get_light_color("darkblue", 0.4), markeredgewidth=1.2,
)

ax1.set_ylabel(L"E_{b}", labelpad=2)
ax1.tick_params(axis="y", labelcolor="royalblue")
# ax1.set_ylim(0, 0.2)
# ax1.set_yticks(0:0.05:0.2)


ax2 = ax1.twinx() 

ax2.plot(Δlims, binding_energies_mag, 
    color="firebrick", linewidth=1.5, linestyle="--", alpha=0.8,
)

# ax2.set_ylabel(L"E^{mag}_{b}", color="forestgreen", rotation=270, labelpad=15)
ax2.tick_params(axis="y", labelcolor="firebrick")
# ax2.set_ylim(0, 1)
# ax2.set_yticks(0:0.2:1)

# ax1.text(2.2, 0.10, L"$\delta=1.5 \ \ q=\pi$", 
#     rotation=35,
#     color="royalblue",
#     fontsize=10, 
#     horizontalalignment="center",
#     verticalalignment="bottom"
# )

# ax1.text(2.2, 0.038, L"$\delta=1.0 \ \ q=0$", 
#     rotation=15,
#     color="steelblue",
#     fontsize=10,
#     horizontalalignment="center",
#     verticalalignment="bottom"
# )

# ax2.text(1.6, 0.66, L"$\delta=1.5 \ \ q=0$", 
#     rotation=50,
#     color="firebrick",
#     fontsize=10,
#     horizontalalignment="center",
#     verticalalignment="bottom"
# )

ax1.grid(true, linestyle="--", alpha=0.5)
ax1.set_xlabel(L"\Delta", labelpad=2)
plt.tight_layout()
# plt.savefig("binding_with_U_with_Delta.pdf")
display(fig)   # show figure
