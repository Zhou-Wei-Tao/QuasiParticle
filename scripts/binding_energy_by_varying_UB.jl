using LinearAlgebra: eigen, Hermitian
using LaTeXStrings
import PythonPlot as plt
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Quasiparticle

# Prepare the energies and Umesh for bound state PED calculation
Nb = 24
δ = 1
energies = zeros(2, Nb, 2)
Umesh = zeros(ComplexF64, 2, Nb, 2, 2)
for i = 1:Nb, s = 1:2
    k = (i - 1) * 2π / Nb
    energies[s,i,:], Umesh[s,i,:,:] = Tasaki_chain(k, δ)
end

U₁ = 1
U₂lims = 0.2:0.2:3
binding_energies = zeros(length(U₂lims), Nb + 1)

for (i, U₂) in enumerate(U₂lims)
    U = [U₁, U₂]
    E, S = Quasiparticle._E_and_S(Umesh, U; dim=1, kgrid=(Nb,))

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
    amd_cont_minimum = zeros(Nb + 1)

    for Q = 0:Nb
        amd_cont_minimum[Q+1] = minimum([onemagnon_energies[k+1,1] + spin_down_energies[k₃+1] for k = 0:Nb-1 for k₃ = 0:Nb-1 if mod(k + k₃, Nb) == mod(Q, Nb)])
    end

    # Spin polaron quasiparticle calculation (one spin-up hole and two spin-down electrons)
    spinpolaron_udd_minimum = []

    for Q = 0:Nb
        result = quasiparticle(2, 1, 1, 2π * Q / Nb, energies, E, S; dim=1, kgrid=(Nb,), g=(2π,))
        push!(spinpolaron_udd_minimum, result.values[1])
    end

    for Q = 0:Nb
        binding_energies[i,Q+1] = amd_cont_minimum[Q+1] - spinpolaron_udd_minimum[Q+1]
    end
end


# 全局设置
plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rc("text", usetex=false)
plt.rc("xtick", labelsize=10, direction="out", top=false)
plt.rc("ytick", labelsize=10, direction="out", right=false)
plt.rc("axes", labelsize=12, linewidth=1.2)
plt.rc("mathtext", fontset="cm")

fig = plt.figure(figsize=(3.4, 3.0), dpi=300)
ax = plt.gca()

x_axis = 0:Nb

####################################### plot of spectrum ################################################

mesh = ax.pcolormesh(0:Nb, U₂lims, binding_energies, 
    cmap = "inferno",
    shading = "auto", 
    rasterized = true,
)

cbar = fig.colorbar(mesh, ax=ax)
cbar.ax.tick_params(labelsize=10, direction="out") # 调整 colorbar 刻度样式
# 如果需要给 colorbar 加标签:
# cbar.set_label("Log Intensity", rotation=270, labelpad=15)

cbar.locator = plt.matplotlib.ticker.LogLocator(base=10.0, numticks=15)

# ax.set_title(L"δ = 2/\sqrt{3}", fontsize=12)
ax.set_xlim(0, Nb)
ax.set_xticks([0, Nb/2, Nb])
ax.set_xticklabels([L"0", L"\pi", L"2\pi"])
ax.set_ylim(U₂lims[1], U₂lims[end])

ax.set_ylabel(L"U_{B}/U_{A}")

plt.tight_layout(pad=0.5)
# plt.savefig("magnon_spectrum_$(δ).pdf")
display(fig)   # show figure
