using DelimitedFiles
using LaTeXStrings
import PythonPlot as plt
include("../Tasaki_boundstate_PED.jl")

# 读取数据
data = readdlm(joinpath(@__DIR__, "binding_energies_Nb48_delta1.15.txt"))
U₂lims = data[:,1]
binding_energies = data[:,2:end]

Nb = size(binding_energies, 2) - 1

# 全局设置
plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rc("text", usetex=false)
plt.rc("xtick", labelsize=10, direction="out", top=false)
plt.rc("ytick", labelsize=10, direction="out", right=false)
plt.rc("axes", labelsize=12, linewidth=1.2)
plt.rc("mathtext", fontset="cm")

fig = plt.figure(figsize=(2.3, 2.1), dpi=300)
ax = plt.gca()

x_axis = 0:Nb

####################################### plot of spectrum ################################################

mesh = ax.pcolormesh(0:Nb, U₂lims, binding_energies, 
    cmap = "magma",
    shading = "auto", 
    rasterized = true,
    vmin = 0,
    vmax = 0.02
)

ax.axhline(1, color="white", linestyle="--", linewidth=0.8, zorder=10, alpha=0.5)

# cbar = fig.colorbar(mesh, ax=ax, 
#     extend="max",
#     ticks=[0, 0.01, 0.02]
# )
# cbar.ax.set_yticklabels(["0", "0.01", "≥0.02"])
# cbar.ax.tick_params(labelsize=10, direction="out")
# cbar.ax.set_title(L"E_{b}")

# # 如果需要给 colorbar 加标签:
# # cbar.set_label("Log Intensity", rotation=270, labelpad=15)

# cbar.locator = plt.matplotlib.ticker.LogLocator(base=10.0, numticks=15)

# ax.set_title(L"$\delta = 2/\sqrt{3} \rule{0pt}{3ex}$", fontsize=12)
ax.set_title(L"$\delta = 1.15$", fontsize=12)
ax.set_xlim(0, Nb)
ax.set_xticks([0, Nb/2, Nb])
ax.set_xticklabels([L"0", L"\pi", L"2\pi"])
ax.set_ylim(U₂lims[1], U₂lims[end])
ax.set_yticks([0.2, 1, 2, 3])
ax.set_ylabel(L"U_{B}/U_{A}")

plt.tight_layout(pad=0.5)
# plt.savefig("binding_energy_1.5.pdf")
plt.gcf()