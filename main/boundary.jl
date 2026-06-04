using LaTeXStrings
import PythonPlot as plt

f(δ) = δ / ( √(δ ^ 2 + 4) - δ )

δlim = 0.7:0.01:2.1

data = [f(δ) for δ in δlim]

plt.rc("font", family="serif", serif=["Times New Roman"])
plt.rc("text", usetex=false)
plt.rc("xtick", labelsize=10, direction="in", top=true)
plt.rc("ytick", labelsize=10, direction="in", right=true)
plt.rc("axes", labelsize=12, linewidth=1.2)
plt.rc("mathtext", fontset="cm")

fig = plt.figure(figsize=(3, 1.8), dpi=300) 
ax = plt.gca()
ax.grid(true, linestyle="--", alpha=0.5)

ax.plot(δlim, data, color="firebrick", linewidth=1.5, label="boundary")

color_below = "lightcyan"
color_above = "bisque"
fill_alpha = 0.5

ax.fill_between(δlim, 0, data,
    color=color_below,
    alpha=fill_alpha
)

ymax_safe = 4
ax.fill_between(δlim, data, ymax_safe,
    color=color_above,
    alpha=fill_alpha
)

ax.set_xlim(δlim[1], δlim[end])
ax.set_xticks(0.75:0.25:2.0) 
ax.set_xlabel(L"δ", labelpad=2)
ax.set_ylim(0.2, 3)
ax.set_yticks([0.2, 1, 2, 3])
ax.set_ylabel(L"U_{B}/U_{A}", labelpad=2)


plt.tight_layout(pad=0.5)
plt.savefig("dependence_UBUA_delta.pdf")
display(fig)