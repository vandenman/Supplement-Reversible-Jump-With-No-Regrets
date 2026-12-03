using CairoMakie

# ------------------------------------------------------------
# Figure: MoMS intuition with two candidate effects
# ------------------------------------------------------------

CairoMakie.activate!()

# Soft, slightly "glassy" palette
bg          = RGBf(0.965, 0.975, 0.99)
plane_fill  = RGBAf(0.25, 0.55, 0.95, 0.14)
plane_edge  = RGBAf(0.25, 0.55, 0.95, 0.55)
axis_x_col  = RGBAf(0.16, 0.72, 0.58, 0.95)
axis_y_col  = RGBAf(0.92, 0.45, 0.26, 0.95)
origin_col  = RGBAf(0.18, 0.18, 0.22, 1.0)
grid_col    = RGBAf(0.3, 0.4, 0.55, 0.12)
text_col    = RGBf(0.12, 0.16, 0.22)
muted_col   = RGBAf(0.12, 0.16, 0.22, 0.65)

fig = Figure(
    size = (1000, 800),
    backgroundcolor = bg,
    fontsize = 20
)

ax = Axis(
    fig[1, 1],
    xlabel = L"\beta_1",
    ylabel = L"\beta_2",
    xlabelsize = 24,
    ylabelsize = 24,
    xticklabelsize = 16,
    yticklabelsize = 16,
    title = "Two candidate effects: four mutually singular model components",
    titlesize = 24,
    aspect = DataAspect(),
    backgroundcolor = :transparent,
    xgridcolor = grid_col,
    ygridcolor = grid_col,
    xgridwidth = 1,
    ygridwidth = 1,
    leftspinecolor = RGBAf(0.15, 0.18, 0.25, 0.55),
    bottomspinecolor = RGBAf(0.15, 0.18, 0.25, 0.55),
    topspinevisible = false,
    rightspinevisible = false,
)

xlims!(ax, -2.4, 2.4)
ylims!(ax, -2.4, 2.4)

# ------------------------------------------------------------
# M11: full 2D plane component (both effects included)
# ------------------------------------------------------------
plane = Rect(-2.15, -2.15, 4.3, 4.3)
poly!(
    ax,
    plane,
    color = plane_fill,
    strokecolor = plane_edge,
    strokewidth = 2.5
)

# faint diagonal highlight to mimic a glassy panel
band_x = [-2.05, -1.15, 1.95, 1.05]
band_y = [ 1.95,  2.05, -1.95, -2.05]
poly!(
    ax,
    Point2f.(band_x, band_y),
    color = RGBAf(1, 1, 1, 0.10),
    strokewidth = 0
)

# ------------------------------------------------------------
# M10 and M01: coordinate axes excluding the origin
# ------------------------------------------------------------
# Draw a subtle white underlay for a "glow"
lines!(ax, [-2.15, 2.15], [0, 0], color = RGBAf(1, 1, 1, 0.45), linewidth = 16)
lines!(ax, [0, 0], [-2.15, 2.15], color = RGBAf(1, 1, 1, 0.45), linewidth = 16)

# Main colored axes
lines!(ax, [-2.15, 2.15], [0, 0], color = axis_x_col, linewidth = 8)
lines!(ax, [0, 0], [-2.15, 2.15], color = axis_y_col, linewidth = 8)

# Small white disk to visually separate the origin from the axes
scatter!(ax, [0], [0], color = :white, markersize = 24, strokewidth = 0)

# ------------------------------------------------------------
# M00: origin (both effects excluded)
# ------------------------------------------------------------
scatter!(
    ax,
    [0], [0],
    color = origin_col,
    markersize = 16,
    strokecolor = :white,
    strokewidth = 2
)

# ------------------------------------------------------------
# Labels for the four model components
# ------------------------------------------------------------
text!(
    ax,
    -1.55, 0.18,
    text = L"M_{10}: \beta_1 \neq 0,\ \beta_2 = 0",
    align = (:left, :bottom),
    color = axis_x_col,
    fontsize = 18
)

text!(
    ax,
    0.14, 1.55,
    text = L"M_{01}: \beta_1 = 0,\ \beta_2 \neq 0",
    align = (:left, :bottom),
    color = axis_y_col,
    fontsize = 18,
    rotation = 0
)

text!(
    ax,
    0.20, -0.20,
    text = L"M_{00}",
    align = (:left, :top),
    color = origin_col,
    fontsize = 18
)

text!(
    ax,
    1.35, 1.85,
    text = L"M_{11}: \beta_1 \neq 0,\ \beta_2 \neq 0",
    align = (:center, :center),
    color = text_col,
    fontsize = 20
)

# ------------------------------------------------------------
# Explanatory annotation
# ------------------------------------------------------------
annotation_text = """
Each model lives on a different support:
• M₀₀: the origin
• M₁₀ and M₀₁: the coordinate axes (excluding the origin)
• M₁₁: the plane away from the axes

A continuous distribution on the plane assigns probability zero to the axes,
whereas a model supported on an axis assigns probability one to that axis.
Hence these distributions are mutually singular.
"""

Label(
    fig[1, 2],
    annotation_text,
    tellwidth = false,
    tellheight = false,
    halign = :left,
    valign = :top,
    padding = (20, 20, 20, 20),
    fontsize = 17,
    color = text_col
)

# ------------------------------------------------------------
# Caption-like footer
# ------------------------------------------------------------
Label(
    fig[2, 1:2],
    "Illustration of mutually singular model components for two candidate effects.",
    fontsize = 16,
    color = muted_col,
    padding = (10, 10, 0, 0)
)

colsize!(fig.layout, 1, Relative(0.67))
colsize!(fig.layout, 2, Relative(0.33))

fig

save("moms_mutual_singularity_figure.pdf", fig)
save("moms_mutual_singularity_figure.png", fig, px_per_unit = 2)
