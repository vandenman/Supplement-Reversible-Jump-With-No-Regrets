using CairoMakie

CairoMakie.activate!()

# ------------------------------------------------------------
# 3D intuition figure for MoMS with two candidate effects
# ------------------------------------------------------------

bg          = RGBf(0.965, 0.975, 0.99)
text_col    = RGBf(0.12, 0.16, 0.22)
muted_col   = RGBAf(0.12, 0.16, 0.22, 0.65)

plane_fill  = RGBAf(0.25, 0.55, 0.95, 0.18)
plane_edge  = RGBAf(0.25, 0.55, 0.95, 0.50)

xaxis_col   = RGBAf(0.16, 0.72, 0.58, 1.0)
yaxis_col   = RGBAf(0.92, 0.45, 0.26, 1.0)
origin_col  = RGBAf(0.18, 0.18, 0.22, 1.0)

fig = Figure(size = (1100, 850), backgroundcolor = bg, fontsize = 20)

ax = Axis3(
    fig[1, 1],
    xlabel = L"\beta_1",
    ylabel = L"\beta_2",
    zlabel = "",
    xlabelsize = 22,
    ylabelsize = 22,
    # Align axis titles with horizontal tick labels
    xlabelrotation = 0.0,
    ylabelrotation = 0.0,

    # title = "MoMS intuition in 3D: four mutually singular supports",
    titlesize = 24,
    protrusions = (40, 30, 20, 10),
    aspect = (1, 1, 0.45),
    xgridcolor = RGBAf(0.2, 0.3, 0.5, 0.10),
    ygridcolor = RGBAf(0.2, 0.3, 0.5, 0.10),
    zgridcolor = RGBAf(0.2, 0.3, 0.5, 0.06),
    backgroundcolor = :transparent,
    azimuth = 1.08,
    elevation = 0.50,
    # Hide the decorative vertical axis
    zlabelvisible = false,
    zticklabelsvisible = false,
    zticksvisible = false,
    zgridvisible = false,
    zspinesvisible = false,

    xspinesvisible = false,
    yspinesvisible = false,
    # zspinesvisible = false,

    xgridvisible = false,
    ygridvisible = false,
    # zgridvisible = false,

    xypanelvisible = false,
    xzpanelvisible = false,
    yzpanelvisible = false,

)

# Camera angle
# azimuth!(ax.scene, 1.08)
# elevation!(ax.scene, 0.50)

xlims!(ax, -2.4, 2.4)
ylims!(ax, -2.4, 2.4)
zlims!(ax, -0.4, 1.8)

# ------------------------------------------------------------
# M11: a translucent plane lifted slightly above z=0 for visibility
# (geometrically it represents the 2D support in (β1,β2))
# ------------------------------------------------------------
xs = range(-2.1, 2.1, length=2)
ys = range(-2.1, 2.1, length=2)
zs = [0.06 0.06; 0.06 0.06]

xs = range(-2.4, 2.4, length=2)
ys = range(-2.4, 2.4, length=2)
zs = fill(-.4, (2, 2))

# ------------------------------------------------------------
# Custom grid drawn only in the plane z = zs[1]
# ------------------------------------------------------------
grid_z = zs[1] + 0.001   # tiny lift to avoid z-fighting
grid_color = RGBAf(0.2, 0.3, 0.5, 0.10)

xticks = -2:1:2
yticks = -2:1:2

for x in xticks
    lines!(ax, [x, x], [ys[1], ys[end]], [grid_z, grid_z],
        color = grid_color, linewidth = 1)
end

for y in yticks
    lines!(ax, [xs[1], xs[end]], [y, y], [grid_z, grid_z],
        color = grid_color, linewidth = 1)
end

surface!(
    ax, xs, ys, zs,
    color = plane_fill,
    shading = false
)
fig

# outline of plane
lines!(ax, [xs[1],    xs[end]], [xs[1],   xs[1]],   [zs[1], zs[1]], color=plane_edge, linewidth=2)
lines!(ax, [xs[end],  xs[end]], [xs[1],   xs[end]], [zs[1], zs[1]], color=plane_edge, linewidth=2)
lines!(ax, [xs[end],  xs[1]],   [xs[end], xs[end]], [zs[1], zs[1]], color=plane_edge, linewidth=2)
lines!(ax, [xs[1],    xs[1]],   [xs[end], xs[1]],   [zs[1], zs[1]], color=plane_edge, linewidth=2)
fig
# ------------------------------------------------------------
# M10 and M01: the two coordinate axes on z=0
# ------------------------------------------------------------
# white glow underlay
lines!(ax, [xs[1], xs[end]], [0, 0], [zs[1], zs[1]], color=RGBAf(1,1,1,0.45), linewidth=14)
lines!(ax, [0, 0], [xs[1], xs[end]], [zs[1], zs[1]], color=RGBAf(1,1,1,0.45), linewidth=14)

# main axis lines
lines!(ax, [xs[1], xs[end]], [0, 0], [zs[1], zs[1]] .+ 0.005, color=xaxis_col, linewidth=7)
lines!(ax, [0, 0], [xs[1], xs[end]], [zs[1], zs[1]] .+ 0.005, color=yaxis_col, linewidth=7)

fig
# ------------------------------------------------------------
# M00: the origin
# ------------------------------------------------------------
scatter!(
    ax,
    [0.0], [0.0], [zs[1]],
    color = origin_col,
    markersize = 22,
    strokecolor = :white,
    strokewidth = 2
)

# ------------------------------------------------------------
# Labels in 3D
# ------------------------------------------------------------
function model_label!(ax, position, label, color; offset = (0, 0))
    textlabel!(
        ax, Point3f(position...);
        text = label,
        fontsize = 34,
        text_color = color,
        background_color = RGBAf(1, 1, 1, 0.88),
        strokecolor = RGBAf(color.r, color.g, color.b, 0.22),
        strokewidth = 1,
        cornerradius = 8,
        padding = (10, 10, 5, 5),
        offset,
        draw_on_top = true
    )
end

model_label!(
    ax, (-1.35, -1.35, zs[1]+0.1),
    L"M_{11}", RGBf(0.18, 0.38, 0.68);
    offset = (0, 0)
)

model_label!(
    ax, (2.0, -.3, zs[1]+0.1),
    L"M_{10}", xaxis_col;
    offset = (0, 0)
)

model_label!(
    ax, (-.3, 2.0, zs[1]+0.1),
    L"M_{01}", yaxis_col;
    offset = (0, 0)
)

model_label!(
    ax, (-.3, -.3, zs[1]+0.1),
    L"M_{00}", origin_col;
    offset = (0, 0)
)


# ------------------------------------------------------------
# Explanatory panel
# ------------------------------------------------------------
annotation = """
All four models are embedded in a common parameter space.

• M₀₀: the origin
• M₁₀: the β₁-axis (excluding the origin)
• M₀₁: the β₂-axis (excluding the origin)
• M₁₁: the full two-dimensional plane

A continuous distribution on the plane assigns probability zero
to the axes, whereas a distribution supported on one axis assigns
probability one to that axis. Hence the model components are
mutually singular.
"""

# Label(
#     fig[1, 2],
#     annotation,
#     tellwidth = false,
#     tellheight = false,
#     halign = :left,
#     valign = :top,
#     padding = (20, 20, 20, 20),
#     fontsize = 17,
#     color = text_col
# )

# Label(
#     fig[2, 1:2],
#     "Perspective view of the support geometry for two candidate effects.",
#     fontsize = 16,
#     color = muted_col,
#     padding = (10, 10, 0, 0)
# )

# colsize!(fig.layout, 1, Relative(0.68))
# colsize!(fig.layout, 2, Relative(0.32))

ax.aspect[] = (1, 1, 0.08)
zlims!(ax, -0.4, -0.2)

resize!(fig.scene, (1100, 650))

fig

# save("Figures/moms_mutual_singularity_3d.pdf", fig)
# save("Figures/moms_mutual_singularity_3d.png", fig, px_per_unit = 2)




# this one is wayy to fancy for a paper
using CairoMakie

CairoMakie.activate!()

# ------------------------------------------------------------
# Palette
# ------------------------------------------------------------

bg          = RGBf(0.965, 0.975, 0.99)
text_col    = RGBf(0.12, 0.16, 0.22)
muted_col   = RGBf(0.40, 0.45, 0.52)

plane_fill  = RGBAf(0.25, 0.55, 0.95, 0.20)
plane_edge  = RGBAf(0.25, 0.55, 0.95, 0.45)

xaxis_col   = RGBf(0.10, 0.60, 0.46)
yaxis_col   = RGBf(0.85, 0.36, 0.19)
origin_col  = RGBf(0.18, 0.18, 0.22)

fig = Figure(
    size = (1150, 800),
    backgroundcolor = bg,
    fontsize = 20
)

ax = Axis3(
    fig[1, 1],
    xlabel = L"\beta_1",
    ylabel = L"\beta_2",
    xlabelsize = 28,
    ylabelsize = 28,

    # Align axis titles with horizontal tick labels
    xlabelrotation = 0.0,
    ylabelrotation = 0.0,

    # Hide the decorative vertical axis
    zlabelvisible = false,
    zticklabelsvisible = false,
    zticksvisible = false,
    zgridvisible = false,
    zspinesvisible = false,


    azimuth = 1.08,
    elevation = 0.55,
    aspect = (1, 1, 0.32),

    xgridcolor = RGBAf(0.2, 0.3, 0.5, 0.08),
    ygridcolor = RGBAf(0.2, 0.3, 0.5, 0.08),

    xzpanelvisible = false,
    yzpanelvisible = false,
    xypanelvisible = false,

    protrusions = (40, 30, 20, 10),
    backgroundcolor = :transparent
)
fig
xlims!(ax, -2.6, 2.6)
ylims!(ax, -2.6, 2.6)
zlims!(ax, -0.65, 0.8)

# ------------------------------------------------------------
# Helpers for drawing flat quadrilaterals in 3D
# ------------------------------------------------------------

function quad!(ax, corners, z; color)
    vertices = [Point3f(x, y, z) for (x, y) in corners]
    faces = [1 2 3; 3 4 1]

    mesh!(
        ax, vertices, faces;
        color,
        shading = NoShading
    )
end

function rectangle!(ax, xlo, xhi, ylo, yhi, z; color)
    quad!(
        ax,
        [
            (xlo, ylo),
            (xhi, ylo),
            (xhi, yhi),
            (xlo, yhi)
        ],
        z;
        color
    )
end

# ------------------------------------------------------------
# Shadow floor
# ------------------------------------------------------------

floor_z = -0.55

rectangle!(
    ax, -2.5, 2.5, -2.5, 2.5, floor_z;
    color = RGBAf(0.75, 0.81, 0.89, 0.18)
)

# Layered translucent rectangles approximate a soft shadow.
# Larger rectangles are more transparent.
for i in 1:15
    padding = 0.35 * (1 - i / 15)
    extent = 2.1 + padding
    z = floor_z + 0.001 * i

    rectangle!(
        ax,
        -extent + 0.12, extent + 0.12,
        -extent - 0.12, extent - 0.12,
        z;
        color = RGBAf(0.12, 0.20, 0.38, 0.012)
    )
end

# ------------------------------------------------------------
# M11: translucent glass quadrants
# ------------------------------------------------------------

extent = 2.1
gap = 0.045

intervals = [
    (-extent, -gap),
    (gap, extent)
]

for (xlo, xhi) in intervals, (ylo, yhi) in intervals

    # Main glass surface
    rectangle!(
        ax, xlo, xhi, ylo, yhi, 0.0;
        color = plane_fill
    )

    # Glass outline
    lines!(
        ax,
        [xlo, xhi, xhi, xlo, xlo],
        [ylo, ylo, yhi, yhi, ylo],
        fill(0.002, 5);
        color = plane_edge,
        linewidth = 1.5
    )

    dx = xhi - xlo
    dy = yhi - ylo

    # Broad diagonal reflection
    quad!(
        ax,
        [
            (xlo,             ylo + 0.55dy),
            (xlo,             ylo + 0.85dy),
            (xlo + 0.85dx,    yhi),
            (xlo + 0.45dx,    yhi)
        ],
        0.005;
        color = RGBAf(1, 1, 1, 0.28)
    )

    # Narrow secondary reflection
    quad!(
        ax,
        [
            (xlo + 0.55dx, ylo),
            (xlo + 0.65dx, ylo),
            (xhi,          ylo + 0.45dy),
            (xhi,          ylo + 0.35dy)
        ],
        0.006;
        color = RGBAf(1, 1, 1, 0.18)
    )

    # Bright glass edge
    lines!(
        ax,
        [xlo, xlo, xhi],
        [ylo, yhi, yhi],
        fill(0.008, 3);
        color = RGBAf(1, 1, 1, 0.85),
        linewidth = 2.5
    )
end

# ------------------------------------------------------------
# M10 and M01: coordinate axes excluding the origin
# ------------------------------------------------------------

origin_gap = 0.07

segments = [
    [-extent, -origin_gap],
    [origin_gap, extent]
]

for segment in segments
    # Soft highlights underneath the colored lines
    lines!(
        ax, segment, zeros(2), zeros(2);
        color = RGBAf(1, 1, 1, 0.75),
        linewidth = 13
    )

    lines!(
        ax, zeros(2), segment, zeros(2);
        color = RGBAf(1, 1, 1, 0.75),
        linewidth = 13
    )

    # Main colored axes
    lines!(
        ax, segment, zeros(2), zeros(2);
        color = xaxis_col,
        linewidth = 7
    )

    lines!(
        ax, zeros(2), segment, zeros(2);
        color = yaxis_col,
        linewidth = 7
    )
end

# ------------------------------------------------------------
# M00: the origin
# ------------------------------------------------------------

scatter!(
    ax, [Point3f(0, 0, 0)];
    color = origin_col,
    markersize = 23,
    strokecolor = :white,
    strokewidth = 3
)

# ------------------------------------------------------------
# Floating labels, rendered above the geometry
# ------------------------------------------------------------

function model_label!(ax, position, label, color; offset = (0, 0))
    textlabel!(
        ax, Point3f(position...);
        text = label,
        fontsize = 34,
        text_color = color,
        background_color = RGBAf(1, 1, 1, 0.88),
        strokecolor = RGBAf(color.r, color.g, color.b, 0.22),
        strokewidth = 1,
        cornerradius = 8,
        padding = (10, 10, 5, 5),
        offset,
        draw_on_top = true
    )
end

model_label!(
    ax, (-1.35, -1.35, 0.0),
    L"M_{11}", RGBf(0.18, 0.38, 0.68);
    offset = (0, 12)
)

model_label!(
    ax, (1.55, 0, 0),
    L"M_{10}", xaxis_col;
    offset = (0, 22)
)

model_label!(
    ax, (0, 1.55, 0),
    L"M_{01}", yaxis_col;
    offset = (0, 22)
)

model_label!(
    ax, (0, 0, 0),
    L"M_{00}", origin_col;
    offset = (0, -30)
)

# ------------------------------------------------------------
# Explanatory panel
# ------------------------------------------------------------

# Label(
#     fig[1, 2],
#     """
#     Four model components
#     """;
#     fontsize = 24,
#     font = :bold,
#     color = text_col,
#     halign = :left,
#     valign = :top,
#     tellheight = false,
#     tellwidth = false,
#     padding = (15, 15, 25, 0)
# )

# Label(
#     fig[1, 2],
#     """
#     M₀₀   Both effects excluded

#     M₁₀   Only β₁ included

#     M₀₁   Only β₂ included

#     M₁₁   Both effects included


#     The four distributions assign
#     probability one to mutually
#     exclusive regions of a common
#     parameter space.
#     """;
#     fontsize = 19,
#     color = text_col,
#     justification = :left,
#     halign = :left,
#     valign = :center,
#     tellwidth = false,
#     tellheight = false,
#     padding = (15, 15, 15, 15)
# )

# Label(
#     fig[0, 1:2],
#     "Mixtures of mutually singular distributions";
#     fontsize = 28,
#     font = :bold,
#     color = text_col
# )

# colsize!(fig.layout, 1, Relative(0.72))
# colsize!(fig.layout, 2, Relative(0.28))

# save("moms_mutual_singularity_3d.pdf", fig)
# save("moms_mutual_singularity_3d.png", fig; px_per_unit = 3)

fig