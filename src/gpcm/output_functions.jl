if !isdefined(Main, :_GPCM_OUTPUT_FUNCTIONS_LOADED)
    const _GPCM_OUTPUT_FUNCTIONS_LOADED = Ref(false)
end

if !_GPCM_OUTPUT_FUNCTIONS_LOADED[]
    using Statistics

    import Makie, CairoMakie, Colors, ColorSchemes, KernelDensity, Printf
    using CairoMakie: @L_str
    import LogExpFunctions
    import GraphMakie, Graphs, SimpleWeightedGraphs as SWG
    import MCMCChains
    import MCMCDiagnosticTools
    import PrettyTables

    include(joinpath(@__DIR__, "output_helpers.jl"))
    include(joinpath(@__DIR__, "plot_helpers.jl"))

    _GPCM_OUTPUT_FUNCTIONS_LOADED[] = true
end