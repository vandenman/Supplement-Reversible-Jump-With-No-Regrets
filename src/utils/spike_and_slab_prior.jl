"""
    SpikeAndSlabPrior(indicator, slab_distribution)

Spike-and-slab prior represented as a masked continuous multivariate distribution.

The `indicator` vector contains `0/1` entries that determine which coordinates are
active (slab) and which are fixed at zero (spike). `logpdf` is evaluated only on
active coordinates, and random draws fill inactive coordinates with zero.
"""
struct SpikeAndSlabPrior{T<:AbstractVector{<:Integer},U<:Distributions.ContinuousMultivariateDistribution} <: Distributions.ContinuousMultivariateDistribution
    indicator::T
    slab_distribution::U
end

Base.eltype(d::SpikeAndSlabPrior) = eltype(d.slab_distribution)
Base.length(d::SpikeAndSlabPrior) = length(d.indicator)

function Distributions.logpdf(d::SpikeAndSlabPrior, x::AbstractVector)
    xv = view(x, findall(isone, d.indicator))
    isempty(xv) && return zero(eltype(x))
    return logpdf(d.slab_distribution, xv)
end

function Distributions._rand!(rng::Random.AbstractRNG, d::SpikeAndSlabPrior, x::AbstractVector)
    u = rand(rng, d.slab_distribution)
    fill!(x, zero(eltype(x)))
    c = 1
    for i in eachindex(d.indicator)
        if isone(d.indicator[i])
            x[i] = u[c]
            c += 1
        end
    end
    return x
end