include(joinpath(@__DIR__, "..", "utils", "data_readers.jl"))

function load_healthcare_dataset()
    return load_healthcare_data_cleaned()
end