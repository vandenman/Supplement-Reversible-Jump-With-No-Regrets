import CSV, DataFrames

function load_running_example()
    data = CSV.read(joinpath("datasets", "diabetes_cleaned.csv"), DataFrames.DataFrame)
    y = float.(collect(data.Y))
    X = Matrix(data[:, 1:10])
    colnames = names(data)[1:10]
    return y, X, colnames
end

function load_healthcare_data()
    return CSV.read(joinpath("datasets", "healthcare", "Validation of the RAQ and the OMS-HC_Main Test Data.csv"), DataFrames.DataFrame)
end

function load_healthcare_data_cleaned()
    data_health = load_healthcare_data()
    # Keep the OMS-HC items in the order used for the factor loadings.
    items = [:OA1, :OA12, :OA13, :OA14, :OA18, :OA20, :OS3, :OS8, :OS9, :OS17, :OS19, :OD4, :OD6, :OD7, :OD10]
    scores = DataFrames.dropmissing(data_health[:, items])
    for item in (:OS3, :OS8, :OS9, :OD10, :OS19)
        scores[!, item] = 6 .- scores[!, item]
    end
    data_health_mat = Matrix{Int}(scores) .- 1

    return (
        dataset = data_health_mat,
        M = 5,
        Q = 3,
    )
end

function load_sleep_memory_recall_data()
    return (
        lure = CSV.read(joinpath("datasets", "sleep_memory_recall", "recall_data", "lure_final.csv"), DataFrames.DataFrame),
        studied = CSV.read(joinpath("datasets", "sleep_memory_recall", "recall_data", "studied_final.csv"), DataFrames.DataFrame),
        full = CSV.read(joinpath("datasets", "sleep_memory_recall", "recall_data", "full.csv"), DataFrames.DataFrame),
    )
end

function load_sleep_memory_recall_studied()
    return CSV.read(joinpath("datasets", "sleep_memory_recall", "recall_data", "studied_final.csv"), DataFrames.DataFrame)
end