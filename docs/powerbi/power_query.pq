// MarketLift Power Query queries
// Load from the repository root; adjust paths to your local clone.

// 1. Customers
let
    Source = Csv.Document(
        File.Contents("data/processed/customers.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"customer_id", type text}, {"arm", type text}, {"treatment", Int64.Type},
        {"recency", Int64.Type}, {"history", type number}, {"history_log", type number},
        {"history_per_month", type number}, {"history_segment_order", Int64.Type},
        {"mens", Int64.Type}, {"womens", Int64.Type}, {"both_categories", Int64.Type},
        {"newbie", Int64.Type}, {"zip_code", type text}, {"channel", type text},
        {"is_multichannel", Int64.Type}, {"value_tier", type text}, {"visit", Int64.Type},
        {"conversion", Int64.Type}, {"spend", type number}, {"split", type text}
    }),
    Filtered = Table.SelectRows(Typed, each [customer_id] <> null)
in
    Filtered

// 2. Model scores
let
    Source = Csv.Document(
        File.Contents("artifacts/scores_uplift.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"customer_id", type text}, {"p_response", type number},
        {"tau_s_learner", type number}, {"tau_t_learner", type number},
        {"tau_x_learner", type number}, {"tau_dr_learner", type number},
        {"tau_causal_forest", type number}
    })
in
    Typed

// 3. Budget curve (one row per strategy and reach level)
let
    Source = Csv.Document(
        File.Contents("reports/tables/17_budget_curve.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"k", type number}, {"strategy", type text}, {"incr_conv_rate", type number},
        {"n_targeted", Int64.Type}, {"net_contribution", type number}, {"roi", type number}
    })
in
    Typed
