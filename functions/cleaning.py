"""Phase 1: loading, cleaning and feature engineering."""

import numpy as np
import pandas as pd

TAX_FEE_FACTOR = 1.137  # median of gross_bookings_usd / (price_usd * nights * rooms) on booked rows

FEATURES = [
    "log_price_minus_search_mean", "price_rank_in_search", "log_price_vs_hist", "hist_price_missing",
    "prop_starrating", "star_missing", "prop_review_score", "review_none",
    "prop_location_score1", "prop_location_score2", "loc2_missing", "prop_location_score2_rank_in_search",
    "prop_brand_bool", "promotion_flag", "comp_n_cheaper_on_expedia", "comp_n_pricier_on_expedia",
    "star_diff_vs_history", "price_diff_vs_history",
]


def load_raw(path):
    """Read the CSV and parse dates explicitly (sorting the text dates gives a wrong range)."""
    df = pd.read_csv(path)
    df["date_time"] = pd.to_datetime(df["date_time"], format="%m/%d/%Y %H:%M")
    return df


def flag_price_outlier_searches(data, min_ratio=0.2, max_ratio=5, min_median_price=10, max_median_price=5_000):
    """Return the srch_ids whose prices look like data errors (e.g. currency conversion).

    Rule adapted from Kaspar's preprocessing: for each search, take the median of
    displayed price / the hotel's historical price (exp(prop_log_historical_price), when > 0).
    Flag the search if that median is below min_ratio or above max_ratio. If no hotel in the
    search has a historical price, flag it if its median displayed price is outside
    [min_median_price, max_median_price]. Whole searches are removed so that the remaining
    sets of alternatives stay intact.
    """
    ratio = np.where(data["prop_log_historical_price"] > 0,
                     data["price_usd"] / np.exp(data["prop_log_historical_price"]), np.nan)
    s = data.assign(ratio=ratio).groupby("srch_id").agg(p50_ratio=("ratio", "median"),
                                                         median_price=("price_usd", "median"))
    no_hist = s.p50_ratio.isna()
    bad = (s.p50_ratio < min_ratio) | (s.p50_ratio > max_ratio) | (
        no_hist & ((s.median_price < min_median_price) | (s.median_price > max_median_price)))
    return s.index[bad]


def clean(d, price_floor=10, price_cap=3_500):
    """Row-level cleaning: clip remaining extreme prices, impute with missing flags, aggregate competitors."""
    d = d.copy()
    # remaining single-row price anomalies: flag and clip (rows still tell us whether the customer clicked)
    d["price_outlier"] = ((d.price_usd < price_floor) | (d.price_usd > price_cap)).astype(int)
    d["price_clean"] = d.price_usd.clip(price_floor, price_cap)
    # hotel quality
    d["star_missing"] = (d.prop_starrating == 0).astype(int)
    d["review_missing"] = d.prop_review_score.isna().astype(int)
    d["review_none"] = (d.prop_review_score == 0).astype(int)
    d["prop_review_score"] = d.prop_review_score.fillna(0)
    # location score 2: missing hotels tend to be less popular -> 25th percentile of the destination
    d["loc2_missing"] = d.prop_location_score2.isna().astype(int)
    q25 = d.groupby("srch_destination_id").prop_location_score2.transform(lambda s: s.quantile(0.25))
    d["prop_location_score2"] = d.prop_location_score2.fillna(q25).fillna(d.prop_location_score2.quantile(0.25))
    d["hist_price_missing"] = (d.prop_log_historical_price == 0).astype(int)
    d["affinity_missing"] = d.srch_query_affinity_score.isna().astype(int)
    d["srch_query_affinity_score"] = d.srch_query_affinity_score.fillna(d.srch_query_affinity_score.min())
    d["distance_missing"] = d.orig_destination_distance.isna().astype(int)
    med = d.groupby("srch_destination_id").orig_destination_distance.transform("median")
    d["orig_destination_distance"] = d.orig_destination_distance.fillna(med).fillna(d.orig_destination_distance.median())
    d["has_history"] = d.visitor_hist_starrating.notna().astype(int)
    # competitors: counts across the 8 competitors
    rate = d[[f"comp{i}_rate" for i in range(1, 9)]]
    inv = d[[f"comp{i}_inv" for i in range(1, 9)]]
    d["comp_n_available"] = rate.notna().sum(axis=1)
    d["comp_n_cheaper_on_expedia"] = (rate == 1).sum(axis=1)   # competitor is pricier than Expedia
    d["comp_n_pricier_on_expedia"] = (rate == -1).sum(axis=1)
    d["comp_n_no_inventory"] = (inv == 1).sum(axis=1)
    d["comp_missing"] = (d.comp_n_available == 0).astype(int)
    # outcome value: kept for revenue evaluation only, never used as a feature
    d["gross_bookings_usd"] = d.gross_bookings_usd.fillna(0.0)
    return d


def add_features(d):
    """Page-relative, history and fit-with-customer features; exposure terms; revenue if booked."""
    d = d.copy()
    g = d.groupby("srch_id")
    d["log_price"] = np.log(d.price_clean)
    d["log_price_minus_search_mean"] = d.log_price - g.log_price.transform("mean")
    d["price_rank_in_search"] = g.price_clean.rank(pct=True)
    d["prop_location_score2_rank_in_search"] = g.prop_location_score2.rank(pct=True)
    hist = np.where(d.hist_price_missing == 1, np.nan, d.prop_log_historical_price)
    d["log_price_vs_hist"] = np.nan_to_num(d.log_price - hist)
    d["star_diff_vs_history"] = (d.prop_starrating - d.visitor_hist_starrating).abs().fillna(0)
    d["price_diff_vs_history"] = (d.log_price - np.log(d.visitor_hist_adr_usd.clip(lower=1))).abs().fillna(0)
    # exposure terms: used only to estimate the position effect, never to score
    d["logpos"] = np.log(d.position)
    d["logpos_x_normal"] = d.logpos * (1 - d.random_bool)
    d["R"] = TAX_FEE_FACTOR * d.price_clean * d.srch_length_of_stay * d.srch_room_count
    return d


def assign_folds(d, k=5, seed=42):
    """k folds by srch_id, stratified by (random_bool, search has a booking)."""
    s = d.groupby("srch_id").agg(rb=("random_bool", "first"), hb=("booking_bool", "max"))
    rng = np.random.default_rng(seed)
    fold = pd.Series(-1, index=s.index)
    for _, grp in s.groupby(["rb", "hb"]):
        ids = rng.permutation(grp.index.values)
        fold[ids] = np.arange(len(ids)) % k
    return d.srch_id.map(fold)
