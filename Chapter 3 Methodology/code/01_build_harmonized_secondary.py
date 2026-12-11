"""Build one farm-level table from the WorldFish carp aquaculture survey (Bangladesh, production year 2020).

Source: Rossignoli et al. (2023), Harvard Dataverse, https://doi.org/10.7910/DVN/R01ZTM (CC BY 4.0).
The raw workbook (55 MB) is not in the student package. This script changes the data: it sums ponds and species to
farm level, treats 888/8888 as missing, counts only ponds used in 2020, and derives costs and ratios. Download it from the DOI above and pass its path:

    python 01_build_harmonized_secondary.py <path to Carp_aquaculture_systems_characterisation_Bangladesh_Dataset.xlsx>

Output: ../data/secondary_carp_farms_harmonized.csv  (one row per farm, same variable names as the primary survey)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "secondary_carp_farms_harmonized.csv"

# Feed codes of question 8.1. Commercial = factory-made pellets; everything else is farm-made or a raw ingredient.
COMMERCIAL_FEED = {1, 2, 5, 6}        # sinking pellet, floating pellet, nursery/starter, shrimp pellet
MISSING_CODES = [888, 8888]          # the survey's "don't know / not applicable" code in the stocking questions
DECIMAL_PER = {1: 1.0, 2: 100.0, 3: 247.105}      # pond size unit -> decimals (1 decimal = 40.47 m2)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def cols(d, pattern):
    return d[[c for c in d.columns if re.fullmatch(pattern, c)]].apply(num)


def selected(series):
    """'2 9 11' -> [2, 9, 11]; slot j of the follow-up questions belongs to the j-th selected code."""
    return series.map(lambda x: [] if pd.isna(x) else [int(float(c)) for c in str(x).split()])


def build(raw_path):
    keep = lambda c: bool(re.match(r"(uid$|a1_(4|5|6)_|c(4|5|8|10|11|13)_)", str(c)))   # no names, phones or addresses
    d = pd.read_excel(raw_path, sheet_name=0, header=1, usecols=keep)
    f = pd.DataFrame({"Farm_ID": d["uid"], "Division": d["a1_4_Division"], "District": d["a1_5_District"], "Upazila": d["a1_6_Upazila"]})

    # --- ponds
    used = cols(d, r"c4_2_\d+_Pond_use_2020").values == 1          # a third of listed ponds were not farmed in 2020
    size = cols(d, r"c4_10_\d+_Pond_size")
    unit = cols(d, r"c4_11_\d+_Pond_size_unit").replace(DECIMAL_PER)
    rent = cols(d, r"c4_5_\d+_Annual_rent_pond")
    assert size.shape == unit.shape == used.shape == rent.shape
    f["Ponds"] = used.sum(axis=1)
    f["Pond_Area_decimal"] = np.nansum(np.where(used, size.values * unit.values, np.nan), axis=1)   # nansum: most farms have fewer ponds than columns
    rent = pd.Series(np.nansum(np.where(used, rent.values, np.nan), axis=1), index=d.index)

    # --- stocking and harvest: one column per (species, pond)
    part = lambda k, name: cols(d, rf"c5_{k}_\d+_\d+_{name}")
    known = lambda k, name: part(k, name).replace(MISSING_CODES, np.nan)
    stocked, w0, w1 = known(2, "Fingerlings_number"), known(3, "Stocking_weight"), known(10, "Final_size")
    months, surv = known(9, "Culture_period"), known(7, "Survival_rate_estimated")
    harvest, revenue = part(11, "Total_harvested_weight"), part(14, "All_sales_revenue")
    sold = part(12, "Sold_raw_weight").values + part(13, "Sold_processed_weight").fillna(0).values
    def wmean(x):                                   # mean over species, weighted by number stocked, skipping unknowns
        w = np.where(x.notna().values & stocked.notna().values, stocked.values, 0.0)
        return np.nansum(x.fillna(0).values * w, axis=1) / np.where(w.sum(axis=1) > 0, w.sum(axis=1), np.nan)

    f["Fish_Stocked"] = stocked.sum(axis=1, min_count=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["Initial_Weight_g"] = wmean(w0)          # weighted by number stocked
        f["Final_Weight_g"] = wmean(w1)
        f["Culture_Months"] = wmean(months)
        f["Survival_Rate"] = wmean(surv) / 100
    # columns are c5_<question>_<species>_<pond>_...; count the distinct species the farm harvested
    f["Species_Count"] = harvest.notna().T.groupby(lambda c: c.split("_")[2]).any().T.sum(axis=1)
    f["Production_kg"] = harvest.sum(axis=1)
    f["Sold_kg"] = np.nansum(sold, axis=1)
    f["Sales_Revenue"] = revenue.sum(axis=1)
    f["Price_per_kg"] = f["Sales_Revenue"] / f["Sold_kg"].replace(0, np.nan)
    # value of everything harvested at the farm's own price, to match the primary survey (sales = production x price)
    f["Sales"] = f["Production_kg"] * f["Price_per_kg"]

    # --- feed: slot j belongs to the j-th feed selected in 8.1
    codes = selected(d["c8_1_Feed_use"])
    kg = pd.DataFrame({j: num(d[f"c8_5_{j}_All_ponds_feed"]).where(num(d[f"c8_6_{j}_AP_Feed_unit"]) == 2) for j in range(1, 9)})  # unit 2 = kg
    cost = pd.DataFrame({j: num(d[f"c8_7_{j}_Total_feed_cost"]) for j in range(1, 9)})
    is_com = pd.DataFrame({j: codes.map(lambda x: len(x) >= j and x[j - 1] in COMMERCIAL_FEED) for j in range(1, 9)})
    f["Feed_Used_kg"] = kg.sum(axis=1)
    f["Feed_Cost"] = cost.sum(axis=1)
    f["Commercial_Feed_kg"] = kg.where(is_com).sum(axis=1)
    f["Commercial_Share"] = f["Commercial_Feed_kg"] / f["Feed_Used_kg"].replace(0, np.nan)
    f["Feed_Type"] = np.select([f["Feed_Used_kg"] <= 0, f["Commercial_Share"] >= 0.5], ["No feed", "Commercial"], "Local/Homemade")
    f["Feed_Group3"] = np.select([f["Feed_Used_kg"] <= 0, f["Commercial_Share"] >= 0.999, f["Commercial_Share"] <= 0.001],
                                 ["No feed", "Commercial only", "Local only"], "Mixed")

    # --- other costs
    f["Seed_Cost"] = known(5, "Seed_cost").sum(axis=1)
    # fertilizer, lime, chemicals, medicines, energy. Not split further: the dataset ships no codebook for the input codes.
    f["Input_Cost"] = sum(num(d[f"c10_4_{j}_Input_cost"]).fillna(0) for j in range(1, 11))

    labour = 0
    for days, hours, price, punit in [("5_{j}_Person_days_hired", "6_{j}_hired_daily_hours", "7_{j}_price_hired", "8_{j}_Price_unit"),
                                      ("10_{j}_Days_women_hired", "11_{j}_Hired_women_hours", "12_{j}_female_daily_price", "13_{j}_female_price_unit"),
                                      ("16_{j}_PT_men_days", "17_{j}_PT_men_hours", "18_{j}_PT_Male_price", "19_{j}_PTM_Price_unit"),
                                      ("21_{j}_PT_Women_days", "22_{j}_PT_Women_hours", "23_{j}_PT_Female_PPD", "24_{j}_")]:
        for j in range(1, 11):       # ten activity slots
            g = lambda t: num(d["c11_" + t.format(j=j)])
            u = g(punit)
            per_day = np.select([u == 2, u == 3], [g(price) * g(hours), g(price) / 26], g(price))   # 1 = per day, 2 = per hour, 3 = per month
            labour = labour + (g(days) * per_day).fillna(0)
    f["Labor_Cost"] = labour                      # hired labour only; family labour is unpaid in both surveys
    other = sum(num(d[f"c13_2_{j}_Total_cost"]).fillna(0) for j in (1, 2, 4, 5))   # 3 = equipment purchase, a capital cost, left out
    f["Other_Cost"] = f["Seed_Cost"] + f["Input_Cost"] + other + rent     # includes medicines, which the primary survey lists separately

    f["Total_Cost"] = f[["Feed_Cost", "Labor_Cost", "Other_Cost"]].sum(axis=1)
    f["Net_Profit"] = f["Sales"] - f["Total_Cost"]
    f["BCR"] = f["Sales"] / f["Total_Cost"].replace(0, np.nan)
    f["Cost_per_kg"] = f["Total_Cost"] / f["Production_kg"].replace(0, np.nan)
    f["Profit_per_kg"] = f["Net_Profit"] / f["Production_kg"].replace(0, np.nan)
    f["Feed_Price_per_kg"] = f["Feed_Cost"] / f["Feed_Used_kg"].replace(0, np.nan)
    f["Gross_FCR"] = f["Feed_Used_kg"] / f["Production_kg"].replace(0, np.nan)
    f["Feed_Cost_Share"] = f["Feed_Cost"] / f["Total_Cost"].replace(0, np.nan)
    f["Weight_Gain_g"] = f["Final_Weight_g"] - f["Initial_Weight_g"]
    f["Gain_g_per_month"] = f["Weight_Gain_g"] / f["Culture_Months"].replace(0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan)


def self_check(f):
    assert f["Farm_ID"].is_unique and len(f) > 4000
    ok = f.dropna(subset=["BCR"])
    assert np.allclose(ok["Net_Profit"] + ok["Total_Cost"], ok["Sales"])
    assert f["Commercial_Share"].dropna().between(0, 1).all()
    assert (f["Pond_Area_decimal"] > 0).mean() > 0.9, "pond area missing for many farms"
    assert f["Survival_Rate"].dropna().le(1).all() and (f["Initial_Weight_g"] != 888).all(), "missing-value code 888 leaked into the data"
    # commercial pellets must cost more per kg than farm-made feed, otherwise the slot-to-code mapping is wrong
    price = f[f["Feed_Group3"].isin(["Commercial only", "Local only"])].groupby("Feed_Group3")["Feed_Price_per_kg"].median()
    assert price["Commercial only"] > price["Local only"], price


if __name__ == "__main__":
    farms = build(sys.argv[1])
    self_check(farms)
    OUT.parent.mkdir(exist_ok=True)
    farms.round(4).to_csv(OUT, index=False)
    print(f"{len(farms)} farms -> {OUT}")
    print(farms["Feed_Type"].value_counts().to_string())
    print(farms[["Production_kg", "Feed_Used_kg", "Total_Cost", "Sales", "BCR", "Gross_FCR", "Feed_Cost_Share", "Initial_Weight_g", "Final_Weight_g"]].describe().T.round(2).to_string())
