"""Build one table, one row per sampled pond, from the aquaculture value chain survey (south and southwest Bangladesh,
last complete production cycle before the Dec 2020 - Jan 2021 interviews).

Source: Ali, Belton, Murshed-e-Jahan, Hernandez & Haque (2022), "Aquaculture value chain performance", Harvard Dataverse,
https://doi.org/10.7910/DVN/XHMZYU (CC BY 4.0). The raw workbook is in ../data/raw_valuechain/. This script changes
the data: it sums species, feeds, inputs and labour to pond level, treats 9997/9998 (and 97/98 in prices) as missing,
and derives costs and ratios. "Sales" is the value of ALL fish harvested (sold, eaten at home or given away) at the price
received; "Sales_Cash" is the value of the fish actually sold. Each farm reported on ONE randomly sampled pond or gher, so every figure is for that unit, not the whole farm.

    python 01b_build_harmonized_valuechain.py ../data/raw_valuechain/Final_Farm_Household_dataset_ANO.xlsx

Output: ../data/secondary_valuechain_ponds_harmonized.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "secondary_valuechain_ponds_harmonized.csv"

DONT_KNOW = [9997, 9998]                  # "don't know" / "not applicable"
COMMERCIAL_FEED = {1, 2, 3, 4}            # sinking pellet, floating pellet, nursery/starter, shrimp pellet
SHELLFISH = {24, 25, 26, 27, 28}          # bagda, golda, chaka and harina shrimp, mud crab
KG_PER_PRICE_UNIT = {1: 1, 2: 1000, 3: 20, 4: 25, 5: 40, 6: 50}    # feed price quoted per kg, ton or bag
RENT_PER_YEAR = {1: 12, 2: 1, 3: 1, 4: 1 / 3, 5: 0.2}              # rent quoted per month, season, year, 3 years, 5 years
RENT_OTHER = {"For 7 years": 1 / 7}                                # the one written-out rent period in the file


def num(s):
    return pd.to_numeric(s, errors="coerce").replace(DONT_KNOW, np.nan)


def build(raw_path):
    sheets = pd.read_excel(raw_path, sheet_name=[0, "repeatfishgroup", "repeatfeedgroup", "repeatnonfeedgroup", "repeatfishlabor", "NamePlot"])
    main, fish, feed, nonfeed, labour, plot = sheets.values()
    key = "_parent_index"

    f = pd.DataFrame(index=main["_index"])
    f["Farm_ID"] = ["VC%04d" % i for i in f.index]            # the survey's own row number; submission ids are not kept
    pond = main.set_index("_index")["sampled_pond"].astype(str).str.extract(r"^\d+-(?P<Unit_Type>.+)-(?P<area>[\d.]+) (?P<unit>\w+)$")
    assert (pond["unit"] == "Decimal").all()
    f["Unit_Type"] = pond["Unit_Type"]
    f["Pond_Area_decimal"] = pond["area"].astype(float)
    # the published file has no usable location (coordinates are masked), so standard errors cannot be clustered

    # --- stocking and harvest, one row per species in the pond
    s = fish.assign(qty=num(fish["c306"]), per_kg=num(fish["c307"]), harvest=num(fish["c317"]), sold=num(fish["c318"]),
                    price=num(fish["c321"]).replace([97, 98], np.nan), seed=num(fish["c308"]))
    finfish = ~fish["FishType"].isin(SHELLFISH)                                            # shrimp post-larvae are not counted as fish
    s["number"] = np.where(fish["c306_u"] == 1, s["qty"], s["qty"] * s["per_kg"])          # unit 1 = pieces, 2 = kg (needs pieces per kg)
    s["number"] = s["number"].where(finfish)
    s["unknown"] = finfish & s["qty"].notna() & s["number"].isna()                         # stocked by weight, size not remembered
    s["w0"] = (1000 / s["per_kg"]).where(finfish)                                          # grams per fish at stocking
    s["value"] = s["harvest"] * s["price"]
    s["cash"] = s["sold"] * s["price"]
    s["shell_kg"] = s["harvest"].where(~finfish)
    s["nw"] = s["number"].where(s["w0"].notna())
    g = s.groupby(key)
    f["Fish_Stocked"] = g["number"].sum(min_count=1)                                       # finfish only
    f["Stocking_Complete"] = ~g["unknown"].any()                                           # False: at least one species has no count
    f["Initial_Weight_g"] = g.apply(lambda t: (t["w0"] * t["nw"]).sum() / t["nw"].sum() if t["nw"].sum() > 0 else np.nan)
    f["Species_Count"] = g["harvest"].apply(lambda v: (v > 0).sum())
    f["Production_kg"] = g["harvest"].sum()
    f["Shellfish_Share"] = g["shell_kg"].sum() / f["Production_kg"].replace(0, np.nan)
    f["Sold_kg"] = g["sold"].sum()
    f["Sales"] = g["value"].sum()                    # value of all fish harvested
    f["Sales_Cash"] = g["cash"].sum()                # value of fish sold
    f["Price_per_kg"] = f["Sales"] / g.apply(lambda t: t.loc[t["price"].notna(), "harvest"].sum()).replace(0, np.nan)
    f["Seed_Cost"] = g["seed"].sum()

    # --- feed, one row per feed type
    assert (feed["c404_u"] == 1).all()                                                     # all quantities are in kg
    d = feed.assign(kg=num(feed["c404"]), price=num(feed["c405"]), transport=num(feed["c412"]).fillna(0))
    d["cost"] = np.where(feed["c405_u"] == 7, d["price"], d["kg"] * d["price"] / feed["c405_u"].map(KG_PER_PRICE_UNIT)) + d["transport"]   # 7 = total value
    d["com_kg"] = d["kg"].where(feed["FeedType"].isin(COMMERCIAL_FEED))
    g = d.groupby(key)
    f["Feed_Used_kg"] = g["kg"].sum().reindex(f.index).fillna(0)
    f["Feed_Cost"] = g["cost"].sum().reindex(f.index).fillna(0)
    f["Commercial_Feed_kg"] = g["com_kg"].sum().reindex(f.index).fillna(0)
    f["Commercial_Share"] = f["Commercial_Feed_kg"] / f["Feed_Used_kg"].replace(0, np.nan)
    f["Feed_Type"] = np.select([f["Feed_Used_kg"] <= 0, f["Commercial_Share"] >= 0.5], ["No feed", "Commercial"], "Local/Homemade")

    # --- non-feed inputs: value is per unit (same unit as the quantity, or kg/litre for fuel) or a total (unit 6)
    n = nonfeed.assign(q=num(nonfeed["c503"]), v=num(nonfeed["c504"]))
    per_unit = (nonfeed["c503_u"] == nonfeed["c504_u"]) | (nonfeed["c503_u"].isin([1, 2]) & nonfeed["c504_u"].isin([1, 2]))
    n["cost"] = np.select([nonfeed["c504_u"] == 6, per_unit], [n["v"], n["q"] * n["v"]], np.nan)
    f["Input_Cost"] = n.groupby(key)["cost"].sum().reindex(f.index).fillna(0)

    # --- casual hired labour in aquaculture activities (1-10). Long-term wages are not in the published file.
    lab = labour[labour["ActivityType"].between(1, 10)]
    cost = (num(lab["c810"]) * num(lab["c811"]) * num(lab["c813"])).fillna(0) + (num(lab["c814"]) * num(lab["c815"]) * num(lab["c817"])).fillna(0) + num(lab["c819"]).fillna(0)
    f["Labor_Cost"] = cost.groupby(lab[key]).sum().reindex(f.index).fillna(0)

    # --- harvesting costs (nets, containers, ice, transport) and rent of the sampled pond
    m = main.set_index("_index")
    harvest_cost = sum(num(m[c]).fillna(0) for c in ["c601", "c603", "c605", "c608"])
    p = plot.merge(main[["_index", "sampled_pond"]].rename(columns={"_index": "farm"}), left_on=[key, "unique_id"], right_on=["farm", "sampled_pond"])
    assert p["farm"].is_unique                                   # exactly one plot row per sampled pond
    per_year = p["b107_u"].map(RENT_PER_YEAR).fillna(p["b107_a"].map(RENT_OTHER))          # unit 99 = other, period written out
    rent = (num(p["b107"]) * per_year).groupby(p["farm"]).sum().reindex(f.index).fillna(0)
    f["Other_Cost"] = f["Seed_Cost"] + f["Input_Cost"] + harvest_cost + rent

    f["Total_Cost"] = f[["Feed_Cost", "Labor_Cost", "Other_Cost"]].sum(axis=1)
    f["Net_Profit"] = f["Sales"] - f["Total_Cost"]
    f["BCR"] = f["Sales"] / f["Total_Cost"].replace(0, np.nan)
    f["Cost_per_kg"] = f["Total_Cost"] / f["Production_kg"].replace(0, np.nan)
    f["Profit_per_kg"] = f["Net_Profit"] / f["Production_kg"].replace(0, np.nan)
    f["Feed_Price_per_kg"] = f["Feed_Cost"] / f["Feed_Used_kg"].replace(0, np.nan)
    f["Gross_FCR"] = f["Feed_Used_kg"] / f["Production_kg"].replace(0, np.nan)
    f["Feed_Cost_Share"] = f["Feed_Cost"] / f["Total_Cost"].replace(0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def self_check(f):
    assert f["Farm_ID"].is_unique and len(f) == 721
    ok = f.dropna(subset=["BCR"])
    assert np.allclose(ok["Net_Profit"] + ok["Total_Cost"], ok["Sales"])
    assert f["Commercial_Share"].dropna().between(0, 1).all() and f["Shellfish_Share"].dropna().between(0, 1).all()
    assert not f.select_dtypes("number").isin(DONT_KNOW).any().any(), "a missing-value code leaked into the data"
    price = f[f["Commercial_Share"].isin([0, 1])].groupby("Commercial_Share")["Feed_Price_per_kg"].median()
    assert price[1.0] > price[0.0], price      # pellets must cost more per kg than farm-made feed


if __name__ == "__main__":
    ponds = build(sys.argv[1])
    self_check(ponds)
    OUT.parent.mkdir(exist_ok=True)
    ponds.round(4).to_csv(OUT, index=False)
    print(f"{len(ponds)} sampled ponds -> {OUT}")
    print(pd.crosstab(ponds["Unit_Type"], ponds["Feed_Type"]).to_string())
    print(ponds[["Pond_Area_decimal", "Production_kg", "Shellfish_Share", "Fish_Stocked", "Initial_Weight_g", "Feed_Used_kg", "Total_Cost", "Sales", "BCR", "Gross_FCR", "Feed_Cost_Share"]].describe().T.round(2).to_string())
