from pathlib import Path
import pandas as pd
import numpy as np
import textwrap
import matplotlib.pyplot as plt
import seaborn as sns

bench_file = Path(
    r"C:\Users\PC\OneDrive\Desktop\FYDP_Final_Report\3_Analysis_Code\T9_bcr_benchmarks.csv"
)

if bench_file.exists():

    b = pd.read_csv(bench_file)

    b = b[
        b["metric"].astype(str).str.upper().str.contains("BCR")
    ].copy()

    b = b[b["id"] != "L23"]

    b["BCR"] = pd.to_numeric(b["value"], errors="coerce")
    b = b.dropna(subset=["BCR"])

    b["Source"] = (
        b["id"].astype(str) + " " +
        b["species_or_system"].astype(str).map(
            lambda v: textwrap.shorten(v, 30, placeholder="...")
        ) + ": " +
        b["feed_type_or_system"].astype(str).map(
            lambda v: textwrap.shorten(v, 30, placeholder="...")
        )
    )

    same = (
        b["bcr_definition"].astype(str).str.contains(
            "total cost|gross cost|cost of production",
            case=False
        )
        &
        ~b["bcr_definition"].astype(str).str.contains(
            "variable|other", case=False
        )
    )

    b["Kind"] = np.where(
        same,
        "Published, return ÷ total cost",
        "Published, other or unstated definition"
    )

    b = b.rename(columns={"country": "Country"})

    allb = b[["Source", "Country", "BCR", "Kind"]].copy()

    fig, ax = plt.subplots(
        figsize=(6.3, min(8.6, max(4, 0.19 * len(allb))))
    )

    sns.scatterplot(
        data=allb,
        x="BCR",
        y="Source",
        hue="Country",
        style="Kind",
        s=40,
        ax=ax
    )

    ax.axvline(1, color="black", lw=0.8, ls="--")
    ax.set(
        ylabel="",
        xlabel="BCR (1 = break-even)",
        xlim=(0.9, allb["BCR"].max() + 0.15)
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.075),
        ncol=2,
        fontsize=7
    )

    fig.tight_layout()

    fig.savefig(
        FIG / "F5_published_benchmarks.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    output_file = TAB / "T9_bcr_benchmarks_comparison.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    allb.to_csv(output_file, index=False)

    print("Benchmark comparison completed successfully!")
    print(f"Output saved: {output_file}")

    display(
        b.groupby(["Country", "Kind"])["BCR"]
        .agg(["count", "min", "median", "max"])
        .round(2)
    )

else:
    print(f"Benchmark file not found: {bench_file}")