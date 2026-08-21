"""Visualise design rainfall events across future climate scenarios."""

import logging
import os
from datetime import timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


LOGGER = logging.getLogger(__name__)
WORKFLOW_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("HK_METRO_DATA_DIR", WORKFLOW_DIR / "data"))
SCENARIO_KEYS = (
    "nf_ssp126",
    "nf_ssp245",
    "nf_ssp585",
    "ff_ssp126",
    "ff_ssp245",
    "ff_ssp585",
)


def _parse_datetime(value):
    """Return a timestamp for a supported spreadsheet date value."""
    value = str(value).strip("'\" ")
    if not value or value.lower() in {"nan", "nat"}:
        return None

    for date_format in (None, "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M"):
        try:
            if date_format is None:
                return pd.to_datetime(value)
            return pd.to_datetime(value, format=date_format)
        except (TypeError, ValueError):
            continue
    return None


def _extract_scenario_data(dataframe):
    """Extract timestamp and rainfall series from the paired spreadsheet columns."""
    scenario_columns = [
        column
        for column in dataframe.columns
        if "rain_" in str(column).lower() and "unnamed" not in str(column).lower()
    ]
    scenario_mapping = {
        key: [column for column in scenario_columns if key in str(column).lower()]
        for key in SCENARIO_KEYS
    }
    scenario_data = {key: {"dates": [], "rainfall": []} for key in SCENARIO_KEYS}

    for scenario_key, columns in scenario_mapping.items():
        if not columns:
            LOGGER.warning("No spreadsheet column found for %s", scenario_key)
            continue

        scenario_column = columns[0]
        rainfall_column_index = dataframe.columns.get_loc(scenario_column) + 1
        if rainfall_column_index >= len(dataframe.columns):
            LOGGER.warning("No rainfall column paired with %s", scenario_column)
            continue
        rainfall_column = dataframe.columns[rainfall_column_index]

        for row_index in range(1, len(dataframe)):
            timestamp = _parse_datetime(dataframe.iloc[row_index][scenario_column])
            if timestamp is None:
                continue

            rainfall = pd.to_numeric(
                dataframe.iloc[row_index][rainfall_column], errors="coerce"
            )
            if pd.notna(rainfall) and rainfall > 0:
                scenario_data[scenario_key]["dates"].append(timestamp)
                scenario_data[scenario_key]["rainfall"].append(float(rainfall))

    return scenario_data


def plot_rainfall_scenarios():
    """Create the six-panel rainfall-scenario comparison figure."""
    input_file = Path(
        os.environ.get(
            "HK_METRO_RAINFALL_SCENARIOS_FILE",
            DATA_DIR / "hydro_scenarios.xlsx",
        )
    )
    sheet_name = os.environ.get("HK_METRO_RAINFALL_SHEET", "rain input")
    output_dir = WORKFLOW_DIR / "outputs" / "rainfall_scenarios"
    output_file = output_dir / "rainfall_scenarios_comparison.png"
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Reading rainfall scenarios from %s", input_file)
    dataframe = pd.read_excel(input_file, sheet_name=sheet_name)
    scenario_data = _extract_scenario_data(dataframe)

    max_rainfall = max(
        (
            max(data["rainfall"])
            for data in scenario_data.values()
            if data["rainfall"]
        ),
        default=1.0,
    )

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 15,
            "axes.titlesize": 15,
            "axes.labelsize": 16,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": True,
            "grid.linestyle": "-",
            "grid.alpha": 0.3,
        }
    )

    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    figure.suptitle(
        "Rainfall Events Comparison Across Climate Scenarios", fontsize=16, y=0.92
    )
    scenario_grid = (
        ("nf_ssp126", "nf_ssp245", "nf_ssp585"),
        ("ff_ssp126", "ff_ssp245", "ff_ssp585"),
    )

    for row_index, scenario_row in enumerate(scenario_grid):
        for column_index, scenario_key in enumerate(scenario_row):
            axis = axes[row_index, column_index]
            data = scenario_data[scenario_key]

            if data["dates"] and data["rainfall"]:
                first_date = data["dates"][0]
                axis.bar(
                    data["dates"],
                    data["rainfall"],
                    width=0.04,
                    color="LightSteelBlue",
                    edgecolor=None,
                    alpha=0.9,
                )
                axis.set_xlim(
                    min(data["dates"]) - timedelta(hours=6),
                    max(data["dates"]) + timedelta(hours=6),
                )
                axis.text(
                    0.95,
                    0.95,
                    str(first_date.year),
                    transform=axis.transAxes,
                    ha="right",
                    va="top",
                    fontsize=16,
                )
                axis.text(
                    0.95,
                    0.87,
                    first_date.strftime("%b %d").replace(" 0", " "),
                    transform=axis.transAxes,
                    ha="right",
                    va="top",
                    fontsize=16,
                )

            axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            axis.xaxis.set_major_locator(mdates.HourLocator(interval=4))
            axis.set_ylim(0, max_rainfall * 1.1)
            axis.grid(True, linestyle="-", alpha=0.3)
            axis.set_title("")

            if column_index == 0:
                axis.set_ylabel("Rainfall (mm/hr)", fontsize=16, fontweight="bold")
            if row_index == 1:
                axis.set_xlabel("Hour", fontsize=16, fontweight="bold")

    row_labels = ("Near Future (2021-2050)", "Far Future (2071-2100)")
    column_labels = ("SSP126", "SSP245", "SSP585")
    for row_index, label in enumerate(row_labels):
        figure.text(
            0.03,
            0.69 - row_index * 0.42,
            label,
            va="center",
            ha="left",
            rotation=90,
            fontsize=17,
            fontweight="bold",
        )
    for column_index, label in enumerate(column_labels):
        figure.text(
            0.21 + column_index * 0.3,
            0.87,
            label,
            va="top",
            ha="center",
            fontsize=17,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0.04, 0.03, 0.97, 0.90])
    figure.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(figure)
    LOGGER.info("Saved rainfall comparison to %s", output_file)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    plot_rainfall_scenarios()
