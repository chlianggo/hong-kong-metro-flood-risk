import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import os
import matplotlib as mpl
from pathlib import Path

def plot_rainfall_scenarios():
    # Set file path
    workflow_dir = Path(__file__).resolve().parent
    data_dir = Path(os.environ.get('HK_METRO_DATA_DIR', workflow_dir / 'data'))
    excel_file = data_dir / 'hydro_scenarios.xlsx'
    sheet_name = "rain input"
    output_dir = workflow_dir / 'outputs' / 'rainfall_scenarios'
    output_path = os.path.join(output_dir, "rainfall_scenarios_comparison.png")

    print("Starting to plot rainfall scenarios...")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Read the Excel file
    print(f"Reading Excel file: {excel_file}")
    try:
        df = pd.read_excel(excel_file, sheet_name=sheet_name)
        print(f"Successfully read Excel file. Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")

        # Print first few rows to debug
        print("First 5 rows of data:")
        print(df.head())
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return

    # Based on the structure, identify scenario columns
    scenario_columns = []
    for col in df.columns:
        if 'rain_' in str(col).lower() and 'unnamed' not in str(col).lower():
            scenario_columns.append(col)

    print(f"Found scenario columns: {scenario_columns}")

    # Process data for each scenario
    scenario_data = {}

    # Map scenario columns to our expected scenario keys
    scenario_mapping = {
        'nf_ssp126': [],
        'nf_ssp245': [],
        'nf_ssp585': [],
        'ff_ssp126': [],
        'ff_ssp245': [],
        'ff_ssp585': []
    }

    # Map each column to the appropriate scenario
    for col in scenario_columns:
        col_lower = str(col).lower()
        if 'nf_ssp126' in col_lower:
            scenario_mapping['nf_ssp126'].append(col)
        elif 'nf_ssp245' in col_lower:
            scenario_mapping['nf_ssp245'].append(col)
        elif 'nf_ssp585' in col_lower:
            scenario_mapping['nf_ssp585'].append(col)
        elif 'ff_ssp126' in col_lower:
            scenario_mapping['ff_ssp126'].append(col)
        elif 'ff_ssp245' in col_lower:
            scenario_mapping['ff_ssp245'].append(col)
        elif 'ff_ssp585' in col_lower:
            scenario_mapping['ff_ssp585'].append(col)

    print("Scenario mapping:")
    for key, cols in scenario_mapping.items():
        print(f"  {key}: {cols}")

    # Initialize scenario data
    for scenario_key in scenario_mapping.keys():
        scenario_data[scenario_key] = {
            'dates': [],
            'rainfall': []
        }

    # Process each scenario
    for scenario_key, columns in scenario_mapping.items():
        if not columns:
            print(f"No columns found for scenario {scenario_key}")
            continue

        # Use the first column found for this scenario
        scenario_col = columns[0]
        print(f"Processing scenario {scenario_key} using column {scenario_col}")

        # Find the corresponding rainfall column (next column)
        rainfall_col_idx = df.columns.get_loc(scenario_col) + 1
        if rainfall_col_idx >= len(df.columns):
            print(f"Error: No rainfall column found for {scenario_col}")
            continue

        rainfall_col = df.columns[rainfall_col_idx]
        print(f"  Using rainfall column: {rainfall_col}")

        # Skip the header row (row 0 contains headers)
        for i in range(1, len(df)):
            try:
                # Get date string and clean it
                date_str = str(df.iloc[i][scenario_col]).strip("'\" ")

                # Skip empty rows
                if not date_str or date_str.lower() == 'nan' or date_str.lower() == 'nat':
                    continue

                # Try to parse the date
                try:
                    # First try direct conversion
                    date = pd.to_datetime(date_str)
                except:
                    # If that fails, try different formats
                    try:
                        date = pd.to_datetime(date_str, format='%Y-%m-%d %H:%M:%S')
                    except:
                        try:
                            date = pd.to_datetime(date_str, format='%m/%d/%Y %H:%M')
                        except Exception as e:
                            print(f"Could not parse date '{date_str}' for {scenario_key}: {e}")
                            continue

                # Get rainfall value
                rainfall_val = df.iloc[i][rainfall_col]

                # Convert to numeric and check if valid
                try:
                    rainfall_val = pd.to_numeric(rainfall_val)
                    if not pd.isna(rainfall_val) and rainfall_val > 0:
                        scenario_data[scenario_key]['dates'].append(date)
                        scenario_data[scenario_key]['rainfall'].append(rainfall_val)
                except Exception as e:
                    print(f"Error converting rainfall value '{rainfall_val}' for {scenario_key}: {e}")
            except Exception as e:
                print(f"Error processing row {i} for {scenario_key}: {e}")

    # Print summary of data for each scenario
    for scenario, data in scenario_data.items():
        print(f"Scenario {scenario}: {len(data['dates'])} data points")
        if len(data['dates']) > 0:
            print(f"  Date range: {min(data['dates'])} to {max(data['dates'])}")
            print(f"  Rainfall range: {min(data['rainfall'])} to {max(data['rainfall'])}")

    # Find maximum rainfall value across all scenarios for consistent y-axis
    max_rainfall = 0
    for scenario, data in scenario_data.items():
        if len(data['rainfall']) > 0:
            max_rainfall = max(max_rainfall, max(data['rainfall']))

    print(f"Maximum rainfall across all scenarios: {max_rainfall}")

    # Set up the figure with custom style similar to the example
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 15,
        'axes.titlesize': 15,
        'axes.labelsize': 16,
        'xtick.labelsize': 15,
        'ytick.labelsize': 15,
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.grid': True,
        'grid.linestyle': '-',
        'grid.alpha': 0.3,
    })

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Rainfall Events Comparison Across Climate Scenarios', fontsize=16, y=0.92)

    # Define blue color similar to example
    bar_color = 'LightSteelBlue'  # Changed to MediumPurple as requested

    # Define scenario order and labels
    row_labels = ['Near Future (2021-2050)', 'Far Future (2071-2100)']
    col_labels = ['SSP126', 'SSP245', 'SSP585']

    # Organize scenarios by row and column
    scenario_grid = [
        ['nf_ssp126', 'nf_ssp245', 'nf_ssp585'],
        ['ff_ssp126', 'ff_ssp245', 'ff_ssp585']
    ]

    # Plot each scenario in its proper position
    for row in range(2):
        for col in range(3):
            ax = axes[row, col]

            # Find the corresponding scenario
            scenario_key = scenario_grid[row][col]

            print(f"Plotting {scenario_key} at position [{row},{col}]")

            if scenario_key in scenario_data:
                data = scenario_data[scenario_key]

                if len(data['dates']) > 0 and len(data['rainfall']) > 0:
                    print(f"  Found {len(data['dates'])} data points to plot")

                    # Get the first date to extract year and date information
                    first_date = data['dates'][0]
                    year = first_date.year
                    month = first_date.month
                    day = first_date.day

                    # Format month name
                    month_name = first_date.strftime('%b')

                    # Calculate x-axis limits (extend by 6 hours on each side)
                    min_date = min(data['dates']) - timedelta(hours=6)
                    max_date = max(data['dates']) + timedelta(hours=6)

                    # Plot the rainfall data
                    ax.bar(data['dates'], data['rainfall'], width=0.04, color=bar_color, edgecolor=None, alpha=0.9)

                    # Set x-axis limits and format
                    ax.set_xlim(min_date, max_date)
                    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))


                    ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))

                    # Set y-axis limit
                    ax.set_ylim(0, max_rainfall * 1.1)

                    # Add year and date in the upper right corner with larger font size
                    ax.text(0.95, 0.95, f"{year}", transform=ax.transAxes,
                           ha='right', va='top', fontsize=16)  # Increased font size
                    ax.text(0.95, 0.87, f"{month_name} {day}", transform=ax.transAxes,
                           ha='right', va='top', fontsize=16)  # Increased font size

                    # Removed scenario number completely as requested

                    # Add grid
                    ax.grid(True, linestyle='-', alpha=0.3)

                    # Show all spines
                    for spine in ax.spines.values():
                        spine.set_visible(True)

                    # Only add y-label for the leftmost plots
                    if col == 0:
                        ax.set_ylabel('Rainfall (mm/hr)', fontsize=16, fontweight='bold')

                    # Add "Hour" label at the bottom
                    if row == 1:
                        ax.set_xlabel('Hour', fontsize=16, fontweight='bold')
                else:
                    print(f"  No data to plot for {scenario_key}")
            else:
                print(f"  Scenario {scenario_key} not found in data")

            # Remove the title
            ax.set_title('')

    # Add row labels on the left side
    for row, label in enumerate(row_labels):
        # Move row labels further down (adjusted vertical position)
        fig.text(0.03, 0.69 - row * 0.42, label, va='center', ha='left', rotation=90, fontsize=17, fontweight='bold')

    # Add column labels at the top
    for col, label in enumerate(col_labels):
        fig.text(0.21 + col * 0.3, 0.87, label, va='top', ha='center', fontsize=17, fontweight='bold')

    # Adjust layout
    plt.tight_layout(rect=[0.04, 0.03, 0.97, 0.90])  # Adjusted to leave more space for labels

    # Save the figure
    print(f"Saving figure to {output_path}")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print("Plotting completed!")

if __name__ == '__main__':
    print("Starting to plot rainfall scenarios...")
    plot_rainfall_scenarios()
    print("Plotting completed!")
