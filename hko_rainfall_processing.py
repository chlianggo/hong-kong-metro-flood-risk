import os
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.io import savemat

# Configuration
WORKFLOW_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get('HK_METRO_DATA_DIR', WORKFLOW_DIR / 'data'))
FOLDER_PATH = DATA_DIR / 'hko_hourly' / 'stations'
OUTPUT_DIR = DATA_DIR / 'hko_hourly' / 'processed'
TIME_RANGE = pd.date_range(start='1985-01-01 01:00',
                          end='2014-12-31 23:00',
                          freq='H').strftime('%Y%m%d%H')

def process_file(file_path):
    """Process a single rainfall data file

    Args:
        file_path: Path to the rainfall data file

    Returns:
        DataFrame with processed rainfall data
    """
    file_name = os.path.basename(file_path)

    # Determine file type and set parameters
    if file_name.startswith('rfhourly'):
        station_id = file_name[8:-4]  # Remove 'rfhourly' and '.txt'
        names = ['Date', 'Hour', 'Rainfall']
    else:
        station_id = file_name[2:-4]  # Remove 'rf' and '.txt'
        names = ['StationID', 'Date', 'Hour', 'Rainfall']

    # Read and process data
    df = pd.read_csv(file_path,
                    skiprows=3,
                    delim_whitespace=True,
                    header=None,
                    names=names,
                    na_values=['n/a', ' ', ''],
                    keep_default_na=False,
                    engine='python')

    # Process rainfall values
    df['Rainfall'] = df['Rainfall'].replace(['Trace', 'trace'], 0.05)
    df['Rainfall'] = pd.to_numeric(df['Rainfall'], errors='coerce')

    # Handle hour=24 cases
    df.loc[df['Hour'] == 24, 'Hour'] = 0
    df.loc[df['Hour'] == 0, 'Date'] = (pd.to_datetime(df['Date'], format='%Y%m%d') +
                                      pd.Timedelta(days=1)).dt.strftime('%Y%m%d')

    # Create datetime and format output
    df['DateTime'] = df['Date'].astype(str) + df['Hour'].astype(str).str.zfill(2)
    df = df[['DateTime', 'Rainfall']].rename(columns={'Rainfall': station_id})
    df.set_index('DateTime', inplace=True)

    return df

def process_all_stations():
    """Process all station data files and combine them"""
    # Process all files
    data_frames = []
    for file in os.listdir(FOLDER_PATH):
        if file.endswith('.txt'):
            file_path = os.path.join(FOLDER_PATH, file)
            df = process_file(file_path)
            data_frames.append(df)

    # Combine all data
    all_data = pd.concat(data_frames, axis=1)
    all_data.reset_index(inplace=True)

    # Merge with complete time range
    all_time = pd.DataFrame({'DateTime': TIME_RANGE})
    all_data = all_time.merge(all_data, on='DateTime', how='left').fillna(np.nan)

    return all_data

def save_outputs(all_data):
    """Save processed data to Excel and MAT formats"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Save to Excel
    excel_path = os.path.join(OUTPUT_DIR, 'HKO_hourlyrf.xlsx')
    all_data.to_excel(excel_path, index=False)
    print(f"Excel file saved: {excel_path}")

    # Save to MAT format
    mat_data = {'Pr': all_data['HKO'].values.reshape(-1, 1)}
    mat_path = os.path.join(OUTPUT_DIR, 'pr_HKO.mat')
    savemat(mat_path, mat_data)
    print(f"MAT file saved: {mat_path}")

def main():
    """Main function to process HKO rainfall data"""
    print("Processing HKO rainfall data...")

    # Process all station data
    all_data = process_all_stations()

    # Save results
    save_outputs(all_data)

    print("Processing completed successfully!")

if __name__ == "__main__":
    main()
