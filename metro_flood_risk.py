"""Calculate station-level flood hazard and risk for Hong Kong metro scenarios."""

import math
import os
import pickle
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKFLOW_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get('HK_METRO_DATA_DIR', WORKFLOW_DIR / 'data')).expanduser()
MODEL_OUTPUT_DIR = Path(
    os.environ.get('HK_METRO_MODEL_OUTPUT_DIR', DATA_DIR / 'model_outputs')
).expanduser()

class MetroFloodRisk:
    def __init__(self, scenario=None):
        # Scenario configurations
        self.SCENARIOS = {
            'nf_ssp126_upper21': {'timerange': range(1, 480)},
            'nf_ssp245_upper39': {'timerange': range(1, 480)},
            'nf_ssp585_upper06': {'timerange': range(1, 480)},
            'ff_ssp126_upper31': {'timerange': range(1, 480)},
            'ff_ssp245_upper11': {'timerange': range(1, 480)},
            'ff_ssp585_upper25': {'timerange': range(1, 480)}
        }

        # Data paths configuration
        self.DATA_PATHS = {
            name: MODEL_OUTPUT_DIR / f'op{name}' for name in self.SCENARIOS
        }

        self.scenario = scenario
        if scenario and scenario not in self.SCENARIOS:
            raise ValueError(f"Invalid scenario: {scenario}")

        # Set timerange based on scenario
        self.timerange = self.SCENARIOS[scenario]['timerange'] if scenario else range(1, 480)

        # Set up output directories
        self.output_dir = WORKFLOW_DIR / 'outputs' / 'flood_risk'
        if scenario:
            self.output_dir = self.output_dir / f'rst_{scenario}'
        os.makedirs(self.output_dir, exist_ok=True)

        self.checkpoint_dir = os.path.join(self.output_dir, 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Runtime state populated by the data-loading methods.
        self.station_positions = []
        self.station_nolist = []

        # Define thresholds for different station types
        self.thresholds = {
            'threshold1': [25, 40, 55, 85, 115],    # Underground stations
            'threshold3': [5, 15, 30, 50, 70],      # Above-ground stations
            'threshold5': [500, 700, 900, 1000, 1300]  # Elevated stations
        }

    def load_station_data(self):
        """Load station number data"""
        stationno_path = DATA_DIR / 'metro' / 'station_30m_utm.asc'
        self.stationno_data = []
        with open(stationno_path, 'r') as file:
            for _ in range(6):
                next(file)
            for line in file:
                values = line.strip().split()
                self.stationno_data.append(values)

        # Process station numbers
        station_no = set()
        for row in self.stationno_data:
            station_no.update(row)
        self.station_nolist = sorted([x for x in station_no if x != '-9999'])

        # Get station positions
        self.station_positions = []
        for No in self.station_nolist:
            for i, row in enumerate(self.stationno_data):
                for j, elem in enumerate(row):
                    if elem == No:
                        self.station_positions.append((No, i, j))

        return self.stationno_data

    def load_station_attributes(self):
        # Load station attributes from Excel
        stationxls_path = DATA_DIR / 'metro' / 'station_attributes.xlsx'
        sheet_name = 'stationprojecthk (2)'

        df = pd.read_excel(stationxls_path, sheet_name=sheet_name)
        df1 = df.set_index('FID')
        df2 = df.set_index('Station No')

        # Extract and process various attributes
        StationNo_data = df1['Station No'].drop_duplicates()
        Area_data = df2['Floor Area (m²)'].drop_duplicates()
        Exitnum_data = df2['Exit count']
        Internum_data = df2['Interchange']
        Linelen_data = df2['Line length(km)']
        Affstation_data = df2['Station number']
        Form_data = df2['Form']
        Rider_data = df2['Ridership']

        # Sort data
        Station_sorted = sorted(StationNo_data)
        Area_sorted = Area_data.sort_index()
        Exitnum_sorted = Exitnum_data[~Exitnum_data.index.duplicated(keep='first')].sort_index()
        Internum_sorted = Internum_data[~Internum_data.index.duplicated(keep='first')].sort_index()
        Linelen_sorted = Linelen_data[~Linelen_data.index.duplicated(keep='first')].sort_index()
        Affstation_sorted = Affstation_data[~Affstation_data.index.duplicated(keep='first')].sort_index()
        Form_sorted = Form_data[~Form_data.index.duplicated(keep='first')].sort_index()
        Rider_sorted = Rider_data[~Rider_data.index.duplicated(keep='last')].sort_index()

        return (Station_sorted, Area_sorted, Exitnum_sorted, Internum_sorted,
                Linelen_sorted, Affstation_sorted, Form_sorted, Rider_sorted)

    def calculate_exposure_vulnerability(self, Area_sorted, Exitnum_sorted, Internum_sorted,
                                      Linelen_sorted, Affstation_sorted, Rider_sorted):
        """Calculate exposure and vulnerability indices"""
        # Calculate Exposure indices
        Area_value = [float(str(x).replace('\xa0', '')) for x in Area_sorted.dropna().tolist()]
        Exitnum_value = Exitnum_sorted.dropna().tolist()

        self.E1 = np.array([(x-min(Area_value)) / (max(Area_value) - min(Area_value)) for x in Area_value])
        self.E2 = np.array([(x-min(Exitnum_value)) / (max(Exitnum_value) - min(Exitnum_value)) for x in Exitnum_value])

        # Calculate Vulnerability indices
        Internum_value = Internum_sorted.dropna().tolist()
        Linelen_value = Linelen_sorted.dropna().tolist()
        Affstation_value = Affstation_sorted.dropna().tolist()
        Rider_value = Rider_sorted.dropna().tolist()

        self.V1 = np.array([(x-min(Internum_value)) / (max(Internum_value) - min(Internum_value)) for x in Internum_value])
        self.V2 = np.array([(x-min(Linelen_value)) / (max(Linelen_value) - min(Linelen_value)) for x in Linelen_value])
        self.V3 = np.array([(x-min(Affstation_value)) / (max(Affstation_value) - min(Affstation_value)) for x in Affstation_value])
        self.V4 = np.array([(x-min(Rider_value)) / (max(Rider_value) - min(Rider_value)) for x in Rider_value])

        return self.E1, self.E2, self.V1, self.V2, self.V3, self.V4

    def plot_vulnerability_exposure_maps(self, E1, E2, V1, V2, V3, V4):
        # Load terrain and line data
        terrain_path = DATA_DIR / 'metro' / 'terrain_30m_utm.asc'
        line_path = DATA_DIR / 'metro' / 'lines_30m_utm.asc'

        terrain_data = np.flipud(np.loadtxt(terrain_path, skiprows=6))
        line_data = np.flipud(np.loadtxt(line_path, skiprows=6))

        # Extract coordinates
        rows = [1645 - pos[1] for pos in self.station_positions]
        cols = [pos[2] for pos in self.station_positions]

        # Plot vulnerability maps
        fig, axs = plt.subplots(2, 2, figsize=(12, 9))
        self._plot_scatter(fig, axs[0,0], V1, 'Reds', 'V1', terrain_data, line_data, rows, cols)
        self._plot_scatter(fig, axs[0,1], V2, 'Blues', 'V2', terrain_data, line_data, rows, cols)
        self._plot_scatter(fig, axs[1,0], V3, 'Greens', 'V3', terrain_data, line_data, rows, cols)
        self._plot_scatter(fig, axs[1,1], V4, 'Purples', 'V4', terrain_data, line_data, rows, cols)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/vulnerability_maps.png', dpi=300)
        plt.close()

        # Plot exposure maps
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        self._plot_scatter(fig, axs[0], E1, 'Reds', 'E1', terrain_data, line_data, rows, cols)
        self._plot_scatter(fig, axs[1], E2, 'Blues', 'E2', terrain_data, line_data, rows, cols)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/exposure_maps.png', dpi=300)
        plt.close()

    def _plot_scatter(self, fig, ax, data, cmap, label, terrain_data, line_data, rows, cols):
        sc_i = ax.scatter(cols, rows, c=data, cmap=cmap, edgecolor='black', linewidths=0.5, alpha=1, s=40, zorder=2)
        ax.imshow(terrain_data, cmap='gist_gray_r', origin='lower', alpha=0.2, zorder=1)
        ax.imshow(line_data, cmap='gist_yarg', origin='lower', alpha=1, zorder=0)

        # Set up colorbar and axes
        cbar = fig.colorbar(sc_i, ax=ax, shrink=0.4, pad=0.02)
        cbar.set_label(label, labelpad=8, fontsize=20, fontdict={'family': 'Arial'})
        cbar.mappable.set_clim(vmin=0, vmax=1.1)
        cbar.set_ticks(np.arange(0, 1.1, 0.2))

        # Configure axes
        ax.tick_params(axis='both', direction='in', top='on', bottom='on', left='on', right='on', length=1)
        ax.set_xlim(401, 1650)
        ax.set_ylim(401, 1570)

        # Set labels
        ticks_x = ax.get_xticks()
        ticks_y = ax.get_yticks()
        labels_x = ticks_x * 30/1000 - 12
        labels_y = ticks_y * 30/1000 - 12

        ax.set_xticklabels(labels_y, fontsize=12)
        ax.set_yticklabels(labels_y, fontsize=12)
        ax.set_xlabel('(km)', fontsize=12, labelpad=2)
        ax.set_ylabel('(km)', fontsize=12, labelpad=2)
        ax.grid(True)

    def save_checkpoint(self, data, checkpoint_name):
        """Save calculation results to checkpoint file"""
        checkpoint_path = os.path.join(self.checkpoint_dir, f'{checkpoint_name}.pkl')
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(data, f)

    def load_checkpoint(self, checkpoint_name):
        """Load calculation results from checkpoint file"""
        checkpoint_path = os.path.join(self.checkpoint_dir, f'{checkpoint_name}.pkl')
        if os.path.exists(checkpoint_path):
            with open(checkpoint_path, 'rb') as f:
                return pickle.load(f)
        return None

    def calculate_water_depth(self, Form_sorted):
        """Calculate water depth for each station"""
        # Try to load from checkpoint
        checkpoint_data = self.load_checkpoint('water_depth')
        if checkpoint_data is not None:
            print("Loading water depth data from checkpoint...")
            return checkpoint_data

        print("\nCalculating water depth for all stations...")
        start_time = time.time()

        cellsize = 30
        bufferarea = 1000**2/(cellsize)**2
        diameter = bufferarea**0.5

        # Get station types
        Form_value = Form_sorted.dropna().tolist()
        s1 = [i for i, v in enumerate(Form_value) if v == 1]  # Underground stations
        s3 = [i for i, v in enumerate(Form_value) if v == 3]  # Above-ground stations
        s5 = [i for i, v in enumerate(Form_value) if v == 5]  # Elevated stations

        # Initialize water depth arrays for each threshold
        H_total = {}
        for key, threshold in self.thresholds.items():
            for m in threshold:
                H_total[f'H0{m}_total'] = []

        # Calculate water depth for each timestep
        total_steps = len(self.timerange)
        for x in self.timerange:
            if x % 10 == 0:
                elapsed = time.time() - start_time
                eta = (elapsed / x) * (total_steps - x)
                print(f"Processing timestep {x}/{total_steps} (ETA: {eta:.1f}s)")

            h_path = self.get_water_depth_path(x)
            h_data = []
            with open(h_path, 'r') as file:
                for _ in range(6):
                    next(file)
                for line in file:
                    h_data.append(line.strip().split())

            # Calculate for each threshold
            for key, threshold in self.thresholds.items():
                H_values = {}
                for m in threshold:
                    H_values[f'H0{m}'] = []

                # Calculate for each station
                for position in self.station_positions:
                    station_x, station_y = position[1], position[2]

                    x_start = math.floor(station_x - (diameter-1)/2)
                    x_end = math.ceil(station_x + (diameter-1)/2 + 1)
                    y_start = math.floor(station_y - (diameter-1)/2)
                    y_end = math.ceil(station_y + (diameter-1)/2 + 1)

                    counts = {f'count_h0{m}': 0 for m in threshold}

                    # Count cells exceeding threshold
                    for i in range(x_start, x_end):
                        for j in range(y_start, y_end):
                            if 0 <= i < len(h_data) and 0 <= j < len(h_data[i]):
                                for m in threshold:
                                    if float(h_data[i][j]) > (m * 0.01):
                                        counts[f'count_h0{m}'] += 1

                    # Calculate ratios
                    for m in threshold:
                        ratio = counts[f'count_h0{m}'] / bufferarea
                        H_values[f'H0{m}'].append(ratio)

                # Add values to total arrays
                for m in threshold:
                    H_total[f'H0{m}_total'].append(H_values[f'H0{m}'])

        # Convert to numpy arrays
        for key in H_total:
            H_total[key] = np.array(H_total[key])

        print(f"\nWater depth calculation completed in {time.time() - start_time:.1f}s")

        # Save results to checkpoint
        checkpoint_data = (H_total, s1, s3, s5)
        self.save_checkpoint(checkpoint_data, 'water_depth')

        return H_total, s1, s3, s5

    def get_water_depth_path(self, timestep):
        """Get water depth file path for current scenario and timestep"""
        base_path = self.DATA_PATHS[self.scenario]
        return os.path.join(base_path, f'd{timestep:09}.asc')

    def calculate_hazard_risk(self, H_total, s1, s3, s5, E1, E2, V1, V2, V3, V4):
        """Calculate hazard and flood risk levels"""
        # Try to load from checkpoint
        checkpoint_data = self.load_checkpoint('hazard_risk')
        if checkpoint_data is not None:
            print("Loading hazard risk data from checkpoint...")
            return checkpoint_data

        print("\nCalculating hazard and flood risk...")
        start_time = time.time()

        # Risk thresholds
        RH = RSH = RM = RSL = RL = 2.5/100

        # Initialize risk arrays
        R = np.zeros((len(self.timerange), 97))
        R[:, :] = 0.01
        R_total = np.zeros(97)

        # Evaluate risk for each station type
        def evaluate_R(stations, threshold_key):
            threshold = self.thresholds[threshold_key]
            for m in stations:
                for i in self.timerange:
                    if H_total[f'H0{threshold[-1]}_total'][i-1, m] > RH:
                        R[i-1, m] = 1.0
                    elif H_total[f'H0{threshold[-2]}_total'][i-1, m] > RSH:
                        R[i-1, m] = 0.8
                    elif H_total[f'H0{threshold[-3]}_total'][i-1, m] > RM:
                        R[i-1, m] = 0.6
                    elif H_total[f'H0{threshold[-4]}_total'][i-1, m] > RSL:
                        R[i-1, m] = 0.4
                    elif H_total[f'H0{threshold[-5]}_total'][i-1, m] > RL:
                        R[i-1, m] = 0.2

        evaluate_R(s1, 'threshold1')
        evaluate_R(s3, 'threshold3')
        evaluate_R(s5, 'threshold5')

        # Calculate flood risk
        FR = ((E1 + E2) / 2) ** (1/3) * ((V1 + V2 + V3 + V4) / 4) ** (1/3) * R ** (1/3)

        # Calculate summary statistics
        s = list(range(97))
        R_total = np.zeros(97)
        FR_total = np.zeros(97)
        FR_time = np.zeros(97)

        for m in s:
            # Calculate R_total
            R_max = np.max(R[:, m])
            second_max_R = sorted(set(R[:, m]))[-2] if len(set(R[:, m])) > 1 else R_max
            R_total[m] = R_max if np.sum(R[:, m] == R_max) >= 2 else second_max_R

            # Calculate FR_total and FR_time
            FR_max = np.max(FR[:, m])
            count = np.sum(FR[:, m] == FR_max)
            if count >= 2:
                FR_total[m] = FR_max
                FR_time[m] = np.where(FR[:, m] == FR_max)[0][0] / 2
            else:
                second_max = sorted(set(FR[:, m]) - {FR_max})[-1] if len(set(FR[:, m])) > 1 else FR_max
                FR_total[m] = second_max
                FR_time[m] = np.where(FR[:, m] == second_max)[0][0] / 2

        # Normalize FR_total
        FR_norm = (FR_total - min(FR_total)) / (max(FR_total) - min(FR_total))

        print(f"Hazard and risk calculation completed in {time.time() - start_time:.1f}s")

        # Save results to checkpoint
        checkpoint_data = (R, R_total, FR, FR_total, FR_time, FR_norm)
        self.save_checkpoint(checkpoint_data, 'hazard_risk')

        return R, R_total, FR, FR_total, FR_time, FR_norm

    def plot_hazard_risk_results(self, R_total, FR_norm):
        """Plot hazard and flood risk results"""
        # Plot hazard level distribution
        plt.figure(figsize=(6, 4))
        labels = ['safe', 'L', 'SL', 'M', 'SH', 'H']
        counts = np.zeros(6)
        for level in R_total:
            index = np.where(level == np.array([0.01, 0.2, 0.4, 0.6, 0.8, 1.0]))[0][0]
            counts[index] += 1

        plt.bar(labels, counts, color='gray', width=0.7, alpha=0.5)
        plt.ylim(0, 60)
        plt.xlabel('Hazard Level', fontsize=16, color='black')
        plt.ylabel(r'$\mathit{N}$', fontsize=16, color='black')
        plt.savefig(f'{self.output_dir}/hazard_distribution.png', dpi=300)
        plt.close()

        # Plot flood risk map
        terrain_path = DATA_DIR / 'metro' / 'terrain_30m_utm.asc'
        line_path = DATA_DIR / 'metro' / 'lines_30m_utm.asc'

        terrain_data = np.flipud(np.loadtxt(terrain_path, skiprows=6))
        line_data = np.flipud(np.loadtxt(line_path, skiprows=6))

        rows = [1645 - pos[1] for pos in self.station_positions]
        cols = [pos[2] for pos in self.station_positions]

        fig, ax = plt.subplots(1, 1, figsize=(16, 6))
        self._plot_scatter(fig, ax, FR_norm, 'RdYlBu_r', 'Flood risk', terrain_data, line_data, rows, cols)
        plt.savefig(f'{self.output_dir}/flood_risk_map.png', dpi=300)
        plt.close()

        # Plot flood risk distribution
        plt.figure(figsize=(6, 4))
        hist, _ = np.histogram(FR_norm, bins=[0, 0.2, 0.4, 0.6, 0.8, 1])
        plt.bar(['VL', 'L', 'M', 'H', 'VH'], hist, color='gray', width=0.7, alpha=0.5)
        plt.ylim(0, 60)
        plt.xlabel('Flood risk level', fontsize=16, color='black')
        plt.ylabel(r'$\mathit{N}$', fontsize=16, color='black')
        plt.savefig(f'{self.output_dir}/flood_risk_distribution.png', dpi=300)
        plt.close()

    def save_results_to_excel(self, R_total, FR_norm, Form_sorted):
        """Save analysis results to Excel file"""
        print("\nSaving results to Excel...")

        # Create DataFrame for station results
        station_results = pd.DataFrame({
            'Station_No': range(1, 98),
            'Hazard_Level': R_total,
            'Flood_Risk_Normalized': FR_norm
        })

        # Add hazard level categories
        def categorize_hazard(value):
            if value == 0.01: return 'safe'
            elif value == 0.2: return 'L'
            elif value == 0.4: return 'SL'
            elif value == 0.6: return 'M'
            elif value == 0.8: return 'SH'
            elif value == 1.0: return 'H'
            return 'unknown'

        def categorize_risk(value):
            if value < 0.2: return 'VL'
            elif value < 0.4: return 'L'
            elif value < 0.6: return 'M'
            elif value < 0.8: return 'H'
            else: return 'VH'

        station_results['Hazard_Category'] = station_results['Hazard_Level'].apply(categorize_hazard)
        station_results['Risk_Category'] = station_results['Flood_Risk_Normalized'].apply(categorize_risk)
        station_results['Station_Type'] = Form_sorted.iloc[:97].values

        # Calculate hazard level counts
        hazard_counts = station_results['Hazard_Category'].value_counts()
        hazard_summary = pd.DataFrame({
            'Category': ['safe', 'L', 'SL', 'M', 'SH', 'H'],
            'Count': [hazard_counts.get(cat, 0) for cat in ['safe', 'L', 'SL', 'M', 'SH', 'H']]
        })

        # Calculate risk level counts
        risk_counts = station_results['Risk_Category'].value_counts()
        risk_summary = pd.DataFrame({
            'Category': ['VL', 'L', 'M', 'H', 'VH'],
            'Count': [risk_counts.get(cat, 0) for cat in ['VL', 'L', 'M', 'H', 'VH']]
        })

        # Calculate counts by station type
        type_hazard_counts = pd.crosstab(
            station_results['Station_Type'],
            station_results['Hazard_Category']
        ).reindex(columns=['safe', 'L', 'SL', 'M', 'SH', 'H'], fill_value=0)

        type_risk_counts = pd.crosstab(
            station_results['Station_Type'],
            station_results['Risk_Category']
        ).reindex(columns=['VL', 'L', 'M', 'H', 'VH'], fill_value=0)

        # Save to Excel with scenario-specific name
        excel_name = f'flood_risk_analysis_{self.scenario}.xlsx' if self.scenario else 'flood_risk_analysis_results.xlsx'
        excel_path = os.path.join(self.output_dir, excel_name)
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            station_results.to_excel(writer, sheet_name='Station Results', index=False)
            hazard_summary.to_excel(writer, sheet_name='Hazard Summary', index=False)
            risk_summary.to_excel(writer, sheet_name='Risk Summary', index=False)
            type_hazard_counts.to_excel(writer, sheet_name='Hazard by Station Type')
            type_risk_counts.to_excel(writer, sheet_name='Risk by Station Type')

        print(f"Results saved to: {excel_path}")

    def save_common_checkpoint(self):
        """Save common data checkpoint"""
        checkpoint_data = {
            'station_positions': self.station_positions,
            'station_nolist': self.station_nolist,
            'stationno_data': self.stationno_data,
            'E1': self.E1,
            'E2': self.E2,
            'V1': self.V1,
            'V2': self.V2,
            'V3': self.V3,
            'V4': self.V4,
            'Form_sorted': self.Form_sorted
        }

        common_checkpoint_dir = os.path.join(self.output_dir, 'common_checkpoints')
        os.makedirs(common_checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(common_checkpoint_dir, 'common_data.pkl')

        print(f"Saving common data checkpoint to: {checkpoint_path}")
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint_data, f)

    def load_common_checkpoint(self):
        """Load common data checkpoint"""
        checkpoint_path = os.path.join(self.output_dir, 'common_checkpoints', 'common_data.pkl')
        if os.path.exists(checkpoint_path):
            print("Loading common data from checkpoint...")
            with open(checkpoint_path, 'rb') as f:
                data = pickle.load(f)
                for key, value in data.items():
                    setattr(self, key, value)
            return True
        return False

def main():
    """Main execution function"""
    scenarios = [
        'nf_ssp126_upper21', 'nf_ssp245_upper39', 'nf_ssp585_upper06',
        'ff_ssp126_upper31', 'ff_ssp245_upper11', 'ff_ssp585_upper25'
    ]

    # Initialize with no scenario to load common data
    print("\nLoading common station data and calculating indices...")
    fr_common = MetroFloodRisk()

    # Try to load common data from checkpoint
    if not fr_common.load_common_checkpoint():
        # Load and calculate common data
        stationno_data = fr_common.load_station_data()
        (Station_sorted, Area_sorted, Exitnum_sorted, Internum_sorted,
         Linelen_sorted, Affstation_sorted, Form_sorted, Rider_sorted) = fr_common.load_station_attributes()

        E1, E2, V1, V2, V3, V4 = fr_common.calculate_exposure_vulnerability(
            Area_sorted, Exitnum_sorted, Internum_sorted,
            Linelen_sorted, Affstation_sorted, Rider_sorted
        )

        # Store calculated data
        fr_common.E1, fr_common.E2 = E1, E2
        fr_common.V1, fr_common.V2 = V1, V2
        fr_common.V3, fr_common.V4 = V3, V4
        fr_common.Form_sorted = Form_sorted

        # Save common data checkpoint
        fr_common.save_common_checkpoint()

        # Generate vulnerability and exposure maps
        fr_common.plot_vulnerability_exposure_maps(E1, E2, V1, V2, V3, V4)

    # Process each scenario
    for scenario in scenarios:
        start_time = time.time()
        print(f"\nProcessing scenario: {scenario}")

        # Initialize scenario-specific calculator
        fr = MetroFloodRisk(scenario)

        # Copy common data
        fr.station_positions = fr_common.station_positions
        fr.E1, fr.E2 = fr_common.E1, fr_common.E2
        fr.V1, fr.V2 = fr_common.V1, fr_common.V2
        fr.V3, fr.V4 = fr_common.V3, fr_common.V4
        fr.Form_sorted = fr_common.Form_sorted

        # Check if scenario calculation is complete
        if (os.path.exists(os.path.join(fr.checkpoint_dir, 'water_depth.pkl')) and
            os.path.exists(os.path.join(fr.checkpoint_dir, 'hazard_risk.pkl'))):
            print(f"Scenario {scenario} already calculated, skipping...")
            continue

        print(f"Starting flood risk analysis at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Calculate water depth
        H_total, s1, s3, s5 = fr.calculate_water_depth(fr.Form_sorted)

        # Calculate hazard and risk
        R, R_total, FR, FR_total, FR_time, FR_norm = fr.calculate_hazard_risk(
            H_total, s1, s3, s5, fr.E1, fr.E2, fr.V1, fr.V2, fr.V3, fr.V4
        )

        # Generate final plots and save results
        print("\nGenerating final hazard and risk plots...")
        fr.plot_hazard_risk_results(R_total, FR_norm)
        fr.save_results_to_excel(R_total, FR_norm, fr.Form_sorted)

        total_time = time.time() - start_time
        print(f"\nAnalysis for scenario {scenario} completed in {total_time:.1f} seconds")
        print(f"Results saved to: {fr.output_dir}")

if __name__ == "__main__":
    main()
