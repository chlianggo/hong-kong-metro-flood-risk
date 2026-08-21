"""Assess station and line resilience under metro flood scenarios."""

import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import simps

WORKFLOW_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get('HK_METRO_DATA_DIR', WORKFLOW_DIR / 'data')).expanduser()
MODEL_OUTPUT_DIR = Path(
    os.environ.get('HK_METRO_MODEL_OUTPUT_DIR', DATA_DIR / 'model_outputs')
).expanduser()
RESULTS_DIR = WORKFLOW_DIR / 'outputs' / 'resilience'

# Analysis configuration can be overridden without editing the source file.
SCENARIO = os.environ.get('HK_METRO_SCENARIO', 'historical')
START_TIMESTEP = int(os.environ.get('HK_METRO_START_TIMESTEP', '1'))
STOP_TIMESTEP = int(os.environ.get('HK_METRO_STOP_TIMESTEP', '400'))
RAINFALL_SAMPLES = int(os.environ.get('HK_METRO_RAINFALL_SAMPLES', '300'))
PLOT_STATION_PERFORMANCE = os.environ.get(
    'HK_METRO_PLOT_STATIONS', ''
).strip().lower() in {'1', 'true', 'yes', 'y'}

timerange = range(START_TIMESTEP, STOP_TIMESTEP)
t_rain = np.arange(RAINFALL_SAMPLES)

rainfall_path = Path(
    os.environ.get(
        'HK_METRO_RAINFALL_FILE',
        DATA_DIR / 'rainfall' / f'rain_{SCENARIO}.txt',
    )
).expanduser()
stationno_path = DATA_DIR / 'metro' / 'station_30m_utm.asc'
stationxls_path = DATA_DIR / 'metro' / 'station_attributes.xlsx'

# Sheet names
sheet_name1 = 'stationprojecthk (2)'
sheet_name2 = 'line'

# Buffer parameters
thresholds = {
    'threshold1': [40, 115],
    'threshold3': [15, 70],
    'threshold5': [700, 1000]
}
cellsize = 30
bufferarea = 1000**2 / (cellsize)**2
diameter = math.sqrt(bufferarea)

# Plotting parameters
metrics = ['Resilience', 'Robustness', 'Rapidity', 'ReRe']
colors = ['navy', 'olive', 'gray', 'purple']

# Load line data
line = pd.read_excel(stationxls_path, sheet_name=sheet_name2)\
    .groupby('Line')['Station No'].apply(np.array).to_dict()

# Load station data
stationno_data = np.loadtxt(stationno_path, skiprows=6, dtype=str)
stationno_data[stationno_data == '-9999'] = np.nan
station_nolist = np.array(sorted(set(x for x in stationno_data.flatten() if x != 'nan')))

# Load exposure data
df = pd.read_excel(stationxls_path, sheet_name=sheet_name1)
df2 = df.set_index('Station No')
df2_unique = df2.loc[~df2.index.duplicated(keep='first')]

Form_sorted = df2_unique['Form'].sort_index().dropna()
sorted_Area = df2_unique['Floor Area (m²)'].sort_index().dropna()
sorted_Exitnum = df2_unique['Exit count'].sort_index().dropna()
sorted_Internum = df2_unique['Interchange'].sort_index().dropna()

# Load normalized population-density series for each time horizon.
sorted_PopDensity_hist = df2_unique['Population density_historical'].sort_index().dropna()
sorted_PopDensity_nf = df2_unique['Population density_nf'].sort_index().dropna()
sorted_PopDensity_ff = df2_unique['Population density_ff'].sort_index().dropna()

# Select the population-density series aligned with the rainfall scenario.
scenario = os.path.basename(rainfall_path).replace('rain_', '').replace('.txt', '')

if 'nf' in scenario:
    sorted_PopDensity = sorted_PopDensity_nf
elif 'ff' in scenario:
    sorted_PopDensity = sorted_PopDensity_ff
else:
    sorted_PopDensity = sorted_PopDensity_hist

E1 = pd.Series([(x - sorted_Area.min()) / (sorted_Area.max() - sorted_Area.min())
     for x in sorted_Area], index=sorted_Area.index)
E2 = pd.Series([(x - sorted_Exitnum.min()) / (sorted_Exitnum.max() - sorted_Exitnum.min())
     for x in sorted_Exitnum], index=sorted_Exitnum.index)
E3 = pd.Series([(x - sorted_Internum.min()) / (sorted_Internum.max() - sorted_Internum.min())
     for x in sorted_Internum], index=sorted_Internum.index)
E4 = pd.Series(sorted_PopDensity, index=sorted_PopDensity.index)

station_positions = np.array([
    (int(No), row, col)
    for No in station_nolist
    for row, col in zip(*np.where(stationno_data == No))
])

E = pd.Series([(E1[x]+E2[x]+E3[x]+E4[x])/4 for x in station_positions[:,0]], index=E1.index)


# 1. Data processing functions
def read_h_data(file_path, skip_lines=6):
    """Read and process h_data from file"""
    h_data = []
    with open(file_path, 'r') as file:
        for _ in range(skip_lines):
            next(file)
        h_data = [line.strip().split() for line in file]
    return np.array(h_data, dtype=float)

def resi_assign(h_data, position, thresholds, diameter, Form_sorted):
    """Calculate resilience for a station"""
    station_x, station_y = position[1], position[2]
    x_start = math.floor(station_x - (diameter - 1) / 2)
    x_end   = math.ceil(station_x  + (diameter - 1) / 2 + 1)
    y_start = math.floor(station_y - (diameter - 1) / 2)
    y_end   = math.ceil(station_y  + (diameter - 1) / 2 + 1)

    Form_value = Form_sorted[position[0]]

    if Form_value == 1:
        low_threshold = (thresholds['threshold1'][0])*0.01
        high_threshold = (thresholds['threshold1'][1])*0.01
    elif Form_value == 3:
        low_threshold = (thresholds['threshold3'][0])*0.01
        high_threshold = (thresholds['threshold3'][1])*0.01
    elif Form_value == 5:
        low_threshold = (thresholds['threshold5'][0])*0.01
        high_threshold = (thresholds['threshold5'][1])*0.01
    else:
        raise ValueError(f"Unsupported form value: {Form_value}")

    buffer_width = x_end - x_start
    buffer_height = y_end - y_start
    resi_buffer = np.ones((buffer_height, buffer_width))

    for i in range(buffer_height):
        for j in range(buffer_width):
            h_data_x = x_start + i
            h_data_y = y_start + j
            if 0 <= h_data_x < h_data.shape[0] and 0 <= h_data_y < h_data.shape[1]:
                value = h_data[h_data_x, h_data_y]
                if value > high_threshold:
                    resi_buffer[i, j] = 0
                elif value < low_threshold:
                    resi_buffer[i, j] = 1
                else:
                    resi_buffer[i, j] = (high_threshold - value) / (high_threshold - low_threshold)

    return resi_buffer

def Pfm_analyse(time, performance):
    """Analyze performance metrics"""
    gradients = np.gradient(performance, time)

    # 1. t0
    drop_index = np.argmin(gradients)
    drop_point = (time[drop_index], performance[drop_index])

    # 2. t1
    min_index = np.argmin(performance)
    min_point = (time[min_index], performance[min_index])

    # 3. t2
    stable_threshold = 0.0001
    recovery_threshold = 0
    stable_index = None

    window = 4
    for i in range(min_index, len(gradients)):
        if np.all(gradients[i:i+window] > recovery_threshold) \
            and np.all(np.abs(gradients[i:i+window]) < stable_threshold):
            stable_index = i
            break

    if stable_index is not None:
        stable_point = (time[stable_index], performance[stable_index])
    else:
        stable_point = (None, None)


    if stable_index is not None:
        Resilience = simps(performance[drop_index:stable_index+1],\
                     time[drop_index:stable_index+1] )/ \
                         (time[stable_index] -time[drop_index])
        Robustness = min_point[1]
        Rapidity = (stable_point[1]-min_point[1]) /(stable_point[0]-min_point[0])*24
        ReRe  = gradients[(stable_index + min_index)//2]
    else:
        Resilience, Robustness, Rapidity, ReRe = None, None, None, None

    return drop_point, min_point, stable_point, Resilience, Robustness, Rapidity, ReRe

def calculate_line_performance(Pfm_s, E):
    """Calculate performance metrics for lines"""
    Pfm_l = {}
    weight = {}

    for lines, stations in line.items():
        Pfm_l[lines] = np.array(Pfm_s[stations[0]]).copy()
        Pfm_l[lines][:, 1] = 0
        weight[lines] = 0

        for station in stations:
            Pfm_l[lines][:, 1] += np.array(Pfm_s[station])[:, 1] * E[station]
            weight[lines] += E[station]

        Pfm_l[lines][:, 1] /= weight[lines]

    return Pfm_l

# 2. Visualization functions
def plot_single_line(ax, pfm_data, line_name, rainfall_data):
    """Plot single line performance"""
    pfm_l = np.array(pfm_data)[:, 1]

    # Performance curve
    ax1 = ax
    ax1.plot(timerange, pfm_l, label='p', linewidth=3)
    ax1.set_xlim(0, 350)
    ax1.set_ylim(0.5, 1.1)
    ax1.set_xlabel('Time (0.5hr)')
    ax1.set_ylabel('Performance')
    ax1.set_title(f'{line_name}')

    # Rainfall
    ax2 = ax1.twinx()
    ax2.bar(t_rain, rainfall_data, label='Rainfall', color='g', alpha=0.6, width=1)
    ax2.set_ylabel('Rainfall (mm)', color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    ax2.set_ylim(0, 300)

    # Performance metrics
    p1, p2, p3, p4, p5, p6, p7 = Pfm_analyse(timerange, pfm_l)
    ax1.text(0.98, 0.4, f'Resilience: {p4:.2f}\nRobustness: {p5:.2f}\nRapidity: {p6:.5f}',
        transform=ax1.transAxes, fontsize=15,
        verticalalignment='bottom', horizontalalignment='right',
        bbox=dict(facecolor='white', alpha=0.5))

    # Time points
    if p1[0] is not None:
        ax1.axvline(x=p1[0], linestyle='--', color='r', linewidth=1)
        ax1.text(p1[0], p1[1], 't0', color='r', verticalalignment='bottom', fontsize=20)
    if p2[0] is not None:
        ax1.axvline(x=p2[0], linestyle='--', color='b', linewidth=1)
        ax1.text(p2[0], p2[1], 't1', color='b', verticalalignment='top', fontsize=20)
    if p3[0] is not None:
        ax1.axvline(x=p3[0], linestyle='--', color='purple', linewidth=1)
        ax1.text(p3[0], p3[1], 't2', color='purple', verticalalignment='bottom', fontsize=20)

def plot_single_station(ax, pfm_data, station_id, rainfall_data):
    """Plot single station performance"""
    pfm_s = np.array(pfm_data)[:, 1]

    # Performance curve
    ax1 = ax
    ax1.plot(timerange, pfm_s, label='performance', linewidth=3)
    ax1.set_xlim(0, 450)
    ax1.set_ylim(0.5, 1.1)
    ax1.set_xlabel('Time (0.5hr)')
    ax1.set_ylabel('Performance')
    ax1.set_title(f'Station {station_id}')
    ax1.legend(loc='upper right', bbox_to_anchor=(1, 1))

    # Rainfall
    ax2 = ax1.twinx()
    ax2.bar(t_rain, rainfall_data, label='Rainfall', color='g', alpha=0.6, width=1)
    ax2.set_ylabel('Rainfall (mm)', color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    ax2.set_ylim(0, 300)
    ax2.legend(loc='upper right', bbox_to_anchor=(1, 0.9))

def plot_single_metric(ax, Pfm_RRRR, i):
    """Plot single RRRR metric"""
    ax.barh(list(Pfm_RRRR.keys())[::-1], [v[i] for v in Pfm_RRRR.values()][::-1],
            color=colors[i], height=0.5, alpha=0.3)
    ax.set_xlabel(metrics[i])

    if metrics[i] == 'Resilience':
        ax.set_xlim(0.92, 1)
    elif metrics[i] == 'Robustness':
        ax.set_xlim(0.80, 1)
    elif metrics[i] == 'Rapidity':
        ax.set_xlim(0, 0.06)
    elif metrics[i] == 'ReRe':
        ax.set_xlim(0, 0.0008)

def plot_line_performance(Pfm_l, rainfall_data):
    """Plot performance curves for lines"""
    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(30, 18))
    plt.rcParams.update({'font.size': 15})

    s = np.array([str(s) for s in line])
    for i, j in enumerate(s):
        m, n = divmod(i, 4)
        plot_single_line(axes[m,n], Pfm_l[j], j, rainfall_data)

    for idx in range(10, 12):
        fig.delaxes(axes[2, idx % 4])

    plt.tight_layout()
    return fig

def plot_RRRR_metrics(Pfm_RRRR):
    """Plot RRRR metrics"""
    fig, axes = plt.subplots(nrows=1, ncols=4, figsize=(25, 5))

    for i in range(4):
        plot_single_metric(axes[i], Pfm_RRRR, i)

    plt.tight_layout()
    return fig

def plot_station_performance(Pfm_s, rainfall_data):
    """Plot performance curves for stations"""
    fig, axes = plt.subplots(nrows=25, ncols=4, figsize=(20, 100))

    s = np.array([int(s) for s in station_nolist])
    for i, j in enumerate(s):
        m, n = divmod(i, 4)
        plot_single_station(axes[m,n], Pfm_s[j], j, rainfall_data)

    plt.tight_layout()
    return fig

def save_checkpoint(data, filename):
    """Save intermediate results"""
    np.save(filename, data)

def load_checkpoint(filename):
    """Load intermediate results"""
    return np.load(filename, allow_pickle=True).item()

# 3. Main function
def main():
    try:
        # Get scenario name from rainfall path
        scenario = os.path.basename(rainfall_path).replace('rain_', '').replace('.txt', '')

        # Set up checkpoint directory with scenario
        checkpoint_dir = RESULTS_DIR
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

        # Check for existing checkpoint
        pfm_checkpoint = os.path.join(checkpoint_dir, f'checkpoint_{scenario}.npy')

        if os.path.exists(pfm_checkpoint):
            print("Loading from checkpoint...")
            Pfm_s = load_checkpoint(pfm_checkpoint)
            # Load rainfall data here too
            rainfall_data = np.loadtxt(rainfall_path)
            print("Checkpoint loaded.")
        else:
            print("No checkpoint found, calculating from scratch...")
            # Load rainfall and station data.
            print("\nStep 1: Loading data...")
            # Load station data
            rainfall_data = np.loadtxt(rainfall_path)

            # Process station data
            station_positions = np.array([
                (int(No), row, col)
                for No in station_nolist
                for row, col in zip(*np.where(stationno_data == No))
            ])

            # Calculate station performance for each model timestep.
            print("\nStep 2: Processing time steps...")
            Pfm_t = {}
            Pfm_s = {position[0]: [] for position in station_positions}

            total_steps = len(timerange)
            for i, t in enumerate(timerange):
                h_path_r = MODEL_OUTPUT_DIR / f'op{scenario}' / f'd{t:09}.asc'
                h_data_r = read_h_data(h_path_r)

                time_resi_buffers = {}
                for position in station_positions:
                    resi_buffer = resi_assign(h_data_r, position, thresholds, diameter, Form_sorted)
                    time_resi_buffers[position[0]] = resi_buffer

                res = [[int(j), np.mean(buf)] for j, buf in time_resi_buffers.items()]
                Pfm_t[t] = res
                if (i + 1) % 10 == 0:
                    print(f"Progress: {i+1}/{total_steps} ({(i+1)/total_steps*100:.1f}%)")

            # Process station performance
            for t in timerange:
                for pfm_t in Pfm_t[t]:
                    Pfm_s[pfm_t[0]].append([t, pfm_t[1]])

            # Save checkpoint
            save_checkpoint(Pfm_s, pfm_checkpoint)
            print("Checkpoint saved.")

        # Calculate network and station resilience metrics.
        print("\nStep 3: Calculating performance metrics...")
        Pfm_l = calculate_line_performance(Pfm_s, E)

        # Calculate RRRR metrics
        Pfm_ttt_l, Pfm_RRRR_l = {}, {}
        Pfm_ttt_s, Pfm_RRRR_s = {}, {}

        # Analyze line and station performance
        print("- Analyzing line performance...")
        s = np.array([str(s) for s in line])
        for i, j in enumerate(s):
            metrics = Pfm_analyse(Pfm_l[j][:,0], Pfm_l[j][:,1])
            Pfm_ttt_l[j] = [m[0] if m[0] is not None else np.nan for m in metrics[:3]]
            Pfm_RRRR_l[j] = metrics[3:]

        print("- Analyzing station performance...")
        for station in station_nolist:
            # Convert station number to int before using as key
            station_key = int(station)
            station_data = np.array(Pfm_s[station_key])
            metrics = Pfm_analyse(station_data[:,0], station_data[:,1])
            # Convert back to string for consistent output
            Pfm_ttt_s[str(station_key)] = [m[0] if m[0] is not None else np.nan for m in metrics[:3]]
            Pfm_RRRR_s[str(station_key)] = metrics[3:]

        # Save tabular results.
        print("\nStep 4: Saving results...")
        output_dir = RESULTS_DIR / f'rst_{scenario}'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        output_path = os.path.join(output_dir, f'Pfm_{scenario}.xlsx')

        with pd.ExcelWriter(output_path, mode='w') as writer:
            # Save Pfm_s and Pfm_l (only performance values)
            pfm_s_df = pd.DataFrame({
                station: [data[i][1] for i in range(len(data))]  # only performance values
                for station, data in Pfm_s.items()
            }, index=timerange)
            pfm_s_df.to_excel(writer, sheet_name='Pfm_s')

            pfm_l_df = pd.DataFrame({
                line_name: line_data[:,1]  # only performance values
                for line_name, line_data in Pfm_l.items()
            }, index=timerange)
            pfm_l_df.to_excel(writer, sheet_name='Pfm_l')

            # Save event timing and resilience metrics.
            ttt_df_l = pd.DataFrame.from_dict(Pfm_ttt_l, orient='index', columns=['t0', 't1', 't2'])
            rrrr_df_l = pd.DataFrame.from_dict(Pfm_RRRR_l, orient='index',
                                             columns=['Resilience', 'Robustness', 'Rapidity', 'ReRe'])

            ttt_df_s = pd.DataFrame.from_dict(Pfm_ttt_s, orient='index', columns=['t0', 't1', 't2'])
            rrrr_df_s = pd.DataFrame.from_dict(Pfm_RRRR_s, orient='index',
                                             columns=['Resilience', 'Robustness', 'Rapidity', 'ReRe'])

            # Write to Excel
            ttt_df_l.to_excel(writer, sheet_name='Pfm_ttt_l')
            rrrr_df_l.to_excel(writer, sheet_name='Pfm_RRRR_l')
            ttt_df_s.to_excel(writer, sheet_name='Pfm_ttt_s')
            rrrr_df_s.to_excel(writer, sheet_name='Pfm_RRRR_s')

        # Generate summary figures.
        print("\nStep 5: Generating visualizations...")

        # 1. Line performance plots
        print("- Generating line performance plots...")
        fig = plot_line_performance(Pfm_l, rainfall_data)
        fig.savefig(os.path.join(output_dir, f'fig_LinePfm_{scenario}.png'))
        plt.close(fig)
        print("  Line performance plots saved")

        # 2. RRRR metrics plots
        print("- Generating RRRR metrics plots...")
        fig = plot_RRRR_metrics(Pfm_RRRR_l)
        fig.savefig(os.path.join(output_dir, f'fig_RRRR_{scenario}.png'))
        plt.close(fig)
        print("  RRRR metrics plots saved")

        if PLOT_STATION_PERFORMANCE:
            print("- Generating station performance plots...")
            fig = plot_station_performance(Pfm_s, rainfall_data)
            fig.savefig(os.path.join(output_dir, f'station_performance_{scenario}.png'))
            plt.close(fig)
            print("  Station performance plots saved")

        print("\nAll results saved to:", output_dir)

    except Exception as e:
        print(f"\nError occurred: {e}")
        raise
    finally:
        plt.close('all')

if __name__ == "__main__":
    main()
