import os
import glob
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- GLOBAL HARDWARE & ALGORITHM CONSTANTS ---
C = 440e-6             # Capacitance: 440 uF converted to Farads
PEAK_WINDOW = 8       # Window size to evaluate a peak
DROP_THRESHOLD = 0.05   # Minimum voltage drop (V) to confirm a peak
TROUGH_LOOKAHEAD = 8  # Lookahead window to find the subsequent trough

def find_charge_cycles(timestamps, raw_signal, part_name, plot=True):
    """
    Identifies the boundaries (troughs and peaks) of active charging cycles.
    """
    n_samples = len(raw_signal)
    peaks_idx = []
    troughs_idx = []
    looking_for_peak = True

    # FORCE START CONDITION (first sample is start of first charging cycle)
    troughs_idx.append(0)

    i = 0
    while i < n_samples - PEAK_WINDOW:
        # Start by searching for the end of the charging cycle (the peak)
        if looking_for_peak:
            # Consider a window of data (15 samples)
            window = raw_signal[i : i + PEAK_WINDOW]
            window_max = np.max(window)
            max_relative_idx = np.argmax(window)
            window_end_val = window[-1]

            # If we detect a large voltage drop from the max value in the window, we found the peak
            if (window_max - window_end_val) >= DROP_THRESHOLD:
                peak_global_idx = i + max_relative_idx
                peaks_idx.append(peak_global_idx)
                looking_for_peak = False
                i += PEAK_WINDOW
                continue
            i += 1
        else:
            # Once we found a peak, look for end of discharge cycle (trough)
            trough_start_idx = i

            # Look at the window of data (10 samples) from the end of charging and get the minimum value
            trough_end_idx = min(i + TROUGH_LOOKAHEAD, n_samples)

            # The min value after the peak is the end of discharge
            if trough_start_idx < trough_end_idx:
                lookahead_window = raw_signal[trough_start_idx:trough_end_idx]
                min_relative_idx = np.argmin(lookahead_window)
                trough_global_idx = trough_start_idx + min_relative_idx

                troughs_idx.append(trough_global_idx)
                looking_for_peak = True
                i = trough_end_idx
            else:
                i += 1

    # FORCE END CONDITION (Handles when the signal cuts off near a peak)
    last_sample_idx = n_samples - 1

    if looking_for_peak:
        # Look at the remaining tail-end of the signal that the loop couldn't process
        remaining_signal = raw_signal[i:]
        if len(remaining_signal) > 0:
            # Find exactly where the highest point was in this remaining section
            max_relative_idx = np.argmax(remaining_signal)
            peak_global_idx = i + max_relative_idx
            
            # Append the actual peak index instead of the absolute last sample
            if (not peaks_idx or peaks_idx[-1] != peak_global_idx) and troughs_idx[-1] != peak_global_idx:
                peaks_idx.append(peak_global_idx)
        else:
            # Fallback if remaining signal is somehow empty
            if (not peaks_idx or peaks_idx[-1] != last_sample_idx) and troughs_idx[-1] != last_sample_idx:
                peaks_idx.append(last_sample_idx)
    else:
        # If looking for a trough when the signal ends, the last sample is the trough
        if (not troughs_idx or troughs_idx[-1] != last_sample_idx) and peaks_idx[-1] != last_sample_idx:
            troughs_idx.append(last_sample_idx)

    if plot:
        plt.figure(figsize=(12, 4))
        plt.plot(timestamps, raw_signal, color="black", linewidth=1.2, label="Raw Voltage")
        if peaks_idx:
            plt.scatter(timestamps[peaks_idx], raw_signal[peaks_idx], color="red", s=50, zorder=5, label="End of Charging (Peak)")
        if troughs_idx:
            plt.scatter(timestamps[troughs_idx], raw_signal[troughs_idx], color="blue", s=50, zorder=5, label="Start of Charging (Trough)")
        plt.title(f"Charge Cycle Detection: {part_name}")
        plt.xlabel("Time (s)")
        plt.ylabel("Voltage (V)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.show()

    return troughs_idx, peaks_idx


def smooth_charging_cycles(timestamps, raw_signal, troughs_idx, peaks_idx, part_name, plot=True):
    """
    Applies a centered moving-average smoothing filter (window radius = 5) to active 
    charging segments only, clipping search windows safely at cycle boundaries.
    """
    n_samples = len(raw_signal)
    full_smoothed_signal = raw_signal.copy()
    is_charging = np.zeros(n_samples, dtype=bool)

    for t_idx in troughs_idx:
        valid_peaks = [p for p in peaks_idx if p > t_idx]
        if not valid_peaks:
            continue
        p_idx = valid_peaks[0]

        # Extract indices for this specific charging cycle
        cycle_indices = np.arange(t_idx, p_idx + 1)
        cycle_raw = raw_signal[cycle_indices]
        cycle_smoothed = np.zeros_like(cycle_raw)

        is_charging[cycle_indices] = True

        # Process each step relative to the macro signal indices (global boundary constraints)
        for i, global_idx in enumerate(cycle_indices):
            # Calculate dynamic window bounds based on absolute distance to the cycle limits
            dist_from_start = global_idx - t_idx
            dist_to_end = p_idx - global_idx

            if dist_from_start < 5:
                # Within 5 steps of start: Only look in front
                start_w = global_idx
                end_w = global_idx + 6
            elif dist_to_end < 5:
                # Within 5 steps of end: Only look behind
                start_w = global_idx - 5
                end_w = global_idx + 1
            else:
                # Safe center region: Standard +/- 5 lookaround
                start_w = global_idx - 5
                end_w = global_idx + 6

            # Clip indices to guarantee they stay strictly inside this charging block
            start_w = max(t_idx, start_w)
            end_w = min(p_idx + 1, end_w)

            full_smoothed_signal[global_idx] = np.mean(raw_signal[start_w:end_w])

    if plot:
        plt.figure(figsize=(12, 4))
        plt.plot(timestamps, raw_signal, color="black", linewidth=1.0, alpha=0.3, label="Raw Noisy Voltage")
        smoothed_charging_only = np.where(is_charging, full_smoothed_signal, np.nan)
        plt.plot(timestamps, smoothed_charging_only, color="green", linewidth=2.0, label="Boundary-Aware Smoothed Slopes")
        plt.title(f"Localized Boundary-Aware Cycle Smoothing: {part_name}")
        plt.xlabel("Time (s)")
        plt.ylabel("Voltage (V)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.show()

    return full_smoothed_signal, is_charging


def calculate_harvested_energy(timestamps, raw_signal, full_smoothed_signal, troughs_idx, peaks_idx, part_name, plot=True):
    """
    Calculates left-shifted interval energy, fills discharge gaps with the 
    average of the last 5 active samples before the gap, and normalizes the results 
    to match the true physical endpoint energy, eliminating accumulation drift.
    """
    n_samples = len(full_smoothed_signal)
    energy_harvested_uJ = np.zeros(n_samples)
    is_gap = np.ones(n_samples, dtype=bool)
    
    # 1. First pass: Calculate forward-shifted active charging intervals
    for t_idx in troughs_idx:
        valid_peaks = [p for p in peaks_idx if p > t_idx]
        if not valid_peaks:
            continue
        p_idx = valid_peaks[0]
        
        # Mark active charging space up to p_idx - 1 (since index i references i+1)
        if t_idx < p_idx:
            is_gap[t_idx:p_idx] = False
        
        for step in range(t_idx, p_idx):
            v0 = full_smoothed_signal[step]
            v1 = full_smoothed_signal[step + 1]
            
            dE = 0.5 * C * (v1**2 - v0**2) * 1e6
            energy_harvested_uJ[step] = max(0.0, dE)

    # 2. Second pass: Fill gaps using the average of the last 5 steps before the gap
    recent_active_buffer = []
    for idx in range(0, n_samples - 1):
        if not is_gap[idx]:
            recent_active_buffer.append(energy_harvested_uJ[idx])
            if len(recent_active_buffer) > 5:
                recent_active_buffer.pop(0)
        else:
            if recent_active_buffer:
                energy_harvested_uJ[idx] = np.mean(recent_active_buffer)
            else:
                energy_harvested_uJ[idx] = 0.0
                
    energy_harvested_uJ[-1] = energy_harvested_uJ[-2] if n_samples > 1 else 0.0

    # 3. Third pass: Macro Endpoint Normalization (Forced Zero Integration Drift)
    for i in range(len(troughs_idx)):
        t_start = troughs_idx[i]
        t_end = troughs_idx[i+1] if i + 1 < len(troughs_idx) else n_samples
        
        valid_peaks = [p for p in peaks_idx if p > t_start and p < t_end]
        if not valid_peaks:
            continue
        p_idx = valid_peaks[0]
        
        # Establish true baseline capacity target using smoothed cycle limits
        v_trough = full_smoothed_signal[t_start]
        v_peak = full_smoothed_signal[p_idx]
        true_total_energy_uJ = max(0.0, 0.5 * C * (v_peak**2 - v_trough**2) * 1e6)
        
        # Sum up our current approximation across this discrete block window
        approx_step_sum = np.sum(energy_harvested_uJ[t_start:t_end])
        
        # Scale the step elements proportionally to match the endpoint target exactly
        if approx_step_sum > 0:
            scale_factor = true_total_energy_uJ / approx_step_sum
            energy_harvested_uJ[t_start:t_end] *= scale_factor

    # Generate cumulative profiles for visualization
    cumulative_gross = np.cumsum(energy_harvested_uJ)
    
    if plot:
        fig, (ax_rate, ax_volts) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        
        # --- SUBPLOT 1: STEP RATE ---
        active_rate = np.where(~is_gap, energy_harvested_uJ, np.nan)
        gap_rate = np.where(is_gap, energy_harvested_uJ, np.nan)
        
        ax_rate.plot(timestamps, active_rate, color="green", linewidth=2.0, label="Normalized Active Deltas")
        ax_rate.plot(timestamps, gap_rate, color="darkorange", linestyle="--", linewidth=1.5, label="Gap Deltas (Last-5 Pre-Gap Average)")
        ax_rate.set_ylabel("Step Energy Delta (uJ)")
        ax_rate.set_title(f"Instantaneous Left-Shifted Energy Harvested Per Step: {part_name}")
        ax_rate.grid(True, linestyle="--", alpha=0.5)
        ax_rate.legend(loc="upper left")
        
        # --- SUBPLOT 2: OVERLAY VISUALIZATION ---
        ax_volts.plot(timestamps, raw_signal, color="black", linewidth=1.0, alpha=0.2, label="Raw Background Voltage")
        
        smoothed_active = np.where(~is_gap, full_smoothed_signal, np.nan)
        smoothed_gap = np.where(is_gap, full_smoothed_signal, np.nan)
        ax_volts.plot(timestamps, smoothed_active, color="green", linewidth=2.0, label="Smoothed Voltage (Charging)")
        ax_volts.plot(timestamps, smoothed_gap, color="darkorange", linestyle=":", linewidth=1.5, alpha=0.7, label="Smoothed Voltage (Gap)")
        
        if peaks_idx:
            ax_volts.scatter(timestamps[peaks_idx], raw_signal[peaks_idx], color="red", s=60, zorder=5, label="Peak (End Charge)")
        if troughs_idx:
            ax_volts.scatter(timestamps[troughs_idx], raw_signal[troughs_idx], color="blue", s=60, zorder=5, label="Trough (Start Charge)")
            
        ax_volts.set_ylabel("Voltage (V)", color="black")
        ax_volts.tick_params(axis="y", labelcolor="black")
        
        ax_energy = ax_volts.twinx()
        ax_energy.plot(timestamps, cumulative_gross, color="purple", linewidth=2.5, label="Gross Energy (Drift-Free)")
        ax_energy.set_ylabel("Total Gross Energy (uJ)", color="purple")
        ax_energy.tick_params(axis="y", labelcolor="purple")
        
        ax_volts.set_title(f"Voltage Signal & Error-Normalized Cumulative Energy Overlay: {part_name}")
        ax_volts.set_xlabel("Time (s)")
        ax_volts.grid(True, linestyle="--", alpha=0.5)
        
        lines_v, labels_v = ax_volts.get_legend_handles_labels()
        lines_e, labels_e = ax_energy.get_legend_handles_labels()
        ax_volts.legend(lines_v + lines_e, labels_v + labels_e, loc="upper left", framealpha=0.9)
        
        plt.tight_layout()
        plt.show()
        
    return energy_harvested_uJ


def add_energy_columns_to_dataset(subject_numbers=[1], activity_names=None,to_plot=False):
    """
    Loops through all specified subjects and activities, processes the harvesting pipeline,
    and inserts a matching '_uJ' energy column adjacent to each raw voltage channel.
    """
    voltage_columns = {
        "Left Wrist": "Left_Wrist_V",
        "Right Wrist": "Right_Wrist_V",
        "Left Leg": "Left_Leg_V",
        "Right Leg": "Right_Leg_V",
    }

    # If no activities specified, look for all CSV files in the training path
    if activity_names is None:
        activity_names = ["*"]

    for subj in subject_numbers:
        dir_path = os.path.join(f"Subject_{subj}", "Session_1_dense")
        
        for activity in activity_names:
            search_pattern = os.path.join(dir_path, f"*_{activity}.csv")
            matching_files = glob.glob(search_pattern)
            
            for file_path in matching_files:
                print(f"Processing file: {file_path}")
                df = pd.read_csv(file_path)
                timestamps = df["Timestamp"].values
                
                # We will keep track of columns to add and insert them safely
                for part_name, col_name in voltage_columns.items():
                    if col_name not in df.columns:
                        continue
                    
                    raw_signal = df[col_name].values
                    
                    # 1. Step-by-Step Segmentation (Function 1)
                    # (Assuming find_charge_cycles is imported or defined globally)
                    troughs, peaks = find_charge_cycles(timestamps, raw_signal, part_name, plot=to_plot)
                    
                    # 2. Localized Centered Boundary Smoothing (Function 2)
                    smoothed_signal, is_charging = smooth_charging_cycles(
                        timestamps, raw_signal, troughs, peaks, part_name, plot=to_plot
                    )
                    
                    # 3. Error-Normalized Left-Shifted Energy Vector Calculation (Function 3)
                    energy_harvested_uJ = calculate_harvested_energy(
                        timestamps, raw_signal, smoothed_signal, troughs, peaks, part_name, plot=to_plot
                    )
                    
                    # 4. Insert column adjacent to the current voltage column
                    energy_col_name = col_name.replace("_V", "_uJ")
                    
                    # If it already exists from a previous run, drop it to update it freshly
                    if energy_col_name in df.columns:
                        df.drop(columns=[energy_col_name], inplace=True)
                        
                    # Find the exact numerical index where the current voltage column lives
                    v_col_idx = df.columns.get_loc(col_name)
                    
                    # Insert the new continuous delta energy array right next to it (+1)
                    df.insert(loc=v_col_idx + 1, column=energy_col_name, value=energy_harvested_uJ)
                
                # Save the updated dataset back over the original file path
                df.to_csv(file_path, index=False)
                print(f"  -> Successfully updated and re-saved: {file_path}")


if __name__ == '__main__':
    ACTIVITY_MAPPING = {
        0: "move_boxes", 1: "work_on_computer", 2: "sort_papers",
        3: "writing", 4: "whiteboard_drawing", 5: "disassemble_fan",
        6: "use_phone", 7: "assemble_cart", 8: "shred_paper"
    }
    
    # Define your parameters once
    subjects = np.arange(1,16) # Generates [1, 2, ..., 15]
    activities = list(ACTIVITY_MAPPING.values())
    
    print(f"Starting batch update for subjects {subjects}...")
    
    # Run the function EXACTLY once
    add_energy_columns_to_dataset(
        subject_numbers=subjects,
        activity_names=activities,
        to_plot=False
    )
    
    print("All datasets successfully updated!")