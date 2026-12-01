import os
import glob
import math
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import random

class SolHARDenseDataset(Dataset):
	"""
	PyTorch Dataset class for Human Activity Recognition data.
	
	Parameters
	----------
	dataset_dir: str
		Path to the root dataset directory containing Subject_1, Subject_2, etc.
	subjects: list of int
		List of subject IDs to load (e.g., [1, 2, 4])
	mode: str
		One of 'train', 'val', or 'test'
	window_size: int
		Number of samples per window
	overlap_frac: float
		Fraction of overlap between windows (used if mode is 'train' or 'val')
	val_frac: float
		Fraction of data to reserve from the end of each activity for validation
	normalize: bool
		Whether to z-score normalize the features using training metrics
	"""
	
	ACTIVITY_MAPPING = {
		0: "move_boxes", 1: "work_on_computer", 2: "sort_items",
		3: "writing", 4: "whiteboard_drawing", 5: "disassemble_fan",
		6: "use_phone", 7: "assemble_cart", 8: "shred_paper"
	}

	def __init__(self, 
				 dataset_dir: str, 
				 subjects: list, 
				 mode: str = 'train', 
				 window_size: int = 25, 
				 overlap_frac: float = 0.5, 
				 val_frac: float = 0.1,
				 normalize: bool = True,
				 include_energy: bool = False,
				 **kwargs):
		
		assert mode in ['train', 'val', 'test'], "mode must be 'train', 'val', or 'test'"
		
		self.dataset_dir = dataset_dir
		self.subjects = subjects
		self.mode = mode
		self.window_size = window_size
		self.overlap_frac = overlap_frac
		self.val_frac = val_frac
		self.normalize = normalize
		self.include_energy = include_energy
		
		print(f"========= Building {mode.capitalize()} Dataset =========")
		print(f"Subjects: {self.subjects}")

		# Reverse mapping to look up class indices by activity string name
		self.activity_to_idx = {v: k for k, v in self.ACTIVITY_MAPPING.items()}

		# 1. Load, parse, filter and segment data
		# Dynamically unpack based on include_energy flag
		if self.include_energy:
			self.all_features, self.all_labels, self.all_energy, self.all_voltage = self._load_and_split_data()
		else:
			self.all_features, self.all_labels = self._load_and_split_data()
		
		# 2. Global Z-score Normalization 
		# (Saves mean/std from train mode, loads them for val and test modes)
		mean_path = os.path.join(dataset_dir, "training_mean.npy")
		std_path = os.path.join(dataset_dir, "training_std.npy")
		
		if self.mode == 'train':
			self.mean = np.mean(self.all_features, axis=0)
			self.std = np.std(self.all_features, axis=0)
			np.save(mean_path, self.mean)
			np.save(std_path, self.std)
		else:
			if os.path.exists(mean_path) and os.path.exists(std_path):
				self.mean = np.load(mean_path)
				self.std = np.load(std_path)
			else:
				print("Warning: Training metrics not found. Defaulting to current matrix metrics.")
				self.mean = np.mean(self.all_features, axis=0)
				self.std = np.std(self.all_features, axis=0)
				
		if self.normalize:
			self.all_features = (self.all_features - self.mean) / (self.std + 1e-5)
			
		# 3. Slit into windows
		if self.mode in ['train', 'val']:
			# Slide window stride configuration
			self.stride = int(math.floor(window_size * (1 - overlap_frac)))
		else:
			# Dense sampling for testing
			self.stride = 1
			
		self.X_windows, self.y_windows = self._create_windows(self.all_features, self.all_labels)
		print(f"Generated {len(self.X_windows)} windows.")

	def _load_and_split_data(self):
		stacked_features = []
		stacked_labels = []
		stacked_energy = []
		stacked_voltage = []

		# Initialize data accumulator dictionary for each activity index
		activity_data_accumulator = {
			idx: {'sensors': [], 'energy': [], 'voltage': []}
			for idx in self.ACTIVITY_MAPPING.keys()
		}

		# For each subject, load their CSVs for each activity
		for sub in self.subjects:
			subject_folder = os.path.join(self.dataset_dir, f"Subject_{sub}", "Session_1_dense")
			if not os.path.exists(subject_folder):
				print(f"Warning: Folder missing for Subject_{sub} at {subject_folder}. Skipping.")
				continue

			csv_files = glob.glob(os.path.join(subject_folder, "*.csv"))

			# Read in data from all activity CSVs
			for file_path in csv_files:
				file_name = os.path.basename(file_path)

				parts = file_name.replace(".csv", "").split("_", 1)
				if len(parts) < 2:
					continue
				activity_name = parts[1]

				if activity_name not in self.activity_to_idx:
					continue
				class_idx = self.activity_to_idx[activity_name]

				df = pd.read_csv(file_path)
				if df.empty:
					continue

				# 1. Extract matrices based on column flags
				valid_cols = [col for col in df.columns if col.endswith(('_X', '_Y', '_Z'))]
				sensor_matrix = df[valid_cols].to_numpy()

				energy_matrix = None
				voltage_matrix = None
				if self.include_energy:
					energy_cols = [col for col in df.columns if col.endswith('_uJ')]
					energy_matrix = df[energy_cols].to_numpy()

					voltage_cols = [col for col in df.columns if col.endswith('_V')]
					voltage_matrix = df[voltage_cols].to_numpy()

				# 2. Slice data using train/val/test splits
				total_samples = len(sensor_matrix)

				def _slice_array(arr):
					"""Helper to slice any matrix based on self.mode and train/val splits."""
					if arr is None:
						return None
					if self.mode == 'test':
						return arr
					
					val_len = int(total_samples * self.val_frac)
					mid_point = total_samples // 2
					val_start = mid_point - (val_len // 2)
					val_end = val_start + val_len

					if self.mode == 'val':
						return arr[val_start:val_end]
					elif self.mode == 'train':
						return np.concatenate([arr[:val_start], arr[val_end:]], axis=0)
					return arr

				selected_data = _slice_array(sensor_matrix)
				selected_energy = _slice_array(energy_matrix)
				selected_voltage = _slice_array(voltage_matrix)

				# Append isolated data
				if selected_data is not None and len(selected_data) > 0:
					activity_data_accumulator[class_idx]['sensors'].append(selected_data)
					if self.include_energy and selected_energy is not None:
						activity_data_accumulator[class_idx]['energy'].append(selected_energy)
						activity_data_accumulator[class_idx]['voltage'].append(selected_voltage)

		# Concatenate accumulated data across all subjects per class
		for class_idx, data_content in activity_data_accumulator.items():
			sensor_list = data_content['sensors']
			if len(sensor_list) == 0:
				continue

			final_activity_array = np.concatenate(sensor_list, axis=0)
			stacked_features.append(final_activity_array)
			stacked_labels.append(np.full((len(final_activity_array),), class_idx))

			if self.include_energy:
				stacked_energy.append(np.concatenate(data_content['energy'], axis=0))
				stacked_voltage.append(np.concatenate(data_content['voltage'], axis=0))

		if len(stacked_features) == 0:
			raise ValueError(f"No data loaded for mode: {self.mode}. Check your data paths and fractions.")

		# Prepare return tuple dynamically based on enabled flags
		return_items = [
			np.concatenate(stacked_features, axis=0),
			np.concatenate(stacked_labels, axis=0)
		]
		if self.include_energy:
			return_items.append(np.concatenate(stacked_energy, axis=0))
			return_items.append(np.concatenate(stacked_voltage, axis=0))

		return tuple(return_items)

	def _create_windows(self, data: np.ndarray, labels: np.ndarray):
		X_list = []
		y_list = []
		
		# Identify where continuous blocks switch activities to avoid bleeding window segments
		# Find index boundaries where labels change
		label_changes = np.where(labels[:-1] != labels[1:])[0] + 1
		boundaries = [0] + list(label_changes) + [len(labels)]
		
		for i in range(len(boundaries) - 1):
			start_seg = boundaries[i]
			end_seg = boundaries[i+1]
			
			seg_data = data[start_seg:end_seg]
			seg_labels = labels[start_seg:end_seg]
			
			# Continuous sequence framing
			if len(seg_data) < self.window_size:
				continue
				
			start_idxs = np.arange(0, len(seg_data) - self.window_size + 1, self.stride)
			for start in start_idxs:
				end = start + self.window_size
				window = seg_data[start:end]
				
				# Grab the final label of the window sequence
				label = seg_labels[end - 1]
				
				X_list.append(window)
				y_list.append(label)
				
		return X_list, y_list

	def __len__(self):
		return len(self.X_windows)

	def __getitem__(self, idx):
		X = self.X_windows[idx]
		if self.mode == 'train':
			X = sensor_swap(X,0.25)
			X = random_scaling(X)
			X = add_gaussian_noise(X,.1)
		y = self.y_windows[idx]
		
		return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

def sensor_swap(X, swap_prob=0.25):
    """
    Swaps entire sensor nodes with each other.
    Simulates a user wearing sensor 1 on sensor 2's position and vice versa.
    Pairs:
      - Node 1 (0,1,2) <-> Node 2 (3,4,5)
      - Node 3 (6,7,8) <-> Node 4 (9,10,11)
    Input X: shape (N, 12)
    """
    X_new = np.copy(X)
    
    # Check swap for Pair 1: Node 1 (0:3) and Node 2 (3:6)
    if np.random.rand() < swap_prob:
        # We read from the unchanged 'X' copy to avoid accidental overwrites
        X_new[:, 0:3] = X[:, 3:6]
        X_new[:, 3:6] = X[:, 0:3]
        
    # Check swap for Pair 2: Node 3 (6:9) and Node 4 (9:12)
    if np.random.rand() < swap_prob:
        X_new[:, 6:9] = X[:, 9:12]
        X_new[:, 9:12] = X[:, 6:9]
            
    return X_new

def add_gaussian_noise(X, sigma=0.03):
    """
    Adds random zero-mean Gaussian noise to the data window.
    Simulates electronic sensor noise or micro-vibrations.
    Input X: shape (N, 12)
    """
    # Generate noise with the exact same shape as X
    noise = np.random.normal(loc=0.0, scale=sigma, size=X.shape)
    return X + noise

def random_scaling(X, scale_min=0.9, scale_max=1.1):
    """
    Scales the amplitude of the entire window by a random factor.
    Forces the model to be scale-invariant (handling gentle vs. explosive movements).
    Input X: shape (N, 12)
    """
    # Sample a single scalar factor uniformly between your limits
    factor = np.random.uniform(scale_min, scale_max)
    
    # Multiply the entire matrix by this factor
    return X * factor

def axis_shuffling(X, shuffle_prob=0.3):
    """
    Randomly shuffles the X, Y, Z axis ordering within each sensor node.
    Simulates a sensor being mounted in a different orientation (e.g. turned 90/180 degrees).
    Input X: shape (N, 12)
    """
    N, C = X.shape
    X_new = np.copy(X)
    num_sensors = C // 3
    
    for s in range(num_sensors):
        if np.random.rand() < shuffle_prob:
            c_idx = np.array(range(s * 3, (s + 1) * 3))
            
            # Generate a random permutation of [0, 1, 2] indices for the axes
            shuffled_order = np.random.permutation(3)
            target_idx = c_idx[shuffled_order]
            
            # Reassign the shuffled axes back to this sensor block
            X_new[:, c_idx] = X_new[:, target_idx]
            
    return X_new

class SolHARBatterylessDataset(Dataset):
	"""
	PyTorch Dataset class for Human Activity Recognition data.
	
	Parameters
	----------
	dataset_dir: str
		Path to the root dataset directory containing Subject_1, Subject_2, etc.
	subjects: list of int
		List of subject IDs to load (e.g., [1, 2, 4])
	normalize: bool
		Whether to z-score normalize the features using training metrics
	"""
	
	ACTIVITY_MAPPING = {
		0: "move_boxes", 1: "work_on_computer", 2: "sort_items",
		3: "writing", 4: "whiteboard_drawing", 5: "disassemble_fan",
		6: "use_phone", 7: "assemble_cart", 8: "shred_paper"
	}

	sensor_channel_map = {
		'left_wrist' : np.array([0,1,2]),
		'right_wrist' : np.array([3,4,5]),
		'left_leg' : np.array([6,7,8]),
		'right_leg' : np.array([9,10,11])
	}

	def __init__(self, 
				 dataset_dir: str, 
				 subjects: list,
				 normalize: bool = False,
				 aggregation_window: int = 10,
				 sampling_frequency: int = 25,
				 **kwargs):
		
		self.dataset_dir = dataset_dir
		self.subjects = subjects
		self.normalize = normalize
		self.aggregation_window = aggregation_window
		self.sampling_frequency = sampling_frequency
		
		print(f"========= Building Batteryless Session Dataset =========")
		print(f"Subjects: {self.subjects}")

		# Reverse mapping to look up class indices by activity string name
		self.activity_to_idx = {v: k for k, v in self.ACTIVITY_MAPPING.items()}

		# 1. Load, parse, filter and segment data
		self.all_features, self.all_labels = self._load_and_split_data()
		
		# 2. Global Z-score Normalization 
		# (Saves mean/std from train mode, loads them for val and test modes)
		mean_path = os.path.join(dataset_dir, "training_mean.npy")
		std_path = os.path.join(dataset_dir, "training_std.npy")
		
		if os.path.exists(mean_path) and os.path.exists(std_path):
			self.mean = np.load(mean_path)
			self.std = np.load(std_path)
				
		if self.normalize:
			self.all_features = (self.all_features - self.mean) / (self.std + 1e-5)

		self.packet_timestamps = self.get_sensor_packets(self.all_features,self.sensor_channel_map)

		key = list(self.packet_timestamps.keys())[0]

		if len(self.packet_timestamps[key]) == 0:
			self.packet_size = 8
		else:
			self.packet_size = self.packet_timestamps[key][0][1] - self.packet_timestamps[key][0][0]

		# get the packet arrival points (end times)
		packet_arrival_times = {}
		for bp in self.packet_timestamps.keys():
			packet_arrival_times[bp] = self.packet_timestamps[bp][:,1] - 1

		# merge across body parts
		merged = []
		for bp, time_stamps in self.packet_timestamps.items():
			merged.extend([(time_stamp, bp) for time_stamp in time_stamps])
		merged.sort(key=lambda x: x[0][1])
		
		self.sorted_time_stamps = [time_stamp for time_stamp, bp in merged]
		self.packet_sources = [bp for at, bp in merged]
		
		# save the idx where each packet appears for each body part
		self.packet_source_idxs = {}
		for bp in self.packet_timestamps.keys():
			self.packet_source_idxs[bp] = np.array([idx for idx, value in enumerate(self.packet_sources) if value == bp])

		self.unique_packet_timestamps = np.unique(np.stack(self.sorted_time_stamps),axis=0)
		
		self.labels = self.all_labels[self.unique_packet_timestamps[:,1]-1].astype(int)

		self.all_features_per_bp = {}
		for bp_i, bp in enumerate(self.sensor_channel_map.keys()):
			bp_channels = self.sensor_channel_map[bp]
			self.all_features_per_bp[bp] = self.all_features[:,bp_channels]

	def _load_and_split_data(self):
		stacked_features = []
		stacked_labels = []
		
		activity_data_accumulator = {idx: [] for idx in self.ACTIVITY_MAPPING.keys()}
		
		for sub in self.subjects:
			subject_folder = os.path.join(self.dataset_dir, f"Subject_{sub}", "Session_2_batteryless")
			if not os.path.exists(subject_folder):
				print(f"Warning: Folder missing for Subject_{sub} at {subject_folder}. Skipping.")
				continue
				
			csv_files = glob.glob(os.path.join(subject_folder, "*.csv"))
			
			for file_path in csv_files:
				file_name = os.path.basename(file_path)
				
				parts = file_name.replace(".csv", "").split("_", 1)
				if len(parts) < 2:
					continue
				activity_name = parts[1]
				
				if activity_name not in self.activity_to_idx:
					continue
				class_idx = self.activity_to_idx[activity_name]
				
				df = pd.read_csv(file_path)
				
				# Sensor processing
				valid_cols = [col for col in df.columns if col.endswith(('_X', '_Y', '_Z'))]
				sensor_matrix = df[valid_cols].to_numpy()

				# Create a row of NaNs with the same number of columns
				nan_row = np.full((1, sensor_matrix.shape[1]), np.nan)

				# Stack them vertically
				sensor_matrix = np.vstack([sensor_matrix, nan_row])
				
				activity_data_accumulator[class_idx].append(sensor_matrix)
				
		# Split features based on requested execution split (Train, Val, or Test)
		for class_idx, data_content in activity_data_accumulator.items():
			sensor_list = data_content
				
			full_activity_array = np.concatenate(sensor_list, axis=0)
			
			selected_data = full_activity_array
				
			stacked_features.append(selected_data)
			stacked_labels.append(np.full((len(selected_data),), class_idx))
			
		return np.concatenate(stacked_features, axis=0), np.concatenate(stacked_labels, axis=0)

	def get_sensor_packets(self, data, sensor_channel_map):
		packet_dict = {}
		
		for body_part, channels in sensor_channel_map.items():
			# 1. We only need to look at the first channel for each sensor
			channel_idx = channels[0]
			series = data[:, channel_idx]
			
			# 2. Create a boolean array where True represents a valid number
			is_num = ~np.isnan(series)
			
			# Pad with False at the beginning and end to catch packets 
			# that start at index 0 or end at the very last index
			padded = np.concatenate(([False], is_num, [False]))
			
			# 3. Use np.diff to find transitions:
			# False -> True ( 1) : Packet Start
			# True  -> False (-1) : Packet End
			diff = np.diff(padded.astype(int))
			
			starts = np.where(diff == 1)[0]
			ends = np.where(diff == -1)[0]
			
			# 4. Stack them horizontally to get an (m x 2) array
			packets = np.column_stack((starts, ends))
			
			packet_dict[body_part] = packets
			
		return packet_dict

	def __getitem__(self, idx):
		# reference_packet_timestamp is likely [start_idx, arrival_time]
		reference_packet_timestamp = self.unique_packet_timestamps[idx]
		reference_at = reference_packet_timestamp[1]
		
		# Define your fixed aggregation window duration (e.g., 10.0 seconds or 5.0 seconds)
		window_size = self.aggregation_window * self.sampling_frequency
		window_start = reference_at - window_size
		# print(reference_packet_timestamp)
		
		packet_data = {}
		
		for bp in self.all_features_per_bp.keys():
			# Get all arrival timestamps for this body part
			# self.packet_timestamps[bp] shape is assumed to be [Num_Packets, 2] -> [start_idx, arrival_time]
			ats = self.packet_timestamps[bp][:, 1]
			
			# Find indices of ALL packets that arrived within the sliding window
			valid_packet_indices = ((ats > window_start) & (ats <= reference_at)).nonzero()[0]
			
			if len(valid_packet_indices) > 0:
				bp_packets = []
				bp_ages = []
				bp_arrival_times = []
				
				# Loop through all packets that fell into the window for this body part
				for p_idx in valid_packet_indices:
					st, en = self.packet_timestamps[bp][p_idx]
					arrival_time = self.packet_timestamps[bp][p_idx][1]
					
					# Age is how long ago this specific packet arrived relative to the window's end
					age = reference_at - arrival_time
					
					# Append data for this individual packet
					bp_packets.append(self.all_features_per_bp[bp][st:en])
					bp_ages.append(age)
					bp_arrival_times.append(arrival_time)
				
				# Convert list of arrays to standard numpy arrays or tensors
				# bp_packets shape will be [num_valid_packets, packet_size, 3]
				packet_data[bp] = {
					'data': np.array(bp_packets, dtype=np.float32), 
					'age': np.array(bp_ages, dtype=np.float32),
					'arrival_time': np.array(bp_arrival_times, dtype=np.float32)
				}
			else:
				# No packets arrived for this body part during the 10-second window
				# We return empty arrays with 0 packets so our custom collate_fn knows it's empty
				packet_data[bp] = {
					'data': np.empty((0, self.packet_size, 3), dtype=np.float32), 
					'age': np.empty((0,), dtype=np.float32),
					'arrival_time': np.empty((0,), dtype=np.float32)
				}
				
		label = torch.tensor(self.all_labels[reference_at]).long()

		return packet_data, label
	
	def __len__(self):
		return len(self.unique_packet_timestamps)


def load_har_dataloaders(train_subjects: list, test_subjects: list, **kwargs):
	"""
	Constructs PyTorch DataLoaders for LOSO cross-validation pipeline.
	"""
	# Create Train Dataset
	kwargs['subjects'] = train_subjects
	train_ds = SolHARDenseDataset(**kwargs, mode='train')
	# Create Validation Dataset (Re-uses same subjects, extracts tail ends)
	val_ds = SolHARDenseDataset(**kwargs, mode='val')
	# Create Test Dataset (Uses completely distinct cross-validation test subject list)
	kwargs['subjects'] = test_subjects
	test_ds = SolHARDenseDataset(**kwargs, mode='test')
	
	batch_size = kwargs['batch_size']
	train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
	val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
	test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, drop_last=False)
	
	return train_loader, val_loader, test_loader


def visualize_batch(dataset, num_samples=9):
	"""
	Plots a grid of random windows from the dataset showing X, Y, Z sensor signals.
	
	Parameters
	----------
	dataset: HumanActivityDataset
		The instantiated PyTorch dataset object.
	num_samples: int
		Number of windows to plot (best if it's a perfect square like 4, 9, or 16).
	"""
	# Calculate grid dimensions
	grid_size = int(math.ceil(math.sqrt(num_samples)))
	
	fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 10))
	fig.subplots_adjust(wspace=0.4, hspace=0.6)
	
	# Flatten axes array for easy looping
	axes = axes.flatten()
	
	# Pick random indices from the dataset
	random_indices = random.sample(range(len(dataset)), num_samples)
	
	for i, idx in enumerate(random_indices):
		# Fetch the window tensor and integer label
		window_tensor, label_tensor = dataset[idx]
		
		# Convert back to numpy for plotting
		window_data = window_tensor.numpy() # Shape: (window_size, num_channels)
		label_idx = int(label_tensor.item())
		activity_name = dataset.ACTIVITY_MAPPING[label_idx]
		
		ax = axes[i]
		x_axis = np.arange(window_data.shape[0])
		
		# If your dataset filtered columns, channels are usually in multiples of 3 (X, Y, Z)
		# We will plot the first available X, Y, Z triplet (e.g., Left Wrist)
		if window_data.shape[1] >= 3:
			ax.plot(x_axis, window_data[:, 0], label='X', color='crimson', alpha=0.8)
			ax.plot(x_axis, window_data[:, 1], label='Y', color='forestgreen', alpha=0.8)
			ax.plot(x_axis, window_data[:, 2], label='Z', color='royalblue', alpha=0.8)
		else:
			# Fallback if there are fewer channels than expected
			for ch in range(window_data.shape[1]):
				ax.plot(x_axis, window_data[:, ch], label=f'Ch {ch}')
				
		ax.set_title(f"Idx {idx}: {activity_name}", fontsize=10, fontweight='bold')
		ax.set_xlabel("Sample #", fontsize=8)
		ax.set_ylabel("Normalized Value", fontsize=8)
		ax.grid(True, linestyle='--', alpha=0.6)
		
		if i == 0:
			ax.legend(loc='upper right', fontsize=8)
			
	# Hide any unused subplots in the grid
	for j in range(i + 1, len(axes)):
		fig.delaxes(axes[j])
		
	plt.suptitle(f"Random Batch Visualization ({dataset.mode.upper()} Mode)", fontsize=14, fontweight='bold', y=0.95)
	plt.savefig("./batch.png")


if __name__ == '__main__':
	# Initialize your dataset
	train_dataset = SolHARDataset(
		dataset_dir="./raw_data", 
		subjects=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], 
		mode='train',
		window_size=25*5,
		normalize=False,
		include_energy=True
	)

	print(train_dataset.all_features.shape)
	print(train_dataset.all_labels.shape)
	print(train_dataset.all_energy.shape)

	# # Visualize 9 random windows from the training batch
	# visualize_batch(train_dataset, num_samples=16)