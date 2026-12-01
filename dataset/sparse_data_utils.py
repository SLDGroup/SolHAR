import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataset.dataset import SolHARDenseDataset, SolHARBatterylessDataset
from functools import partial
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
from energy_harvesting.batteryless_sensor import EnergyHarvestingSensor

class SparseHarDataset(Dataset):
	""" PyTorch Dataset class to work with sparse HAR data

	Parameters
	----------

	original_data: dict
		a dict of numpy arrays where each item is the 
		original raw data (L x C) for each body part.
		For example: {'torso' : np.ndarray(L x 3)}

	original_labels: np.ndarray
		numpy array of length L with labels for each sample

	packet_timestamps: dict
		a dict where the keys are the body parts and the
		values are N x 2 arrays with the start and end idx of each
		packet observed by the sensor
	"""

	def __init__(self,
				 original_data,
				 original_labels,
				 packet_timestamps,
				 aggregation_window,
				 sampling_frequency):
		
		self.original_data = original_data
		self.original_labels = original_labels
		self.packet_timestamps = packet_timestamps
		self.aggregation_window = aggregation_window
		self.sampling_frequency = sampling_frequency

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
		for bp in self.original_data.keys():
			self.packet_source_idxs[bp] = np.array([idx for idx, value in enumerate(self.packet_sources) if value == bp])

		self.unique_packet_timestamps = np.unique(np.stack(self.sorted_time_stamps),axis=0)
		

		self.labels = self.original_labels[self.unique_packet_timestamps[:,1]-1].astype(int)


	def __getitem__(self, idx):
		# reference_packet_timestamp is likely [start_idx, arrival_time]
		reference_packet_timestamp = self.unique_packet_timestamps[idx]
		reference_at = reference_packet_timestamp[1]
		
		# Define your fixed aggregation window duration (e.g., 10.0 seconds or 5.0 seconds)
		window_size = self.aggregation_window * self.sampling_frequency
		window_start = reference_at - window_size
		# print(reference_packet_timestamp)
		
		packet_data = {}
		
		for bp in self.original_data.keys():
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
					bp_packets.append(self.original_data[bp][st:en])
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
				
		label = torch.tensor(self.original_labels[reference_at]).long()

		return packet_data, label
	
	def __len__(self):
		return len(self.unique_packet_timestamps)
	


def universal_bag_collate_fn(batch,aggregation_window):
	"""
	Custom collate function for SparseHarDataset. 
	Flattens variable-length packets from multiple body parts and distinct windows 
	into a single continuous flat-list tensor.
	
	Parameters
	----------
	batch: list of tuples
		A list of length Batch_Size containing the outputs from __getitem__:
		[(packet_data_0, label_0), (packet_data_1, label_1), ...]
		
	Returns
	-------
	collated_packets: torch.Tensor
		Flat tensor of all valid packets in the batch. Shape: [Total_Packets_In_Batch, Packet_Size, 3]
	collated_indices: torch.Tensor
		1D mapping array mapping each packet to its respective window index. Shape: [Total_Packets_In_Batch]
	collated_labels: torch.Tensor
		The ground truth classification labels for each window. Shape: [Batch_Size]
	"""
	batch_packets = []
	batch_indices = []
	batch_labels = []
	
	# Loop through each window sample in the mini-batch
	for window_idx, (packet_data, label) in enumerate(batch):
		window_packets = []
		
		# Extract and stack all active packets across all body parts for this window
		for bp, bp_content in packet_data.items():
			data = bp_content['data']  # NumPy array shape: [num_valid_packets, packet_size, 3]
			
			# If this specific sensor channel captured data, convert and store it
			if data.shape[0] > 0: 
				window_packets.append(torch.from_numpy(data))
		
		# Concatenate all body part packets for THIS specific window sample
		# Shape: [Total_Window_Packets, Packet_Size, 3]
		combined_window_data = torch.cat(window_packets, dim=0) 
		
		num_packets_in_window = combined_window_data.size(0)
		
		# Append data payloads and their corresponding window labels
		batch_packets.append(combined_window_data)
		batch_labels.append(label)
		
		# Generate the tracking tracking breadcrumbs (window ID map) for this window's packets
		indices = torch.full((num_packets_in_window,), window_idx, dtype=torch.long)
		batch_indices.append(indices)
		
	# --- FLATTEN THE ENTIRE BATCH END-TO-END FOR THE GPU ---
	# Combines all separate windows into a single continuous sequence of packets
	collated_packets = torch.cat(batch_packets, dim=0)   # Shape: [Total_Packets_In_Batch, Packet_Size, 3]
	collated_indices = torch.cat(batch_indices, dim=0)   # Shape: [Total_Packets_In_Batch]
	collated_labels = torch.stack(batch_labels, dim=0)    # Shape: [Batch_Size]
	
	# Pack data components into a dictionary to keep a 2-element unpack structure
	data_dict = {
		'packets': collated_packets,
		'indices': collated_indices
	}
	
	return data_dict, collated_labels

	# return collated_packets, collated_indices, collated_labels


def load_sparse_har_dataloaders(train_subjects: list, test_subjects: list, debug: bool = False, held_out: bool = False, **kwargs):
	"""
	Constructs PyTorch DataLoaders for the Sparse/Asynchronous HAR cross-validation pipeline.
	Integrates the custom flat-list collate function to handle variable packet counts.
	"""

	collate_functions = {
			'sparseformer': universal_bag_collate_fn,
			'warpformer': collate_warpformer,
			'mtm': collate_mtm
		}

	if held_out:
		# 3. Create Test Dataset (Uses completely distinct cross-validation test subject list)
		kwargs['subjects'] = test_subjects
		test_ds = SolHARBatterylessDataset(**kwargs)
		test_loader = DataLoader(
			test_ds, 
			batch_size=kwargs['batch_size'], 
			shuffle=False, 
			drop_last=False,
			collate_fn=partial(collate_functions[kwargs['architecture']], aggregation_window=kwargs['aggregation_window'])
		)
		return test_loader
	else:

		batch_size = kwargs['batch_size']
		
		# 1. Create Train Dataset
		kwargs['subjects'] = train_subjects
		train_ds = SolHARDenseDataset(**kwargs, mode='train', include_energy=True)
		train_data_sequence = train_ds.all_features
		train_labels_sequence = train_ds.all_labels
		train_energy_sequence = train_ds.all_energy/1e6
		train_voltage_sequence = train_ds.all_voltage
		train_packet_idxs = {}
		per_bp_data_train = {}
		
		# 2. Create Validation Dataset (Re-uses same subjects, extracts middle/tail chunks)
		val_ds = SolHARDenseDataset(**kwargs, mode='val', include_energy=True)
		val_data_sequence = val_ds.all_features
		val_labels_sequence = val_ds.all_labels
		val_energy_sequence = val_ds.all_energy/1e6
		val_voltage_sequence = val_ds.all_voltage
		val_packet_idxs = {}
		per_bp_data_val = {}
		
		# 3. Create Test Dataset (Uses completely distinct cross-validation test subject list)
		kwargs['subjects'] = test_subjects
		test_ds = SolHARDenseDataset(**kwargs, mode='test', include_energy=True)
		test_data_sequence = test_ds.all_features
		test_labels_sequence = test_ds.all_labels
		test_energy_sequence = test_ds.all_energy/1e6
		test_voltage_sequence = test_ds.all_voltage

		test_packet_idxs = {}
		per_bp_data_test = {}

		sensor_channel_map = {
			'left_wrist' : np.array([0,1,2]),
			'right_wrist' : np.array([3,4,5]),
			'left_leg' : np.array([6,7,8]),
			'right_leg' : np.array([9,10,11])
		}

		ehs = EnergyHarvestingSensor(kwargs['packet_size'],
									kwargs['energy_loss'],
									kwargs['sample_frequency'],
									kwargs['max_energy'],
									kwargs['policy_frequency'],
									kwargs['init_energy'],
									kwargs['acquisition_thresh'],
									kwargs['packet_error_rate'],
									kwargs['seed'])

		# print("Sparse Data ===================")
		energy_traces = {}
		voltage_traces = {}
		for bp_i, bp in enumerate(sensor_channel_map.keys()):
			bp_channels = sensor_channel_map[bp]
			# print(f"BP: {bp} -->  {bp_channels}")
			per_bp_data_train[bp] = train_data_sequence[:,bp_channels]
			# print(f"train: {per_bp_data_train[bp].shape}")
			per_bp_data_val[bp] = val_data_sequence[:,bp_channels]
			# print(f"val: {per_bp_data_val[bp].shape}")
			per_bp_data_test[bp] = test_data_sequence[:,bp_channels]
			# print(f"test: {per_bp_data_test[bp].shape}")
			
			train_packet_idxs[bp] = ehs.sparsify_data(train_energy_sequence[:,bp_i],'opportunistic')
			# print(f"BP: {bp}, {train_packet_idxs[bp][:5,:]}")
			# print(ehs.e_trace[:90])
			# print(f"train: {train_packet_idxs[bp].shape}, {train_energy_sequence[:,bp_i].shape}")
			val_packet_idxs[bp] = ehs.sparsify_data(val_energy_sequence[:,bp_i],'opportunistic')
			# print(f"val: {val_packet_idxs[bp].shape}, {val_energy_sequence[:,bp_i].shape}")
			test_packet_idxs[bp] = ehs.sparsify_data(test_energy_sequence[:,bp_i],'opportunistic')
			# print(f"test: {test_packet_idxs[bp].shape}, {test_energy_sequence[:,bp_i].shape}")
			energy_traces[bp] = ehs.e_trace
			voltage_traces[bp] = test_voltage_sequence[:,bp_i]
		
		sparse_train_ds = SparseHarDataset(per_bp_data_train, train_labels_sequence, train_packet_idxs, kwargs['aggregation_window'], kwargs['sample_frequency'])
		sparse_val_ds = SparseHarDataset(per_bp_data_val, val_labels_sequence, val_packet_idxs, kwargs['aggregation_window'], kwargs['sample_frequency'])
		sparse_test_ds = SparseHarDataset(per_bp_data_test, test_labels_sequence, test_packet_idxs, kwargs['aggregation_window'], kwargs['sample_frequency'])
		# print(len(sparse_train_ds))
		# breakpoint()
		
		# --- CRITICAL STEP: INTEGRATE CUSTOM COLLATE ---
		# We pass our universal_bag_collate_fn to the loaders. 
		# This prevents PyTorch from attempting to stack the irregular window structures natively.
		
		train_loader = DataLoader(
			sparse_train_ds, 
			batch_size=batch_size, 
			shuffle=True, 
			drop_last=True,
			collate_fn=partial(collate_functions[kwargs['architecture']], aggregation_window=kwargs['aggregation_window'])
		)
		
		val_loader = DataLoader(
			sparse_val_ds, 
			batch_size=batch_size, 
			shuffle=False, 
			drop_last=False,
			collate_fn=partial(collate_functions[kwargs['architecture']], aggregation_window=kwargs['aggregation_window'])
		)
		
		# Large evaluation batch size for speed since flattening optimizes memory usage
		test_loader = DataLoader(
			sparse_test_ds, 
			batch_size=batch_size, 
			shuffle=False, 
			drop_last=False,
			collate_fn=partial(collate_functions[kwargs['architecture']], aggregation_window=kwargs['aggregation_window'])
		)

		if debug == True:
			return train_loader, val_loader, test_loader, energy_traces, voltage_traces
		else:
			return train_loader, val_loader, test_loader

def plot_sparse_by_body_part(dataset, idx=0):
	"""
	Plots sparse, asynchronous packets for a single dataset item.
	Each body part gets its own subplot, showing X, Y, and Z channels 
	mapped to their true absolute arrival times.
	"""
	packet_data, label = dataset[idx]
	activity_name = SolHARDenseDataset.ACTIVITY_MAPPING[label.item()]
	
	# Get all active or expected body parts to determine subplot count
	body_parts = list(packet_data.keys())
	num_bps = len(body_parts)
	
	# Set up subplots: 1 row per body part, sharing the same X-axis timeline
	fig, axes = plt.subplots(num_bps, 1, figsize=(12, 2.5 * num_bps), sharex=True)
	
	# Ensure axes is an iterable array even if there's only 1 body part
	if num_bps == 1:
		axes = [axes]
		
	channel_colors = ['crimson', 'forestgreen', 'royalblue']
	channel_labels = ['X', 'Y', 'Z']
	
	for i, bp in enumerate(body_parts):
		ax = axes[i]
		content = packet_data[bp]
		data = content['data']                  # Shape: [num_packets, packet_size, 3]
		arrival_times = content['arrival_time']  # Shape: [num_packets]
		
		ax.set_title(f"Sensor Location: {bp.replace('_', ' ').title()}", fontsize=11, fontweight='bold', loc='left')
		ax.set_ylabel("Accel Value", fontsize=9)
		ax.grid(True, linestyle='--', alpha=0.5)
		
		if data.shape[0] == 0:
			# Visual indicator that the sensor was completely dead/starved during this window
			ax.text(0.5, 0.5, "No Packets Transmitted (Energy Starved)", 
					transform=ax.transAxes, ha='center', va='center', color='gray', style='italic')
			continue
			
		num_packets, packet_size, _ = data.shape
		
		# Plot each packet in this specific body part subplot
		for p in range(num_packets):
			packet_payload = data[p]  # Shape: [packet_size, 3]
			arrival_t = arrival_times[p]
			
			# Reconstruct the absolute sample index timeline for this packet
			x_axis = np.arange(arrival_t - packet_size, arrival_t)
			
			for c in range(3):
				# Only give a label to the very first channel line of the plot for a clean legend
				lbl = channel_labels[c] if (p == 0) else ""
				ax.plot(x_axis, packet_payload[:, c], color=channel_colors[c], label=lbl, alpha=0.8)
		
		# Add a legend to the subplot to distinguish X, Y, Z
		ax.legend(loc='upper right', fontsize=8)

	# Label the shared bottom X-axis
	axes[-1].set_xlabel("Absolute Sample Index (Timeline)", fontsize=10)
	
	plt.suptitle(f"Sparse Asynchronous Window (Idx {idx}) | Activity: {activity_name.upper()}", 
				 fontsize=14, fontweight='bold', y=0.98)
	
	plt.tight_layout()
	plt.savefig("sparse_body_parts.png")


def collate_warpformer(batch, aggregation_window):
	"""
	Collates a batch of packet dictionaries by reconstructing sample-level 
	timestamps from packet 'age' and unrolling them onto a global timeline.
	
	Args:
		batch: List of tuples from Dataset: (packet_data_dict, label)
		body_parts_list: List of the 4 body part keys in a fixed order
	"""
	body_parts_list = ['left_wrist','right_wrist','left_leg','right_leg']

	batch_tensors = []
	batch_labels = []
	
	# Constants based on hardware configuration
	fs = 25.0
	ts = 1.0 / fs         # 0.04 seconds (40ms)
	packet_len = 8
	window_duration = aggregation_window
	
	# Offsets to step BACKWARDS from the last sample (index 7) to the first (index 0)
	# Generates: [0.28, 0.24, 0.20, 0.16, 0.12, 0.08, 0.04, 0.00]
	time_offsets = np.arange(packet_len - 1, -1, -1) * ts
	
	for packet_data, label in batch:
		all_events = {}  # Map: rounded_timestamp -> {channel_idx: value}
		
		for bp_idx, bp in enumerate(body_parts_list):
			base_ch = bp_idx * 3  # Base index for X, Y, Z channels
			
			# Skip if this body part sent zero packets during this window
			if bp not in packet_data or len(packet_data[bp]['age']) == 0:
				continue
				
			ages = np.array(packet_data[bp]['age'], dtype=np.float32)     # Shape: (num_packets,)
			bp_data = np.array(packet_data[bp]['data'], dtype=np.float32)  # Shape: (num_packets, 8, 3)
			
			# 1. Compute the arrival time of the last sample in each packet
			packet_arrival_times = window_duration - (ages / fs)  # Shape: (num_packets,)
			
			# 2. Reconstruct sample-level timelines via broadcasting
			# (num_packets, 1) - (1, 8) -> Shape: (num_packets, 8)
			sample_times = packet_arrival_times[:, None] - time_offsets[None, :]
			
			# 3. Flatten arrays to loop through individual samples
			flat_data = bp_data.reshape(-1, 3)
			flat_times = sample_times.flatten()
			
			# 4. Register each sample point into the global timeline
			for i in range(len(flat_times)):
				# Rounding to 4 decimal places prevents tiny floating-point precision 
				# mismatches from separating samples meant to share the same row.
				t = round(float(flat_times[i]), 4)
				
				if t not in all_events:
					all_events[t] = {}
				
				all_events[t][base_ch + 0] = float(flat_data[i, 0])  # X axis
				all_events[t][base_ch + 1] = float(flat_data[i, 1])  # Y axis
				all_events[t][base_ch + 2] = float(flat_data[i, 2])  # Z axis

		# 5. Sort the unified global timeline
		sorted_timestamps = sorted(list(all_events.keys()))
		L = len(sorted_timestamps)
		
		if L == 0:
			sorted_timestamps = [0.0]
			L = 1
			all_events[0.0] = {}

		# 6. Allocate empty arrays for Warpformer
		X_val = np.zeros((L, 12), dtype=np.float32)
		X_mask = np.zeros((L, 12), dtype=np.float32)
		X_time = np.array(sorted_timestamps, dtype=np.float32).reshape(-1, 1)
		
		# 7. Fill the matrix grid
		for row_idx, t in enumerate(sorted_timestamps):
			for ch_idx, val in all_events[t].items():
				X_val[row_idx, ch_idx] = val
				X_mask[row_idx, ch_idx] = 1.0  # Flip observation mask
				
		# Stack into Warpformer schema: [12 Values, 12 Masks, 1 Timestamp]
		sample_combined = np.hstack([X_val, X_mask, X_time])
		batch_tensors.append(torch.tensor(sample_combined, dtype=torch.float32))
		
		if isinstance(label, torch.Tensor):
			batch_labels.append(label)
		else:
			batch_labels.append(torch.tensor(label))
		
	# 8. Pad varying sequence lengths across the batch
	padded_batch = torch.nn.utils.rnn.pad_sequence(batch_tensors, batch_first=True, padding_value=0.0)
	final_labels = torch.stack(batch_labels)
	
	return padded_batch, final_labels

def collate_mtm(batch,aggregation_window):
	"""
	Collates a batch of sparse packet data into the structure expected by MTM.
	Time values are mapped to integer steps relative to a 250-timestep max window.
	
	Returns:
		tuple: (data_dict, final_labels)
			data_dict contains:
				'padded': [Batch, Length, Channels] -> Sensor values
				'mask': [Batch, Length, Channels] -> Mask (True for missing/padded)
				't': [Batch, Length] -> Quantized sample-relative time step indices (int64)
				'static': [Batch, 0] -> Empty static vector placeholder
				'uid': List of strings -> Unique item identifiers
			final_labels: [Batch] -> Target labels
	"""
	body_parts_list = ['left_wrist', 'right_wrist', 'left_leg', 'right_leg']
	
	# Base Constants 
	fs = 25.0
	ts = 1.0 / fs
	packet_len = 8
	window_duration = aggregation_window + packet_len/fs
	time_offsets = np.arange(packet_len - 1, -1, -1) * ts
	
	batch_x = []
	batch_mask = []
	batch_t = []
	batch_labels = []
	uids = []
	
	for idx, (packet_data, label) in enumerate(batch):
		all_events = {}  # Map: rounded_timestamp -> {channel_idx: value}
		
		for bp_idx, bp in enumerate(body_parts_list):
			base_ch = bp_idx * 3
			
			if bp not in packet_data or len(packet_data[bp]['age']) == 0:
				continue
				
			ages = np.array(packet_data[bp]['age'], dtype=np.float32)
			bp_data = np.array(packet_data[bp]['data'], dtype=np.float32)
			
			# Reconstruct timelines (0.0 to 10.0 seconds)
			packet_arrival_times = window_duration - (ages / fs)
			sample_times = packet_arrival_times[:, None] - time_offsets[None, :]
			
			flat_data = bp_data.reshape(-1, 3)
			flat_times = sample_times.flatten()
			
			for i in range(len(flat_times)):
				t_val = round(float(flat_times[i]), 4)
				if t_val not in all_events:
					all_events[t_val] = {}
				
				all_events[t_val][base_ch + 0] = float(flat_data[i, 0])
				all_events[t_val][base_ch + 1] = float(flat_data[i, 1])
				all_events[t_val][base_ch + 2] = float(flat_data[i, 2])
		
		sorted_timestamps = sorted(list(all_events.keys()))
		L = len(sorted_timestamps)
		
		if L == 0:
			sorted_timestamps = [0.0]
			L = 1
			all_events[0.0] = {}
			
		# Allocate sample matrices
		X_val = np.zeros((L, 12), dtype=np.float32)
		# MTM treats True (1.0) as missing/padded, False (0.0) as observed[cite: 3, 4]
		X_mask = np.ones((L, 12), dtype=np.float32) 
		
		sample_time_indices = []
		
		for row_idx, t_val in enumerate(sorted_timestamps):
			for ch_idx, val in all_events[t_val].items():
				X_val[row_idx, ch_idx] = val
				X_mask[row_idx, ch_idx] = 0.0  # 0.0 means Observed in MTM
			
			# Convert 0.0 - 10.0s time domain to an absolute 0 - 250 integer timestamp step
			t_idx = int(round(t_val / ts))
			# Clip step indexing to a max of 250 rows to prevent any rounding edge anomalies
			t_idx = min(t_idx, int(window_duration*fs+packet_len))
			# if t_idx < 0:
			# 	print("ERROR NEGATIVE INDEX")
			# 	print(t_idx)
			# 	print(t_val)
			# 	print(time_offsets)
			sample_time_indices.append(t_idx)
				
		batch_x.append(torch.tensor(X_val, dtype=torch.float32))
		batch_mask.append(torch.tensor(X_mask, dtype=torch.float32))
		
		# Must be torch.long (int64) for MTM embedding indexing parameters[cite: 6]
		batch_t.append(torch.tensor(sample_time_indices, dtype=torch.long))
		
		if isinstance(label, torch.Tensor):
			batch_labels.append(label)
		else:
			batch_labels.append(torch.tensor(label))
			
		uids.append(f"sample_{idx}")

	# Pad everything along the sequence dimension
	padded_x = torch.nn.utils.rnn.pad_sequence(batch_x, batch_first=True, padding_value=0.0)
	# Mask padding gets filled with 1.0 (True) to signify unobserved steps to the attention layers[cite: 3, 4]
	padded_mask = torch.nn.utils.rnn.pad_sequence(batch_mask, batch_first=True, padding_value=1.0)
	# Time sequences are padded with 0. (MTM handles 0 or negative via embeddings gracefully)[cite: 4, 6]
	padded_t = torch.nn.utils.rnn.pad_sequence(batch_t, batch_first=True, padding_value=0)
	
	final_labels = torch.stack(batch_labels)
	
	# Generate the empty static array placeholder matching batch size (d_static = 0)[cite: 9]
	x_static = torch.zeros((len(batch), 0), dtype=torch.float32)
	
	# Cast mask to boolean as enforced by MTM's internal operations[cite: 3, 4]
	padded_mask = padded_mask.to(torch.bool)

	data_dict = {
		'padded': padded_x, 
		'mask': padded_mask, 
		't': padded_t, 
		'static': x_static, 
		'uid': uids
	}
	
	return data_dict, final_labels


if __name__ == '__main__':
	from utils.setup_funcs import PROJECT_ROOT, MODEL_ROOT, DATA_ROOT, init_logger, init_seeds

	kwargs = {
		'val_frac': 0.1,
		'packet_size': 8,
		'energy_loss': 7.5e-6,
		'sample_frequency': 25,
		'max_energy': 539e-6,
		'policy_frequency': 25,
		'init_energy': 0,#35e-6,
		'acquisition_thresh': 55e-6,
		'aggregation_window': 10,
		'dataset_dir': DATA_ROOT['solhar'],
		'subjects': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
		'normalize': False,
		'batch_size': 4
	}

	tr, val, test = load_sparse_har_dataloaders([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],[1],**kwargs)
	# sparse_train_ds = tr.dataset
	# plot_sparse_by_body_part(sparse_train_ds, idx=120)
	
	b = next(iter(tr))
	print(b[0].shape)
	print(b[1].shape)
	print(b[2].shape)