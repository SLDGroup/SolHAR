import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class EnergyHarvestingSensor():
	""" Class to produce sparse data from HAR sensor signals

	Parameters
	----------

	packet_size: int
		the number of samples per data transmission

	energy_loss: float
		energy consumed per second (power) to stay "ON" --> cost to run policy and sleep (uJ/second or uW)
	
	sample_frequency: int
		samples per second of accelerometer data

	max_energy: float
		max energy that can be stored by sensor (uJ)

	policy_frequency: int
		times per second to run the policy (Hz)

	init_energy: int
		energy required to start the sensor after dying (uJ)

	"""

	def __init__(self,
				 packet_size: int,
				 energy_loss: float,
				 sample_frequency: int,
				 max_energy: float = 539e-6, # uJ
				 policy_frequency: int = 2, # Hz
				 init_energy: int = 35, # uJ
				 acquisition_thresh: int = 50, # uJ
				 packet_error_rate: float = 0.33,
				 seed = 0
				 ):
		
		np.random.seed(seed)
		self.packet_size = packet_size
		self.energy_loss = energy_loss
		self.FS = sample_frequency
		self.MAX_E = max_energy
		self.init_energy = init_energy
		self.acquisition_thresh = acquisition_thresh
		self.packet_error_rate = packet_error_rate

		# helpful constants
		self.dt = 1/sample_frequency # time step (in seconds)
		self.LOSS_PER_SAMPLE = self.dt*self.energy_loss # energy usage to stay ON (uJ/sample)
		self.policy_period = int(sample_frequency / policy_frequency) # number of time steps to execute policy

		# assume a linear energy usage over the course of a packet
		# i.e., the quantity thresh/packet_size is used per sample. 
		# Ex: suppose packet size is 5 samples and thresh is 10uJ --> 2uJ per sample used
		# time step k ->	0	1	2	3	4	5	....
		# sample      ->		s1  s2  s3  s4  s5	....
		self.linear_usage = np.linspace(0,self.acquisition_thresh,self.packet_size+1)[1:]

		# provide a small margin to avoid turning off right after sending
		self.MARGIN = 0 #5*self.LEAKAGE_PER_SAMPLE


	def send_packet(self, k):
		""" Alters the harvester state accordingly when want to send a packet.
		If insufficient energy is available, the time index just increments

		Parameters
		----------

		k: int
			the time index

		Returns
		-------

		k: int
			the time index

		"""
		# Check if have sufficient energy to send
		if ((k % self.policy_period) == 0) and (self.e_trace[k] >= self.acquisition_thresh + self.MARGIN + self.need_to_init*self.init_energy):
			if self.need_to_init == 1:
				self.need_to_init = 0
				usage_factor = (self.acquisition_thresh + self.init_energy) / self.acquisition_thresh
			else:
				usage_factor = 1
			# we are within one packet of the end of the data
			if k + self.packet_size + 1 >= len(self.e_trace):
				self.valid[k+1:] = 1
				self.e_trace[k+1:] = (-self.linear_usage[:len(self.e_trace)-k-1]*usage_factor + np.cumsum(self.energy_harvesting_trace[k:-1])) + self.e_trace[k]
				k = len(self.e_trace)
			else:
				# once thresh is reached, we start sampling on the next sample
				if np.random.random() > self.packet_error_rate:
					self.valid[k+1:k+1+self.packet_size] = 1 # only acquire if packet successfully received

				# we apply linear energy usage for each sample and get harvested amount each step
				self.e_trace[k+1:k+1+self.packet_size] = (-self.linear_usage[:]*usage_factor + np.cumsum(self.energy_harvesting_trace[k:k+self.packet_size])) + self.e_trace[k]
				# print(self.e_trace[k])
				# print(self.e_trace[k+1:k+1+self.packet_size])
				# print(self.linear_usage[:]*usage_factor)
				# print(self.energy_harvesting_trace[k:k+self.packet_size])
				# exit()
				
				k += (self.packet_size+1)
			self.last_sent_idx = k
			
		else: # otherwise, move forward one time step
			k += 1

		return k

	def obtain_packets(self):
		# get the transition points of the masked data to see where packets start and end
		og_data = self.valid
		rolled_data = np.roll(og_data, 1)
		rolled_data[0] = np.nan # in case we end halfway through a valid packet
		nan_to_num_transition_indices = np.where(~np.isnan(og_data) & np.isnan(rolled_data))[0] # arrival idxs
		num_to_nan_transition_indices = np.where(np.isnan(og_data) & ~np.isnan(rolled_data))[0] # ending idxs
		if len(num_to_nan_transition_indices) < len(nan_to_num_transition_indices):
			nan_to_num_transition_indices = nan_to_num_transition_indices[:-1]
		
		packet_idxs = np.stack([nan_to_num_transition_indices, num_to_nan_transition_indices]).T

		return packet_idxs
		

	def sparsify_data(self,
				      energy_harvesting_trace: np.ndarray,
					  policy: str):
		""" Given the policy, obtain sparse packet idxs

		Parameters
		----------

		
		"""

		# amount of energy harvested per sample (uJ/sample)
		self.energy_harvesting_trace = energy_harvesting_trace

		# energy level
		self.e_trace = np.zeros(len(self.energy_harvesting_trace))

		# create a mask of seen and unseen data
		self.valid = np.empty(len(self.e_trace))
		self.valid[:] = np.nan
		
		# initialize the energy harvesting parameters
		self.last_sent_idx = 0
		self.need_to_init = 1 # on first transmission after dying, need to init, add offset to thresh

		# energy starts from 0 at time step 0 so simulate from timestep 1
		k = 1

		# this is a special case
		if "unconstrained" in policy:
			stride = int(policy.split("_")[1])
			start_idxs = np.arange(0,len(self.e_trace)-self.packet_size,stride)
			end_idxs = start_idxs + self.packet_size
			self.packet_idxs = np.stack([start_idxs, end_idxs]).T
			return self.packet_idxs

		# if policy == "opportunistic":
		# 	self.theta_power = 0
		# 	self.theta_energy = 0
			
		# elif "conservative" in policy:
		# 	args = policy.split("_")
		# 	self.theta_energy, self.theta_power = float(args[1]), float(args[2])

		# -------------- start policy --------------

		# iterate over energy values
		while k < len(self.e_trace):
			# update energy state
			self.e_trace[k] = self.e_trace[k-1] + self.energy_harvesting_trace[k-1] - self.LOSS_PER_SAMPLE

			# saturate if exceed max or becomes negative
			if self.e_trace[k] > self.MAX_E:
				self.e_trace[k] = self.MAX_E
			elif self.e_trace[k] < 0: # device died
				self.e_trace[k] = 0
				self.last_sent_idx = k # reset parameter
				self.need_to_init = 1

			k = self.send_packet(k)

		self.packet_idxs = self.obtain_packets()
		return self.packet_idxs
		

if __name__ == '__main__':
	eh = EnergyHarvester()
	ehs = EnergyHarvestingSensor(eh,
							  	 8,
								 6.6e-6,
								 25,
								 200e-6)
	# load har datasets and then just retrieve the preprocessed raw data
	# then do gen test sequence from it
