import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import pickle
from pathlib import Path

from models.model_builder import model_builder
from dataset.dataset import SolHARDenseDataset, load_har_dataloaders
from dataset.sparse_data_utils import SparseHarDataset, load_sparse_har_dataloaders
from experiments.train import train, validate, validate_with_predictions
from utils.setup_funcs import PROJECT_ROOT, MODEL_ROOT, DATA_ROOT, init_logger, init_seeds
# from utils.parse_results import get_results

def get_args():
	parser = argparse.ArgumentParser(
			description="Dataset and model arguments for training HAR classifiers",
			formatter_class=argparse.ArgumentDefaultsHelpFormatter
		)
	parser.add_argument("--logging_prefix", default="logfile", type=str, help="name for this training session")
	parser.add_argument('--subjects', default=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15], nargs='+', type=int, help='List of subjects')
	parser.add_argument("--architecture",default="sparseformer",type=str,choices=["sparseformer","warpformer","mtm"],help="Sparse HAR architecturesc")
	parser.add_argument("--seed", default=0, type=int, help="seed for experiment")
	parser.add_argument("--val_frac", default=0.1, type=float, help="fraction of training data for validation")
	parser.add_argument("--window_size", default=8, type=int, help="sliding window size")
	parser.add_argument("--overlap_frac", default=0.5, type=float, help="fraction of window to overlap")
	parser.add_argument("--batch_size", default=128, type=int, help="training batch size")
	parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
	parser.add_argument("--epochs", default=50, type=int, help="training epochs")
	parser.add_argument("--ese", default=10, type=int, help="early stopping epochs")
	parser.add_argument("--log_freq", default=200, type=int, help="after how many batches to log")

	parser.add_argument("--energy_loss", default=7.5e-6, type=float, help="Idle + Policy energy consumption")
	parser.add_argument("--packet_size", default=8, type=int, help="samples in a packet")
	parser.add_argument("--sample_frequency", default=25, type=int, help="sampling frequency of data")
	parser.add_argument("--max_energy", default=539e-6, type=int, help="max energy stored by sensor")
	parser.add_argument("--init_energy", default=0, type=int, help="energy required on startup")
	parser.add_argument("--policy_frequency", default=2, type=int, help="how often to execute policy in Hz")
	parser.add_argument("--packet_error_rate", default=0.33, type=float, help="fraction of packets missed")
	parser.add_argument("--acquisition_thresh", default=55e-6, type=int, help="cost of data acquisition")
	parser.add_argument("--aggregation_window", default=10, type=int, help="seconds of data to consider")

	args = parser.parse_args()

	return args


def train_LOOCV(**kwargs):
	""" Trains N models for Leave One Subject Out Cross Validation

		Parameters
		----------
		
		**kwargs:
			parameters used for the dataset (e.g. batch_size, body parts, subjects, etc.)

		Returns
		-------
	"""

	subjects = kwargs['subjects']
	logging_prefix = kwargs['logging_prefix']
	seed = kwargs['seed']

	# setup the session
	logger = init_logger(f"{logging_prefix}/train_log_seed{seed}")
	init_seeds(seed)

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	kwargs['device'] = device

	results_table = {subject: None for subject in subjects}

	for subject_i, subject in enumerate(subjects):
		train_subjects = subjects[:subject_i] + subjects[subject_i+1:]
		test_subjects = [subjects[subject_i]]

		logger.info(f"Train Group: {train_subjects} --> Test Group: {test_subjects}")

		# create the dataset
		kwargs['dataset_dir'] = DATA_ROOT['solhar']
		kwargs['normalize'] = False
		train_loader,val_loader,test_loader = load_sparse_har_dataloaders(train_subjects=train_subjects, test_subjects=test_subjects, **kwargs)
	
		logger.info(f"Train Samples: {len(train_loader.dataset)}")
		logger.info(f"Val Samples: {len(val_loader.dataset)}")
		logger.info(f"Test Samples: {len(test_loader.dataset)}")

		# init training parameters
		model = model_builder(**kwargs)
		kwargs['model'] = model
		kwargs['loss_fn'] = nn.CrossEntropyLoss()
		kwargs['optimizer'] = torch.optim.Adam(model.parameters(),lr=kwargs['lr'])
		kwargs['train_logname'] = f"{logging_prefix}/{test_subjects}_seed{seed}"
		kwargs['device'] = device
		kwargs['train_loader'] = train_loader
		kwargs['val_loader'] = val_loader
		kwargs['logger'] = logger
		kwargs['lr_scheduler'] = torch.optim.lr_scheduler.CosineAnnealingLR(kwargs['optimizer'],kwargs['epochs'])

		# load the model if already trained
		ckpt_path = os.path.join(MODEL_ROOT,f"saved_data/checkpoints/",f"{kwargs['train_logname']}.pth")
		if os.path.exists(ckpt_path):
			model.load_state_dict(torch.load(ckpt_path)['model_state_dict'])
		else:
			# otherwise train the model
			train(**kwargs)
		
		# load the one with the best validation accuracy and evaluate on test set
		model.load_state_dict(torch.load(ckpt_path)['model_state_dict'])

		# Extract 1D prediction arrays
		test_acc_emulated, test_f1_emulated, test_loss, true_labels, pred_labels = validate_with_predictions(
			model, test_loader, device, kwargs['loss_fn']
		)
		
		logger.info(f"Subject {subject} -> Test F1 (Emulated Batteryless): {test_f1_emulated:.4f}, Test Acc: {test_acc_emulated:.4f}")
		logger.info("==========================================\n\n")
		results_table[subject] = (test_f1_emulated, test_acc_emulated)

		# --- SAVE LEAN INFERENCE PAYLOAD ---
		pred_dir = Path(MODEL_ROOT) / "saved_data/predictions" / logging_prefix
		pred_dir.mkdir(parents=True, exist_ok=True)
		
		output_payload = {
			'subject': subject,
			'seed': seed,
			'true_labels': true_labels,  # NumPy array shape: (N_samples,)
			'pred_labels': pred_labels,  # NumPy array shape: (N_samples,)
		}
		
		payload_path = pred_dir / f"subj_{subject}_seed_{seed}_preds_emulated.pt"
		torch.save(output_payload, payload_path)
		logger.info(f"Saved inference predictions to: {payload_path}")



		# ============================= Held Out Test Set on real batteryless data
		held_out_test_loader = load_sparse_har_dataloaders(train_subjects=train_subjects, test_subjects=test_subjects, held_out=True, **kwargs)

		# Extract 1D prediction arrays
		test_acc, test_f1, test_loss, true_labels, pred_labels = validate_with_predictions(
			model, held_out_test_loader, device, kwargs['loss_fn']
		)
		
		logger.info(f"Subject {subject} -> Test F1 (Real Batteryless): {test_f1:.4f}, Test Acc: {test_acc:.4f}")
		logger.info("==========================================\n\n")
		results_table[subject] = (test_f1_emulated, test_acc_emulated, test_f1, test_acc)

		# --- SAVE LEAN INFERENCE PAYLOAD ---
		pred_dir = Path(MODEL_ROOT) / "saved_data/predictions" / logging_prefix
		pred_dir.mkdir(parents=True, exist_ok=True)
		
		output_payload = {
			'subject': subject,
			'seed': seed,
			'true_labels': true_labels,  # NumPy array shape: (N_samples,)
			'pred_labels': pred_labels,  # NumPy array shape: (N_samples,)
		}
		
		payload_path = pred_dir / f"subj_{subject}_seed_{seed}_preds_real.pt"
		torch.save(output_payload, payload_path)
		logger.info(f"Saved inference predictions to: {payload_path}")


	logger.info(f"Results: {results_table}")
	# create parent directories if needed
	kwargs['train_logname'] = os.path.join(logging_prefix,f"results_seed{seed}")
	path_items = kwargs['train_logname'].split("/")
	if  len(path_items) > 1:
		Path(os.path.join(MODEL_ROOT,"saved_data/results",*path_items[:-1])).mkdir(parents=True, exist_ok=True)

	with open(os.path.join(MODEL_ROOT,"saved_data/results",kwargs['train_logname']+".pickle"), 'wb') as file:
		pickle.dump(results_table, file)

if __name__ == '__main__':

	args = get_args()
	args = vars(args)

	# organize logs by architecture
	args['logging_prefix'] = os.path.join(args['architecture'],args['logging_prefix'])

	train_LOOCV(**args)
	
	