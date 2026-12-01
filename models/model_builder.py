'''
code basd on https://github.com/teco-kit/ISWC22-HAR
'''

import yaml
import os
import torch

from models.Attend import AttendDiscriminate
from models.ConvLstm import DeepConvLSTM
from models.TinyHAR import TinyHAR_Model
from models.Transformer import SparseHARTransformer
from models.sparse_wrappers import SparseTransformerModel, WarpformerModel, MTMModel
from models.warpformer.Models import Classifier as WF_classifier, Hie_Encoder as WF_encoder
from models.mtm.mtm import MTM
from models.convtran.model import ConvTran
from utils.setup_funcs import PROJECT_ROOT, MODEL_ROOT

def model_builder(**kwargs):
    """ Initializes the specified architecture

		Parameters
		----------
		
		**kwargs:
			has dataset and training specific parameters (e.g. number of classes and input channels)

		Returns
		-------

        model: nn.Module
            the initialized model
	"""

    architecture = kwargs['architecture']
    num_channels = 3*4 # 3 channels for each of 4 sensors
    num_classes = 9

    config_file = open(os.path.join(PROJECT_ROOT,'models','model_configs.yaml'), mode='r')

    if architecture == 'attend':
        config = yaml.load(config_file, Loader=yaml.FullLoader)["attend"]
        model = AttendDiscriminate(input_dim=num_channels,**config,num_class=num_classes)
        return model
    elif architecture == 'convlstm':
        config = yaml.load(config_file, Loader=yaml.FullLoader)["convlstm"]
        model = DeepConvLSTM(input_shape=(1,1,kwargs['window_size'],num_channels),nb_classes=num_classes,**config)
        return model
    elif architecture == 'tinyhar':
        config = yaml.load(config_file, Loader=yaml.FullLoader)["tinyhar"]
        model = TinyHAR_Model(input_shape=(1,1,kwargs['window_size'],num_channels),number_class=num_classes,**config)
        return model
    elif architecture == 'convtran':
        config = {
            'Data_shape': [None,num_channels,kwargs['window_size']],
            'emb_size': 64,
            'num_heads': 8,
            'dim_ff': 64,
            'dropout': 0.1,
            'Fix_pos_encode': 'tAPE',
            'Rel_pos_encode': 'eRPE'
        }
        model = ConvTran(config, num_classes)
        return model
    elif architecture == 'sparseformer':
        device = kwargs['device']
        model = SparseHARTransformer(num_classes=num_classes)
        return SparseTransformerModel(model, device, packet_size=kwargs.get('packet_size', 8))
    elif architecture == 'warpformer':
        device = kwargs['device']

        class WarpformerConfig:
            def __init__(self):
                # Hardware & Dataset Settings
                self.num_types = 12       # 4 body parts * 3 axes (X, Y, Z)
                self.device = device
                # Architecture Hyperparameters
                self.d_model = 16         
                self.d_inner_hid = 16     
                self.d_k = 8              
                self.d_v = 8              
                self.n_head = 4           
                self.n_layers = 2         
                self.dropout = 0.1        
                
                self.warp_num = [0, 50, 10]
                self.full_attn = True
                self.hourly = False
                self.only_down = False
                self.warpfunc = 'l2'
                self.warpact = 'relu'
                self.nonneg_trans = 'sigmoid'
                self.input_only = False
                self.dec_only = False
                self.remove_rep = None

                self.task = None
                self.n_classes = 9

        # 1. Initialize configuration and models
        opt = WarpformerConfig()

        encoder = WF_encoder(
            opt=opt,
            num_types=opt.num_types,
            d_model=opt.d_model,
            d_inner=opt.d_inner_hid,
            n_layers=opt.n_layers,
            n_head=opt.n_head,
            d_k=opt.d_k,
            d_v=opt.d_v,
            dropout=opt.dropout
        ).to(opt.device)

        classifier = WF_classifier(opt.d_model, opt.num_types, opt.n_classes).to(opt.device)

        model = WarpformerModel(encoder, classifier, device, sample_frequency=kwargs.get('sample_frequency', 25))
        return model
    
    elif architecture == 'mtm':
        device = kwargs['device']

        # 1. Define your dataset/task specific dimensions
        NUM_CHANNELS = 12       # 4 body parts * 3 axes (X, Y, Z)
        NUM_CLASSES = 9         # Set this to the number of target activities in your dataset
        STATIC_DIM = 0          # No static metadata vectors

        # 2. Configure hyper-parameters (Adopted from the PAM/P12 benchmarks in mtm_clsf_config.py)
        ratios = [5, 5, 5]      # Downsampling factor per multi-scale stage
        d_model = 16            # Hidden dimension size of token embeddings
        r_hid = 4               # MLP expansion dimension factor (d_model * r_hid)
        drop = 0.15             # Dropout rate
        norm_first = True       # Apply LayerNorm before attention/MLP blocks
        down_mode = 'concat'    # Strategy to aggregate tokens ('concat', 'max', or 'avg')

        # 3. Instantiate the model
        model = MTM(
            num_chn=NUM_CHANNELS,
            d_static=STATIC_DIM,
            num_cls=NUM_CLASSES,
            ratios=ratios,
            d_model=d_model,
            r_hid=r_hid,
            drop=drop,
            norm_first=norm_first,
            down_mode=down_mode
        )

        model = MTMModel(model,device)
        # total_params = sum(p.numel() for p in model.parameters())
        # print(f"Total parameters: {total_params:,}")
        return model
