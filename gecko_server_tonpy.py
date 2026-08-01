import pathlib, torch, json
import gecko, utils
from argparse import ArgumentParser
from tqdm import tqdm

parser = ArgumentParser()
parser.add_argument('--latent-model', type=str, required=True)
parser.add_argument('--save-dir', type=str, default='results/server-model')
args = parser.parse_args()
logger = utils.get_logger(__file__)

# * load model
latent_model = gecko.module.latent.ReluApproxMLP.load(args.latent_model)
latent_model.cuda()
logger.info(f'latent_model loaded from: {args.latent_model}')
logger.info(f'latent_model type: {latent_model.notation_str()}')

save_path = pathlib.Path(args.save_dir).joinpath(
                f'{latent_model.notation_str()}-{gecko.utils.timestamp()}')
save_path.mkdir(parents=True, exist_ok=True)
logger.info(f'Save dir: {save_path}')

# * save model weights
# handle feature mask layer
if latent_model.feature_mask is not None:
    first_fc = latent_model.feature_mask.fuse_into_linear(latent_model.fcs[0])
else:
    first_fc = latent_model.fcs[0]
latent_model.fcs = torch.nn.ModuleList([first_fc]).extend(latent_model.fcs[1:])
latent_model.feature_mask = None

# handle feature attention layer
if latent_model.feature_attention is not None:
    first_fc = latent_model.feature_attention.fuse_into_linear(latent_model.fcs[0])
else:
    first_fc = latent_model.fcs[0]
latent_model.fcs = torch.nn.ModuleList([first_fc]).extend(latent_model.fcs[1:])
latent_model.feature_attention = None

macs, params = latent_model.get_macs_nd_params(format=True)
logger.info(f'Number of final Crypto. MACs: {macs}')
logger.info(f'Number of final Crypto. parameters: {params}')

for name, weight in latent_model.named_parameters():
    savepath = save_path.joinpath(f'{name}.npy')
    gecko.utils.save_to_npy(weight, savepath)
    logger.info(f'{name} saved to {savepath}')

# * save args
json_path = save_path.joinpath('args.json')
with open(json_path, 'w') as f:
    json.dump(vars(args), f, indent=2)

