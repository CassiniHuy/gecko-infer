import pathlib, torch, json
import gecko, utils
from argparse import ArgumentParser
from tqdm import tqdm

parser = ArgumentParser()
parser.add_argument('--task', type=str, required=True)
parser.add_argument('--x-prior', type=str, required=True)
parser.add_argument('--latent-model', type=str, default=None)
parser.add_argument('--save-dir', type=str, default='results/client-infer')
parser.add_argument('--test-num', type=int, default=16)
parser.add_argument('--rand-seed', type=int, default=2025)
parser.add_argument('--batch-size', type=int, default=16)
parser.add_argument('--cpu', action='store_true', default=False)
args = parser.parse_args()
logger = utils.get_logger(__file__)

# * load task data
testset = gecko.data.load_dataset(args.task, train=False)
batch_size = 1 if args.cpu else args.batch_size
testset_loader = gecko.data.utils.dataloader(testset, batch_size, shuffle=True, random_seed=args.rand_seed)
logger.info(f'{args.task} testset loaded of size {len(testset)}')

# * load x prior
x_prior = gecko.module.InputBackbonePrior.load(args.x_prior)
if args.cpu:
    x_prior.cpu()
else:
    x_prior.cuda()
logger.info(f'x_prior loaded from: {args.x_prior}')
logger.info(f'x_prior type: {x_prior.notation_str()}')
if args.latent_model is not None:
    latent_model = gecko.module.latent.ReluApproxMLP.load(args.latent_model)
    if args.cpu:
        latent_model.cpu()
    else:
        latent_model.cuda()
    logger.info(f'latent_model loaded from: {args.latent_model}')
    logger.info(f'latent_model type: {latent_model.notation_str()}')
else:
    latent_model = None

# * inference
@torch.no_grad()
def get_latent_xy(raw_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x_prior.inverse(raw_x)
    if latent_model is not None:
        y = latent_model(x)
    else:
        y = None
    return x, y

save_path = pathlib.Path(args.save_dir).joinpath(
                f'{args.task}-{x_prior.notation_str()}-'
                f'{args.test_num}-{gecko.utils.timestamp()}')
save_path.mkdir(parents=True, exist_ok=True)
logger.info(f'Save dir: {save_path}')

x_list, y_list = [], []
logger.info(f'Sampling {args.test_num} samples...')
for raw_x, _ in tqdm(testset_loader):
    raw_x = raw_x.cpu() if args.cpu else raw_x.cuda()
    x, y = get_latent_xy(raw_x)
    if (len(x_list) * batch_size) >= args.test_num:
        break
    x_list.append(x)
    if y is not None:
        y_list.append(y)

# * Save to npy
x = torch.cat(x_list, dim=0)[:args.test_num]
y = torch.cat(y_list, dim=0)[:args.test_num] if len(y_list) != 0 else None

x_path = save_path.joinpath('x.npy')
gecko.utils.save_to_npy(x, x_path)
logger.info(f'Got x of shape: {x.shape}')
logger.info(f'Saved x to: {x_path}')

if y is not None:
    y_path = save_path.joinpath('y.npy')
    gecko.utils.save_to_npy(y, y_path)
    logger.info(f'Got y of shape: {y.shape}')
    logger.info(f'Saved y to: {y_path}')

json_path = save_path.joinpath('args.json')
with open(json_path, 'w') as f:
    json.dump(vars(args), f, indent=2)

