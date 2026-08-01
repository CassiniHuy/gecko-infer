import pathlib, json
from argparse import ArgumentParser
from typing import Any

import gecko
import utils

parser = ArgumentParser()
parser.add_argument('--path', type=str, default=None,)
parser.add_argument('--task', type=str, default='cifar10')
parser.add_argument('--batch-size', type=int, default=64)
parser.add_argument('--backbone', type=str, default='resnetv2_50')
parser.add_argument('--reduced-size', type=int, default=2000)
parser.add_argument('--final-feat', action='store_true', default=False)
parser.add_argument('--division-size', type=int, default=None)
parser.add_argument('--reference-mi', action='store_true', default=False)
parser.add_argument('--truncate', type=int, default=None)
parser.add_argument('--only-label', type=int, default=None)
parser.add_argument('--run-times', type=int, default=None)
parser.add_argument('--epochs', type=int, default=None)
parser.add_argument('--lr', type=float, default=None)
parser.add_argument('--samples-num', type=int, default=10000)
parser.add_argument('--max-img-size', type=int, default=128)
parser.add_argument('--hidden-dims', type=int, nargs='*', default=None, help='hidden dimensions')
parser.add_argument('--save-to', type=str, default='results/mi-estimate')
parser.add_argument('--log-tag', type=str, default='', help='Log file tag')
args = parser.parse_args()
logger = utils.get_logger('-'.join([__file__, args.log_tag]) if len(args.log_tag) else __file__)

# * Load data
all_train_data = gecko.data.load_dataset(args.task, train=True)
dataloader = gecko.data.utils.dataloader(
            all_train_data, args.batch_size, shuffle=True, 
            random_seed=2025, pin_memory=True)

# * Load prior
if args.path:
    xprior = gecko.module.InputBackbonePrior.load(args.path)
else:
    xprior = gecko.module.InputBackbonePrior(args.backbone, 'fastfood_project', 
                                            args.reduced_size, False, 
                                            args.final_feat, args.division_size)
xprior.cuda()

# * Load MI estimator
cfg = gecko.module.mi.MIEstimatorConfig()
if args.run_times is not None:
    logger.info(f'Run time: {cfg.run_times} -> {args.run_times}')
    cfg.run_times = args.run_times
if args.epochs is not None:
    logger.info(f'Epochs: {cfg.max_epochs} -> {args.epochs}')
    cfg.max_epochs = args.epochs
if args.lr is not None:
    logger.info(f'Learning rate: {cfg.lr} -> {args.lr}')
    cfg.lr = args.lr
if args.hidden_dims is not None:
    logger.info(f'Hidden dimensions: {cfg.hidden_dims} -> {args.hidden_dims}')
    cfg.hidden_dims = args.hidden_dims

# * Print Results
task_img_size = gecko.data.utils.task_image_size[args.task]
input_size = min(task_img_size, args.max_img_size)
logger.info(f"Input size: {input_size}")
mean, std = xprior.estimate_mi(dataloader, 
                                input_size, args.reference_mi, cfg,
                                args.only_label, args.samples_num, args.truncate, logger)
logger.info(f"Mutual information estimated: {mean:.4f} ± {std:.4f} nats")

# * Save results
dict_to_save: dict[str, Any] = dict(args=args.__dict__, cfg=cfg.__dict__, 
                    xprior=xprior.str_dict(), 
                    layers=xprior.fext.return_layers)
dict_to_save.update(mean=mean, std=std)
savepath = pathlib.Path(args.save_to)
savepath.mkdir(parents=True, exist_ok=True)
savepath = savepath.joinpath(f'{args.task}-{xprior.backbone}-{args.truncate}'
                             f'-{xprior.reduced_size}-{xprior.latent_dim()}'
                             f'-{gecko.utils.timestamp()}.json')
with open(savepath, 'w') as f:
    json.dump(dict_to_save, f, indent=4)
logger.info(f"Results saved to {savepath}")
# %%