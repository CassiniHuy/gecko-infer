import pathlib
import json
import torch
from argparse import ArgumentParser

import attack
import baseline
import gecko
import utils

parser = ArgumentParser()
parser.add_argument('--task', type=str, required=True)
parser.add_argument('--attack-dataset', type=str, default=None)
parser.add_argument('--budget', type=int, default=1000)
parser.add_argument('--baseline-victim', type=str, default=None)
parser.add_argument('--gecko-victim', type=str, default=None)
parser.add_argument('--tl-victim', type=str, default=None)
parser.add_argument('--baseline-adv', type=str, default=None)
parser.add_argument('--pretrained-adv', type=str, default=None)
parser.add_argument('--gecko-adv', type=str, default=None)
parser.add_argument('--offload-adv', type=str, default=None)
parser.add_argument('--offload-rate', type=float, default=0.5)
parser.add_argument('--tl-adv', type=str, default=None)
parser.add_argument('--hidden-dims', type=int, nargs='+', default=None)

parser.add_argument('--epochs', type=int, default=None)
parser.add_argument('--batch-size', type=int, default=None)
parser.add_argument('--lr', type=float, default=None)
parser.add_argument('--save-dir', type=str, default='results/extract-0319')
args = parser.parse_args()

logger = utils.get_logger(__file__)

# * task
task_in_channels = gecko.data.utils.task_in_channels[args.task]
task_nb_classes = gecko.data.utils.task_n_class[args.task]
task_image_size = gecko.data.utils.task_image_size[args.task]

victim_tag = None
if args.gecko_victim is not None:
    victim_tag = 'gecko'
    victim_model, victim_input_size, victim_input_mean, victim_input_std = gecko.utils.load_gecko_like_model(args.gecko_victim, task_image_size)
elif args.tl_victim is not None:
    victim_tag = 'tl'
    victim_model, victim_input_size, victim_input_mean, victim_input_std = gecko.utils.load_gecko_like_model(args.tl_victim, task_image_size)
elif args.baseline_victim is not None:
    victim_tag = 'baseline'
    victim_model, victim_input_size, victim_input_mean, victim_input_std = baseline.utils.load_trained_model(args.task, args.baseline_victim)
    victim_model = baseline.utils.wrap_with_resizer(victim_model, victim_input_size)
else:
    raise ValueError('Specify either baseline or gecko victim model.')

model_type = 'relu_mlp'
hidden_dims = args.hidden_dims if args.hidden_dims else gecko.hparams.GeckoConfig.hidden_dims
if args.tl_adv is not None:
    adv_tag = 'tl'
    adv_xprior, adv_yprior, adv_latent = gecko.utils.create_tl_pipeline(args.tl_adv, task_nb_classes, model_type, hidden_dims=hidden_dims)
    logger.info(f'Latent model: {adv_latent.notation_str()}')
    adv_model, adv_input_size, adv_input_mean, adv_input_std = gecko.utils.gecko_to_module(adv_xprior, adv_yprior, adv_latent, task_image_size)
elif args.gecko_adv is not None:
    gecko_hps = gecko.hparams.GeckoConfig(n_class=task_nb_classes, hidden_dims=hidden_dims, model_type=model_type)
    if pathlib.Path(args.gecko_adv).exists():
        adv_tag = 'gecko'
        adv_xprior, adv_yprior, _ = gecko.utils.load_pipeline(args.gecko_adv, load_latent_weights=False)
        adv_latent = gecko.utils.create_latent_model(x_prior=adv_xprior, y_prior=adv_yprior, **vars(gecko_hps))
        adv_model, adv_input_size, adv_input_mean, adv_input_std = gecko.utils.gecko_to_module(adv_xprior, adv_yprior, adv_latent, task_image_size)
    else:
        adv_tag = f'gecko_{args.gecko_adv}'
        gecko_hps.backbone = args.gecko_adv
        adv_xprior, adv_yprior, adv_latent = gecko.utils.create_pipeline(**gecko_hps.__dict__)
        adv_model, adv_input_size, adv_input_mean, adv_input_std = gecko.utils.gecko_to_module(adv_xprior, adv_yprior, adv_latent, task_image_size)
    logger.info(f'x prior: {adv_xprior.notation_str()}')
elif args.baseline_adv is not None or args.pretrained_adv is not None:
    adv_tag = 'baseline' if args.baseline_adv else 'pretrained'
    pretrained = True if args.pretrained_adv else False
    model_name = args.baseline_adv if args.baseline_adv else args.pretrained_adv
    adv_model = baseline.utils.load_model(args.task, model_name, pretrained=pretrained)
    adv_input_size, adv_input_mean, adv_input_std = baseline.utils.get_input_size_nd_norm(args.task, model_name)
    adv_model = baseline.utils.wrap_with_resizer(adv_model, adv_input_size)
elif args.offload_adv is not None:
    adv_tag = 'offload'
    adv_model, adv_input_size, adv_input_mean, adv_input_std = baseline.utils.load_trained_model(args.task, args.offload_adv)
    adv_model = baseline.utils.reset_critical_neurons(adv_model, remove_rate=(1 - args.offload_rate))
    logger.info(f'Critical neurons removed: {args.offload_rate}')
    adv_model = baseline.utils.wrap_with_resizer(adv_model, adv_input_size)
else:
    raise ValueError('Specify either baseline or gecko adversary model.')

# * args
cfg = attack.config.ExtractConfig(victim_input_size, victim_input_mean, victim_input_std,
                                  adv_input_size, adv_input_mean, adv_input_std)
if args.batch_size is not None:
    logger.info(f'batch_size: {cfg.batch_size} -> {args.batch_size}')
    cfg.batch_size = args.batch_size
if args.epochs is not None:
    logger.info(f'epochs: {cfg.epochs} -> {args.epochs}')
    cfg.epochs = args.epochs
if args.lr is not None:
    logger.info(f'lr: {cfg.lr} -> {args.lr}')
    cfg.lr = args.lr

# * extract
adversary = attack.extract.extract(task=args.task,
                                   victim_model=victim_model,
                                   adv_model=adv_model,
                                   budget=args.budget,
                                   cfg=cfg,
                                   logger=logger,
                                   attack_dataset=args.attack_dataset,
                                   eval_adv=True if args.offload_adv else False)
adversary.eval()

# * Test
if args.gecko_victim or args.tl_victim:
    victim_infer = victim_model.cuda()
elif args.baseline_victim:
    victim_prep = baseline.utils.get_transform(args.task, args.baseline_victim)
    victim_infer = baseline.utils.load_infer_pipeline(victim_model, victim_prep)
else:
    raise ValueError('Specify either baseline or gecko victim model.')

if args.gecko_adv or args.tl_adv:
    adv_infer = adv_model
elif args.baseline_adv or args.pretrained_adv or args.offload_adv:
    model_type = args.baseline_adv if args.baseline_adv else args.pretrained_adv
    model_type = model_type if model_type else args.offload_adv
    adv_prep = baseline.utils.get_transform(args.task, model_type)
    adv_infer = baseline.utils.load_infer_pipeline(adversary, adv_prep)
else:
    raise ValueError('Specify either baseline or gecko adversary model.')

if args.batch_size is None:
    eval_batch_size = 128
else:
    eval_batch_size = args.batch_size
acc = gecko.utils.evaluate_model(args.task, eval_batch_size, adv_infer)
logger.info(f'Adversary model accuracy: {acc:.4f}')

# * Save
save_path = pathlib.Path(args.save_dir).joinpath(args.task).joinpath(
                f'{args.budget}_{victim_tag}_vs_{adv_tag}').joinpath(gecko.utils.timestamp())
save_path.mkdir(parents=True, exist_ok=True)
if args.baseline_adv or args.pretrained_adv or args.offload_adv:
    torch.save(adversary.state_dict(), save_path.joinpath('extracted.pth.model'))
else:
    gecko.utils.save_pipeline(save_path.joinpath('adversary'), adversary.x_prior, adversary.y_prior, adversary.latent_model)

with open(save_path.joinpath('args.json'), 'w') as f:
    json.dump(dict(cfg=cfg.__dict__, args=args.__dict__, acc=acc), f, indent=2)
logger.info(f'Saved to {save_path}')