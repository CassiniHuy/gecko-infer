import json
from argparse import ArgumentParser

from gecko import train
import baseline.ckpt_path
import utils, gecko, baseline

parser = ArgumentParser()
parser.add_argument('--task', type=str, default='cifar10', help='task to perform')

parser.add_argument('--backbone', type=str, default=None, help='backbone model')
parser.add_argument('--reduce-method', type=str, default=None, help='reduce method')
parser.add_argument('--reduced-size', type=int, default=None, help='reduced dimension per layer')
parser.add_argument('--only-spatial-dim', action='store_true', default=False, help='reduce along all features')
parser.add_argument('--final-feat-only', action='store_true', default=None, help='only use the final feature')
parser.add_argument('--division-size', type=int, default=None, help='division size for x prior')

parser.add_argument('--model-type', type=str, default=None, help='model type')
parser.add_argument('--hidden-dims', type=int, nargs='*', default=None, help='hidden dimensions')
parser.add_argument('--attention-num', type=int, default=None, help='number of attention heads')
parser.add_argument('--attention-temperature', type=float, default=None, help='temperature for attention')
parser.add_argument('--use-feature-mask', action='store_true', default=None, help='whether enable feature mask')

parser.add_argument('--save-path', type=str, default='results', help='path to save the model')
parser.add_argument('--random-seed', type=int, default=None, help='random seed')
parser.add_argument('--val-ratio', type=float, default=None, help='validation ratio')
parser.add_argument('--lr', type=float, default=None, help='learning rate')
parser.add_argument('--weight-decay', type=float, default=None, help='weight decay')
parser.add_argument('--batch-size', type=int, default=None, help='batch size')
parser.add_argument('--epoch', type=int, default=None, help='training epochs')
parser.add_argument('--early-stop', type=int, default=None, help='early stop epochs')

parser.add_argument('--teacher-model', type=str, default=None, help='teacher model')
parser.add_argument('--teacher-weight', type=str, default=None, help='path to teacher model')
parser.add_argument('--temperature', type=float, default=None, help='temperature for distillation')
parser.add_argument('--cel-weight', type=float, default=None, help='cross-entropy loss weight for distillation')

parser.add_argument('--restore-from', type=str, default=None, help='path to restore the model')
parser.add_argument('--log-tag', type=str, default='', help='Log file tag')


args = parser.parse_args()

logger = utils.get_logger('-'.join([__file__, args.log_tag]) if len(args.log_tag) else __file__)

# * Init Hparams
gecko_hps = gecko.hparams.GeckoConfig(n_class=gecko.data.utils.task_n_class[args.task])
trainer_cfg = gecko.hparams.LatentModelTrainHPs(save_path=args.save_path)

for k, v in gecko_hps.__dict__.items():
    try:
        args_value = getattr(args, k)
    except AttributeError:
        continue
    if args_value is not None and args_value != v:
        setattr(gecko_hps, k, getattr(args, k))
        logger.info(f'=========== Overwrite {k}: {v} -> {args_value}')
if args.attention_temperature is not None:
    gecko_hps.temperature = args.attention_temperature
    logger.info(f'=========== Overwrite attention_temperature: {gecko_hps.temperature} -> {args.attention_temperature}')

for k, v in trainer_cfg.__dict__.items():
    try:
        args_value = getattr(args, k)
    except AttributeError:
        continue
    if args_value is not None and args_value != v:
        setattr(trainer_cfg, k, args_value)
        logger.info(f'=========== Overwrite {k}: {v} -> {args_value}')

# * Init objs
if args.restore_from is not None:
    trainer = train.TrainLatentModel.restore_checkpoint(logger, args.restore_from)
else:
    xprior, yprior, latent_model = gecko.utils.create_pipeline(**gecko_hps.__dict__)

    if args.teacher_model is not None:
        if args.teacher_weight is None:
            teacher_weight = baseline.ckpt_path.paths[args.task][args.teacher_model]
        else:
            teacher_weight = args.teacher_weight
        teacher_model = baseline.utils.load_model(args.task, args.teacher_model, teacher_weight)
        teacher_prep = baseline.utils.get_transform(args.task, args.teacher_model)
        teacher_infer_f = baseline.utils.load_infer_pipeline(teacher_model, teacher_prep)
        logger.info(f'Load teacher model {args.teacher_model} from {teacher_weight}')
        teacher_acc = gecko.utils.evaluate_model(args.task, 256, teacher_infer_f)
        logger.info(f'Teacher model {args.teacher_model} accuracy: {teacher_acc:.4f}')
    else:
        teacher_infer_f = None

    trainer = train.TrainLatentModel(
        logger=logger,
        x_prior=xprior,
        y_prior=yprior,
        latent_model=latent_model,
        task_name=args.task,
        cfg=trainer_cfg,
        teacher=teacher_infer_f,
    )

# * Print utils
title = f'Train Setting of {trainer.task_name}'
def print_all_params():
    trainer.logger.info(f"{'=' * 9} {title} {'=' * 9}")
    trainer.logger.info('=' * (20 + len(title)))
    for k, v in gecko_hps.__dict__.items():
        trainer.logger.info(f'Gecko {k} ---> {v}')
    for k, v in trainer.cfg.__dict__.items():
        trainer.logger.info(f'Trainer {k} ---> {v}')

def print_dataset():
    trainer.logger.info(f'Train set: {len(trainer.train_set)} samples')
    trainer.logger.info(f'Val set: {len(trainer.val_set)} samples')

def print_x_prior():
    trainer.logger.info(f'X Prior: Type ---> {type(trainer.x_prior).__name__}')
    for k, v in trainer.x_prior.str_dict().items():
        trainer.logger.info(f'X Prior: {k} ---> {v}')
    trainer.logger.info('====== Feature Reduction ======')
    if isinstance(trainer.x_prior, gecko.module.InputBackbonePrior):
        ori_shapes = trainer.x_prior.fred.shapes
        reduced_shapes = trainer.x_prior.fred.reduced_shapes()
        for layer_name, ori_shape in ori_shapes.items():
            trainer.logger.info(f'{layer_name}: {ori_shape} ---> {reduced_shapes[layer_name]}')
        trainer.logger.info(f'{len(ori_shapes)} layers reduced')

def print_y_prior():
    trainer.logger.info(f'Y Prior: Type ---> {type(trainer.y_prior).__name__}')
    for k, v in trainer.y_prior.str_dict().items():
        trainer.logger.info(f'Y Prior: {k} ---> {v}')

def print_latent_model():
    trainer.logger.info(f'Latent Model: Type ---> {type(trainer.latent_model).__name__}')
    for k, v in trainer.latent_model.str_dict().items():
        trainer.logger.info(f'Latent Model: {k} ---> {v}')
    trainer.logger.info(f'Latent Model: MACs, Params ---> {trainer.latent_model.get_macs_nd_params(format=True)}')

if args.final_feat_only is True:
    logger.warning('Final feature only is set to True. The feature reduction will be skipped.')

# * Train!
print('=' * 60)
print_x_prior()
print('=' * 60)
print_y_prior()
print('=' * 60)
print_dataset()
print('=' * 60)
print_all_params()
print('=' * 60)
print_latent_model()
print('\n\n')

trainer.train()
args_dict = vars(args)
with open(trainer.logging_root.joinpath('args.json'), 'w') as f:
    json.dump(args_dict, f, indent=4)
print('Training finished!')
print(f'Check the result in {trainer.logging_root}')
