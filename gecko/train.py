import json, pathlib
import torch
from tqdm import tqdm
from logging import Logger
from torch.utils.tensorboard.writer import SummaryWriter
from typing import Callable

from . import data, losses
from . import utils as gutils
from . import module as gmod
from .hparams import LatentModelTrainHPs


class SummaryWriterWrapper():
    def __init__(self, writer: SummaryWriter):
        self.writer = writer
        self.steps = dict()
    
    def add_scalar(self, tag: str, scalar_value: float):
        if tag not in self.steps:
            self.steps[tag] = 0
        self.writer.add_scalar(tag, scalar_value, self.steps[tag])
        self.steps[tag] += 1

    def flush(self):
        self.writer.flush()


class TrainLatentModel():
    def __init__(
        self,
        logger: Logger, 
        x_prior: gmod.InputPrior,
        y_prior: gmod.OutputPrior,
        latent_model: gmod.LatentModel,
        task_name: str,
        cfg: LatentModelTrainHPs,
        teacher: Callable[[torch.Tensor], torch.Tensor] | None = None
    ):
        '''
        Args:
            logger (Logger): The logger for logging.
            x_prior (gmod.InputPrior): The input prior.
            y_prior (gmod.OutputPrior): The output prior.
            latent_model (gmod.LatentModel): The latent model.
            task_name (str): The name of the task.
            cfg (LatentModelTrainHPs): The hyperparameters for training.
            teacher (Callable[[torch.Tensor], torch.Tensor], optional): The teacher model which output logits. Defaults
                to None.
        '''
        self.logger = logger
        self.task_name = task_name
        self.cfg = cfg
        self.x_prior = x_prior
        self.y_prior = y_prior
        self.latent_model = latent_model
        self.teacher = teacher
        torch.random.manual_seed(self.cfg.random_seed)
        self._init_dataset()
        self._init_optim()
    
    ################# * variable init functions
    def _init_dataset(self):
        # Get augmentation transform
        self.cfg = gutils.refine_augment_for_task(self.cfg, self.task_name)
        if self.cfg.use_augmentation:
            rand_crop_size = int(self.cfg.crop_size_ratio * data.utils.task_image_size[self.task_name])
            augment_prep = gutils.get_augment_transform(rand_crop_size,
                                                        self.cfg.pad_proportion,
                                                        self.cfg.padding_mode,
                                                        self.cfg.vertical_flip)
        else:
            self.logger.info('No augmentation used.')
            augment_prep = None
        # Get dataset and dataloader
        all_train_data = data.load_dataset(self.task_name, train=True)
        self.val_set, self.train_set = data.utils.subset_dataset(
            all_train_data, self.cfg.valset_ratio, self.cfg.random_seed)
        if augment_prep is not None:
            self.logger.info(f'Using augmentation: {augment_prep}')
            self.train_set.dataset.transform = augment_prep
        self.val_loader = data.utils.dataloader(
            self.val_set, self.cfg.batch, shuffle=False, 
            random_seed=self.cfg.random_seed, pin_memory=True)
        self.train_loader = data.utils.dataloader(
            self.train_set, self.cfg.batch, shuffle=True, 
            random_seed=self.cfg.random_seed, pin_memory=True)
    
    def _init_optim(self):
        params_to_optim = self.latent_model.parameters()
        self.optimizer = torch.optim.SGD(params_to_optim, lr=self.cfg.lr,
                            momentum=0.9, weight_decay=self.cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.cfg.epoch)

    def _save_all_params(self):
        # * Define the savename and content
        json_path = self.logging_root.joinpath('hps.json')
        json_dict = dict(
            task_name=self.task_name,
            cfg_dict=self.cfg.__dict__,
            x_prior_type=self.x_prior.__class__.__name__,
            y_prior_type=self.y_prior.__class__.__name__,
            latent_model_type=self.latent_model.__class__.__name__,
            x_prior=self.x_prior.str_dict(),
            y_prior=self.y_prior.str_dict(),
            latent_model=self.latent_model.str_dict(),
            macs_nd_params=self.latent_model.get_macs_nd_params(format=True)
        )
        # * Write to the file
        with open(json_path, 'w') as f:
            f.write(json.dumps(json_dict, indent=4))
        self.logger.info(f'Finetuning args info saved into path: {json_path}')
    
    # Utils functions used during training
    def _train_init(self, logging_root: str | None = None):
        if not hasattr(self, 'logging_root'):
            if logging_root:
                self.logging_root = pathlib.Path(logging_root)
            else:
                pipeline_str = '_'.join([self.x_prior.notation_str(), 
                                        self.latent_model.notation_str(), 
                                        self.y_prior.notation_str()])
                logging_name = '-'.join([pipeline_str, gutils.timestamp()])
                self.logging_root = pathlib.Path(self.cfg.save_path
                                                ).joinpath(self.task_name
                                                            ).joinpath(logging_name)
        self.logger.info(f'Logging root: {self.logging_root}')
        if self.logging_root.exists() is False:
            self.logging_root.mkdir(parents=True)
        if not hasattr(self, 'writer'):
            writer = SummaryWriter(self.logging_root.joinpath('runs'))
            self.writer = SummaryWriterWrapper(writer)
        if not hasattr(self, 'val_accs'):
            self.val_accs = list()
        if not hasattr(self, 'train_accs'):
            self.train_accs = list()
        self.x_prior.cuda()
        self.y_prior.cuda()
        self.latent_model.cuda()
    
    @property
    def epoch(self) -> int:
        return len(self.train_accs)

    ################# * Checkpoint saving and restoring
    def _save_checkpoint(self, override: bool):
        # * Save the pipeline
        gutils.save_pipeline(self.logging_root, self.x_prior, self.y_prior, self.latent_model,
                               None if override else f'-epoch{self.epoch}')
        # * Save hyperparams
        self._save_all_params()
        # * Save the optimizer
        torch.save(self.optimizer.state_dict(), self.logging_root.joinpath('optimizer.pth'))
        # * Save the scheduler
        torch.save(self.scheduler.state_dict(), self.logging_root.joinpath('scheduler.pth'))
        self.logger.info(f'Checkpoint saved at epoch {self.epoch}.')
        # * Save training states
        states = dict(val_accs=self.val_accs, train_accs=self.train_accs)
        with open(self.logging_root.joinpath('states.json'), 'w') as f:
            f.write(json.dumps(states, indent=4))

    @classmethod
    def restore_checkpoint(cls, logger: Logger, path: str) -> 'TrainLatentModel':
        # * Load the hps
        root = pathlib.Path(path)
        hps_path = root.joinpath('hps.json')
        with open(hps_path, 'r') as f:
            hps_dict = json.load(f)
        cfg = LatentModelTrainHPs(**hps_dict['cfg_dict'])
        # * Load the priors and latent model
        x_prior, y_prior, latent_model = gutils.load_pipeline(
            path, hps_dict['x_prior_type'], hps_dict['y_prior_type'], hps_dict['latent_model_type'])
        # * Create the instance
        trainer = cls(logger, x_prior, y_prior, hps_dict['task_name'], cfg)
        trainer.latent_model = latent_model
        # * Load the optimizer
        optimizer_path = root.joinpath('optimizer.pth')
        trainer.optimizer.load_state_dict(torch.load(optimizer_path))
        # * Load the scheduler
        scheduler_path = root.joinpath('scheduler.pth')
        trainer.scheduler.load_state_dict(torch.load(scheduler_path))
        # * Set the same logging root
        trainer.logging_root = root
        # * Restore states
        with open(root.joinpath('states.json'), 'r') as f:
            states: dict = json.load(f)
            for k, v in states.items():
                setattr(trainer, k, v)
        return trainer
    
    ################# * training steps
    @torch.no_grad()
    def _validate(self) -> float | None:
        """Validate for one epoch. Return None if no val set.
        """
        n_steps = len(self.val_loader)
        if n_steps == 0:
            return None
        progress = tqdm(self.val_loader)
        preds, truths = list(), list()
        images: torch.Tensor
        targets: torch.Tensor
        for i_step, (images, targets) in enumerate(progress):
            # Inference
            images, targets = images.cuda(non_blocking=True), targets.cuda(
                non_blocking=True)
            outputs = gutils.pipeline_infer(images, self.x_prior, self.y_prior, self.latent_model, True)
            # Collect
            preds.extend(torch.argmax(outputs, dim=1).cpu().reshape(-1).numpy().tolist())
            truths.extend(targets.cpu().reshape(-1).numpy().tolist())
            realtime_acc = gutils.calculate_acc(preds, truths)
            progress.set_description(f'Validation: Step: {i_step}/{n_steps} Acc: {realtime_acc:.4f} Num: {len(preds)}')
        overall_acc = gutils.calculate_acc(preds, truths)
        self.writer.add_scalar('Val/Acc', overall_acc)
        return overall_acc
    
    def _compute_loss(self, images: torch.Tensor, targets: torch.Tensor
                      ) -> tuple[float, list[int], torch.Tensor]:
        '''
        Return the train accuracy, output labels and loss of the model.
        '''
        images, targets = images.cuda(non_blocking=True), targets.cuda(non_blocking=True).long()
        if self.teacher is None:
            outputs_logprob, loss = losses.celoss_forward(
                images, targets, self.x_prior, self.y_prior, self.latent_model)
        else:
            outputs_logprob, loss, (teach_loss, celoss) = losses.distill_loss_forward(
                images, targets, self.x_prior, self.y_prior, self.latent_model, self.teacher, 
                self.cfg.temperature, self.cfg.cel_weight)
            self.writer.add_scalar('Train/CELoss', celoss.item())
            self.writer.add_scalar('Train/TeachLoss', teach_loss.item())
        # Compute Metrics
        realtime_acc = gutils.calculate_acc(torch.argmax(outputs_logprob, dim=1), targets)
        pred_labels = torch.argmax(outputs_logprob, dim=1).cpu().reshape(-1).numpy().tolist()
        self.writer.add_scalar('Train/Loss', loss.item())
        self.writer.add_scalar('Train/Acc-steps', realtime_acc)
        return realtime_acc, pred_labels, loss

    def _train(self) -> float:
        """Train for one epoch
        """
        n_steps = len(self.train_loader)
        progress = tqdm(self.train_loader)
        self.optimizer.zero_grad()
        preds, truths = list(), list()
        images: torch.Tensor
        targets: torch.Tensor
        for i_step, (images, targets) in enumerate(progress):
            # Forward pass
            realtime_acc, pred_labels, loss = self._compute_loss(images, targets)
            preds.extend(pred_labels)
            truths.extend(targets.cpu().reshape(-1).numpy().tolist())
            # Backward propagation
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            progress.set_description(
                'Train: Step: {0}/{1} Loss: {2:.4f} Acc: {3:.4f} Num: {4}'.format(
                    i_step, n_steps, loss.item(), realtime_acc, len(preds)))
        if n_steps % self.cfg.batch != 0:
            self.optimizer.step()
        overall_acc = gutils.calculate_acc(preds, truths)
        self.writer.add_scalar('Train/Acc-epoch', overall_acc)
        return overall_acc

    @torch.no_grad()
    def _evaluate(self) -> float:
        """Evaluate model on test split
        """
        overall_acc = gutils.evaluate(self.task_name, self.cfg.batch, 
                                       self.x_prior, self.y_prior, self.latent_model)
        self.writer.add_scalar('Test/Acc', overall_acc)
        return overall_acc
    
    ################# * Training substeps with info logging    
    def _train_one_epoch(self):
        self.latent_model.train()
        train_acc = self._train()
        self.scheduler.step()
        self.train_accs.append(train_acc)
        self.logger.info(f'Epoch {self.epoch}/{self.cfg.epoch}, train accuracy: {train_acc:.4f}')
    
    def _val_one_epoch(self):
        self.latent_model.eval()
        val_acc = self._validate()
        if val_acc is None:
            return
        self.val_accs.append(val_acc)
        self.logger.info(
            f'Epoch {self.epoch}/{self.cfg.epoch}, validation accuracy: {val_acc:.4f}')
    
    def _test_one_epoch(self):
        test_acc = self._evaluate()
        self.logger.info(f'Epoch {self.epoch}/{self.cfg.epoch}, test accuracy: {test_acc:.4f}')

    def _early_stop(self) -> bool:
        if self.cfg.early_stop < 0:
            return False
        if len(self.val_accs) <= self.cfg.early_stop:
            return False
        if self.val_accs[-1] < max(self.val_accs[-(self.cfg.early_stop + 1):-1]):
            return True
        return False
    
    def _better_than_before(self) -> bool:
        if len(self.val_accs) == 1:
            return True
        elif len(self.val_accs) == 0:
            raise RuntimeError(f'No validation results found.')
        else:
            return self.val_accs[-1] > max(self.val_accs[:-1])
        
    def _check_and_save_ckpt(self):
        self.writer.flush()
        # Replare the current or not
        if self.val_loader and self.cfg.save_best_on_val:
            if self._better_than_before():
                self.logger.info(f'Saving the best model...')
                self._save_checkpoint(override=True)
        else:
            self._save_checkpoint(override=True)
        # Save models every n epochs
        if self.cfg.save_every_epoch > 0:
            if (self.epoch) % self.cfg.save_every_epoch == 0:
                self._save_checkpoint(override=False)
                self._evaluate()

    def train(self) -> tuple:
        """Finetune for all epochs. For each epoch, train and validate.
        """
        self._train_init()
        # * Epoch loop: Train and Validate
        print('=' * 200)
        for _ in range(self.cfg.epoch - self.epoch):
            # Train one epoch
            print('=' * 100)
            self._train_one_epoch()
            # Eval after training one epoch
            self._val_one_epoch()
            # If early stop is not used test in each epoch
            if self.cfg.early_stop <= 0:
                self._test_one_epoch()
            # If early stop
            if self._early_stop():
                print('=' * 200)
                self.logger.info('Early stop triggered.')
                break
            # Save the checkpoint
            print('=' * 200)
            self._check_and_save_ckpt()
            # Update latent training state if necessary
            if isinstance(self.latent_model, gmod.FeatureAttentionMLP):
                if self.latent_model.attention_num and self.latent_model.temperature_decay:
                    self.latent_model.update_state()
                    self.logger.info('Latent model state updated: Realtime temperature: '
                                    f'{self.latent_model._realtime_temperature:.4f}')
        # * Test and log
        print('=' * 200)
        if self.cfg.early_stop > 0:
            self._test_one_epoch()
        