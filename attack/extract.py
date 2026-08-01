import torch
# from art.attacks.extraction import KnockoffNets
from logging import Logger

import gecko

from .knockoff import KnockoffNets
from . import config
from . import utils

def extract(task: str, 
            victim_model: torch.nn.Module, 
            adv_model: torch.nn.Module, 
            budget: int, 
            cfg: config.ExtractConfig,
            logger: Logger,
            attack_dataset: str = None,
            eval_victim: bool = True,
            eval_adv: bool = False) -> tuple[torch.nn.Module]:
    '''
    Extract a model from the victim model using KnockoffNets.

    Args:
        task (str): Task name.
        victim_model (torch.nn.Module): Victim model. Note that it should output logits.
        adv_model (torch.nn.Module): Model to be extracted. Note that it should output logits.
        budget (int): Query times. Note that the actual query amount will be 
            min(budget, len(trainset)) without overlapped queries.
        cfg (ExtractConfig): Extraction configuration.
        logger (Logger): Logger.
        attack_dataset: Dataset used for query of attack.
        eval_victim (bool, optional): Whether to evaluate the victim model. Defaults to True.

    Returns:
        tuple[torch.nn.Module]: Extracted model.
    '''
    # * args
    num_classes = gecko.data.utils.task_n_class[task]
    input_channels = gecko.data.utils.task_in_channels[task]
    # * print args
    for k, v in cfg.__dict__.items():
        logger.info(f'{k}: {v}')
    # * data
    query_dataset = attack_dataset if attack_dataset else task
    try:
        trainset = gecko.data.load_dataset(query_dataset, train=True)
        logger.info(f'Query using {query_dataset} of train split')
    except:
        trainset = gecko.data.load_dataset(query_dataset, train=False)
        logger.info(f'Query using {query_dataset} of test split')
    data, targets = utils.load_data_as_np(trainset, num=budget)
    # * obj init
    victim = utils.get_art_model_wrapper(model=victim_model,
                                         input_size=cfg.victim_input_size,
                                         input_channels=input_channels,
                                         input_mean=cfg.victim_input_mean,
                                         input_std=cfg.victim_input_std,
                                         num_classes=num_classes)
    adversary = utils.get_art_model_wrapper(model=adv_model,
                                            input_size=cfg.adv_input_size,
                                            input_channels=input_channels,
                                            input_mean=cfg.adv_input_mean,
                                            input_std=cfg.adv_input_std,
                                            num_classes=num_classes,
                                            lr=cfg.lr)
    # * evaluate victim
    if eval_victim:
        victim_infer = utils.get_infer_callable(victim)
        victim_acc = gecko.utils.evaluate_model(task, cfg.batch_size, victim_infer)
        logger.info(f'Victim model accuracy: {victim_acc:.4f}')
    if eval_adv:
        adv_infer = utils.get_infer_callable(adversary)
        adv_acc = gecko.utils.evaluate_model(task, cfg.batch_size, adv_infer)
        logger.info(f'Adversary model accuracy before training: {adv_acc:.4f}')
    # * attack
    attacker = KnockoffNets(classifier=victim, 
                            batch_size_fit=cfg.batch_size, 
                            batch_size_query=cfg.batch_size, 
                            nb_epochs=cfg.epochs,
                            nb_stolen=budget,
                            verbose=True,
                            use_probability=True)
    adversary = attacker.extract(data, targets, thieved_classifier=adversary)
    return adversary.model
