import pathlib
import medmnist.dataset
import torchvision.datasets as tvdatasets
import torchvision.transforms.v2 as transforms
import medmnist
from torch.utils.data import ConcatDataset

from . import utils

abs_dir_path = pathlib.Path(__file__).resolve()
root = abs_dir_path.parent.joinpath('.cache')

def uniform_transform(task_name: str):
    image_size = utils.task_image_size[task_name]
    in_channel = utils.task_in_channels[task_name]
    if in_channel == 1:
        return transforms.Compose([
            transforms.ToImage(),
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
        ])
    elif in_channel == 3:
        return transforms.Compose([
            transforms.ToImage(),
            transforms.Resize((image_size, image_size)),
            transforms.RGB(),
        ])
    else:
        return transforms.Compose([
            transforms.ToImage(),
            transforms.Resize((image_size, image_size)),
        ])

def load_cifar10(train: bool) -> tvdatasets.CIFAR10:
    """Load CIFAR-10 dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.CIFAR10: CIFAR-10 dataset.
    """
    try:
        return tvdatasets.CIFAR10(root=root, train=train, download=False,
                                  transform=uniform_transform('cifar10'))
    except:
        return tvdatasets.CIFAR10(root=root, train=train, download=True,
                                  transform=uniform_transform('cifar10'))


def load_cifar100(train: bool) -> tvdatasets.CIFAR100:
    """Load CIFAR-100 dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.CIFAR100: CIFAR-100 dataset.
    """
    try:
        return tvdatasets.CIFAR100(root=root, train=train, download=False,
                                   transform=uniform_transform('cifar100'))
    except:
        return tvdatasets.CIFAR100(root=root, train=train, download=True,
                                   transform=uniform_transform('cifar100'))


def load_stl10(train: bool) -> tvdatasets.STL10:
    """Load STL10 dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.STL10: STL10 dataset.
    """
    split = 'train' if train else 'test'
    try:
        dataset = tvdatasets.STL10(root=root, split=split, download=False,
                                   transform=uniform_transform('stl10'))
    except:
        dataset = tvdatasets.STL10(root=root, split=split, download=True,
                                   transform=uniform_transform('stl10'))
    return dataset

def load_mnist(train: bool) -> tvdatasets.MNIST:
    """Load MNIST dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.MNIST: MNIST dataset.
    """
    split = 'train' if train else 'test'
    try:
        dataset = tvdatasets.MNIST(root=root, train=train, download=False,
                                   transform=uniform_transform('mnist'))
    except:
        dataset = tvdatasets.MNIST(root=root, train=train, download=True,
                                   transform=uniform_transform('mnist'))
    return dataset

def load_oxfordiiitpet(train: bool) -> tvdatasets.OxfordIIITPet:
    """Load Oxford-IIIT Pets dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.OxfordIIITPet: Oxford-IIIT Pets dataset.
    """
    split = 'trainval' if train else 'test'
    try:
        dataset = tvdatasets.OxfordIIITPet(root=root, split=split, download=False,
                                           transform=uniform_transform('oxfordiiitpet'))
    except:
        dataset = tvdatasets.OxfordIIITPet(root=root, split=split, download=True,
                                           transform=uniform_transform('oxfordiiitpet'))
    return dataset

def load_caltech101(train: bool) -> tvdatasets.Caltech101:
    """Load Caltech101 dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.Caltech101: Caltech101 dataset.
    """
    try:
        dataset = tvdatasets.Caltech101(root=root, download=False,
                                        transform=uniform_transform('caltech101'))
    except:
        dataset = tvdatasets.Caltech101(root=root, download=True,
                                        transform=uniform_transform('caltech101'))
    trainset, testset = utils.subset_dataset(dataset, 0.5, random_seed=2025)
    return trainset if train else testset

def load_imagenet(train: bool) -> tvdatasets.ImageNet:
    """Load ImageNet dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.ImageNet: ImageNet dataset.
    """
    split = 'train' if train else 'val'
    try:
        dataset = tvdatasets.ImageNet(root=root.joinpath('imagenet'), split=split,
                                      transform=uniform_transform('imagenet'))
    except:
        dataset = tvdatasets.ImageNet(root=root.joinpath('imagenet'), split=split,
                                      transform=uniform_transform('imagenet'))
    return dataset

def load_eurosat(train: bool) -> tvdatasets.EuroSAT:
    """Load EuroSAT dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.EuroSAT: EuroSAT dataset.
    """
    try:
        dataset = tvdatasets.EuroSAT(root=root, download=False,
                                     transform=uniform_transform('eurosat'))
    except:
        dataset = tvdatasets.EuroSAT(root=root, download=True,
                                     transform=uniform_transform('eurosat'))
    trainset, testset = utils.subset_dataset(dataset, 0.5, random_seed=2025)
    return trainset if train else testset

def load_medmnist(cls: type, name: str, train: bool) -> medmnist.dataset.Dataset:
    """Load medmnist dataset splits.

    Args:
        cls (type): Class of the dataset.
        name (str): Name of the dataset.
        train (bool): Whether to load the training split.

    Returns:
        medmnist.Dataset: medmnist dataset.
    """
    split = 'train' if train else 'test'
    try:
        dataset = cls(root=root, split=split, download=False, size=128,
                                       target_transform=transforms.Lambda(lambda x: x.squeeze(-1)),
                                        transform=uniform_transform(name))
    except:
        dataset = cls(root=root, split=split, download=True, size=128,
                                       target_transform=transforms.Lambda(lambda x: x.squeeze(-1)),
                                        transform=uniform_transform(name))
    if split == 'train':
        try:
            dataset_val = cls(root=root, split='val', download=False, size=128,
                                       target_transform=transforms.Lambda(lambda x: x.squeeze(-1)),
                                                transform=uniform_transform(name))
        except:
            dataset_val = cls(root=root, split='val', download=True, size=128,
                                       target_transform=transforms.Lambda(lambda x: x.squeeze(-1)),
                                                transform=uniform_transform(name))
        dataset = ConcatDataset([dataset, dataset_val])
    return dataset

def load_bloodmnist(train: bool) -> medmnist.BloodMNIST:
    """Load BloodMNIST dataset splits.

    Args:
        train (bool): Whether to load the training split.

    Returns:
        medmnist.BloodMNIST: BloodMNIST dataset.
    """
    return load_medmnist(medmnist.BloodMNIST, 'bloodmnist', train)

def load_organsmnist(train: bool) -> medmnist.OrganSMNIST:
    '''
    Load OrganSMNIST dataset splits.
    Args:
        train (bool): Whether to load the training split.
    Returns:
        medmnist.OrganSMNIST: OrganSMNIST dataset.
    '''
    return load_medmnist(medmnist.OrganSMNIST, 'organsmnist', train)

def load_pathmnist(train: bool) -> medmnist.PathMNIST:
    '''
    Load PathMNIST dataset splits.
    Args:
        train (bool): Whether to load the training split.
    Returns:
        medmnist.PathMNIST: PathMNIST dataset.
    '''
    return load_medmnist(medmnist.PathMNIST, 'pathmnist', train)

def load_pneumoniamnist(train: bool) -> medmnist.PneumoniaMNIST:
    '''
    Load PneumoniaMNIST dataset splits.
    Args:
        train (bool): Whether to load the training split.
    Returns:
        medmnist.PneumoniaMNIST: PneumoniaMNIST dataset.
    '''
    return load_medmnist(medmnist.PneumoniaMNIST, 'pneumoniamnist', train)

def load_dermamnist(train: bool) -> medmnist.DermaMNIST:
    '''
    Load DermaMNIST dataset splits.
    Args:
        train (bool): Whether to load the training split.
    Returns:
        medmnist.DermaMNIST: DermaMNIST dataset.
    '''
    return load_medmnist(medmnist.DermaMNIST, 'dermamnist', train)

def load_breastmnist(train: bool) -> medmnist.BreastMNIST:
    '''
    Load BreastMNIST dataset splits.
    Args:
        train (bool): Whether to load the training split.
    Returns:
        medmnist.BreastMNIST: BreastMNIST dataset.
    '''
    return load_medmnist(medmnist.BreastMNIST, 'breastmnist', train)


def load_fsdd(
    train: bool,
) -> tvdatasets.ImageFolder:
    """Load FSDD mel-spectrogram image splits as an ImageFolder dataset.

    Args:
        train (bool): Whether to load the training split.
    Returns:
        tvdatasets.ImageFolder: FSDD mel-spectrogram images.
    """
    split = "train" if train else "test"
    transform = uniform_transform("fsdd")
    folder = pathlib.Path(root).joinpath('fsdd').joinpath(split)
    return tvdatasets.ImageFolder(root=folder, transform=transform)


name_to_loadf = {
    'cifar10': load_cifar10,
    'cifar100': load_cifar100,
    'stl10': load_stl10,
    'mnist': load_mnist,
    'oxfordiiitpet': load_oxfordiiitpet,
    'caltech101': load_caltech101,
    'imagenet': load_imagenet,
    'eurosat': load_eurosat,
    'bloodmnist': load_bloodmnist,
    'organsmnist': load_organsmnist,
    'pathmnist': load_pathmnist,
    'pneumoniamnist': load_pneumoniamnist,
    'dermamnist': load_dermamnist,
    'breastmnist': load_breastmnist,
    'fsdd': load_fsdd,
}

def load_dataset(dataset_name: str, train: bool) -> tvdatasets.VisionDataset:
    """Load a dataset. Note, the default data type is uint8/byte.
 
    Args:
        dataset_name (str): Name of the dataset.
        train (bool): Whether to load the training split.

    Returns:
        tvdatasets.VisionDataset: Dataset.
    """
    if dataset_name in name_to_loadf:
        return name_to_loadf[dataset_name](train)
    raise ValueError(f'Unknown dataset: {dataset_name}. Please select from {list(name_to_loadf.keys())}.')
