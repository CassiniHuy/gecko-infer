import re
from timm.models.resnetv2 import ResNetStage
from dataclasses import dataclass
from torch import nn


# * layer names (str) can be obtained by calling Module.named_modules().


class FeatSelector():
    @classmethod
    def _get_layer_str(cls, module: nn.Module, layer_type: type) -> list[str]:
        """Get the names of layers of a certain type in a model.

        Args:
            module (nn.Module): Model to extract layer names from.
            layer_type (type): Type of layer to extract.

        Returns:
            list[str]: List of layer names.
        """        
        return [name for name, layer in module.named_modules() if isinstance(layer, layer_type)]
    
    @classmethod
    def _layer_sort(cls, model: nn.Module, layer_names: list[str]) -> list[str]:
        """Sort the layer names in the order they appear in the model.

        Args:
            model (nn.Module): Model to extract layer names from.
            layer_names (list[str]): List of layer names.

        Returns:
            list[str]: Sorted list of layer names.
        """        
        sorted_layers = list()
        for layer_name, _ in model.named_modules():
            if layer_name in layer_names:
                sorted_layers.append(layer_name)
        return sorted_layers
    
    @classmethod
    def get_resnet_layers(cls, resnet: nn.Module, backbone_only: bool = False, final_feat_only: bool = False) -> list[str]:
        """Get the names of ResNet layers in a model.

        Args:
            resnet (nn.Module): Timm ResNet Model to extract layer names from.
            backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
            final_feat_only (bool, optional): Whether only extract the final output of the backbone.

        Returns:
            list[str]: List of layer names.
        """        
        if final_feat_only is True:
            return ['layer4']
        layer_names = list()
        for layer_name, layer in resnet.named_modules():
            if "global_pool" == layer_name and backbone_only:
                break
            if isinstance(layer, nn.Sequential):
                relu_layers = cls._get_layer_str(layer, nn.ReLU)
                relu_layers = [layer_name + '.' + name for name in relu_layers]
                layer_names.extend(relu_layers)
            elif isinstance(layer, nn.MaxPool2d):
                layer_names.append(layer_name)
            elif isinstance(layer, nn.AdaptiveAvgPool2d):
                layer_names.append(layer_name)
            elif isinstance(layer, nn.Linear):
                layer_names.append(layer_name)
        return layer_names
    
    @classmethod
    def get_resnetv2_layers(cls, resnetv2: nn.Module, backbone_only: bool = False, final_feat_only: bool = False) -> list[str]:
        """Get the names of ResNetv2 layers in a model.

        Args:
            resnetv2 (nn.Module): Timm ResNetv2 Model to extract layer names from.
            backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
            final_feat_only (bool, optional): Whether only extract the final output of the backbone.

        Returns:
            list[str]: List of layer names.
        """        
        if final_feat_only is True:
            return ['stages']
        layer_names = ['stem']
        if backbone_only is False:
            layer_names.extend(['norm', 'head.global_pool', 'head'])
        for layer_name, layer in resnetv2.named_modules():
            if re.fullmatch('stages.\d.blocks.\d.norm\d.act', layer_name):
                layer_names.append(layer_name)
        return layer_names
    
    @classmethod
    def get_efficientnet_layers(cls, efficientnet: nn.Module, backbone_only: bool = False, final_feat_only: bool = False) -> list[str]:
        """Get the names of EfficientNet layers in a model.

        Args:
            efficientnet (nn.Module): Timm EfficientNet Model to extract layer names from.
            backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
            final_feat_only (bool, optional): Whether only extract the final output of the backbone.

        Returns:
            list[str]: List of layer names.
        """        
        if final_feat_only is True:
            return ['blocks']
        layer_names = ['conv_stem']
        if backbone_only is False:
            layer_names.extend(['bn1', 'bn2', 'global_pool', 'classifier'])
        for layer_name, layer in efficientnet.named_modules():
            # if re.fullmatch('blocks.\d.\d.se.act1', layer_name) and isinstance(layer, nn.SiLU):
            #     layer_names.append(layer_name)
            # if re.fullmatch('blocks.\d.\d.bn1.act', layer_name) and isinstance(layer, nn.SiLU):
            #     layer_names.append(layer_name)
            if re.fullmatch('blocks.\d.\d.bn\d.act', layer_name) and isinstance(layer, nn.SiLU):
                layer_names.append(layer_name)
            elif re.fullmatch('blocks.\d.\d.se.gate', layer_name) and isinstance(layer, nn.Sigmoid):
                layer_names.append(layer_name)
        return layer_names
    
    @classmethod
    def get_mobilenet_layers(cls, mobilenet: nn.Module, backbone_only: bool = False, final_feat_only: bool = False) -> list[str]:
        """Get the names of ResNetv2 layers in a model.

        Args:
            mobilenet (nn.Module): Timm MobileNet Model to extract layer names from.
            backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
            final_feat_only (bool, optional): Whether only extract the final output of the backbone.

        Returns:
            list[str]: List of layer names.
        """
        if final_feat_only is True:
            return ['blocks']
        layer_names = ['conv_stem']
        if backbone_only is False:
            layer_names.extend(['global_pool', 'flatten', 'classifier'])
        for layer_name, layer in mobilenet.named_modules():
            if layer_name.startswith('blocks') and (isinstance(layer, nn.ReLU) or isinstance(layer, nn.Hardsigmoid) or isinstance(layer, nn.Hardswish)):
                layer_names.append(layer_name)
        return layer_names
    
    @classmethod
    def get_vit_layers(cls, vit: nn.Module, backbone_only: bool = False, final_feat_only: bool = False) -> list[str]:
        """Get the names of Vision Transformer layers in a model.

        Args:
            vit (nn.Module): Timm Vision Transformer Model to extract layer names from.
            backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
            final_feat_only (bool, optional): Whether only extract the final output of the backbone.

        Returns:
            list[str]: List of layer names.
        """        
        if final_feat_only is True:
            return ['blocks']
        layer_names = ["patch_embed"]
        if backbone_only is False:
            layer_names.extend(["head_drop", "head"])
        for layer_name, layer in vit.named_modules():
            if re.fullmatch("blocks.\d+.norm1", layer_name):
                layer_names.append(layer_name)
            elif re.fullmatch("blocks.\d+.attn", layer_name):
                layer_names.append(layer_name)
            elif re.fullmatch("blocks.\d+.mlp", layer_name):
                layer_names.append(layer_name)
            elif re.fullmatch("blocks.\d+.mlp.act", layer_name):
                layer_names.append(layer_name)
        return layer_names
    
    @classmethod
    def get_yamnet_layers(cls, yamnet: nn.Module, backbone_only: bool = False, final_feat_only: bool = False) -> list[str]:
        """Get the names of YAMNet layers in a model.

        Args:
            yamnet (nn.Module): YAMNet Model to extract layer names from.
            backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
            final_feat_only (bool, optional): Whether only extract the final output of the backbone.

        Returns:
            list[str]: List of layer names.
        """        
        if final_feat_only is True:
            return ['model.layer14']
        layer_names = []
        if backbone_only is False:
            layer_names.extend(['model.classifier'])
        for layer_name, layer in yamnet.named_modules():
            if isinstance(layer, nn.ReLU):
                layer_names.append(layer_name)
        return layer_names

    @classmethod
    def get_feats_layers(cls, model_name: str, model: nn.Module, 
                         backbone_only: bool = False, 
                         final_feat_only: bool = False) -> list[str]:
        """Get the names of layers in a model.

        Args:
            model_name (str): Name of the model in the timm library.
            model (nn.Module): Model to extract layer names from.
            backbone_only (bool, optional): Whether to extract only the backbone layers. Defaults to False.
            final_feat_only (bool, optional): Whether only extract the final output of the backbone.

        Returns:
            list[str]: List of layer names.
        """        
        if re.fullmatch(r'resnet\d+', model_name):
            layers = cls.get_resnet_layers(model, backbone_only, final_feat_only)
        elif re.fullmatch(r'resnetv2_\d+', model_name):
            layers = cls.get_resnetv2_layers(model, backbone_only, final_feat_only)
        elif re.fullmatch(r'vit_\w+_patch\d+_\d+', model_name):
            layers = cls.get_vit_layers(model, backbone_only, final_feat_only)
        elif model_name.startswith('mobilenetv'):
            layers = cls.get_mobilenet_layers(model, backbone_only, final_feat_only)
        elif re.fullmatch(r'efficientnet_\w+', model_name):
            layers = cls.get_efficientnet_layers(model, backbone_only, final_feat_only)
        elif model_name == 'yamnet':
            layers = cls.get_yamnet_layers(model, backbone_only, final_feat_only)
        else:
            raise ValueError(f'Unsupported model {model_name}')
        return cls._layer_sort(model, layers)

'''
resnetv2_50; 52 layers
['stem', 'norm', 'head.global_pool', 'head', 'stages.0.blocks.0.norm1.act', 'stages.0.blocks.0.norm2.act', 'stages.0.blocks.0.norm3.act', 'stages.0.blocks.1.norm1.act', 'stages.0.blocks.1.norm2.act', 'stages.0.blocks.1.norm3.act', 'stages.0.blocks.2.norm1.act', 'stages.0.blocks.2.norm2.act', 'stages.0.blocks.2.norm3.act', 'stages.1.blocks.0.norm1.act', 'stages.1.blocks.0.norm2.act', 'stages.1.blocks.0.norm3.act', 'stages.1.blocks.1.norm1.act', 'stages.1.blocks.1.norm2.act', 'stages.1.blocks.1.norm3.act', 'stages.1.blocks.2.norm1.act', 'stages.1.blocks.2.norm2.act', 'stages.1.blocks.2.norm3.act', 'stages.1.blocks.3.norm1.act', 'stages.1.blocks.3.norm2.act', 'stages.1.blocks.3.norm3.act', 'stages.2.blocks.0.norm1.act', 'stages.2.blocks.0.norm2.act', 'stages.2.blocks.0.norm3.act', 'stages.2.blocks.1.norm1.act', 'stages.2.blocks.1.norm2.act', 'stages.2.blocks.1.norm3.act', 'stages.2.blocks.2.norm1.act', 'stages.2.blocks.2.norm2.act', 'stages.2.blocks.2.norm3.act', 'stages.2.blocks.3.norm1.act', 'stages.2.blocks.3.norm2.act', 'stages.2.blocks.3.norm3.act', 'stages.2.blocks.4.norm1.act', 'stages.2.blocks.4.norm2.act', 'stages.2.blocks.4.norm3.act', 'stages.2.blocks.5.norm1.act', 'stages.2.blocks.5.norm2.act', 'stages.2.blocks.5.norm3.act', 'stages.3.blocks.0.norm1.act', 'stages.3.blocks.0.norm2.act', 'stages.3.blocks.0.norm3.act', 'stages.3.blocks.1.norm1.act', 'stages.3.blocks.1.norm2.act', 'stages.3.blocks.1.norm3.act', 'stages.3.blocks.2.norm1.act', 'stages.3.blocks.2.norm2.act', 'stages.3.blocks.2.norm3.act']
'''

'''
resnetv2_50, final_feat_only=True
['stages']
'''

'''
vit_base_patch16_384; 51 layers
['patch_embed', 'head_drop', 'head', 'blocks.0.norm1', 'blocks.0.attn', 'blocks.0.mlp', 'blocks.0.mlp.act', 'blocks.1.norm1', 'blocks.1.attn', 'blocks.1.mlp', 'blocks.1.mlp.act', 'blocks.2.norm1', 'blocks.2.attn', 'blocks.2.mlp', 'blocks.2.mlp.act', 'blocks.3.norm1', 'blocks.3.attn', 'blocks.3.mlp', 'blocks.3.mlp.act', 'blocks.4.norm1', 'blocks.4.attn', 'blocks.4.mlp', 'blocks.4.mlp.act', 'blocks.5.norm1', 'blocks.5.attn', 'blocks.5.mlp', 'blocks.5.mlp.act', 'blocks.6.norm1', 'blocks.6.attn', 'blocks.6.mlp', 'blocks.6.mlp.act', 'blocks.7.norm1', 'blocks.7.attn', 'blocks.7.mlp', 'blocks.7.mlp.act', 'blocks.8.norm1', 'blocks.8.attn', 'blocks.8.mlp', 'blocks.8.mlp.act', 'blocks.9.norm1', 'blocks.9.attn', 'blocks.9.mlp', 'blocks.9.mlp.act', 'blocks.10.norm1', 'blocks.10.attn', 'blocks.10.mlp', 'blocks.10.mlp.act', 'blocks.11.norm1', 'blocks.11.attn', 'blocks.11.mlp', 'blocks.11.mlp.act']
'''


'''
resnet50; 51 layers
['maxpool', 'layer1.0.act1', 'layer1.0.act2', 'layer1.0.act3', 'layer1.1.act1', 'layer1.1.act2', 'layer1.1.act3', 'layer1.2.act1', 'layer1.2.act2', 'layer1.2.act3', 'layer2.0.act1', 'layer2.0.act2', 'layer2.0.act3', 'layer2.1.act1', 'layer2.1.act2', 'layer2.1.act3', 'layer2.2.act1', 'layer2.2.act2', 'layer2.2.act3', 'layer2.3.act1', 'layer2.3.act2', 'layer2.3.act3', 'layer3.0.act1', 'layer3.0.act2', 'layer3.0.act3', 'layer3.1.act1', 'layer3.1.act2', 'layer3.1.act3', 'layer3.2.act1', 'layer3.2.act2', 'layer3.2.act3', 'layer3.3.act1', 'layer3.3.act2', 'layer3.3.act3', 'layer3.4.act1', 'layer3.4.act2', 'layer3.4.act3', 'layer3.5.act1', 'layer3.5.act2', 'layer3.5.act3', 'layer4.0.act1', 'layer4.0.act2', 'layer4.0.act3', 'layer4.1.act1', 'layer4.1.act2', 'layer4.1.act3', 'layer4.2.act1', 'layer4.2.act2', 'layer4.2.act3', 'global_pool.pool', 'fc']
'''

