"""Original SIMPL with explicit LoRA/scorer/configurable regression trainability policies."""
from copy import deepcopy
import json

import torch
from torch import nn

from benchmark.project_paths import project_path
from training.joint_config import load_joint_config,validate_joint_config
from .lora import install_qv_lora
from .original import TrainableOriginalSimpl


class JointOriginalSimpl(TrainableOriginalSimpl):
    def __init__(self,settings=None,*,experiment=None,device=None,trainable=None):
        config=deepcopy(experiment) if experiment is not None else load_joint_config()
        validate_joint_config(config)
        if config['adaptation']['lora']['dropout']!=0:
            raise ValueError('Packed-weight LoRA currently requires dropout zero')
        requested=trainable or config['adaptation']['mode']
        if requested not in {'frozen','lora_score','lora_joint'}:raise ValueError('Unsupported joint trainable mode')
        settings=settings if settings is not None else json.loads(project_path(config['model_config']).read_text())
        # Parent construction verifies native features, source revision and base
        # checkpoint before any attention weights are parametrized.
        super().__init__(settings,device=device or config['device'],trainable='frozen')
        self.experiment=config
        self.native_parameter_count=sum(p.numel() for p in self.model.parameters())
        self.target_modules=tuple(config['adaptation']['lora']['target_modules'])
        self.score_head=config['adaptation']['score_head']
        self.regression_head=config['adaptation']['regression_head']
        expected_type=nn.Sequential if self.regression_head=='pred_net.reg' else nn.Linear
        if not isinstance(self.model.get_submodule(self.regression_head),expected_type):
            raise ValueError('Configured regression target has an unexpected module type')
        lora=config['adaptation']['lora']
        targets=[self.model.get_submodule(name) for name in self.target_modules]
        if any(not isinstance(target,nn.MultiheadAttention) for target in targets):
            raise ValueError('Configured fusion target is not MultiheadAttention')
        devices=[self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(config['seed'])
            for target in targets:install_qv_lora(target,rank=lora['rank'],alpha=lora['alpha'])
        self._role_names={name:[] for name in ('lora','score_head','regression_head')}
        for name,_ in self.model.named_parameters():
            if any(name.startswith(target+'.parametrizations.in_proj_weight.0.') for target in self.target_modules):
                self._role_names['lora'].append(name)
            elif name.startswith(self.score_head+'.'):self._role_names['score_head'].append(name)
            elif name.startswith(self.regression_head+'.'):self._role_names['regression_head'].append(name)
        if not all(self._role_names.values()):raise RuntimeError('An intended adaptation parameter group is empty')
        self.set_trainable(requested).eval()

    def set_trainable(self,mode):
        # The parent invokes this method before adapter installation is complete.
        if not hasattr(self,'_role_names'):return super().set_trainable(mode)
        if mode not in {'frozen','lora_score','lora_joint'}:raise ValueError('Unsupported joint trainable mode')
        enabled=set()
        if mode!='frozen':enabled.update(self._role_names['lora']+self._role_names['score_head'])
        if mode=='lora_joint':enabled.update(self._role_names['regression_head'])
        for name,parameter in self.model.named_parameters():
            parameter.requires_grad_(name in enabled)
            if name not in enabled:parameter.grad=None
        self.trainable_mode=mode
        self.train(self.training)
        self.assert_trainability()
        return self

    def train(self,mode=True):
        if not hasattr(self,'_role_names'):return super().train(mode)
        if not isinstance(mode,bool):raise ValueError('Training mode must be boolean')
        # Evaluation behavior does not disable autograd through the shared fusion
        # layers. All frozen normalization/dropout and attention stay in eval.
        nn.Module.train(self,False)
        self.training=mode
        if self.trainable_mode!='frozen':
            self.model.get_submodule(self.score_head).train(mode)
            for path in self.target_modules:
                self.model.get_submodule(path).parametrizations.in_proj_weight[0].train(mode)
        if self.trainable_mode=='lora_joint':self.model.get_submodule(self.regression_head).train(mode)
        return self

    def parameter_roles(self):
        parameters=dict(self.model.named_parameters())
        return {role:[name for name in names if parameters[name].requires_grad] for role,names in self._role_names.items()}

    def assert_trainability(self):
        expected=set()
        if self.trainable_mode!='frozen':expected.update(self._role_names['lora']+self._role_names['score_head'])
        if self.trainable_mode=='lora_joint':expected.update(self._role_names['regression_head'])
        actual={name for name,p in self.model.named_parameters() if p.requires_grad}
        if actual!=expected:raise AssertionError('Joint adaptation trainability differs from its explicit policy')

    def parameter_report(self):
        report=super().parameter_report();parameters=dict(self.model.named_parameters())
        report.update(native_parameters=self.native_parameter_count,
            added_lora_parameters=report['total']-self.native_parameter_count,
            target_modules=list(self.target_modules),
            groups={role:dict(parameters=sum(parameters[name].numel() for name in names),names=names)
                    for role,names in self.parameter_roles().items()})
        return report
