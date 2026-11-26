"""Joint experiment definitions cannot silently execute scorer-only training."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from training.joint_config import FUSION_TARGETS,load_joint_config,validate_joint_config
from training.runner import load_training_config,run_training,validate_config


class JointConfigurationTests(unittest.TestCase):
    def setUp(self):self.config=load_joint_config()

    def test_default_protocol_matches_scoring_control(self):
        scoring=load_training_config()
        for name in ('dataset','model_config','seed','epochs','batch_size','shuffle_buffer',
                     'gradient_clip_norm','early_stopping_patience','scheduler','evaluation','selection','smoke'):
            self.assertEqual(self.config[name],scoring[name])
        self.assertNotEqual(self.config['output'],scoring['output'])
        self.assertEqual(self.config['adaptation']['lora']['target_modules'],list(FUSION_TARGETS))
        self.assertEqual(self.config['adaptation']['lora']['rank'],4)
        self.assertEqual(self.config['loss']['scoring']['objective'],'hard_best_ce')
        self.assertEqual(self.config['loss']['regression']['horizon_s'],6.)

    def test_full_mlp_configuration_disables_stopping_and_uses_six_seconds(self):
        config=load_joint_config(Path(__file__).resolve().parents[1]/'config/training/joint_full_mlp.json')
        self.assertIsNone(config['early_stopping_patience'])
        self.assertEqual(config['adaptation']['regression_head'],'pred_net.reg')
        self.assertEqual(config['adaptation']['score_head'],'pred_net.cls')
        self.assertEqual(config['selection']['horizon_s'],6.)
        self.assertEqual(config['evaluation']['horizons_s'],[6.])
        self.assertNotEqual(config['output'],self.config['output'])
        for invalid in (0,-1,False,'disabled'):
            broken=deepcopy(config);broken['early_stopping_patience']=invalid
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):validate_joint_config(broken)

    def test_validation_does_not_mutate_configuration(self):
        before=deepcopy(self.config);validate_joint_config(self.config)
        self.assertEqual(before,self.config)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'joint.json';path.write_text(json.dumps(before))
            self.assertEqual(load_joint_config(path),before)

    def test_invalid_or_ambiguous_lora_and_layer_policies_rejected(self):
        for path,value in [
            (('adaptation','lora','rank'),True),(('adaptation','lora','rank'),0),
            (('adaptation','lora','rank'),129),(('adaptation','lora','alpha'),0),
            (('adaptation','lora','dropout'),1.),(('adaptation','lora','freeze_base'),False),
            (('adaptation','lora','initialization'),'random_update'),
            (('adaptation','lora','projections'),['k','v']),
            (('adaptation','lora','target_modules'),[FUSION_TARGETS[0]]*2),
            (('adaptation','lora','target_modules'),['actor_net']),
            (('adaptation','freeze_unlisted_parameters'),False),
            (('adaptation','frozen_modules_eval'),False),
            (('adaptation','regression_head'),'pred_net'),
            (('adaptation','initialization'),'hard_best_checkpoint')]:
            config=deepcopy(self.config);target=config
            for key in path[:-1]:target=target[key]
            target[path[-1]]=value
            with self.subTest(path=path,value=value),self.assertRaises(ValueError):validate_joint_config(config)

    def test_optimizer_groups_and_supervised_losses_are_explicit(self):
        for path,value in [
            (('optimizer','learning_rates','lora'),float('nan')),
            (('optimizer','learning_rates','regression_head'),0),
            (('loss','scoring','coefficient'),0),
            (('loss','regression','coefficient'),0),
            (('loss','regression','detach_winner'),False),
            (('loss','regression','winner_source'),'highest_probability'),
            (('loss','regression','horizon_s'),4.),
            (('loss','regression','beta_m'),0),
            (('loss','scoring','require_complete_horizon'),False),
            (('loss','scoring','horizon_s'),3.)]:
            config=deepcopy(self.config);config[path[0]][path[1]][path[2]]=value
            with self.subTest(path=path,value=value),self.assertRaises(ValueError):validate_joint_config(config)

    def test_preservation_is_optional_but_teacher_and_weight_must_agree(self):
        self.assertFalse(self.config['loss']['preservation']['enabled'])
        preservation=self.config['loss']['preservation']
        preservation.update(enabled=True,coefficient=.05)
        validate_joint_config(self.config)
        for key,value in [('coefficient',0),('detach_teacher',False),('teacher','adapted_model'),
                          ('mode_matching','probability_sorted'),('horizon_s',5.)]:
            config=deepcopy(self.config);config['loss']['preservation'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_joint_config(config)
        config=deepcopy(self.config);config['loss']['preservation']['enabled']=False
        with self.assertRaises(ValueError):validate_joint_config(config)

    def test_unknown_fields_and_schema_are_rejected(self):
        for change in ('schema','extra','typo','missing_group'):
            config=deepcopy(self.config)
            if change=='schema':config['schema_version']=1
            if change=='extra':config['learning_rate']=.1
            if change=='typo':config['adaptation']['lora']['rnak']=4
            if change=='missing_group':del config['optimizer']['learning_rates']['lora']
            with self.subTest(change=change),self.assertRaises(ValueError):validate_joint_config(config)

    def test_scorer_runner_rejects_joint_before_reading_data_or_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.config['output']=str(Path(tmp)/'must_not_exist')
            adapter=Mock()
            with patch('training.runner.read_manifest') as reader:
                with self.assertRaisesRegex(ValueError,'Unsupported training config'):
                    run_training(self.config,adapter_factory=adapter)
            reader.assert_not_called();adapter.assert_not_called()
            self.assertFalse(Path(self.config['output']).exists())
        with self.assertRaises(ValueError):validate_config(self.config)
        validate_config(load_training_config())


if __name__=='__main__':unittest.main()
