"""A package move may rename sources, but cannot mask numerical/data changes."""
from copy import deepcopy
import unittest
from training.source_relocation import equivalent_relocated_identity,BEFORE_RUNNER_SHA,AFTER_RUNNER_SHA

def identities():
    old=dict(protocol={'loss':'same'},dataset_manifest_sha256='dataset',code_sha256={
        '/lab/training/joint_runner.py':BEFORE_RUNNER_SHA,
        '/ws/artemis/prediction/simpl_original/simpl_original/preprocessing.py':'same-bytes',
        '/lab/training/joint_losses.py':'same-loss'})
    new=deepcopy(old);new['code_sha256']={
        '/lab/training/joint_runner.py':AFTER_RUNNER_SHA,
        '/lab/training/source_relocation.py':'new-helper',
        '/ws/artemis/prediction_simpl/simpl_original/preprocessing.py':'same-bytes',
        '/lab/training/joint_losses.py':'same-loss'}
    return old,new

class SourceRelocationTests(unittest.TestCase):
    def test_exact_relocation_is_accepted_without_mutating_identities(self):
        a,b=identities();before=deepcopy((a,b))
        self.assertTrue(equivalent_relocated_identity(a,b));self.assertEqual((a,b),before)

    def test_other_changes_are_rejected(self):
        for changed in ['data','objective','numerical_code','unknown_runner','new_code']:
            a,b=identities()
            if changed=='data':b['dataset_manifest_sha256']='different'
            if changed=='objective':b['protocol']['loss']='different'
            if changed=='numerical_code':b['code_sha256']['/lab/training/joint_losses.py']='different'
            if changed=='unknown_runner':b['code_sha256']['/lab/training/joint_runner.py']='different'
            if changed=='new_code':b['code_sha256']['/lab/training/something.py']='extra'
            with self.subTest(changed=changed):self.assertFalse(equivalent_relocated_identity(a,b))

if __name__=='__main__':unittest.main()
