"""Permit the specific package relocation without relaxing code/data resume checks."""
from copy import deepcopy

BEFORE_RUNNER_SHA='823a22b583bf11fc55b0435796f376660324acbdcfa2dfb98c34bd89de535d24'
AFTER_RUNNER_SHA='3f4ada4676226c2ac36906e84e6831aa247a7555fac8dc989a2f1f728297ebcb'
OLD='/artemis/prediction/simpl_original/'
NEW='/artemis/prediction_simpl/'


def equivalent_relocated_identity(previous,current):
    old=deepcopy(previous);new=deepcopy(current)
    prior=old.get('code_sha256',{});present=new.get('code_sha256',{})
    if not any(OLD in key for key in prior):return False
    runner=[key for key in present if key.endswith('/training/joint_runner.py')]
    if len(runner)!=1:return False
    runner=runner[0]
    if prior.get(runner)!=BEFORE_RUNNER_SHA or present[runner]!=AFTER_RUNNER_SHA:return False
    # The new helper is the sole added source; all existing numerical modules
    # must match byte-for-byte after canonicalizing the relocated package path.
    helper=runner.removesuffix('joint_runner.py')+'source_relocation.py'
    if helper not in present or helper in prior:return False
    old['code_sha256']={key.replace(OLD,NEW):value for key,value in prior.items()}
    if len(old['code_sha256'])!=len(prior):return False
    old['code_sha256'][runner]=AFTER_RUNNER_SHA
    new['code_sha256'].pop(helper)
    return old==new
