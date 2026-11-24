"""Future-label isolation, masked supervision, session splits and artifact integrity."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from training.data.bag_reader import input_digest
from training.data.scene_builder import load_scene_config
from training.data.scene_dataset import SceneWriter,file_hash,iter_scenes,write_json
from training.data.splits import assign_bags,sampling_weights,split_readiness,validate_membership
from training.data.targets import ReferenceIndex,build_scene,digest


def labels(end=12.,start=0.,floor=0,klass='car'):
    return [dict(bag_id='bag',track_id='7',reset_index=0,generation_start_ns=floor,class_id=klass,
                 frame_id='odom',observation_time_ns=i*100_000_000,tracking_epoch_ns=i*100_000_000,
                 available_record_ns=i*100_000_000,available_event_index=i,x=i*.1,y=0.,z=0.)
            for i in range(round(start*10),round(end*10)+1)]


def frame(epoch=5_000_000_000):
    actor=dict(track_id='7',is_ego=False,object_type='vehicle',states=[dict(
        time_s=(i-49)*.1,timestep=i,x=epoch/1e9+(i-49)*.1,y=0.,heading_rad=0.,vx_mps=1.,vy_mps=0.) for i in range(50)])
    ego=deepcopy(actor);ego.update(track_id='AV',is_ego=True)
    payload=dict(actors=[actor,ego],map_geometry={'lane_segments':{'1':{'id':1}},'pedestrian_crossings':{},'drivable_areas':{}},
                 frame_id='odom',scenario_id='test')
    return NS(bag_id='bag',epoch_ns=epoch,event_index=100,available_record_ns=epoch+10,
              reset_index=0,payload=payload,snapshot={'actors':[dict(track_id='7',class_id='car',generation_start_ns=0)]},
              active_map={'metadata':{'epoch':1}})


class TargetTests(unittest.TestCase):
    def setUp(self):self.quality=load_scene_config()['quality']

    def build(self,rows,current=None):
        current=current or frame()
        index=ReferenceIndex(rows,self.quality,'odom')
        return build_scene(current,index,self.quality,['7','AV']),index

    def test_complete_future_alignment_and_ego_mask(self):
        scene,_=self.build(labels())
        target,ego=scene['targets']['actors']
        self.assertTrue(target['train_mask']);self.assertEqual(sum(target['valid']),60)
        self.assertAlmostEqual(target['xy_m'][0][0],5.1)
        self.assertAlmostEqual(target['xy_m'][-1][0],11.)
        self.assertFalse(ego['train_mask']);self.assertEqual(ego['reasons'],['ego_context_only'])
        self.assertEqual(scene['targets']['actor_track_ids'],['7','AV'])

    def test_forecasts_interpolate_on_their_own_header_grid(self):
        scene,_=self.build(labels(),frame(5_007_000_000))
        target=scene['targets']['actors'][0]
        self.assertAlmostEqual(target['xy_m'][0][0],5.107)
        self.assertEqual(target['future_sampling']['interpolated'],60)

    def test_partial_future_has_explicit_mask_and_no_endpoint_hold(self):
        scene,_=self.build(labels(end=8.))
        target=scene['targets']['actors'][0]
        self.assertEqual(target['valid_future_steps'],30)
        self.assertFalse(target['train_mask']);self.assertIn('incomplete_future',target['reasons'])
        self.assertEqual(target['xy_m'][30],[0.,0.]);self.assertFalse(target['valid'][30])
        self.quality['require_full_future']=False
        scene,_=self.build(labels(end=8.))
        self.assertTrue(scene['targets']['actors'][0]['train_mask'])
        self.assertEqual(scene['targets']['actors'][0]['effective_horizon_s'],3.)

    def test_gap_cannot_be_bridged_or_rejoined_later(self):
        rows=[r for r in labels() if not 7.<r['observation_time_ns']/1e9<7.5]
        scene,index=self.build(rows)
        target=scene['targets']['actors'][0]
        self.assertEqual(target['valid_future_steps'],20)
        self.assertEqual(index.diagnostics['long_gap'],1)
        self.assertFalse(any(target['valid'][20:]))

    def test_class_jump_and_invalid_position_break_future_segments(self):
        for variant in ('class','jump','invalid'):
            rows=labels()
            for row in rows:
                if row['observation_time_ns']>=7_000_000_000:
                    if variant=='class':row['class_id']='truck'
                    if variant=='jump':row['x']+=100.
                if variant=='invalid' and row['observation_time_ns']==7_000_000_000:row['x']=float('nan')
            scene,index=self.build(rows)
            self.assertLess(scene['targets']['actors'][0]['valid_future_steps'],60)
            self.assertFalse(scene['targets']['actors'][0]['train_mask'])
            self.assertGreater(index.diagnostics['quality_segments'],1)

    def test_generation_identity_prevents_track_id_reuse(self):
        scene,_=self.build(labels(floor=1))
        self.assertIn('no_reference_segment_at_cutoff',scene['targets']['actors'][0]['reasons'])
        self.assertFalse(scene['targets']['actors'][0]['train_mask'])

    def test_future_changes_never_change_observed_inputs(self):
        original=frame();before=deepcopy(original.payload)
        scene,_=self.build(labels(),original)
        changed=labels()
        for row in changed:
            if row['observation_time_ns']>original.epoch_ns:row['x']+=1000.
        other,_=self.build(changed,original)
        self.assertEqual(scene['input_sha256'],other['input_sha256'])
        self.assertEqual(scene['input'],other['input']);self.assertEqual(before,original.payload)
        self.assertNotEqual(scene['targets'],other['targets'])

    def test_quality_break_in_observed_history_masks_supervision(self):
        rows=labels()
        for row in rows:
            if row['observation_time_ns']>=4_000_000_000:row['x']+=20
        scene,_=self.build(rows)
        self.assertIn('history_crosses_quality_break',scene['targets']['actors'][0]['reasons'])

    def test_motion_buckets_use_past_only_and_keep_stationary_targets(self):
        stopped=frame()
        for state in stopped.payload['actors'][0]['states']:state['x']=5.
        scene,_=self.build(labels(),stopped)
        target=scene['targets']['actors'][0]
        self.assertEqual(target['quality']['motion_bucket'],'stationary')
        self.assertTrue(target['train_mask'])

    def test_duplicate_label_identity_is_rejected(self):
        rows=labels();rows.append(deepcopy(rows[0]))
        with self.assertRaises(ValueError):ReferenceIndex(rows,self.quality,'odom')


class SplitTests(unittest.TestCase):
    def test_whole_session_stays_together_and_default_requires_review(self):
        plan=dict(schema_version=1,reviewed=False,groups={'session':dict(bag_patterns=['bag*'],split='unassigned')})
        assigned=assign_bags(['bag0','bag1'],plan)
        rows=[dict(bag_id=bag,**value) for bag,value in assigned.items()]
        self.assertTrue(validate_membership(rows,assigned)['whole_session_assignment'])
        rows[1]['split']='val'
        with self.assertRaises(ValueError):validate_membership(rows,assigned)
        self.assertFalse(split_readiness(plan,{'unassigned':2})['training_ready'])

    def test_ambiguous_or_uncovered_bag_assignment_is_rejected(self):
        plan=dict(schema_version=1,reviewed=False,groups={
            'one':dict(bag_patterns=['bag*'],split='train'),'two':dict(bag_patterns=['*'],split='val')})
        with self.assertRaises(ValueError):assign_bags(['bag0'],plan)
        plan['groups'].pop('two')
        with self.assertRaises(ValueError):assign_bags(['other'],plan)

    def test_reviewed_plan_needs_independent_training_and_validation(self):
        plan=dict(reviewed=True)
        self.assertFalse(split_readiness(plan,{'train':10})['training_ready'])
        self.assertTrue(split_readiness(plan,{'train':10,'val':2})['training_ready'])

    def test_weights_balance_buckets_and_encounters_without_validation_data(self):
        rows=[dict(sample_id=str(i),split='train',class_id=cls,motion_bucket=motion,encounter_id=encounter)
              for i,(cls,motion,encounter) in enumerate([('car','moving','a'),('car','moving','a'),
                                                        ('car','moving','b'),('pedestrian','stationary','c')])]
        weights=sampling_weights(rows)
        self.assertAlmostEqual(weights['0']+weights['1'],weights['2'])
        self.assertAlmostEqual(sum(weights[str(i)] for i in (0,1,2)),weights['3'])
        self.assertAlmostEqual(sum(weights.values())/len(weights),1.)
        rows.append(dict(sample_id='val',split='val',class_id='bicycle',motion_bucket='moving',encounter_id='val'))
        self.assertEqual(weights,sampling_weights(rows))


class StorageTests(unittest.TestCase):
    def dataset(self,root):
        q=load_scene_config()['quality'];current=frame()
        scene=build_scene(current,ReferenceIndex(labels(),q,'odom'),q,['7','AV'])
        scene.update(session_group='session',split='unassigned')
        expected=scene['input_sha256'];second=deepcopy(scene);second['scene_id']='second'
        writer=SceneWriter(root,1);writer.add(scene);writer.add(second);writer.flush()
        write_json(root/'sampling.json',{'weights':{}})
        manifest=dict(schema_version=1,training_ready=False,bag_assignments={'bag':dict(session_group='session',split='unassigned')},
                      preparation_validation={'status':'passed'},shards=writer.shards,maps=writer.maps,
                      sampling_sha256=file_hash(root/'sampling.json'))
        manifest['manifest_sha256']=digest(manifest);write_json(root/'manifest.json',manifest)
        return expected,writer

    def test_roundtrip_deduplicates_maps_and_requires_review_for_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);expected,writer=self.dataset(root)
            self.assertEqual(len(writer.maps),1)
            with self.assertRaises(ValueError):list(iter_scenes(root))
            scenes=list(iter_scenes(root,allow_unreviewed=True))
            self.assertEqual(len(scenes),2)
            self.assertTrue(all(input_digest(scene['input'])==expected for scene in scenes))
            scenes[0]['input']['map_geometry']['lane_segments']['1']['id']=99
            self.assertEqual(scenes[1]['input']['map_geometry']['lane_segments']['1']['id'],1)

    def test_corrupt_shard_or_failed_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.dataset(root)
            (root/'shards/00000.jsonl.gz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'shard changed'):list(iter_scenes(root,allow_unreviewed=True))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.dataset(root);write_json(root/'FAILED.json',{'status':'failed'})
            with self.assertRaisesRegex(ValueError,'preparation failed'):list(iter_scenes(root,allow_unreviewed=True))


if __name__=='__main__':unittest.main()
