"""Missing schemas require exact hashes; schema references cannot bypass layout checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
from training.data.inventory import schema_check

H='RIHS01_'+'1'*64
OTHER='RIHS01_'+'2'*64
resolve=lambda name:NS(get_fields_and_field_types=lambda:{'data':'sequence<double, 240>'})

class SchemaReferenceTests(unittest.TestCase):
    def test_exact_installed_hash_is_sufficient_when_definition_missing(self):
        with patch('training.data.inventory._installed_type_hash',return_value=(H,'installed.json')):
            result=schema_check(None,'example/msg/Track',resolve,recorded_hash=H)
        self.assertEqual(result['status'],'type_hash_match')

    def test_mismatched_and_zero_hashes_are_not_deserialized(self):
        with patch('training.data.inventory._installed_type_hash',return_value=(OTHER,'installed.json')):
            self.assertEqual(schema_check(None,'example/msg/Track',resolve,recorded_hash=H)['status'],'unverified')
            self.assertEqual(schema_check(None,'example/msg/Track',resolve,recorded_hash='RIHS01_'+'0'*64)['status'],'unverified')

    def test_same_hash_reference_still_checks_nested_layout_and_bounds(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'reference.mcap';path.write_bytes(b'reference')
            historical=NS(encoding='ros2msg',encoded_message_definition='float64[<=20] data\n')
            with patch('training.data.inventory._installed_type_hash',return_value=(OTHER,'installed.json')),patch('training.data.inventory._reference_schemas',return_value=({('example/msg/Track',H):historical},'source-sha')):
                result=schema_check(None,'example/msg/Track',resolve,recorded_hash=H,reference_bags=[str(path)])
                self.assertEqual(result['status'],'compatible_bound_widening')
                bad=lambda name:NS(get_fields_and_field_types=lambda:{'data':'sequence<double, 240>','extra':'float'})
                self.assertEqual(schema_check(None,'example/msg/Track',bad,recorded_hash=H,reference_bags=[str(path)])['status'],'incompatible')
                self.assertEqual(result['schema_reference_sha256'],'source-sha')

    def test_reference_with_wrong_hash_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'reference.mcap';path.touch()
            historical=NS(encoding='ros2msg',encoded_message_definition='float64[<=20] data\n')
            with patch('training.data.inventory._installed_type_hash',return_value=(OTHER,'installed.json')),patch('training.data.inventory._reference_schemas',return_value=({('example/msg/Track',OTHER):historical},'sha')):
                result=schema_check(None,'example/msg/Track',resolve,recorded_hash=H,reference_bags=[str(path)])
                self.assertEqual(result['status'],'unverified')

if __name__=='__main__':unittest.main()
