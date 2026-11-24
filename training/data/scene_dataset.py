"""Compressed scene shards, content-addressed maps and strict integrity checks."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import re

from .targets import digest


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def gzip_lines(path,rows):
    with Path(path).open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
            with io.TextIOWrapper(compressed,encoding='utf-8') as text:
                for row in rows:text.write(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')


class SceneWriter:
    def __init__(self,root,shard_size):
        self.root=Path(root);self.shard_size=shard_size
        (self.root/'shards').mkdir(parents=True,exist_ok=True)
        (self.root/'maps').mkdir(parents=True,exist_ok=True)
        self.pending=[];self.shards=[];self.maps={};self.scene_ids=set()

    def add(self,scene):
        if scene['scene_id'] in self.scene_ids:raise ValueError('Duplicate scene identity')
        self.scene_ids.add(scene['scene_id'])
        geometry=scene['input'].pop('map_geometry')
        key=digest(geometry)
        if key not in self.maps:
            path=self.root/'maps'/(key+'.json.gz')
            gzip_lines(path,[geometry])
            self.maps[key]=file_hash(path)
        scene['map_ref']=key
        self.pending.append(scene)
        if len(self.pending)>=self.shard_size:self.flush()

    def flush(self):
        if not self.pending:return
        path=self.root/'shards'/f'{len(self.shards):05d}.jsonl.gz'
        gzip_lines(path,self.pending)
        self.shards.append(dict(path=str(path.relative_to(self.root)),sha256=file_hash(path),scenes=len(self.pending)))
        self.pending=[]


def read_manifest(root):
    root=Path(root)
    if (root/'FAILED.json').exists():raise ValueError('Dataset preparation failed; use a completed dataset')
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest.get('schema_version')!=1 or manifest.get('manifest_sha256')!=digest(
            {k:v for k,v in manifest.items() if k!='manifest_sha256'}):
        raise ValueError('Dataset manifest integrity check failed')
    if manifest.get('preparation_validation',{}).get('status')!='passed':raise ValueError('Dataset preparation validation is incomplete')
    return manifest


def iter_scenes(root,split=None,*,allow_unreviewed=False):
    """The opt-in is for preparation/inspection, not permission to report test scores."""
    root=Path(root).resolve();manifest=read_manifest(root)
    if not manifest['training_ready'] and not allow_unreviewed:
        raise ValueError('Dataset has no reviewed train/validation split; inspection requires allow_unreviewed=True')
    yield from _read_scenes(root,manifest,split)


def validate_shards(root,manifest):
    return sum(1 for _ in _read_scenes(Path(root).resolve(),manifest,None))


def _read_scenes(root,manifest,split):
    from .bag_reader import input_digest
    if split is not None and split not in {'train','val','test','unassigned'}:raise ValueError('Unknown split')
    if file_hash(root/'sampling.json')!=manifest['sampling_sha256']:raise ValueError('Sampling artifact changed')
    weights=json.loads((root/'sampling.json').read_text())['weights']
    maps={}
    for shard in manifest['shards']:
        path=(root/shard['path']).resolve()
        if not path.is_relative_to(root):raise ValueError('Shard path escapes dataset')
        if file_hash(path)!=shard['sha256']:raise ValueError('Scene shard changed')
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            count=0
            for line in stream:
                count+=1;scene=json.loads(line)
                expected=manifest['bag_assignments'][scene['bag_id']]
                if scene['split']!=expected['split'] or scene['session_group']!=expected['session_group']:
                    raise ValueError('Scene violates session assignment')
                if split is not None and scene['split']!=split:continue
                key=scene['map_ref']
                if not re.fullmatch(r'[a-f0-9]{64}',key) or key not in manifest['maps']:raise ValueError('Invalid map reference')
                if key not in maps:
                    map_path=root/'maps'/(key+'.json.gz')
                    if file_hash(map_path)!=manifest['maps'][key]:raise ValueError('Map artifact changed')
                    with gzip.open(map_path,'rt',encoding='utf-8') as source:maps[key]=json.load(source)
                    if digest(maps[key])!=key:raise ValueError('Map content identity differs')
                # Detach so a consumer cannot mutate another scene's input map.
                from copy import deepcopy
                scene['input']['map_geometry']=deepcopy(maps[key])
                if input_digest(scene['input'])!=scene['input_sha256']:raise ValueError('Observed input identity changed')
                for actor in scene['targets']['actors']:
                    actor['sample_weight']=weights.get(scene['scene_id']+':'+actor['track_id'],1.)
                yield scene
            if count!=shard['scenes']:raise ValueError('Shard scene count differs')
