#!/usr/bin/env python3
"""Watch a camera MCAP in ffplay: play_bag_video.py 48 (or a full bag path)."""
import argparse
from itertools import chain,islice
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.video_playback import video_packets


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag',help='Test bag number 48–55, or path to an MCAP file')
    parser.add_argument('--topic',default='/camera/front/center/video')
    parser.add_argument('--fps',type=float,help='Override frame rate inferred from video timestamps')
    parser.add_argument('--check',action='store_true',help='Decode with ffmpeg without opening a window')
    args=parser.parse_args()
    path=Path(args.bag).expanduser()
    if args.bag.isdigit():
        if not 48<=int(args.bag)<=55:parser.error('Test bag number must be 48–55; otherwise give a file path')
        path=ROOT.parent/'data/rosbags/2026-10-28_manual_driving_full'/f'2026-10-28_manual_driving_{int(args.bag)}.mcap'
    if not path.is_file():parser.error(f'Missing MCAP: {path}')
    tool='ffmpeg' if args.check else 'ffplay'
    if shutil.which(tool) is None:parser.error(f'{tool} is missing; install ffmpeg')
    try:
        packets=video_packets(path,args.topic);initial=list(islice(packets,32))
    except ImportError:parser.error('Source /opt/ros/jazzy/setup.bash and use system python3 (rosbag2_py required)')
    if not initial:parser.error('No video frames')
    differences=[b[0]-a[0] for a,b in zip(initial,initial[1:]) if b[0]>a[0]]
    fps=args.fps if args.fps is not None else (1/statistics.median(differences) if differences else 20.)
    if not 0<fps<1000:parser.error('Invalid frame rate')
    codec=initial[0][1];formats={'h264':'h264','h265':'hevc','hevc':'hevc'}
    if codec not in formats:parser.error(f'Unsupported elementary-stream format: {codec}')
    command=[tool,'-hide_banner','-loglevel','error']
    if not args.check:command+=['-autoexit','-window_title',path.name]
    command+=['-f',formats[codec],'-framerate',str(fps),'-i','pipe:0']
    if args.check:command+=['-f','null','-']
    print(f'{"Checking" if args.check else "Playing"} {path.name}: {codec}, {fps:.2f} fps',flush=True)
    player=subprocess.Popen(command,stdin=subprocess.PIPE)
    count=0;closed=False
    try:
        for _,current_codec,data in chain(initial,packets):
            if current_codec!=codec:raise ValueError('Codec changed within bag')
            player.stdin.write(data);count+=1
    except (BrokenPipeError,KeyboardInterrupt):closed=True
    finally:
        try:player.stdin.close()
        except BrokenPipeError:pass
        if closed and player.poll() is None:player.terminate()
        result=player.wait()
    if not closed and result:raise RuntimeError(f'{tool} failed with exit code {result}')
    if not closed:print(f'Finished: {count} video packets',flush=True)

if __name__=='__main__':main()
