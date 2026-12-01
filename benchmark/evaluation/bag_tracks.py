"""Stable per-track colours shared by the Rerun and plain video views."""
import colorsys


def track_palette(frames):
    colors={}
    for frame in frames:
        for actor in frame['actors']:
            key=actor['track_id']
            if key not in colors:
                index=len(colors)
                rgb=colorsys.hsv_to_rgb((index*.618033988749895)%1.,(.60,.45,.30)[index%3],1.)
                colors[key]=tuple(int(255*value) for value in rgb)
    colors['AV']=(255,255,255)
    return colors


def line_color(rgb):
    h,s,v=colorsys.rgb_to_hsv(*(value/255 for value in rgb))
    return tuple(int(255*value) for value in colorsys.hsv_to_rgb(h,min(1.,s+.12),v))