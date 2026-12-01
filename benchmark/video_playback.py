"""Read the embedded foxglove CompressedVideo CDR schema without ROS type support."""
import struct


def decode_compressed_video(payload):
    """Return (timestamp seconds, codec, elementary-stream packet) for CDR1."""
    if len(payload)<12 or payload[:2] not in (b'\x00\x00',b'\x00\x01'):
        raise ValueError('Expected little/big-endian CDR1 CompressedVideo')
    endian='<' if payload[1]==1 else '>'
    sec,nanosec=struct.unpack_from(endian+'iI',payload,4)
    if nanosec>=1_000_000_000:raise ValueError('Invalid video timestamp')
    offset=12
    def blob(string=False):
        nonlocal offset
        offset=4+((offset-4+3)//4)*4
        if offset+4>len(payload):raise ValueError('Truncated CDR length')
        size=struct.unpack_from(endian+'I',payload,offset)[0];offset+=4
        if offset+size>len(payload):raise ValueError('Truncated CDR data')
        value=payload[offset:offset+size];offset+=size
        if string:
            if not value or value[-1]!=0:raise ValueError('Invalid CDR string')
            return value[:-1].decode('utf-8')
        return value
    blob(string=True)  # frame_id
    packet=blob();codec=blob(string=True).lower()
    if not packet:raise ValueError('Empty video packet')
    return sec+nanosec*1e-9,codec,packet


def video_packets(path,topic):
    import rosbag2_py
    reader=rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path),storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
    topics={t.name:t.type for t in reader.get_all_topics_and_types()}
    if topics.get(topic)!='foxglove_msgs/msg/CompressedVideo':
        raise ValueError(f'{topic} is missing or is not foxglove_msgs/msg/CompressedVideo')
    definitions=[d.encoded_message_definition for d in reader.get_all_message_definitions()
                 if d.topic_type=='foxglove_msgs/msg/CompressedVideo']
    if not definitions:raise ValueError('Missing embedded CompressedVideo schema')
    fields=[line.split('#')[0].strip() for line in definitions[0].splitlines()]
    fields=[line for line in fields if line][:4]
    if fields!=['builtin_interfaces/Time timestamp','string frame_id','uint8[] data','string format']:
        raise ValueError('Unsupported CompressedVideo field layout')
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while reader.has_next():
        _,payload,_=reader.read_next()
        yield decode_compressed_video(payload)
