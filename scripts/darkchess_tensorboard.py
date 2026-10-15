#!/usr/bin/env python3
"""Bridge native scalar JSONL to standard TensorBoard events without PyTorch."""
import argparse
import json
import math
import os
from pathlib import Path
import time


class ScalarWriter:
    def __init__(self, folder):
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        self.writer=EventFileWriter(str(folder))

    def write(self, metrics, step, wall_time=None):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        values=[Summary.Value(tag=key,simple_value=float(value)) for key,value in metrics.items()
                if isinstance(value,(int,float)) and math.isfinite(value)]
        self.writer.add_event(Event(wall_time=wall_time or time.time(),step=int(step),
                                    summary=Summary(value=values)))
        self.writer.flush()

    def close(self):
        self.writer.close()


def consume(path, writer, offset=0, step_offset=0):
    if not path.exists():
        return offset
    with path.open() as stream:
        stream.seek(offset)
        while True:
            position=stream.tell()
            line=stream.readline()
            if not line or not line.endswith("\n"):
                return position
            record=json.loads(line)
            metrics=record["metrics"]
            writer.write(metrics,metrics.get("agent_steps",0)+step_offset,record.get("wall_time"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl",type=Path)
    parser.add_argument("--logdir",type=Path,required=True)
    parser.add_argument("--follow",action="store_true")
    parser.add_argument("--pid",type=int)
    parser.add_argument("--step-offset",type=int,default=0)
    args=parser.parse_args()
    writer=ScalarWriter(args.logdir)
    try:
        offset=0
        while True:
            offset=consume(args.jsonl,writer,offset,args.step_offset)
            if not args.follow:
                break
            if args.pid:
                try:os.kill(args.pid,0)
                except ProcessLookupError:
                    consume(args.jsonl,writer,offset,args.step_offset)
                    break
            time.sleep(0.5)
    finally:
        writer.close()


if __name__=="__main__":
    main()
