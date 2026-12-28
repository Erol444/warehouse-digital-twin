"""Rate-limited H.264 profile for paired fisheye publishers."""

import av


def configure(codec, *, high_quality=False):
    """Configure an unopened libx264 encoder and return its clock filter.

    Constrain the H.264 payload per publisher. RTP, encryption and any
    retransmissions use additional bandwidth. VBV allows short bursts.
    """
    keyint = 120 if high_quality else 300
    offset = "-0.5" if high_quality else "-0.60"
    codec.bit_rate = 1_900_000 if high_quality else 850_000
    codec.options = {
        "preset": "veryfast",
        "tune": "zerolatency",
        "profile": "baseline",
        "crf": "21" if high_quality else "28",
        "maxrate": "1900k" if high_quality else "850k",
        "bufsize": "1300k" if high_quality else "950k",
        "x264-params": (
            f"aq-mode=1:keyint={keyint}:min-keyint={keyint}:scenecut=0:repeat-headers=1:aud=1"
        ),
    }
    graph = av.filter.Graph()

    def protect_clock(frame):
        # Apply the ROI after color conversion so conversion cannot strip its
        # side data. Preserve extra detail in the 66 px source timestamp crop.
        frame = frame.reformat(format="yuv420p")
        if not graph.configured:
            graph.link_nodes(
                graph.add_buffer(template=frame),
                graph.add("addroi", f"x=0:y=0:w=80:h=80:qoffset={offset}"),
                graph.add("buffersink"),
            )
            graph.configure()
        graph.push(frame)
        return graph.pull()

    return protect_clock
