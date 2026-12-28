"""Rate-limited H.264 profile for paired fisheye publishers."""

import av


def configure(codec):
    """Configure an unopened libx264 encoder and return its clock filter.

    Constrain the H.264 payload per publisher. RTP, encryption and any
    retransmissions use additional bandwidth. VBV allows short bursts.
    """
    codec.bit_rate = 850_000
    codec.options = {
        "preset": "veryfast",
        "tune": "zerolatency",
        "profile": "baseline",
        "crf": "28",
        "maxrate": "850k",
        "bufsize": "950k",
        "x264-params": (
            "aq-mode=1:keyint=300:min-keyint=300:scenecut=0:repeat-headers=1:aud=1"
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
                graph.add("addroi", "x=0:y=0:w=80:h=80:qoffset=-0.60"),
                graph.add("buffersink"),
            )
            graph.configure()
        graph.push(frame)
        return graph.pull()

    return protect_clock
